"""Qwen-owned output contract, handoff and prompt versioning.

Legacy L2 rows/events are internal derived views, never additional model targets.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import re
from pathlib import Path

PROTOCOL = "subtask_checks_v2"
MARKER = "Protocol: " + PROTOCOL
PIPELINE_ID = "object_sop_visible_core8_padding4s_three_views2fps_" + PROTOCOL
TEMPLATE = Path(__file__).parent / "prompts" / "qwen_subtask_checks_v2.md"
OWNER = "qwen"
CHECKS = {"object_error": "object", "object_visible": "object", "wrong_order": "sop",
          "wrong_execution": "sop", "extra_action": "sop"}
KEYS = {"l2_index": "subtask_index", "l2_indexes": "subtask_indexes"}


def rename(value, *, internal=False):
    keys = {v: k for k, v in KEYS.items()} if internal else KEYS
    if isinstance(value, list):
        return [rename(x, internal=internal) for x in value]
    if isinstance(value, dict):
        return {keys.get(k, k): rename(v, internal=internal) for k, v in value.items()}
    return value


def terminology(text):
    return re.sub(r"\bL2\b", "Subtask", text)


def interval_text(times):
    if len(times) < 2:
        return "Only one time point was sampled; no adjacent sampling interval is available."
    gaps = [b - a for a, b in zip(times, times[1:])]
    if all(math.isclose(g, gaps[0], abs_tol=1e-6) for g in gaps):
        return f"Adjacent sampled time points are approximately {gaps[0]:.3f} seconds apart."
    return (f"Sampling intervals vary from {min(gaps):.3f} to {max(gaps):.3f} seconds. "
            "Exact timestamps are provided beside the corresponding images.")


def frame_description(times):
    return ("Images follow in time order. The first standalone image shows the start pose and "
            "the last shows the end pose. In each contact sheet, time columns run left to right; "
            "each column shows HEAD, left wrist, and right wrist from top to bottom. "
            + interval_text(times) + " Exact timestamps appear beside the corresponding images.")


def window_parts(prompt, groups):
    """Identical text/image ordering for teacher requests and SFT rows."""
    parts = [{"text": prompt},
             {"text": "First video frames (start pose): top to bottom, HEAD, left wrist, right wrist."},
             {"inlineData": None}]
    for i, stamps in enumerate(groups, 1):
        times = ", ".join(f"{t:.2f}s" for t in stamps)
        parts.extend([{"text": f"Sample sheet {i}: columns left to right are {times}"
                               "; each column top to bottom is HEAD, left wrist, right wrist."},
                      {"inlineData": None}])
    parts.extend([{"text": "Last video frames (end pose): top to bottom, HEAD, left wrist, right wrist."},
                  {"inlineData": None}])
    return parts


def action_handoff(actions):
    """Drop legacy point timestamps when exporting previously annotated history."""
    cleaned = []
    for action in actions:
        item = copy.deepcopy(action)
        item.pop("time_s", None)
        cleaned.append(item)
    return rename(cleaned)


def bind_handoff(prompt, actions):
    if "{{PREVIOUS_CORE_ACTION}}" in prompt:
        raise ValueError("Subtask protocol has no separate last-action handoff")
    marker = "{{OBSERVED_ACTIONS_HANDOFF}}"
    if prompt.count(marker) != 1:
        raise ValueError("Expected one cumulative action handoff")
    prompt = prompt.replace(marker, json.dumps(action_handoff(actions), ensure_ascii=False))
    if re.search(r"{{[A-Z_]+}}", prompt):
        raise ValueError("Unbound prompt placeholder")
    return prompt


def parse_window(value, core, shown_start, shown_end, final, count_ids,
                 core_start=None, core_end=None, core_intervals=None):
    """Validate wire checks and reuse legacy validation only for shared metadata.

    Evidence has no model-supplied time or SOP-step field. Derived event ranges
    are clipped subtask boundaries, explicitly marked as such (not exact evidence).
    """
    import qwen_fine_schema as legacy
    expected = {"subtask_checks", "count_locations", "observed_actions", "final_omission"}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("Expected subtask_checks/count_locations/observed_actions/final_omission only")
    rows = value["subtask_checks"]
    if not isinstance(rows, list) or len(rows) != len(core):
        raise ValueError("Exactly one check row per judged subtask is required")
    base = rename({k: v for k, v in value.items() if k != "subtask_checks"}, internal=True)
    actions = base.pop("observed_actions")
    if not isinstance(actions, list) or len(actions) > 64:
        raise ValueError("Invalid observed_actions")
    previous_index = -1
    for action in actions:
        if not isinstance(action, dict) or set(action) != {"l2_index", "action", "sop_step", "status"}:
            raise ValueError("Observed actions require subtask_index/action/sop_step/status only")
        index = action["l2_index"]
        if type(index) is not int or index not in core:
            raise ValueError("Observed action must belong to a judged subtask")
        position = core.index(index)
        if position < previous_index:
            raise ValueError("Observed actions must follow subtask order; within a subtask list them in observed order")
        previous_index = position
        if (not isinstance(action["action"], str) or not action["action"].strip()
                or len(action["action"]) > legacy.MAX_OBSERVED_ACTION_CHARS):
            raise ValueError("Invalid observed action description")
        step = action["sop_step"]
        if step is not None and (not isinstance(step, str) or not step.strip() or len(step) > 240):
            raise ValueError("Invalid observed SOP step")
        if not isinstance(action["status"], str) or action["status"] not in {"completed", "in_progress", "unclear"}:
            raise ValueError("Invalid observed action status")
    base.update(l2_labels=[], error_events=[])
    locations = base["count_locations"]
    if not isinstance(locations, list):
        raise ValueError("Invalid count_locations")
    located = set()
    for item in locations:
        if not isinstance(item, dict) or set(item) != {"action_id", "l2_indexes"}:
            raise ValueError("Invalid subtask count location")
        if not isinstance(item["l2_indexes"], list) or any(type(i) is not int for i in item["l2_indexes"]):
            raise ValueError("Count locations require integer subtask indexes")
        located.update(item["l2_indexes"])
    positives, seen = [], set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"subtask_index", *CHECKS}:
            raise ValueError("Invalid subtask check fields")
        index = row["subtask_index"]
        if type(index) is not int or index not in core or index in seen:
            raise ValueError("Invalid or duplicate judged subtask index")
        seen.add(index)
        normalized = {"l2_index": index, "object": {}, "sop": {}, "reasons": {"object": {}, "sop": {}}}
        for kind, dim in CHECKS.items():
            check = row[kind]
            if not isinstance(check, dict):
                raise ValueError("Checks must be objects with label and optional positive evidence")
            label = check.get("label")
            if not ((type(label) is int and label in (0, 1)) or
                    (isinstance(label, str) and label in ("unknown", "not_applicable"))):
                raise ValueError("Invalid subtask label")
            fields = {"label", "evidence"} if label == 1 else {"label"}
            if set(check) != fields:
                raise ValueError("Only positive checks contain evidence; reason fields are not allowed")
            if label == 1:
                evidence = check["evidence"]
                if not isinstance(evidence, list) or not 1 <= len(evidence) <= 16:
                    raise ValueError("Positive checks require a nonempty evidence list")
                signatures = set()
                for entry in evidence:
                    if not isinstance(entry, dict) or set(entry) != {"expected", "observed"}:
                        raise ValueError("Evidence contains expected and observed only")
                    if any(not isinstance(s, str) or not s.strip() or len(s) > 2000 for s in entry.values()):
                        raise ValueError("Evidence requires nonempty expected/observed text within 2000 characters")
                    signature = (entry["expected"], entry["observed"])
                    if signature in signatures:
                        raise ValueError("Duplicate evidence")
                    signatures.add(signature)
                positives.append((index, dim, kind, copy.deepcopy(evidence)))
            # Validate actions, omission and locations without inventing model event fields.
            normalized[dim][kind] = 0 if label == 1 else label
            normalized["reasons"][dim][kind] = None
        normalized["sop"]["wrong_count"] = "unknown" if index in located else "not_applicable"
        normalized["reasons"]["sop"]["wrong_count"] = None
        base["l2_labels"].append(normalized)
    parsed = legacy.parse_window(base, core, shown_start, shown_end, final, count_ids,
                                 core_start, core_end, core_intervals, action_handoff=False)
    parsed["observed_actions"] = actions
    by_index = {r["l2_index"]: r for r in parsed["l2_labels"]}
    for index, dim, kind, evidence in positives:
        by_index[index][dim][kind] = 1
        by_index[index]["reasons"][dim][kind] = "; ".join(e["observed"] for e in evidence)
        start, end = core_intervals[index] if core_intervals else (shown_start, shown_end)
        for entry in evidence:
            parsed["error_events"].append({"dimension": dim, "error_type": kind,
                "sop_step": entry["expected"], "anchor": f"L2-{index:02d}",
                "evidence_start_s": max(start, shown_start), "evidence_end_s": min(end, shown_end),
                **entry, "reversed_sop_steps": [], "source": PROTOCOL,
                "evidence_scope": "subtask_boundary"})
    return parsed


def to_wire(value, *, core_intervals=None):
    """Convert legacy/internal labels to the wire shape, preserving evidence text."""
    rows = []
    for row in value["l2_labels"]:
        index = row["l2_index"]
        target = {"subtask_index": index}
        for kind, dim in CHECKS.items():
            label = row[dim][kind]
            check = {"label": label}
            if label == 1:
                events = [e for e in value["error_events"] if e["dimension"] == dim and e["error_type"] == kind
                          and e["anchor"] == f"L2-{index:02d}"]
                if not events and core_intervals is not None and kind != "wrong_order":
                    start, end = core_intervals[index]
                    events = [e for e in value["error_events"] if e["dimension"] == dim and e["error_type"] == kind
                              and e["evidence_start_s"] < end and e["evidence_end_s"] > start]
                if not events:
                    raise ValueError(f"Positive subtask {index} {kind} has no applicable evidence")
                pairs = list(dict.fromkeys((e["expected"], e["observed"]) for e in events))
                check["evidence"] = [{"expected": a, "observed": b} for a, b in pairs]
            target[kind] = check
        rows.append(target)
    return {"subtask_checks": rows,
            **rename({k: copy.deepcopy(value[k]) for k in ("count_locations", "final_omission")}),
            "observed_actions": action_handoff(value["observed_actions"])}


def source_paths():
    return {"template": TEMPLATE, "protocol": Path(__file__),
             "prompts": Path(__file__).with_name("qwen_prompt_builders.py"),
             "counting": Path(__file__).with_name("qwen_counting.py"),
             "schema": Path(__file__).with_name("qwen_fine_schema.py"),
             "strict_windows": Path(__file__).with_name("strict_windows.py"),
             "fragmentation": Path(__file__).with_name("plan_strict_windows.py"),
             "window_inputs": Path(__file__).with_name("window_inputs.py")}


def contract():
    """Hash only files owned by this Qwen repository, never the Astra source."""
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in source_paths().items()}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {"owner": OWNER, "protocol": PROTOCOL, "sha256": digest, "sources": hashes}


def snapshot(directory):
    """Save the exact local prompt-building sources alongside data/checkpoints."""
    expected = contract()
    paths = []
    for path in source_paths().values():
        relative = path.resolve().relative_to(Path(__file__).resolve().parent)
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        paths.append(target)
    if expected != contract():
        raise ValueError("Qwen prompt sources changed while saving a snapshot")
    return paths


def plan_windows(events, *, max_core=8, cap_seconds=120, padding=4):
    """Same boundary-preserving plan for teacher annotation and Qwen inputs."""
    windows = []
    first = 0
    while first < len(events):
        stop = min(len(events), first + max_core)
        start = max(0.0, events[first]["start_s"] - padding)
        while True:
            end = min(events[-1]["end_s"], events[stop - 1]["end_s"] + padding)
            if stop == first + 1 or end - start < cap_seconds - 1e-8:
                break
            stop -= 1
        windows.append({"index": len(windows) + 1, "start_s": start, "end_s": end,
                        "core_start_s": events[first]["start_s"], "core_end_s": events[stop - 1]["end_s"],
                        "core_l2_indexes": [e["index"] for e in events[first:stop]],
                        "shown_l2_indexes": [e["index"] for e in events if e["end_s"] > start and e["start_s"] < end]})
        first = stop
    return windows
