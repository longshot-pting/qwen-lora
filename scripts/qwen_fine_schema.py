"""Qwen-local label aggregation and legacy metadata validation."""

from __future__ import annotations

import copy
import re

SOP_TYPES = ("wrong_order", "wrong_execution", "wrong_count", "extra_action")
SOP_EVENT_TYPES = ("omitted_step", *SOP_TYPES)
OBJECT_TYPES = ("object_error", "object_visible")
TYPES = {"sop": SOP_TYPES, "object": OBJECT_TYPES}
VALUES = {0, 1, "unknown", "not_applicable"}
MAX_L2_REASON_CHARS = 400
MAX_OBSERVED_ACTION_CHARS = 320


def parse_window(value: dict, core: list[int], shown_start: float, shown_end: float,
                 final: bool, count_ids: set[str], core_start: float | None = None,
                 core_end: float | None = None,
                 core_intervals: dict[int, tuple[float, float]] | None = None,
                 *, action_handoff: bool = True) -> dict:
    expected = {"l2_labels", "error_events", "count_locations", "final_omission"}
    if action_handoff:
        expected |= {"last_action", "observed_actions"}
    if not isinstance(value, dict):
        raise ValueError("Window response must be a JSON object")
    value = copy.deepcopy(value)
    # Astra sometimes places this final-only field alongside final_omission.
    # Accept that equivalent shape without weakening the remaining checks.
    if (final and set(value) == expected | {"unfinished_actions"}
            and isinstance(value["final_omission"], dict)
            and "unfinished_actions" not in value["final_omission"]):
        value["final_omission"]["unfinished_actions"] = value.pop("unfinished_actions")
    if set(value) != expected:
        raise ValueError(f"Invalid window response keys: missing={sorted(expected - set(value))}, "
                         f"extra={sorted(set(value) - expected)}")
    if (final and min(core) == 1 and isinstance(value["final_omission"], dict)
            and set(value["final_omission"]) == {"label", "reason", "missing_steps"}):
        # A one-window episode has no earlier core window to backfill.
        value["final_omission"]["unfinished_actions"] = []
    if not action_handoff:
        # Reuse the common label/event checks without asking the model for a summary.
        value["last_action"] = None if final else "Source L2 descriptions supplied"
        value["observed_actions"] = []
    if final:
        if value["last_action"] is not None:
            raise ValueError("Final last_action must be null")
    elif not isinstance(value["last_action"], str) or not value["last_action"].strip() or len(value["last_action"]) > 500:
        raise ValueError("Invalid last_action")
    actions = value["observed_actions"]
    if not isinstance(actions, list) or len(actions) > 64:
        raise ValueError("Invalid observed_actions")
    previous_time = shown_start
    for action in actions:
        if not isinstance(action, dict) or set(action) != {"l2_index", "time_s", "action", "sop_step", "status"}:
            raise ValueError("Invalid observed action fields")
        index, action_time = action["l2_index"], action["time_s"]
        if type(index) is not int or index not in core or type(action_time) not in (int, float):
            raise ValueError("Invalid observed action location")
        if not shown_start - .02 <= action_time <= shown_end + .02 or action_time < previous_time:
            raise ValueError("Observed actions must be in time order within the shown window")
        if core_intervals is not None:
            start, end = core_intervals[index]
            if not start - .02 <= action_time <= end + .02:
                raise ValueError("Observed action time outside its L2")
        if (not isinstance(action["action"], str) or not action["action"].strip()
                or len(action["action"]) > MAX_OBSERVED_ACTION_CHARS):
            raise ValueError("Invalid observed action description")
        if action["sop_step"] is not None and (not isinstance(action["sop_step"], str) or
                                                not action["sop_step"].strip() or len(action["sop_step"]) > 240):
            raise ValueError("Invalid observed SOP step")
        if not isinstance(action["status"], str) or action["status"] not in {"completed", "in_progress", "unclear"}:
            raise ValueError("Invalid observed action status")
        previous_time = action_time
    omission = value["final_omission"]
    if final:
        if not isinstance(omission, dict) or set(omission) != {"label", "reason", "missing_steps", "unfinished_actions"}:
            raise ValueError("Final window requires final_omission")
        label, reason, missing = omission["label"], omission["reason"], omission["missing_steps"]
        if (type(label) is not int and label != "unknown") or label not in {0, 1, "unknown"}:
            raise ValueError("Invalid final omission label")
        if (not isinstance(missing, list) or
                any(not isinstance(x, dict) or set(x) != {"sop_step", "reason"} or
                    not isinstance(x["sop_step"], str) or not x["sop_step"].strip() or
                    len(x["sop_step"]) > 240 or not isinstance(x["reason"], str) or
                    not x["reason"].strip() or len(x["reason"]) > 300 for x in missing) or
                len(missing) != len({x["sop_step"] for x in missing})):
            raise ValueError("Invalid missing steps")
        if isinstance(reason, str) and len(reason) > 500:
            raise ValueError("Final omission reason too long")
        if label == 1 and (not missing or not isinstance(reason, str) or not reason.strip()):
            raise ValueError("Positive final omission needs missing steps and reason")
        if label == "unknown" and (missing or not isinstance(reason, str) or not reason.strip()):
            raise ValueError("Uncertain final omission needs reason but no asserted missing steps")
        if label == 0 and (missing or reason is not None):
            raise ValueError("Negative final omission needs empty missing steps and null reason")
        unfinished = omission["unfinished_actions"]
        if (not isinstance(unfinished, list) or len(unfinished) > 64 or
                any(not isinstance(x, dict) or set(x) != {"l2_index", "sop_step", "reason"} or
                    type(x["l2_index"]) is not int or not 1 <= x["l2_index"] < min(core) or
                    not isinstance(x["sop_step"], str) or not x["sop_step"].strip() or
                    len(x["sop_step"]) > 240 or not isinstance(x["reason"], str) or
                    not x["reason"].strip() or len(x["reason"]) > 300 for x in unfinished) or
                len(unfinished) != len({(x["l2_index"], x["sop_step"]) for x in unfinished})):
            raise ValueError("Invalid prior-window unfinished actions")
    elif omission is not None:
        raise ValueError("Non-final final_omission must be null")
    labels = value["l2_labels"]
    if not isinstance(labels, list) or len(labels) != len(core):
        raise ValueError("One label row per core L2 required")
    by_index = {}
    for row in labels:
        if not isinstance(row, dict) or set(row) != {"l2_index", "object", "sop", "reasons"}:
            raise ValueError("Invalid L2 label row")
        i = row["l2_index"]
        if type(i) is not int or i not in core or i in by_index:
            raise ValueError("Invalid or duplicate core L2 index")
        for dim, names in TYPES.items():
            if not isinstance(row[dim], dict) or set(row[dim]) != set(names):
                raise ValueError(f"Missing or extra {dim} label")
            if any(type(v) is not int and not isinstance(v, str) or v not in VALUES
                   for v in row[dim].values()):
                raise ValueError("Invalid label value")
            if not isinstance(row["reasons"], dict) or set(row["reasons"]) != set(TYPES):
                raise ValueError("Missing L2 reasons dimensions")
            reasons = row["reasons"].get(dim)
            if isinstance(reasons, dict):
                # A missing null for a non-positive label carries no information.
                # Keep requiring a written reason for every positive label.
                for kind in names:
                    if kind not in reasons and row[dim][kind] != 1:
                        reasons[kind] = None
            if not isinstance(reasons, dict) or set(reasons) != set(names):
                raise ValueError(f"Missing or extra {dim} reasons")
            for kind in names:
                reason = row["reasons"][dim][kind]
                if row[dim][kind] == 1:
                    if not isinstance(reason, str) or not reason.strip() or len(reason) > MAX_L2_REASON_CHARS:
                        raise ValueError(f"Positive L2 label needs short reason within {MAX_L2_REASON_CHARS} characters: "
                                         f"L2-{i:02d} {dim}.{kind}")
                elif reason is not None:
                    raise ValueError(f"Non-positive L2 reason must be null: L2-{i:02d} {dim}.{kind}")
        by_index[i] = row
    events = value["error_events"]
    if not isinstance(events, list):
        raise ValueError("error_events must be a list")
    seen = set()
    positive = set()
    for event in events:
        required = {"dimension", "error_type", "sop_step", "anchor", "evidence_start_s",
                    "evidence_end_s", "expected", "observed", "reversed_sop_steps"}
        if not isinstance(event, dict) or set(event) != required:
            raise ValueError("Invalid error event fields")
        dim, kind, anchor = event["dimension"], event["error_type"], event["anchor"]
        if dim not in TYPES or kind not in TYPES[dim] or kind == "wrong_count":
            raise ValueError("Invalid event type; count and omission are decided separately")
        if not isinstance(anchor, str):
            raise ValueError("Invalid anchor")
        match = re.fullmatch(r"(?:L2-|BEFORE-L2-)(\d+)", anchor)
        if match:
            index = int(match.group(1))
            if index not in core or anchor.startswith("BEFORE-"):
                raise ValueError("Event anchor outside core or wrong anchor kind")
        else:
            raise ValueError("Invalid event anchor")
        start, end = event["evidence_start_s"], event["evidence_end_s"]
        if any(type(t) not in (int, float) for t in (start, end)) or not shown_start - .02 <= start <= end <= shown_end + .02:
            raise ValueError("Evidence time outside shown window")
        if core_start is not None and core_end is not None and (end < core_start or start > core_end):
            raise ValueError("Event evidence lies only in context")
        if index is not None and core_intervals is not None:
            anchor_start, anchor_end = core_intervals[index]
            if end < anchor_start or start > anchor_end:
                raise ValueError("Event evidence does not intersect anchor L2")
        for field in ("sop_step", "expected", "observed"):
            if not isinstance(event[field], str) or not event[field].strip():
                raise ValueError(f"Empty {field}")
        reversed_steps = event["reversed_sop_steps"]
        if kind == "wrong_order":
            if not isinstance(reversed_steps, list) or len(reversed_steps) < 2 or any(
                    not isinstance(x, str) or not x.strip() for x in reversed_steps):
                raise ValueError("wrong_order requires reversed SOP steps")
        elif reversed_steps != []:
            raise ValueError("reversed_sop_steps must otherwise be []")
        identity = (dim, kind, anchor, event["sop_step"])
        if identity in seen:
            raise ValueError("Duplicate event")
        seen.add(identity)
        if by_index[index][dim][kind] != 1:
            raise ValueError("Event must have matching positive L2 label")
        positive.add((index, dim, kind))
        # Non-order events can describe an operation continuing across L2s.
        # Every wrong-order L2 needs its own event and reason.
        if core_intervals is not None and kind != "wrong_order":
            for other_index, (other_start, other_end) in core_intervals.items():
                if other_index in by_index and start < other_end and end > other_start:
                    positive.add((other_index, dim, kind))
    for i, row in by_index.items():
        for dim, names in TYPES.items():
            for kind in names:
                if row[dim][kind] == 1 and (i, dim, kind) not in positive:
                    raise ValueError(f"Positive L2 label lacks event evidence: L2-{i:02d} {dim}.{kind}")
                if kind == "wrong_count" and row[dim][kind] == 1:
                    raise ValueError("Main window cannot decide wrong_count")
    if final and omission["label"] == 1:
        for step in omission["missing_steps"]:
            events.append({"dimension": "sop", "error_type": "omitted_step", "sop_step": step["sop_step"],
                           "anchor": "END", "evidence_start_s": max(shown_start, shown_end - 1),
                           "evidence_end_s": shown_end, "expected": step["sop_step"],
                           "observed": step["reason"], "reversed_sop_steps": [],
                           "source": "final_omission"})
    locations = value["count_locations"]
    if not isinstance(locations, list) or len(locations) != len(count_ids):
        raise ValueError("Count locations must cover counted actions")
    found = set()
    for location in locations:
        if not isinstance(location, dict) or set(location) != {"action_id", "l2_indexes"}:
            raise ValueError("Invalid count location")
        action_id, indexes = location["action_id"], location["l2_indexes"]
        if action_id not in count_ids or action_id in found or not isinstance(indexes, list) or any(
                type(i) is not int or i not in core for i in indexes) or len(indexes) != len(set(indexes)):
            raise ValueError("Invalid count location indexes")
        found.add(action_id)
        if any(by_index[i]["sop"]["wrong_count"] != "unknown" for i in indexes):
            raise ValueError("Located count group must remain unknown before dense review")
    count_indexes = {i for location in locations for i in location["l2_indexes"]}
    if any(by_index[i]["sop"]["wrong_count"] != "not_applicable"
           for i in core if i not in count_indexes):
        raise ValueError("Unlocated L2 cannot claim count judgment")
    if not action_handoff:
        value.pop("last_action")
        value.pop("observed_actions")
    return value


def summarize(labels: list[dict], events: list[dict], final_omission: dict | None = None) -> dict:
    result = {}
    for dim, kinds, criterion in (("object", ("object_error",), "target_object_correctness"),
                                  ("object", ("object_visible",), "target_visible"),
                                  ("sop", SOP_EVENT_TYPES, "sop_execution_correctness")):
        relevant = [e for e in events if e["dimension"] == dim and e["error_type"] in kinds]
        unknown = [(row["l2_index"], kind) for row in labels for kind in TYPES[dim]
                   if kind in kinds and row[dim][kind] == "unknown"]
        if relevant:
            result[criterion] = {"overall": "fail"}
        elif unknown or criterion == "sop_execution_correctness" and final_omission is not None and final_omission["label"] == "unknown":
            result[criterion] = {"overall": "uncertain"}
        else:
            result[criterion] = {"overall": "pass"}
    return result


def apply_final_unfinished(labels: list[dict], events: list[dict],
                           final_omission: dict, boundaries: list[dict]) -> None:
    """Backfill wrong_execution when only the video endpoint proves noncompletion."""
    by_index = {row["l2_index"]: row for row in labels}
    for action in final_omission["unfinished_actions"]:
        index, step, reason = action["l2_index"], action["sop_step"], action["reason"]
        if index not in by_index:
            raise ValueError(f"Unfinished action references absent L2-{index:02d}")
        row = by_index[index]
        if row["sop"]["wrong_execution"] != 1:
            row["sop"]["wrong_execution"] = 1
            row["reasons"]["sop"]["wrong_execution"] = reason
        elif reason not in row["reasons"]["sop"]["wrong_execution"]:
            row["reasons"]["sop"]["wrong_execution"] = (
                row["reasons"]["sop"]["wrong_execution"] + "; " + reason)[:300]
        if not any(event["dimension"] == "sop" and event["error_type"] == "wrong_execution"
                   and event["anchor"] == f"L2-{index:02d}" and event["sop_step"] == step
                   for event in events):
            boundary = boundaries[index - 1]
            events.append({"dimension": "sop", "error_type": "wrong_execution",
                           "sop_step": step, "anchor": f"L2-{index:02d}",
                           "evidence_start_s": boundary["start_s"],
                           "evidence_end_s": boundary["end_s"], "expected": step,
                           "observed": reason, "reversed_sop_steps": [],
                           "source": "final_unfinished_review"})


def apply_count_review(labels: list[dict], events: list[dict], requirements: list[dict],
                       locations: dict[str, list[int]], outcomes: dict[str, dict],
                       boundaries: list[dict]) -> None:
    """Anchor a whole-group count judgment at its last L2, after dense review."""
    by_index = {row["l2_index"]: row for row in labels}
    anchor_values = {}
    anchor_reasons = {}
    for item in requirements:
        action_id = item["action_id"]
        outcome = outcomes[action_id]
        indexes = locations[action_id]
        for index in indexes:
            by_index[index]["sop"]["wrong_count"] = "not_applicable"
            by_index[index]["reasons"]["sop"]["wrong_count"] = None
        anchor = indexes[-1] if indexes else len(boundaries)
        label = (1 if outcome["verdict"] == "fail" else 0 if outcome["verdict"] == "pass"
                 else "unknown")
        anchor_values.setdefault(anchor, []).append(label)
        if label == 1:
            if not indexes:
                raise ValueError("Count failure has no located action; omission needs visual event")
            events.append({"dimension": "sop", "error_type": "wrong_count",
                           "sop_step": item["sop_clause"], "anchor": f"L2-{anchor:02d}",
                           "evidence_start_s": min(boundaries[i - 1]["start_s"] for i in indexes),
                           "evidence_end_s": max(boundaries[i - 1]["end_s"] for i in indexes),
                           "expected": item["target_phrase"],
                           "observed": (f"{outcome['observed_count']} complete repetitions; "
                                        f"{' '.join(outcome['evidence'].splitlines())}"),
                           "reversed_sop_steps": [],
                           "source": "dense_count_review"})
            anchor_reasons.setdefault(anchor, []).append((
                f"Expected {item['target_phrase']}; observed {outcome['observed_count']} complete repetitions. "
                f"{' '.join(outcome['evidence'].splitlines())}"))
    for index, values in anchor_values.items():
        by_index[index]["sop"]["wrong_count"] = (1 if 1 in values else
                                                    "unknown" if "unknown" in values else 0)
        if index in anchor_reasons:
            by_index[index]["reasons"]["sop"]["wrong_count"] = "; ".join(anchor_reasons[index])[:300]
