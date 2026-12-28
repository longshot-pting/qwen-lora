"""Qwen-owned main-window, count and recovery prompts.

Count wording uses the user-approved concise counting units and motion-proxy
guidance. Prompt updates remain independent of later Astra annotation changes. The optional video backend supplies images,
never prompt text or output validation.
"""
from __future__ import annotations
import base64
import hashlib
import json
import math
import re
import tempfile
from pathlib import Path
import qwen_protocol as protocol
from qwen_counting import count_location_candidates, count_requirements, count_verdict

COUNT_REVIEW_REVISION = "count_observation_v1"
TARGET_COMPARISON = re.compile(
    r"(?:,?\s+(?:rather than|instead of)\s+the\s+(?:required|expected)\s+"
    r"|;\s*(?:the\s+)?(?:required|expected|target)\s+(?:count|number)\s+is\s+)"
    r".*?(?=[.!?](?:\s|$)|$)", re.I)

CAMERAS = ("scene", "left", "right")
DEFAULT_FINE_FPS = 4
LONG_WINDOW_FINE_FPS = 2
FINE_HIGH_FPS_LIMIT_S = 30.0
FINE_TILE_WIDTH = 256

def sampling_interval_text(times: list[float]) -> str:
    """Describe the gaps between the time points actually sent to the model."""
    if len(times) < 2:
        return "Only one time point was sampled; there is no adjacent sampling interval."
    gaps = [end - start for start, end in zip(times, times[1:])]
    if all(math.isclose(gap, gaps[0], abs_tol=1e-6) for gap in gaps[1:]):
        return f"Adjacent sampled time points are approximately {gaps[0]:.3f} seconds apart, including across sheet boundaries."
    return "Actual gaps between adjacent sampled time points, in order (seconds): " + ", ".join(
        f"{gap:.3f}" for gap in gaps
    ) + "."


def count_review_prompt(requirements: list[dict], windows: list[dict], *,
                        unlocated_requirements: list[dict] | None = None,
                        l2_timeline: str | None = None,
                        cycle_units: bool = False,
                        motion_proxy_inference: bool = False,
                        protocol: str | None = None, blind: bool = False) -> str:
    if protocol not in (None, "subtask_checks_v2"):
        raise ValueError(f"Unsupported count protocol: {protocol}")
    if blind and (unlocated_requirements or l2_timeline is not None):
        raise ValueError("Count observations require localized visual inputs")
    describe_interval = sampling_interval_text
    if protocol:
        from qwen_protocol import interval_text
        describe_interval = interval_text
    by_id = {item["action_id"]: item for item in requirements}
    descriptions = []
    for window in windows:
        action_id = window["action_id"]
        requirement = by_id[action_id]
        task = requirement["blind_clause"] if blind else requirement["sop_clause"]
        required = "" if blind else f"required {requirement['target_phrase']}; "
        descriptions.append(
            f"- {action_id}: {task} ({required}video interval "
            f"{window['start_s']:.2f}-{window['end_s']:.2f}s; {describe_interval(window['sample_times_s'])})")
    missing = unlocated_requirements or []
    missing_description = "\n".join(
        f"- {item['action_id']}: {item['sop_clause']} (required {item['target_phrase']}; "
        "no L2 action segment was located in the first stage)"
        for item in missing
    )
    l2_guidance = ""
    if l2_timeline is not None:
        l2_guidance = (
            "\nComplete neutral L2 action timeline (absolute seconds):\n"
            f"{l2_timeline}\n"
            "For each action with no located L2 segment, check the complete L2 labels yourself. "
            "If no L2 label describes the required action, you may judge that subtask omitted: "
            "return verdict fail, observed_count 0, and explain that no matching L2 action "
            "label exists. If a matching label does exist but no fine-sampled frames were "
            "provided for it, return uncertain with observed_count null; do not invent a "
            "count. Neutral L2 labels are action descriptions, not quality verdicts.\n"
        )
    evidence_instruction = (
        "For sampled windows, give brief timestamp evidence; for an omitted action, cite "
        "the absence of its label in the complete L2 timeline. "
        if l2_timeline is not None else "Give brief timestamp evidence for each result. "
    )
    images_intro = ("Images, when provided, follow below, " if l2_timeline is not None
                    else "Images follow below, ")
    l2_section = f"{missing_description}\n{l2_guidance}" if l2_timeline is not None else ""
    if cycle_units:
        if motion_proxy_inference:
            inference_guidance = (
                "If the interaction point is hidden, infer counts from continuous hand, wrist, "
                "tool, or cloth motion relative to the operated object. State when a count is "
                "inferred. Use uncertain with observed_count null only when the available motion "
                "cannot distinguish plausible counts. "
            )
        else:
            inference_guidance = (
                "Do not infer cycles across unclear gaps. In the evidence, state the "
                "action-specific cycle definition and list the approximate start and end time "
                "of each complete cycle; explain any visible incomplete final motion separately. "
                "If the frames do not support an exact number of complete cycles, answer "
                "uncertain with observed_count null. "
            )
        count_guidance = (
            "Define the counting unit from the SOP wording: “来回/往返” means A to B and back "
            "to A; “圈” means a complete approximately circular trajectory; “下/次” means "
            "individual repetitions, not automatically back-and-forth cycles; “向同一方向” "
            "counts only action-bearing strokes in that direction, excluding opposite-direction "
            "returns. Do not count pickup, repositioning, regripping, or withdrawal. "
            f"{inference_guidance}"
            "State the counting unit used. "
        )
    else:
        count_guidance = (
            "For each back-and-forth action, first locate the moving object's two endpoints in the "
            "visible frames: A is the starting endpoint and B is the opposite endpoint. Count one "
            "complete repetition only when the object moves A to B and then returns to A. Reaching "
            "B without returning to A is incomplete. Do not count separate strokes as complete "
            "cycles or infer cycles across gaps. "
            "For other actions, count only complete visible executions. If exact counting is not "
            "supported by the frames, answer uncertain with observed_count null. "
        )
    output = (
        'Return only JSON: {"counts":[{"action_id":"C1","observed_count":null,'
        '"evidence":"brief visible evidence with times"}]}. '
        "Include every listed action exactly once. Count the action marked 待计数动作 in each line. "
        "Report the observed number from the frames. Use a decimal for a measurable partial-turn action "
        "and null when the count cannot be determined."
        if blind else
        'Return only JSON: {"counts":[{"action_id":"C1","verdict":"pass|fail|uncertain",'
        '"observed_count":2,"evidence":"brief visible evidence with times"}]}. '
        "Include every listed action exactly once. A pass requires observed_count equal to the "
        "required number; fail requires a different observed_count; uncertain requires null."
    )
    if blind:
        count_guidance = count_guidance.replace("uncertain with observed_count null", "observed_count null")
        count_guidance += "For a partial-turn action, measure the visible rotation as a fraction of one turn. "
    evidence_source = "Count using the supplied frames." if blind else "Do not use any verdict from the coarse pass."
    prompt = (
        "Review only the execution counts of the listed SOP actions. "
        f"{images_intro}"
        "grouped by action and ordered by absolute video timestamp. Each image has up to four "
        "time columns; each column shows HEAD, left wrist, right wrist from top to bottom. "
        "If the HEAD view is occluded or unclear, use the wrist views to judge the motion. "
        f"{count_guidance}"
        f"{evidence_instruction}{evidence_source}\n"
        "Write all descriptions and explanations in English, except that direct quotations "
        "of the original SOP may remain in Chinese.\n"
        + "\n".join(descriptions) + "\n"
        f"{l2_section}"
        + output
    )

    if protocol:
        from qwen_protocol import MARKER, terminology
        prompt = MARKER + "\n" + terminology(prompt)
    return prompt


def count_observation_content(requirements, windows):
    """Build exactly the prompt and image captions used for count SFT rows."""
    prompt = count_review_prompt(requirements, windows, cycle_units=True, motion_proxy_inference=True,
                                 protocol="subtask_checks_v2", blind=True)
    captions = []
    for window in windows:
        times = window["sample_times_s"]
        for start in range(0, len(times), 4):
            stamps = ", ".join(f"{t:.2f}s" for t in times[start:start + 4])
            captions.append(f"{window['action_id']}, sheet {start // 4 + 1}: {stamps}<image>")
    return prompt + "".join(captions)


def response_json(value):
    if "counts" in value or "count_locations" in value:
        return value
    parts = value["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, re.S | re.I)
    parsed = json.loads(fenced[1] if fenced else text)
    if not isinstance(parsed, dict):
        raise ValueError("Model reply must be a JSON object")
    return parsed


def image_part(data):
    return {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(data).decode("ascii")}}


def request_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

def parse_count_review(response: dict, requirements: list[dict], *, observations=False) -> dict[str, dict]:
    value = response_json(response)
    if set(value) != {"counts"} or not isinstance(value["counts"], list):
        raise ValueError("Count review must contain a counts array")
    expected = {item["action_id"]: item for item in requirements}
    if len(value["counts"]) != len(expected):
        raise ValueError("Count review must cover every localized action")
    results = {}
    fields = {"action_id", "observed_count", "evidence"}
    if not observations:
        fields.add("verdict")
    for item in value["counts"]:
        if not isinstance(item, dict) or set(item) != fields:
            raise ValueError("Invalid count review fields")
        action_id = item["action_id"]
        if action_id not in expected or action_id in results:
            raise ValueError("Unexpected or duplicate count action ID")
        if not isinstance(item["evidence"], str) or not item["evidence"].strip():
            raise ValueError("Count review evidence must be nonempty")
        verdict, observed = count_verdict(expected[action_id], item["observed_count"])
        if not observations and item["verdict"] != verdict:
            raise ValueError("Count verdict disagrees with observed and required counts")
        results[action_id] = {**item, "verdict": verdict, "observed_count": observed}
    return results


def observation_target(answer, action_id=None):
    """Project the pinned count record onto fields the model can observe."""
    return dict(action_id=action_id or answer["action_id"],
                observed_count=answer["observed_count"],
                evidence=TARGET_COMPARISON.sub("", answer["evidence"]).strip())


def prepare_count_review(videos: dict[str, Path], requirements: list[dict], windows: list[dict],
                         output: Path, *, fps: int, max_request_bytes: int,
                         save_request: bool = False,
                         unlocated_requirements: list[dict] | None = None,
                         l2_timeline: str | None = None,
                         cycle_units: bool = False,
                         motion_proxy_inference: bool = False,
                         protocol: str | None = None, video_backend=None) -> tuple[dict, dict]:
    """Create one fine-sampled request covering every localized counted action."""
    if video_backend is None:
        raise ValueError("A video backend is required to sample count images")
    output.mkdir(parents=True, exist_ok=True)
    for old in output.glob("sheet_*.jpg"):
        old.unlink()
    parts = []
    window_metadata = []
    with tempfile.TemporaryDirectory(prefix="video-qc-count-") as work:
        work_dir = Path(work)
        for window_number, window in enumerate(windows, 1):
            action_id = window["action_id"]
            start, end = window["start_s"], window["end_s"]
            window_fps = window.get("sample_fps")
            if window_fps is None:
                window_fps = min(fps, LONG_WINDOW_FINE_FPS) if end - start > FINE_HIGH_FPS_LIMIT_S else fps
            if window_fps not in range(1, 31):
                raise ValueError("Invalid count review sample_fps")
            count = max(2, math.ceil((end - start) * window_fps) + 1)
            times = [start + index * (end - start) / (count - 1) for index in range(count)]
            passes = {
                camera: video_backend.extract_window_samples(videos[camera], times, work_dir / f"{action_id}_{window_number}" / camera)
                for camera in CAMERAS
            }
            sheet_count = 0
            for index in range(0, count, 4):
                points = [
                    {camera: passes[camera][position] for camera in CAMERAS}
                    for position in range(index, min(index + 4, count))
                ]
                stamps = times[index:index + 4]
                sheet = video_backend.contact_sheet(points, stamps, FINE_TILE_WIDTH)
                sheet_count += 1
                sheet_name = (f"sheet_{action_id}_{window_number:03d}_{sheet_count:03d}.jpg"
                              if "sample_fps" in window else f"sheet_{action_id}_{sheet_count:03d}.jpg")
                (output / sheet_name).write_bytes(sheet)
                parts += [{"text": f"{action_id}, sheet {sheet_count}: "
                          + ", ".join(f"{value:.2f}s" for value in stamps)}, image_part(sheet)]
            window_metadata.append({**window, "fps": window_fps,
                                    "sample_times_s": times, "sheet_count": sheet_count})
    prompt = count_review_prompt(requirements, window_metadata,
                                 unlocated_requirements=unlocated_requirements,
                                 l2_timeline=l2_timeline, cycle_units=cycle_units,
                                 motion_proxy_inference=motion_proxy_inference, protocol=protocol,
                                 blind=protocol == "subtask_checks_v2")
    parts.insert(0, {"text": prompt})
    request = {"contents": [{"role": "user", "parts": parts}],
               "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    size = len(request_bytes(request))
    if size > max_request_bytes:
        if fps > 4 and any(window["fps"] > 4 for window in window_metadata):
            return prepare_count_review(
                videos, requirements, windows, output, fps=max(4, fps // 2),
                max_request_bytes=max_request_bytes, save_request=save_request,
                unlocated_requirements=unlocated_requirements,
                l2_timeline=l2_timeline,
                cycle_units=cycle_units,
                motion_proxy_inference=motion_proxy_inference, protocol=protocol, video_backend=video_backend,
            )
        raise ValueError(f"Count review request is {size} bytes, over {max_request_bytes} byte limit")
    actual_rates = {window["fps"] for window in window_metadata}
    metadata = {"fps": next(iter(actual_rates)) if len(actual_rates) == 1 else None,
                "requested_fps": fps, "tile_width_px": FINE_TILE_WIDTH, "windows": window_metadata,
                "request_bytes": size, "request_sha256": hashlib.sha256(request_bytes(request)).hexdigest()}
    if protocol:
        metadata["protocol"] = protocol
    if motion_proxy_inference:
        metadata["prompt_version"] = COUNT_REVIEW_REVISION if protocol == "subtask_checks_v2" else "motion_proxy_v1"
    if l2_timeline is not None:
        metadata["unlocated_action_ids"] = [item["action_id"] for item in (unlocated_requirements or [])]
        metadata["l2_timeline_included"] = True
    (output / "prompt.txt").write_text(prompt, encoding="utf-8")
    write_json(output / "sampling.json", metadata)
    if save_request:
        (output / "request.json").write_bytes(request_bytes(request))
    return request, metadata



def window_prompt(template, sop, events, window, times, **unused):
    """Build Qwen's boundaries-only input, independent of the teacher template."""
    core = set(window['core_l2_indexes'])
    lines = [f"{'JUDGE' if i in core else 'CONTEXT'} Subtask-{i:02d} "
             f"[{events[i-1]['start_s']:.2f}, {events[i-1]['end_s']:.2f})s"
             for i in window['shown_l2_indexes']]
    context = (f"Call {window['index']}; shown interval [{window['start_s']:.2f}, "
               f"{window['end_s']:.2f})s. Judge only core interval "
               f"[{window['core_start_s']:.2f}, {window['core_end_s']:.2f})s, "
               f"Subtask indexes {', '.join(str(i) for i in window['core_l2_indexes'])}. "
               "All times are absolute seconds from episode start. Adjacent context is visible "
               "only to clarify the core actions. Do not treat an unfinished SOP step at the "
               "core boundary as a violation.")
    first, last = window['core_l2_indexes'][0], window['core_l2_indexes'][-1]
    boundaries = (f"This is window {window['index']}. " +
                  ('There is no previous window. ' if first == 1 else
                   'Earlier actual actions are recorded in the cumulative history below. ') +
                  ('This is the final video window; there is no later opportunity to perform an SOP step.'
                   if last == len(events) else 'A later core window follows; its action is not provided here.'))
    for key, value in {'TASK_SOP': sop, 'WINDOW_CONTEXT': context, 'WINDOW_BOUNDARIES': boundaries,
                       'L2_EVENTS': '\n'.join(lines), 'VIDEO_FRAMES': protocol.frame_description(times)}.items():
        template = template.replace('{{' + key + '}}', value)
    return template


subtask = protocol
PADDING_S = 4.0

COUNT_PATTERN = re.compile(r"(?P<count>\d+|[一二两三四五六七八九十]+)\s*(?:个\s*)?(?:完整\s*)?(?:来回|往返|次|下|圈|遍)")


def _numeric_requirements(sop: str) -> list[dict]:
    """Identify explicit numeric repetitions without relying on the first model verdict."""
    numerals = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
                "六": 6, "七": 7, "八": 8, "九": 9}

    def parse_number(value: str) -> int:
        if value.isdecimal():
            return int(value)
        if "十" in value:
            tens, units = value.split("十", 1)
            return (numerals[tens] if tens else 1) * 10 + (numerals[units] if units else 0)
        return numerals[value]

    requirements = []
    for match in COUNT_PATTERN.finditer(sop):
        start = max(sop.rfind(mark, 0, match.start()) for mark in "。；;\n") + 1
        ends = [sop.find(mark, match.end()) for mark in "。；;\n"]
        end = min((position for position in ends if position >= 0), default=len(sop))
        requirements.append({
            "action_id": f"C{len(requirements) + 1}",
            "sop_clause": sop[start:end].strip(),
            "target_count": parse_number(match.group("count")),
            "target_phrase": match.group(0),
        })
    return requirements


def legacy_count_requirements(sop_text: str) -> list[dict]:
    """Recover the action IDs used in older teacher and Qwen datasets."""
    parsed = _numeric_requirements(sop_text)
    result = []
    for item in parsed:
        nested = (item["target_phrase"] in {"一次", "1次"}
                  and "每遍" in item["sop_clause"]
                  and any(previous["sop_clause"] == item["sop_clause"]
                          and previous["target_phrase"].endswith("遍") for previous in result))
        if not nested:
            result.append({**item, "action_id": f"C{len(result) + 1}"})
    return result


def template_for(template: str, requirements: list[dict]) -> str:
    actions = "\n".join(f"- {item['action_id']}: {item['sop_clause']} (required {item['target_phrase']})"
                        for item in requirements) or "None."
    example = json.dumps([{"action_id": item["action_id"], "l2_indexes": []}
                          for item in requirements], ensure_ascii=False)
    if subtask.MARKER in template:
        example = json.dumps(subtask.rename(json.loads(example)), ensure_ascii=False)
    return template.replace("{{COUNT_ACTIONS}}", actions).replace("{{COUNT_EXAMPLE}}", example)


def recovery_request(sop_text: str, requirements: list[dict], events: list[dict],
                     window: dict, sampled_request: dict, *, protocol: str | None = None,
                     candidate_indexes: dict[str, set[int]] | None = None) -> dict:
    actions = []
    for item in requirements:
        aid = item["action_id"]
        candidates = "" if candidate_indexes is None else " (candidates: " + ", ".join(
            f"L2-{i:02d}" for i in sorted(candidate_indexes[aid])) + ")"
        actions.append(f"- {aid}: {item['sop_clause']}{candidates}")
    example = json.dumps({"count_locations": [{"action_id": item["action_id"],
                                               "l2_indexes": []} for item in requirements]},
                         ensure_ascii=False)
    guidance = (
        " Confirm the specified object, tool and actual motion from the frames. Return an empty list "
        "for a wrong object or tool, preparation, release, or insufficient visual evidence."
        if candidate_indexes is not None else
        " Do not choose mere preparation or release. If the action is not visible in the core, return an empty list."
    )
    candidate_scope = ", using only that action's candidate intervals" if candidate_indexes is not None else ""
    prompt = (
        "Locate the listed SOP actions from this synchronized three-view sampled window. "
        "The first video pass did not return L2 indexes for these actions. Return every "
        "JUDGE L2 interval containing a visible part of the action, including its final "
        f"return stroke{candidate_scope}.{guidance} Do not infer a repetition count.\n"
        f"Task SOP:\n{sop_text}\n"
        f"Actions to locate:\n" + "\n".join(actions) + "\n"
        "Core L2 intervals (absolute seconds):\n"
        + "\n".join(f"JUDGE L2-{i:02d} [{events[i - 1]['start_s']:.2f}, "
                    f"{events[i - 1]['end_s']:.2f})s"
                    for i in window["core_l2_indexes"]) + "\n"
        f"Return only JSON with this structure: {example}. "
        "Include each listed action ID exactly once."
    )
    if protocol == subtask.PROTOCOL:
        prompt = subtask.terminology(prompt).replace("l2_indexes", "subtask_indexes")
    parts = [{"text": prompt}, *sampled_request["contents"][0]["parts"][1:]]
    return {"contents": [{"role": "user", "parts": parts}],
            "generationConfig": sampled_request["generationConfig"]}


def parse_recovery_response(raw: dict, requirements: list[dict],
                            core_indexes: list[int], *, protocol: str | None = None,
                            candidate_indexes: dict[str, set[int]] | None = None) -> dict[str, list[int]]:
    value = response_json(raw)
    if protocol == subtask.PROTOCOL:
        for location in value.get("count_locations", []):
            if not isinstance(location, dict) or set(location) != {"action_id", "subtask_indexes"}:
                raise ValueError("Invalid subtask recovery location")
        value = subtask.rename(value, internal=True)
    if set(value) != {"count_locations"} or not isinstance(value["count_locations"], list):
        raise ValueError("Recovery response must contain count_locations only")
    if len(value["count_locations"]) != len(requirements):
        raise ValueError("Recovery response must cover every unlocated action")
    expected = {item["action_id"] for item in requirements}
    result = {}
    for location in value["count_locations"]:
        if not isinstance(location, dict) or set(location) != {"action_id", "l2_indexes"}:
            raise ValueError("Invalid recovery location fields")
        action_id, indexes = location["action_id"], location["l2_indexes"]
        if isinstance(indexes, list) and candidate_indexes is None:
            indexes = [int(match.group(1)) if isinstance(index, str)
                       and (match := re.fullmatch(r"(?:L2-|Subtask-)(\d+)", index)) else index
                       for index in indexes]
        if not isinstance(action_id, str) or action_id not in expected or action_id in result:
            raise ValueError("Unexpected or duplicate recovery action ID")
        if (not isinstance(indexes, list) or
                any(not isinstance(i, int) or isinstance(i, bool) or i not in core_indexes
                    for i in indexes) or len(set(indexes)) != len(indexes)):
            raise ValueError("Recovery indexes must be unique core L2 indexes")
        if candidate_indexes is not None and not set(indexes) <= candidate_indexes[action_id]:
            raise ValueError("Recovery returned indexes outside the action's candidates")
        result[action_id] = sorted(indexes)
    return result


def aggregate_windows(rows: list[dict], requirements: list[dict]) -> tuple[list[dict], list[dict], dict[str, list[int]]]:
    locations = {item["action_id"]: set() for item in requirements}
    labels, events = [], []
    for row in rows:
        labels.extend(row["prediction"]["l2_labels"])
        events.extend({**event, "window_index": row["window_index"]}
                      for event in row["prediction"]["error_events"])
        for location in row["prediction"]["count_locations"]:
            locations[location["action_id"]].update(location["l2_indexes"])
    return labels, events, {key: sorted(value) for key, value in locations.items()}


def review_windows(requirements: list[dict], locations: dict[str, list[int]], events: list[dict],
                   video_duration_s: float) -> tuple[list[dict], dict[str, dict]]:
    windows, unresolved = [], {}
    for item in requirements:
        action_id = item["action_id"]
        indexes = locations[action_id]
        if not indexes:
            unresolved[action_id] = {"action_id": action_id, "verdict": "uncertain",
                                     "observed_count": None,
                                     "evidence": "No video-supported count interval was located after visual recovery."}
            continue
        start = max(0.0, min(events[i - 1]["start_s"] for i in indexes) - PADDING_S)
        end = min(video_duration_s - 0.04, max(events[i - 1]["end_s"] for i in indexes) + PADDING_S)
        if end <= start:
            unresolved[action_id] = {"action_id": action_id, "verdict": "uncertain",
                                     "observed_count": None, "evidence": "Located L2 segments fall outside video duration."}
        else:
            windows.append({"action_id": action_id, "start_s": start, "end_s": end,
                            "l2_indexes": indexes})
    return windows, unresolved


def combined_verdict(*verdicts: str) -> str:
    if "fail" in verdicts:
        return "fail"
    if "uncertain" in verdicts:
        return "uncertain"
    return "pass"


