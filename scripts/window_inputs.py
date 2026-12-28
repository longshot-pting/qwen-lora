"""Build the same shortened v3 L2 inputs for export and live inference."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


CAP_SECONDS = 120
PADDING_SECONDS = 4
MAX_CORE_L2 = 8
EPSILON = 1e-8
TEMPLATE_NAME = "object_sop_visible_l2_fine_prompt.md"


def teacher_modules(repo: Path):
    sys.path.insert(0, str(repo.resolve()))
    from bench import head_camera, l2_windows, object_sop_visible_fine_schema
    from bench import object_sop_visible_l2_fine_benchmark, sop_correctness_benchmark

    return (l2_windows, head_camera, sop_correctness_benchmark,
            object_sop_visible_l2_fine_benchmark, object_sop_visible_fine_schema)


def under_cap(start, end, cap_seconds=CAP_SECONDS):
    return end - start < cap_seconds - EPSILON


def split_window(original, events, *, max_core_l2=MAX_CORE_L2, cap_seconds=CAP_SECONDS):
    core = original["core_l2_indexes"]
    if len(core) <= max_core_l2 and (len(core) == 1 or under_cap(original["start_s"], original["end_s"], cap_seconds)):
        yield original
        return
    offset = 0
    while offset < len(core):
        stop = min(len(core), offset + max_core_l2)
        core_start = events[core[offset] - 1]["start_s"]
        start = max(0.0, core_start - PADDING_SECONDS)
        while True:
            core_end = events[core[stop - 1] - 1]["end_s"]
            end = min(events[-1]["end_s"], core_end + PADDING_SECONDS)
            if stop == offset + 1 or under_cap(start, end, cap_seconds):
                break
            stop -= 1
        yield {**original, "start_s": start, "end_s": end, "core_start_s": core_start,
               "core_end_s": core_end, "core_l2_indexes": core[offset:stop],
               "shown_l2_indexes": [e["index"] for e in events if e["end_s"] > start and e["start_s"] < end]}
        offset = stop


def image_groups(row, original, window):
    """Keep the exact sampling grid the teacher saw, including on split windows."""
    times = original["sample_times_s"]
    sheets = row["images"][1:-1]
    if len(sheets) != (len(times) + 3) // 4:
        raise ValueError("Source sampling metadata does not match its sheets")
    for i, path in enumerate(sheets):
        stamps = times[4 * i:4 * (i + 1)]
        keep = [j for j, t in enumerate(stamps)
                if window["start_s"] - EPSILON <= t < window["end_s"] - EPSILON]
        if keep:
            yield Path(path), stamps[keep[0]:keep[-1] + 1], keep, len(stamps)


def render_images(row, original, window, groups, relative, stage, destination, videos, head, views):
    result = [Path(row["images"][0])]
    work = stage / relative
    work.mkdir(parents=True, exist_ok=True)
    width = original["tile_width_px"]
    for i, (source, stamps, keep, columns) in enumerate(groups, 1):
        if len(stamps) == columns:
            result.append(source)
            continue
        target = relative / f"sheet_{i:03d}.jpg"
        with Image.open(source) as sheet:
            if sheet.width != width * columns:
                raise ValueError(f"Unexpected contact sheet width: {source}")
            cropped = sheet.crop((keep[0] * width, 0, (keep[-1] + 1) * width, sheet.height))
            (stage / target).write_bytes(views.jpeg_bytes(cropped))
        result.append(destination / target)
    result.append(Path(row["images"][-1]))
    with TemporaryDirectory(dir=work) as tmp:
        for position, field, name in ((0, "start_s", "first_views.jpg"), (-1, "end_s", "last_views.jpg")):
            if abs(window[field] - original[field]) < EPSILON:
                continue
            time = window[field] if position == 0 else max(window["start_s"], window[field] - 0.04)
            frames = {camera: head.extract_frame_at(video, time, Path(tmp) / f"{camera}-{name}")
                      for camera, video in videos.items()}
            target = relative / name
            (stage / target).write_bytes(views.endpoint_sheet(frames))
            result[position] = destination / target
    return list(map(str, result))


def request_content(parts):
    return "".join(part["text"] if "text" in part else "<image>" for part in parts)


def window_parts(prompt, groups):
    if "Protocol: subtask_checks_v2" in prompt:
        from qwen_protocol import window_parts as shared_parts
        return shared_parts(prompt, [stamps for _, stamps, _, _ in groups])
    parts = [{"text": prompt},
             {"text": "First video frames (start pose): top to bottom, HEAD, left wrist, right wrist."},
             {"inlineData": None}]
    for i, (_, stamps, _, _) in enumerate(groups, 1):
        times = ", ".join(f"{t:.2f}s" for t in stamps)
        parts.extend([{"text": f"Sample sheet {i}: columns left to right are {times}"
                               "; each column top to bottom is HEAD, left wrist, right wrist."},
                      {"inlineData": None}])
    parts.extend([{"text": "Last video frames (end pose): top to bottom, HEAD, left wrist, right wrist."},
                  {"inlineData": None}])
    return parts


def format_input(prompt, groups):
    return request_content(window_parts(prompt, groups))


def bind_handoff(prompt: str, previous_action: str | None, actions: list[dict]) -> str:
    if "Protocol: subtask_checks_v2" in prompt:
        from qwen_protocol import bind_handoff as shared_bind
        return shared_bind(prompt, actions)
    previous_marker = "{{PREVIOUS_CORE_ACTION}}"
    if previous_marker in prompt:
        if not isinstance(previous_action, str) or not previous_action.strip():
            raise ValueError("Previous window's last_action is required before inference")
        prompt = prompt.replace(previous_marker, json.dumps(previous_action, ensure_ascii=False))
    elif previous_action is not None or actions:
        raise ValueError("Unexpected action handoff for the first window")
    progress_marker = "{{OBSERVED_ACTIONS_HANDOFF}}"
    if prompt.count(progress_marker) != 1:
        raise ValueError("Prompt needs one observed actions handoff marker")
    prompt = prompt.replace(progress_marker, json.dumps(actions, ensure_ascii=False))
    if re.search(r"{{[A-Z_]+}}", prompt):
        raise ValueError("Unbound prompt placeholder")
    return prompt
