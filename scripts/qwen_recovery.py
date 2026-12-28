"""Inference-only count localization, versioned separately from the SFT prompt."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import qwen_protocol as qwen
from qwen_prompt_builders import CAMERAS, FINE_TILE_WIDTH

SAMPLE_FPS = 1
PROTOCOL = "qwen_count_recovery_1fps_v1"


def contract():
    return {"protocol": PROTOCOL, "sample_fps": SAMPLE_FPS,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "episode_pipeline_sha256": hashlib.sha256(
                Path(__file__).with_name("predict_episode.py").read_bytes()).hexdigest()}


def recovery_prompt(sop_text, requirements, events, window):
    actions = "\n".join(f"- {item['action_id']}: {item['sop_clause']}" for item in requirements)
    indexes = window["core_l2_indexes"]
    example = {"count_locations": [{"action_id": item["action_id"],
                                    "subtask_indexes": [indexes[0]]}
                                   for item in requirements]}
    intervals = "\n".join(
        f"JUDGE Subtask-{i:02d} [{events[i - 1]['start_s']:.2f}, {events[i - 1]['end_s']:.2f})s"
        for i in indexes)
    return (
        "Locate the listed SOP actions from this synchronized three-view sampled window. "
        "The first video pass did not return Subtask indexes for these actions. "
        "Return every JUDGE subtask containing a visible part of the action, including its final "
        "return stroke. Do not choose mere preparation or release. If the action is not visible "
        "in the core, return an empty list. Do not infer a repetition count.\n"
        "Frames are sampled at 1 FPS (one second apart). Each contact-sheet column shows "
        "HEAD, left wrist, and right wrist from top to bottom. Start and end pose images are "
        "also provided.\n"
        f"Task SOP:\n{sop_text}\nActions to locate:\n{actions}\n"
        f"Core Subtask intervals (absolute seconds):\n{intervals}\n"
        "subtask_indexes must be an array of JSON integers corresponding to the numbered "
        "Subtask entries in Core Subtask intervals above. For example, Subtask-04 means the "
        "integer 4, not its start/end timestamps. Use only indexes listed in this window, "
        "without duplicates. Do not return seconds, time ranges, or strings.\n"
        f"Return only JSON with this structure: {json.dumps(example, ensure_ascii=False)}. "
        "The example illustrates integer index format only, not a prediction. Include each "
        "listed action ID exactly once; use subtask_indexes: [] if it is not observed in this core."
    )


def prepare_request(sop_text, requirements, events, window, original_images, videos,
                    output, video_backend):
    """Resample only the recovery pass; retain the original window endpoint poses."""
    start, end = window["start_s"], window["end_s"]
    if end <= start or not window["core_l2_indexes"] or len(original_images) < 2:
        raise ValueError("Recovery requires a nonempty window and start/end pose images")
    times = [start + i / SAMPLE_FPS for i in range(math.ceil((end - start) * SAMPLE_FPS))
             if start + i / SAMPLE_FPS < end - 1e-8]
    if not times:
        raise ValueError("Recovery window has no sampling points")
    output.mkdir(parents=True, exist_ok=True)
    sheets, groups = [], []
    with TemporaryDirectory(prefix="qwen-recovery-") as tmp:
        frames = {camera: video_backend.extract_window_samples(
            videos[camera], times, Path(tmp) / camera) for camera in CAMERAS}
        for first in range(0, len(times), 4):
            stamps = times[first:first + 4]
            points = [{camera: frames[camera][i] for camera in CAMERAS}
                      for i in range(first, first + len(stamps))]
            sheet = output / f"sheet_{len(sheets) + 1:03d}.jpg"
            sheet.write_bytes(video_backend.contact_sheet(points, stamps, FINE_TILE_WIDTH))
            sheets.append(str(sheet.resolve()))
            groups.append(stamps)
    images = [original_images[0], *sheets, original_images[-1]]
    prompt = recovery_prompt(sop_text, requirements, events, window)
    parts = qwen.window_parts(prompt, groups)
    request = {"contents": [{"parts": parts}], "generationConfig": {"temperature": 0}}
    metadata = {"protocol": PROTOCOL, "sample_fps": SAMPLE_FPS,
                "start_s": start, "end_s": end, "sample_times_s": times,
                "core_subtask_indexes": window["core_l2_indexes"], "images": images,
                "sheet_count": len(sheets), "contract": contract()}
    (output / "sampling.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    from window_inputs import request_content
    (output / "prompt.txt").write_text(request_content(parts), encoding="utf-8")
    return request, images
