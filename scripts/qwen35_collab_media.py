"""Shared native-video (512x448 @ 2FPS) and high-res subtask keyframe (1024x576) media loader.

Used identically by:
1. Dataset construction (`build_v6_collab_datasets.py`)
2. ms-swift SFT & evaluation (`qwen35_collab_template.py` for Qwen3.5-4B / Qwen3.8-27B)
3. Qwen4-35B-A3B FSDP2 SFT & evaluation (`train_qwen4_fsdp2.py`)
4. Closed-loop Bench40 evaluation (`eval_bench40_collab.py`)

Zero image files, zero symlinks, and zero hardlinks are created on PFS; all media is decoded
deterministically from the source MP4 cameras via content-addressed `.clip.json` / `.kf.json` descriptors.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import av
from av.video.reformatter import VideoReformatter
import numpy as np
from PIL import Image, ImageOps
import torch

from qwen35_native_layout import frame_size

KEYFRAME_SIZE = (1024, 576)
KEYFRAME_LAYOUTS = ("head_full_1024x576", "quad_3view_1024x576")


def camera_frames(container, times: list[float], area: tuple[int, int]):
    """Select the decoded frame nearest each episode-relative time using source PTS."""
    stream = container.streams.video[0]
    stream.thread_type = "SLICE"
    stream.codec_context.thread_count = 1
    origin = stream.start_time or 0
    period = float(stream.time_base)
    rate = float(stream.average_rate)
    container.seek(origin + int(max(0.0, times[0]) / period), stream=stream, backward=True)
    frames = (f for f in container.decode(stream) if f.pts is not None)
    scaler = VideoReformatter()
    after = next(frames)
    before = after
    for target in times:
        tick = target / period + origin
        while after.pts < tick:
            before = after
            following = next(frames, None)
            if following is None:
                break
            after = following
        frame = min((before, after), key=lambda f: abs(f.pts - tick))
        if abs((frame.pts - origin) * period - target) > max(0.15, 3.0 / rate):
            raise ValueError(f"{container.name}: missing frame near episode time {target}")
        scale = min(area[0] / frame.width, area[1] / frame.height)
        rgb = scaler.reformat(
            frame,
            width=max(1, round(frame.width * scale)),
            height=max(1, round(frame.height * scale)),
            format="rgb24",
            threads=1,
        )
        tile = rgb.to_image()
        yield ImageOps.pad(tile, area), frame.pts - origin


def _decode_camera_times_pil(cam_path: str, sorted_times: list[float]) -> dict[float, Image.Image]:
    """Open `cam_path` ONCE and decode native-resolution RGB PIL frames for all sorted `times`."""
    if not sorted_times:
        return {}
    out: dict[float, Image.Image] = {}
    with av.open(cam_path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        stream.codec_context.thread_count = 1
        origin = stream.start_time or 0
        period = float(stream.time_base)
        rate = float(stream.average_rate)
        max_dur = (
            max(0.0, stream.duration * period - (1.0 / max(rate, 1.0)))
            if stream.duration
            else None
        )
        clamped = [
            min(max(0.0, float(t)), max_dur) if max_dur is not None else max(0.0, float(t))
            for t in sorted_times
        ]
        container.seek(origin + int(min(clamped) / period), stream=stream, backward=True)
        frames = (f for f in container.decode(stream) if f.pts is not None)
        scaler = VideoReformatter()
        after = next(frames)
        before = after
        for orig_t, t_clamped in sorted(zip(sorted_times, clamped), key=lambda x: x[1]):
            if orig_t in out:
                continue
            tick = t_clamped / period + origin
            while after.pts < tick:
                before = after
                following = next(frames, None)
                if following is None:
                    break
                after = following
            frame = min((before, after), key=lambda f: abs(f.pts - tick))
            rgb = scaler.reformat(frame, width=frame.width, height=frame.height, format="rgb24", threads=1)
            out[orig_t] = rgb.to_image()
    return out


def _decode_single_rgb_pil(cam_path: str, target_s: float) -> Image.Image:
    t = float(target_s)
    return _decode_camera_times_pil(cam_path, [t])[t]


def subtask_keyframe_specs(subtask_index: int, start_s: float, end_s: float) -> list[dict]:
    """Deterministic, label-free 1~2 high-res (1024x576) keyframe schedule per JUDGE subtask."""
    s = max(0.0, float(start_s))
    e = max(s + 0.04, float(end_s))
    dur = e - s
    safe_hi = max(s, e - 0.04)
    if dur < 0.80:
        t_mid = round(min(safe_hi, s + 0.50 * dur), 3)
        return [{
            "subtask_index": int(subtask_index),
            "slot": 1,
            "time_s": t_mid,
            "layout": "quad_3view_1024x576",
        }]
    t1 = round(min(safe_hi, s + 0.35 * dur), 3)
    t2 = round(min(safe_hi, max(t1 + 0.04, s + 0.70 * dur)), 3)
    return [
        {
            "subtask_index": int(subtask_index),
            "slot": 1,
            "time_s": t1,
            "layout": "head_full_1024x576",
        },
        {
            "subtask_index": int(subtask_index),
            "slot": 2,
            "time_s": t2,
            "layout": "quad_3view_1024x576",
        },
    ]


def format_keyframe_section(specs: list[dict]) -> str:
    """Deterministic prompt block describing high-res subtask keyframes placed before <video>."""
    if not specs:
        return ""
    lines = [
        "High-resolution subtask keyframes (1024x576; inspect small objects, part mechanisms, "
        "compartment counts, colors, and hand/container occlusion details alongside the 2 FPS video below):"
    ]
    for sp in specs:
        idx = int(sp["subtask_index"])
        t = float(sp["time_s"])
        if sp["layout"] == "head_full_1024x576":
            desc = f"Subtask-{idx:02d} keyframe {sp['slot']} at {t:.2f}s (full HEAD view 1024x576): <image>"
        else:
            desc = (
                f"Subtask-{idx:02d} keyframe {sp['slot']} at {t:.2f}s "
                "(2x2 512x288 views: top-left HEAD, top-right HEAD tabletop zoom, "
                "bottom-left left wrist, bottom-right right wrist): <image>"
            )
        lines.append(desc)
    return "\n".join(lines)


def _compose_keyframe_from_decoded(
    layout: str,
    head_raw: Image.Image,
    left_raw: Image.Image | None = None,
    right_raw: Image.Image | None = None,
) -> Image.Image:
    if layout not in KEYFRAME_LAYOUTS:
        raise ValueError(f"Unsupported keyframe layout: {layout}")
    if layout == "head_full_1024x576":
        return ImageOps.pad(head_raw, KEYFRAME_SIZE, method=Image.Resampling.BICUBIC)

    assert left_raw is not None and right_raw is not None
    w, h = head_raw.size
    crop_w = max(64, round(w * 0.56))
    crop_h = max(36, round(crop_w * 9 / 16))
    x0 = max(0, (w - crop_w) // 2)
    y0 = min(max(0, round(h * 0.30)), max(0, h - crop_h))
    head_zoom_raw = head_raw.crop((x0, y0, min(w, x0 + crop_w), min(h, y0 + crop_h)))

    tile_size = (512, 288)
    canvas = Image.new("RGB", KEYFRAME_SIZE)
    canvas.paste(ImageOps.pad(head_raw, tile_size, method=Image.Resampling.BICUBIC), (0, 0))
    canvas.paste(ImageOps.pad(head_zoom_raw, tile_size, method=Image.Resampling.BICUBIC), (512, 0))
    canvas.paste(ImageOps.pad(left_raw, tile_size, method=Image.Resampling.BICUBIC), (0, 288))
    canvas.paste(ImageOps.pad(right_raw, tile_size, method=Image.Resampling.BICUBIC), (512, 288))
    return canvas


def render_keyframe_image(cameras: dict[str, str], time_s: float, layout: str) -> Image.Image:
    if layout not in KEYFRAME_LAYOUTS:
        raise ValueError(f"Unsupported keyframe layout: {layout}")
    head_raw = _decode_single_rgb_pil(cameras["scene"], time_s)
    if layout == "head_full_1024x576":
        return _compose_keyframe_from_decoded(layout, head_raw)
    left_raw = _decode_single_rgb_pil(cameras["left"], time_s)
    right_raw = _decode_single_rgb_pil(cameras["right"], time_s)
    return _compose_keyframe_from_decoded(layout, head_raw, left_raw, right_raw)


def _read_verified_kf_spec(path: str | Path) -> dict:
    p = Path(path)
    content = p.read_bytes()
    if p.name != hashlib.sha256(content).hexdigest() + ".kf.json":
        raise ValueError(f"Keyframe descriptor hash mismatch: {p}")
    spec = json.loads(content)
    if tuple(spec.get("size", [1024, 576])) != KEYFRAME_SIZE:
        raise ValueError(f"Unexpected keyframe size in {p}: {spec.get('size')}")
    return spec


def load_keyframes(paths: list[str | Path]) -> list[Image.Image]:
    """Batch-decode multiple `.kf.json` descriptors with at most 1 `av.open` per camera MP4."""
    if not paths:
        return []
    specs = [_read_verified_kf_spec(p) for p in paths]
    needed: dict[str, set[float]] = {}
    for sp in specs:
        t = float(sp["time_s"])
        cams = sp["cameras"]
        needed.setdefault(cams["scene"], set()).add(t)
        if sp["layout"] != "head_full_1024x576":
            needed.setdefault(cams["left"], set()).add(t)
            needed.setdefault(cams["right"], set()).add(t)

    decoded_cache: dict[str, dict[float, Image.Image]] = {
        cam_p: _decode_camera_times_pil(cam_p, sorted(t_set))
        for cam_p, t_set in needed.items()
    }

    images: list[Image.Image] = []
    for sp in specs:
        t = float(sp["time_s"])
        cams = sp["cameras"]
        layout = sp["layout"]
        head_im = decoded_cache[cams["scene"]][t]
        if layout == "head_full_1024x576":
            img = _compose_keyframe_from_decoded(layout, head_im)
        else:
            img = _compose_keyframe_from_decoded(
                layout,
                head_im,
                decoded_cache[cams["left"]][t],
                decoded_cache[cams["right"]][t],
            )
        if img.size != KEYFRAME_SIZE:
            raise AssertionError(f"Rendered keyframe size {img.size} != {KEYFRAME_SIZE}")
        images.append(img)
    return images


def load_keyframe(path: str | Path) -> Image.Image:
    return load_keyframes([path])[0]


def load_video(path: str | Path):
    p = Path(path)
    content = p.read_bytes()
    if p.name != hashlib.sha256(content).hexdigest() + ".clip.json":
        raise ValueError(f"Video sampling descriptor changed: {p}")
    clip = json.loads(content)
    times = clip["times_s"]
    width, height = frame_size(clip)
    top = (height - 432) // 2
    frames = np.empty((len(times), height, width, 3), dtype=np.uint8)
    ticks = []
    with ExitStack() as stack:
        cameras = [stack.enter_context(av.open(clip["cameras"][key])) for key in ("scene", "left", "right")]
        stream = cameras[0].streams.video[0]
        base = float(stream.time_base)
        views = [
            camera_frames(camera, times, size)
            for camera, size in zip(cameras, [(512, 288), (256, 144), (256, 144)], strict=True)
        ]
        for index, ((chest, pts), (left, _), (right, _)) in enumerate(zip(*views, strict=True)):
            canvas = Image.new("RGB", (width, height))
            canvas.paste(chest, (0, top))
            canvas.paste(left, (0, top + 288))
            canvas.paste(right, (256, top + 288))
            frames[index] = canvas
            ticks.append(pts)
        duration = stream.duration * base if stream.duration else times[-1] + base
        metadata = dict(
            frames_indices=ticks,
            fps=1 / base,
            total_num_frames=max(ticks[-1] + 1, round(duration / base)),
            duration=duration,
            width=width,
            height=height,
            video_backend="pyav",
        )
    return torch.from_numpy(frames).permute(0, 3, 1, 2), metadata
