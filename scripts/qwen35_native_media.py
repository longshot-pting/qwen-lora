"""Read synchronized source cameras on the pinned v5 sampling timeline."""
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import av
from av.video.reformatter import VideoReformatter
import numpy as np
import torch
from PIL import Image, ImageOps

from qwen35_native_layout import frame_size


def camera_frames(container, times, area):
    """Select the decoded frame nearest each episode-relative time, using source PTS."""
    stream = container.streams.video[0]
    stream.thread_type = 'SLICE'
    stream.codec_context.thread_count = 1
    origin = stream.start_time or 0
    period = float(stream.time_base)
    rate = float(stream.average_rate)
    container.seek(origin + int(times[0] / period), stream=stream, backward=True)
    frames = (f for f in container.decode(stream) if f.pts is not None)
    # Own the swscale context in this decode process. VideoFrame.reformat
    # caches a threaded context that DataLoader workers can inherit after fork.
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
        if abs((frame.pts - origin) * period - target) > max(0.1, 2 / rate):
            raise ValueError(f'{container.name}: missing frame near episode time {target}')
        # Resize in libswscale before converting to RGB. Preserve the camera aspect ratio.
        scale = min(area[0] / frame.width, area[1] / frame.height)
        rgb = scaler.reformat(frame, width=max(1, round(frame.width * scale)),
                              height=max(1, round(frame.height * scale)), format='rgb24', threads=1)
        tile = rgb.to_image()
        yield ImageOps.pad(tile, area), frame.pts - origin


def load_video(path):
    path = Path(path)
    content = path.read_bytes()
    if path.name != hashlib.sha256(content).hexdigest() + '.clip.json':
        raise ValueError(f'Video sampling descriptor changed: {path}')
    clip = json.loads(content)
    times = clip['times_s']
    # Preserve camera tiles; only reduce the outer padding for the new contract.
    width, height = frame_size(clip)
    top = (height - 432) // 2
    frames = np.empty((len(times), height, width, 3), dtype=np.uint8)
    ticks = []
    with ExitStack() as stack:
        cameras = [stack.enter_context(av.open(clip['cameras'][key])) for key in ('scene', 'left', 'right')]
        stream = cameras[0].streams.video[0]
        base = float(stream.time_base)
        views = [camera_frames(camera, times, size) for camera, size in
                 zip(cameras, [(512, 288), (256, 144), (256, 144)], strict=True)]
        for index, ((chest, pts), (left, _), (right, _)) in enumerate(zip(*views, strict=True)):
            canvas = Image.new('RGB', (width, height))
            canvas.paste(chest, (0, top))
            canvas.paste(left, (0, top + 288))
            canvas.paste(right, (256, top + 288))
            frames[index] = canvas
            ticks.append(pts)
        # Metadata represents an absolute PTS clock. ticks / clock_rate gives
        # actual chest times even with irregular sampling or variable source FPS.
        duration = (stream.duration * base if stream.duration else times[-1] + base)
        metadata = dict(frames_indices=ticks, fps=1 / base, total_num_frames=max(ticks[-1]+1, round(duration/base)),
                        duration=duration, width=width, height=height, video_backend='pyav')
    return torch.from_numpy(frames).permute(0, 3, 1, 2), metadata
