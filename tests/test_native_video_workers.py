"""Regression for DataLoader fork after Swift's parent-process video preview."""
import hashlib
import json
import multiprocessing
import sys
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qwen35_native_media import load_video


def decoded_signature(path):
    frames, metadata = load_video(path)
    return hashlib.sha256(frames.numpy().tobytes()).hexdigest(), metadata['frames_indices']


class NativeVideoWorkerTest(unittest.TestCase):
    def test_rectangular_canvas_preserves_camera_pixels_and_source_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            camera = Path(tmp) / 'camera.mkv'
            with av.open(str(camera), 'w') as output:
                stream = output.add_stream('ffv1', rate=4)
                stream.width, stream.height, stream.pix_fmt = 854, 480, 'yuv420p'
                for value in (80, 160):
                    pixels = np.full((480, 854, 3), value, dtype=np.uint8)
                    output.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format='rgb24')))
                output.mux(stream.encode())
            clip = dict(cameras=dict.fromkeys(('scene', 'left', 'right'), str(camera)),
                        times_s=[0, 0.25])
            decoded = []
            for size in (None, [512, 448]):
                if size:
                    clip['frame_size'] = size
                content = json.dumps(clip).encode()
                path = Path(tmp) / (hashlib.sha256(content).hexdigest() + '.clip.json')
                path.write_bytes(content)
                decoded.append(load_video(path))
            (square, square_meta), (rectangle, rectangle_meta) = decoded
            self.assertEqual(tuple(rectangle.shape), (2, 3, 448, 512))
            self.assertTrue(np.array_equal(square[:, :, 40:472].numpy(), rectangle[:, :, 8:440].numpy()))
            self.assertEqual(int(rectangle[:, :, :8].count_nonzero()), 0)
            self.assertEqual(int(rectangle[:, :, 440:].count_nonzero()), 0)
            self.assertEqual(rectangle_meta['height'], 448)
            for key in ('frames_indices', 'fps', 'duration'):
                self.assertEqual(square_meta[key], rectangle_meta[key])

    @unittest.skipUnless('fork' in multiprocessing.get_all_start_methods(), 'requires fork')
    def test_two_workers_after_parent_decoded_same_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            camera = Path(tmp) / 'camera.mkv'
            with av.open(str(camera), 'w') as output:
                stream = output.add_stream('ffv1', rate=4)
                stream.width, stream.height, stream.pix_fmt = 640, 360, 'yuv420p'
                for i in range(4):
                    pixels = np.full((360, 640, 3), 60 * i, dtype=np.uint8)
                    frame = av.VideoFrame.from_ndarray(pixels, format='rgb24')
                    output.mux(stream.encode(frame))
                output.mux(stream.encode())
            clip = dict(cameras=dict.fromkeys(('scene', 'left', 'right'), str(camera)),
                        times_s=[0, 0.25, 0.5, 0.75])
            content = json.dumps(clip).encode()
            path = Path(tmp) / (hashlib.sha256(content).hexdigest() + '.clip.json')
            path.write_bytes(content)
            expected = decoded_signature(path)
            loader = DataLoader([path, path], batch_size=None, num_workers=2,
                                multiprocessing_context='fork', timeout=30, collate_fn=decoded_signature)
            self.assertEqual(list(loader), [expected, expected])
