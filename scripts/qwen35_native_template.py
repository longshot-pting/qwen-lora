"""ms-swift plugin for v5 absolute-time, synchronized video descriptors."""
from pathlib import Path
import sys

from swift.template.templates.qwen import Qwen3_5Template

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen35_native_media import load_video

_original_replace_tag = Qwen3_5Template.replace_tag


def native_tag(self, media_type, index, inputs):
    if media_type != 'video' or not str(inputs.videos[index]).endswith('.clip.json'):
        return _original_replace_tag(self, media_type, index, inputs)
    frames, metadata = load_video(inputs.videos[index])
    inputs.videos[index] = frames
    inputs.mm_processor_kwargs.setdefault('video_metadata', []).append(metadata)
    inputs.mm_processor_kwargs['do_sample_frames'] = False
    return ['<|video_pad|>']


Qwen3_5Template.replace_tag = native_tag
