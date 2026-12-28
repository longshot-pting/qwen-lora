"""ms-swift template plugin supporting both `.clip.json` videos and `.kf.json` 1024x576 keyframes.

Handles BOTH raw string/Path descriptors AND HuggingFace `datasets.Image(decode=False)` dicts
(`{'bytes': None, 'path': '/.../xxx.kf.json'}`) produced by `ms-swift`'s `RowPreprocessor._cast_mm_data`.
"""
from pathlib import Path
import sys

from swift.template.templates.qwen import Qwen3_5Template

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen35_collab_media import load_keyframe, load_keyframes, load_video  # noqa: E402

_original_preprocess_inputs = Qwen3_5Template._preprocess_inputs
_original_load_image = Qwen3_5Template._load_image
_original_replace_tag = Qwen3_5Template.replace_tag


def _extract_suffix_path(item, suffix: str) -> str | None:
    if isinstance(item, dict):
        p = item.get("path")
        if isinstance(p, (str, Path)) and str(p).endswith(suffix):
            return str(p)
        return None
    if isinstance(item, (str, Path)) and str(item).endswith(suffix):
        return str(item)
    return None


def collab_preprocess_inputs(self, inputs, *args, **kwargs):
    images = getattr(inputs, "images", None) or []
    kf_pairs = [
        (i, p)
        for i, im in enumerate(images)
        if (p := _extract_suffix_path(im, ".kf.json")) is not None
    ]
    if kf_pairs and (self.load_images or self.mode in {"vllm", "lmdeploy"} or self.max_pixels is not None):
        decoded = load_keyframes([p for _, p in kf_pairs])
        for (idx, _), pil_im in zip(kf_pairs, decoded, strict=True):
            inputs.images[idx] = pil_im
    return _original_preprocess_inputs(self, inputs, *args, **kwargs)


def collab_load_image(image, load_images: bool):
    kf_path = _extract_suffix_path(image, ".kf.json")
    if kf_path is not None:
        return load_keyframe(kf_path) if load_images else kf_path
    return _original_load_image(image, load_images)


def collab_native_tag(self, media_type, index, inputs):
    if media_type == "video":
        clip_path = _extract_suffix_path(inputs.videos[index], ".clip.json")
        if clip_path is not None:
            frames, metadata = load_video(clip_path)
            inputs.videos[index] = frames
            inputs.mm_processor_kwargs.setdefault("video_metadata", []).append(metadata)
            inputs.mm_processor_kwargs["do_sample_frames"] = False
            return ["<|video_pad|>"]
    if media_type == "image":
        kf_path = _extract_suffix_path(inputs.images[index], ".kf.json")
        if kf_path is not None:
            inputs.images[index] = load_keyframe(kf_path)
            return _original_replace_tag(self, media_type, index, inputs)
    return _original_replace_tag(self, media_type, index, inputs)


Qwen3_5Template._preprocess_inputs = collab_preprocess_inputs
Qwen3_5Template._load_image = staticmethod(collab_load_image)
Qwen3_5Template.replace_tag = collab_native_tag
