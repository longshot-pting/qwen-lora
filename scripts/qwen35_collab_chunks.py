"""ms-swift plugin for memory-bounded ViT chunking across both keyframes and native videos."""
from functools import wraps
import os

import torch
from swift.template.base import Template
from swift.template.templates.qwen import Qwen3_5Template
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model, Qwen3_5VisionModel


def vision_batches(grid_thw, limit):
    batch = []
    size = offset = 0
    for times, height, width in grid_thw.tolist():
        plane = height * width
        capacity = limit // plane
        if capacity < 1:
            raise ValueError(f"One temporal/image group has {plane} patches; chunk limit is {limit}")
        while times:
            count = min(times, capacity)
            if batch and size + count * plane > limit:
                yield slice(offset, offset + size), grid_thw.new_tensor(batch)
                offset += size
                batch, size = [], 0
            batch.append([count, height, width])
            size += count * plane
            times -= count
    if batch:
        yield slice(offset, offset + size), grid_thw.new_tensor(batch)


class FrozenVisionChunks:
    def __init__(self, visual, max_patches):
        self.visual = visual
        self.max_patches = max_patches
        self.dtype = visual.dtype

    @torch.no_grad()
    def __call__(self, pixels, *, grid_thw):
        if pixels.shape[0] <= self.max_patches:
            return self.visual(pixels, grid_thw=grid_thw).pooler_output
        features = [
            self.visual(pixels[patches], grid_thw=grid).pooler_output
            for patches, grid in vision_batches(grid_thw, self.max_patches)
        ]
        return torch.cat(features, dim=0)


MAX_PATCHES = int(os.environ.get("QWEN35_VISION_CHUNK_PATCHES", "16384"))


def chunked_inputs_embeds(inputs_embeds, inputs, visual, processor, config):
    if isinstance(visual, Qwen3_5VisionModel) and not any(p.requires_grad for p in visual.parameters()):
        visual = FrozenVisionChunks(visual, MAX_PATCHES)
    return Template._get_inputs_embeds_hf(inputs_embeds, inputs, visual, processor, config)


Qwen3_5Template._get_inputs_embeds_hf = staticmethod(chunked_inputs_embeds)

_original_video_features = Qwen3_5Model.get_video_features
_original_image_features = Qwen3_5Model.get_image_features


@wraps(_original_video_features)
def chunked_video_features(self, pixel_values_videos, video_grid_thw=None, **kwargs):
    if (
        video_grid_thw is None
        or len(pixel_values_videos) <= MAX_PATCHES
        or (torch.is_grad_enabled() and any(p.requires_grad for p in self.visual.parameters()))
    ):
        return _original_video_features(self, pixel_values_videos, video_grid_thw, **kwargs)
    as_dict = kwargs.pop("return_dict", self.config.return_dict)
    parts = [
        _original_video_features(self, pixel_values_videos[patches], grid, return_dict=True, **kwargs)
        for patches, grid in vision_batches(video_grid_thw, MAX_PATCHES)
    ]
    output = parts[0]
    pooled = torch.cat([tensor for part in parts for tensor in part.pooler_output])
    sizes = (video_grid_thw.prod(-1) // self.visual.spatial_merge_size ** 2).tolist()
    output.pooler_output = pooled.split(sizes)
    output.last_hidden_state = torch.cat([part.last_hidden_state for part in parts])
    return output if as_dict else output.to_tuple()


@wraps(_original_image_features)
def chunked_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
    if (
        image_grid_thw is None
        or len(pixel_values) <= MAX_PATCHES
        or (torch.is_grad_enabled() and any(p.requires_grad for p in self.visual.parameters()))
    ):
        return _original_image_features(self, pixel_values, image_grid_thw, **kwargs)
    as_dict = kwargs.pop("return_dict", self.config.return_dict)
    parts = [
        _original_image_features(self, pixel_values[patches], grid, return_dict=True, **kwargs)
        for patches, grid in vision_batches(image_grid_thw, MAX_PATCHES)
    ]
    output = parts[0]
    pooled = torch.cat([tensor for part in parts for tensor in part.pooler_output])
    sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size ** 2).tolist()
    output.pooler_output = pooled.split(sizes)
    output.last_hidden_state = torch.cat([part.last_hidden_state for part in parts])
    return output if as_dict else output.to_tuple()


Qwen3_5Model.get_video_features = chunked_video_features
Qwen3_5Model.get_image_features = chunked_image_features
