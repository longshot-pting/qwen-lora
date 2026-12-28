"""ms-swift plugin for memory-bounded encoding with the frozen Qwen3.5 ViT."""

import os

import torch
from swift.template.base import Template
from swift.template.templates.qwen import Qwen3_5Template
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel


class FrozenVisionChunks:
    def __init__(self, visual, max_patches):
        self.visual = visual
        self.max_patches = max_patches
        self.dtype = visual.dtype

    @torch.no_grad()
    def __call__(self, pixels, *, grid_thw):
        if pixels.shape[0] <= self.max_patches or len(grid_thw) == 1:
            return self.visual(pixels, grid_thw=grid_thw).pooler_output

        # Attention and patch merging are independent for each media grid.
        # Keep each grid whole and preserve its position in Swift's media stream.
        features = []
        first_grid = first_patch = next_patch = 0
        for grid_index, patches in enumerate(grid_thw.prod(dim=-1).tolist()):
            if grid_index > first_grid and next_patch - first_patch + patches > self.max_patches:
                features.append(self.visual(
                    pixels[first_patch:next_patch], grid_thw=grid_thw[first_grid:grid_index]
                ).pooler_output)
                first_grid, first_patch = grid_index, next_patch
            next_patch += patches

        features.append(self.visual(pixels[first_patch:], grid_thw=grid_thw[first_grid:]).pooler_output)
        return torch.cat(features, dim=0)


def chunked_inputs_embeds(inputs_embeds, inputs, visual, processor, config):
    if isinstance(visual, Qwen3_5VisionModel) and not any(p.requires_grad for p in visual.parameters()):
        visual = FrozenVisionChunks(visual, MAX_PATCHES)
    return Template._get_inputs_embeds_hf(inputs_embeds, inputs, visual, processor, config)


MAX_PATCHES = int(os.environ["QWEN35_VISION_CHUNK_PATCHES"])
Qwen3_5Template._get_inputs_embeds_hf = staticmethod(chunked_inputs_embeds)
