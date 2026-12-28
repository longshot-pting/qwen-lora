"""Limit native Qwen3.5 image encoding to batches of whole media grids."""


def grid_slices(sizes, limit):
    grid_start = patch_start = patch_stop = 0
    for i, size in enumerate(sizes):
        if i > grid_start and patch_stop - patch_start + size > limit:
            yield slice(grid_start, i), slice(patch_start, patch_stop)
            grid_start, patch_start = i, patch_stop
        patch_stop += size
    yield slice(grid_start, len(sizes)), slice(patch_start, patch_stop)


def install(model, limit):
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    core = model.model
    if not isinstance(core, Qwen3_5Model):
        raise TypeError('Vision chunking requires a Qwen3.5 multimodal model')
    original = core.get_image_features

    @torch.inference_mode()
    def get_image_features(pixel_values, image_grid_thw=None, **kwargs):
        if (pixel_values.shape[0] <= limit or image_grid_thw is None or len(image_grid_thw) < 2
                or kwargs.get('return_dict') is False):
            return original(pixel_values, image_grid_thw, **kwargs)
        sizes = image_grid_thw.prod(dim=-1).tolist()
        outputs = [original(pixel_values[patches], image_grid_thw[grids], **kwargs)
                   for grids, patches in grid_slices(sizes, limit)]
        result = outputs[0]
        result.last_hidden_state = torch.cat([part.last_hidden_state for part in outputs], dim=0)
        result.pooler_output = tuple(features for part in outputs for features in part.pooler_output)
        return result

    core.get_image_features = get_image_features
