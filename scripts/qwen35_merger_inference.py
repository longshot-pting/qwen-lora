"""Preserve full-merger FP32 values while matching training's BF16 compute."""
from functools import wraps
import json
from pathlib import Path


def uses_full_merger(adapter):
    if adapter is None:
        return False
    config = json.loads((Path(adapter) / 'adapter_config.json').read_text())
    return 'model.visual.merger' in (config.get('modules_to_save') or [])


def prepare_base(model):
    # This must happen BEFORE PEFT loads FP32 tensors into the base module.
    model.model.visual.merger.float()


def install(model):
    import torch
    visual = model.get_base_model().model.visual
    merger = visual.merger
    active = merger.modules_to_save['default']
    if any(p.dtype != torch.float32 for p in active.parameters()):
        raise ValueError('FP32 merger was rounded while loading the adapter')
    if getattr(merger, '_full_merger_inference', False):
        return
    original = merger.forward

    @wraps(original)
    def forward(hidden, *args, **kwargs):
        # Native HF generation is outside Trainer's mixed-precision context.
        if hidden.dtype in (torch.bfloat16, torch.float16):
            with torch.autocast(hidden.device.type, dtype=hidden.dtype, cache_enabled=False):
                return original(hidden, *args, **kwargs)
        return original(hidden, *args, **kwargs)

    merger.forward = forward
    merger._full_merger_inference = True
    model.requires_grad_(False).eval()
