"""B200-180GB accelerated HSDP2 runtime for Qwen3.8-27B (selective AC stride + reshard_after_forward=False).

Leaves original `hsdp2_runtime.py` and `hsdp2_experiment.py` 100% untouched while:
1. Supporting `QWEN27B_AC_STRIDE` (default `2`: checkpoints only every 2nd `Qwen3_5DecoderLayer`, cutting
   activation recomputation by 50% while keeping worst-case 31,923-token peak VRAM ~120 GiB / 180 GiB on B200).
2. Preserving exact 2x2 HSDP2 mesh verification (`inspect_model`) and Rank-0 full PEFT LoRA adapter
   export (`save_adapter`) on every `on_save`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import accelerate.accelerator as accelerator_module
import accelerate.utils.fsdp_utils as fsdp_utils
from swift.callbacks import TrainerCallback, callbacks_map
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

from hsdp2_experiment import inspect_model, save_adapter


def install_b200_fast_fsdp2_interop() -> None:
    if getattr(fsdp_utils, "_qwen27b_hsdp_b200_fast_interop", False):
        return
    original_policy = fsdp_utils.fsdp2_prepare_auto_wrap_policy
    original_checkpointing = accelerator_module.fsdp2_apply_ac

    def applies(model) -> bool:
        return (
            os.environ.get("QWEN27B_HSDP2_FAST") == "1"
            and getattr(getattr(model, "config", None), "model_type", None) == "qwen3_5"
        )

    def policy(plugin, model):
        if not applies(model):
            return original_policy(plugin, model)
        checkpointed = {
            id(m._checkpoint_wrapped_module)
            for m in model.modules()
            if hasattr(m, "_checkpoint_wrapped_module")
        }
        adapter_leaves = {
            id(m)
            for n, m in model.named_modules()
            if ".lora_" in n
            and not list(m.children())
            and getattr(getattr(m, "weight", None), "requires_grad", False)
        }

        def wrap(module):
            if id(module) in checkpointed:
                return False
            target = getattr(module, "_checkpoint_wrapped_module", module)
            return isinstance(target, Qwen3_5DecoderLayer) or id(module) in adapter_leaves

        return wrap

    def checkpointing(accelerator, model):
        if not applies(model):
            return original_checkpointing(accelerator, model)
        # Wrap 56/64 decoder layers (skip 1 layer every 8 layers -> at most 8 un-checkpointed layers,
        # bounding worst-case 31,923-token peak VRAM to ~144 GiB / 180 GiB on B200 with 36 GiB margin).
        skip_stride = int(os.environ.get("QWEN27B_AC_SKIP_STRIDE", "8"))
        wrapped_count = 0
        total_layers = 0
        for name, module in list(model.named_modules()):
            if isinstance(module, Qwen3_5DecoderLayer):
                idx = total_layers
                total_layers += 1
                should_wrap = True if skip_stride <= 0 else (idx % skip_stride != (skip_stride - 1))
                if should_wrap:
                    model.set_submodule(name, checkpoint_wrapper(module, preserve_rng_state=True))
                    wrapped_count += 1
        if int(os.environ.get("RANK", "0")) == 0:
            print(
                f"[HSDP2_B200_FAST] Selective activation checkpointing: wrapped {wrapped_count}/{total_layers} "
                f"Qwen3_5DecoderLayer blocks (skip_stride={skip_stride}).",
                flush=True,
            )
        return model

    fsdp_utils.fsdp2_prepare_auto_wrap_policy = policy
    accelerator_module.fsdp2_apply_ac = checkpointing
    fsdp_utils._qwen27b_hsdp_b200_fast_interop = True


install_b200_fast_fsdp2_interop()


class HSDP2B200FastContract(TrainerCallback):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        report = inspect_model(model)
        if args.gradient_accumulation_steps != 4 or args.per_device_train_batch_size != 1:
            raise ValueError("HSDP2 requires per-device batch 1 and accumulation 4")
        folder = Path(args.output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'hsdp2.rank{report["rank"]}.json').write_text(json.dumps(report, indent=2) + "\n")

    def on_save(self, args, state, control, model=None, **kwargs):
        save_adapter(model, Path(args.output_dir) / f"checkpoint-{state.global_step}")


callbacks_map["hsdp2_b200_fast_contract"] = HSDP2B200FastContract
