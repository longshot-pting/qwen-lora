"""Enable Flash Linear Attention (FLA Triton `chunk_gated_delta_rule`) for Qwen3.5 / Qwen3.8 in ms-swift.

Why needed:
In `transformers 5.2.0`, `modeling_qwen3_5.py` falls back to pure-PyTorch `torch_chunk_gated_delta_rule`
unless `fla` is importable at module load time, and `FusedRMSNormGated(..., device=torch.cuda.current_device())`
would break CPU-initialized FSDP2 wrapping with mixed CPU/CUDA parameters.

This plugin:
1. Forces `FLA_TILELANG=0` (pure-Triton Blackwell-compatible kernels, verified in Exp 4 on B200).
2. Binds `fla.ops.gated_delta_rule.{chunk_gated_delta_rule, fused_recurrent_gated_delta_rule}` onto
   `transformers.models.qwen3_5.modeling_qwen3_5` while keeping `FusedRMSNormGated = None` (preserving
   device-safe `Qwen3_5RMSNormGated` for both DDP and FSDP2/HSDP2) and `causal_conv1d_fn = None`
   (native cuDNN depthwise `F.conv1d`).
3. Registers `fla_fastpath_audit` callback asserting on `on_train_begin` that 100% of `Qwen3_5GatedDeltaNet`
   layers are bound to Triton `chunk_gated_delta_rule`.
"""
from __future__ import annotations

import os

os.environ.setdefault("FLA_TILELANG", "0")

from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen35_mod

qwen35_mod.chunk_gated_delta_rule = chunk_gated_delta_rule
qwen35_mod.fused_recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule
qwen35_mod.FusedRMSNormGated = None
qwen35_mod.is_fast_path_available = True

# Patch any already-constructed Qwen3_5GatedDeltaNet class defaults if needed
try:
    from swift.callbacks import TrainerCallback, callbacks_map

    class FLAFastPathAuditCallback(TrainerCallback):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            if model is None:
                return
            linear_layers = [
                (name, mod)
                for name, mod in model.named_modules()
                if mod.__class__.__name__ == "Qwen3_5GatedDeltaNet"
            ]
            if not linear_layers:
                raise RuntimeError("FLAFastPathAuditCallback found 0 Qwen3_5GatedDeltaNet layers!")
            bad = [
                name
                for name, mod in linear_layers
                if getattr(mod, "chunk_gated_delta_rule", None) is not chunk_gated_delta_rule
            ]
            if bad:
                raise RuntimeError(f"Qwen3_5GatedDeltaNet layers NOT using Triton FLA kernel: {bad[:5]}")

            # For DDP 4B runs (`QWEN35_DDP_AC_STRIDE=2`), disable per-layer GradientCheckpointingLayer boolean
            # on half of Qwen3_5DecoderLayer blocks (`16/32` checkpointed -> cuts recompute by 50% while bounding
            # worst-case 31,052-token peak VRAM to ~127 GiB / 180 GiB on B200).
            ddp_ac_stride = int(os.environ.get("QWEN35_DDP_AC_STRIDE", "0"))
            ac_enabled = ac_total = 0
            if ddp_ac_stride > 1:
                for _, mod in model.named_modules():
                    if mod.__class__.__name__ == "Qwen3_5DecoderLayer" and hasattr(mod, "gradient_checkpointing"):
                        idx = ac_total
                        ac_total += 1
                        keep_ac = (idx % ddp_ac_stride == (ddp_ac_stride - 1))
                        mod.gradient_checkpointing = bool(keep_ac)
                        if keep_ac:
                            ac_enabled += 1

            if int(os.environ.get("RANK", "0")) == 0:
                print(
                    f"[FLA_FASTPATH] Verified {len(linear_layers)} Qwen3_5GatedDeltaNet layers bound to "
                    f"Triton chunk_gated_delta_rule (FLA_TILELANG={os.environ.get('FLA_TILELANG')}, "
                    f"ddp_selective_ac={f'{ac_enabled}/{ac_total}' if ac_total else 'n/a'}).",
                    flush=True,
                )

    callbacks_map["fla_fastpath_audit"] = FLAFastPathAuditCallback
except Exception:
    # Allow standalone import inside eval_bench40_collab.py outside Trainer context
    pass
