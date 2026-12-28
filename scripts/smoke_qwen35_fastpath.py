"""Run a BF16 training pass through Qwen3.5's linear-attention layer on CUDA."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter


DEFAULT_MODEL = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL, help="Local Qwen3.5 configuration directory")
    parser.add_argument("--seq-len", type=int, default=2048, help="Number of tokens in the test input")
    args = parser.parse_args()
    if args.seq_len < 1:
        parser.error("--seq-len must be positive")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Run this script in an A800 container with a visible GPU.")

    from causal_conv1d import causal_conv1d_fn
    from fla.modules import FusedRMSNormGated
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    model_config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    config = Qwen3_5TextConfig.from_dict(model_config["text_config"])
    config.dtype = torch.bfloat16
    layer_idx = config.layer_types.index("linear_attention")
    layer = qwen.Qwen3_5GatedDeltaNet(config, layer_idx).to(device=device, dtype=config.dtype).train()
    if (not qwen.is_fast_path_available or layer.chunk_gated_delta_rule is not chunk_gated_delta_rule
            or layer.causal_conv1d_fn is not causal_conv1d_fn or not isinstance(layer.norm, FusedRMSNormGated)):
        raise SystemExit("Qwen3.5 did not select the FLA and causal-conv1d fast path.")

    calls = Counter()

    def count_calls(name, kernel):
        def call(*args, **kwargs):
            calls[name] += 1
            return kernel(*args, **kwargs)

        return call

    layer.chunk_gated_delta_rule = count_calls("fla", layer.chunk_gated_delta_rule)
    layer.causal_conv1d_fn = count_calls("causal_conv1d", layer.causal_conv1d_fn)
    hidden = torch.randn(1, args.seq_len, config.hidden_size, dtype=config.dtype, device=device, requires_grad=True)

    def train_step():
        output = layer(hidden)
        loss = output.float().square().mean()
        loss.backward()
        return loss.detach()

    print(f"GPU: {torch.cuda.get_device_name(device)}; torch: {torch.__version__}; CUDA: {torch.version.cuda}")
    print(f"Transformers: {version('transformers')}; FLA: {version('fla-core')}; "
          f"causal-conv1d: {version('causal-conv1d')}; Triton: {version('triton')}")
    print(f"Warming up Qwen3.5 layer {layer_idx} with {args.seq_len} BF16 tokens. "
          "The first pass may compile Triton kernels.", flush=True)
    train_step()
    torch.cuda.synchronize(device)

    calls.clear()
    layer.zero_grad(set_to_none=True)
    hidden.grad = None
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    loss = train_step()
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3

    if calls != {"fla": 1, "causal_conv1d": 1}:
        raise RuntimeError(f"Expected one call to each fast training kernel, observed {dict(calls)}")
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss: {loss.item()}")
    for name, tensor in (("input", hidden), ("QKV projection", layer.in_proj_qkv.weight),
                         ("causal convolution", layer.conv1d.weight)):
        grad = tensor.grad
        if grad is None or not torch.isfinite(grad).all() or not torch.any(grad):
            raise RuntimeError(f"Missing, non-finite, or all-zero {name} gradient")
    print(f"PASS: FLA and causal-conv1d ran; BF16 forward/backward passed. "
          f"Post-warmup: {elapsed:.3f} s, peak allocated: {peak_gib:.2f} GiB.")


if __name__ == "__main__":
    main()
