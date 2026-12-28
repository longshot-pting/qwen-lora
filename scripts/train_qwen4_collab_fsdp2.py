#!/usr/bin/env python3
"""Standalone PyTorch FSDP2 trainer for Experiment 4 (`Qwen4-35B-A3B` on 8xB200).

Architecture & safety contracts:
1. Isolated `envs/glove-qwen4` (`transformers 5.27.1`, `torch 2.11.0+cu130`, `fla_core 0.6.1`).
2. Frozen 20B `.ngram_embedding.weight` (~38 GiB) kept strictly on CPU via `fully_shard(..., ignored_params=ignored)`.
3. Frozen `model.model.visual` with `16,384`-patch ViT chunking across both `1024x576` keyframes (`[1,36,64]` = 576 tokens)
   and `512x448` 2 FPS videos (`[groups,28,32]` = 224 tokens/pair).
4. Language-attention-only LoRA (`fp32` `down`/`up` weights):
   - `linear_attention`: `linear_attn.{in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj}`
   - `full_attention` / `indexed_attention`: `self_attn.{q_proj, k_proj, v_proj, o_proj}`
   Strictly ZERO MoE router `gate` or 3D fused expert tensors adapted.
5. `FLA + blocked_sdpa(block_size=4096)` training backend + full 40-layer non-reentrant activation checkpointing.
6. Assistant-tail `logits_to_keep = T - cut + 1` with `output_router_logits=False`, avoiding `[T, vocab_size]`
   prompt logits allocation (>55 GiB VRAM saved per GPU) while computing exact supervised causal CE loss.
7. Writes `<output_dir>/metrics.jsonl` (`train_start`, `train_step`, `eval_step`, `train_done`, `train_failed`)
   compatible with `liber-train-ops` 2-hour Feishu Card 2.0 progress reporting.
"""
from __future__ import annotations

import argparse
from functools import wraps
import gc
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import MethodType

import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from qwen35_collab_media import KEYFRAME_SIZE, load_keyframes, load_video  # noqa: E402


LORA_TARGETS: dict[str, tuple[str, tuple[str, ...]]] = {
    "linear_attention": ("linear_attn", ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")),
    "full_attention": ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
    "indexed_attention": ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: int):
        super().__init__()
        if not isinstance(base, nn.Linear) or rank <= 0 or alpha <= 0:
            raise ValueError(f"Invalid LoRALinear target/config: {type(base)}, rank={rank}, alpha={alpha}")
        self.base = base.requires_grad_(False)
        self.scale = float(alpha) / float(rank)
        self.down = nn.Linear(base.in_features, rank, bias=False, dtype=torch.float32, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, dtype=torch.float32, device=base.weight.device)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base(x)
        update = self.up(self.down(x.float())) * self.scale
        return result + update.to(result.dtype)


def inject_attention_lora(model: nn.Module, rank: int, alpha: int) -> dict[str, nn.Parameter]:
    model.requires_grad_(False)
    layers = model.model.language_model.layers
    layer_types = list(model.config.text_config.layer_types)
    if len(layers) != len(layer_types):
        raise ValueError(f"Layer count {len(layers)} != layer_types {len(layer_types)}")
    for idx, (layer, kind) in enumerate(zip(layers, layer_types, strict=True)):
        if kind not in LORA_TARGETS:
            raise ValueError(f"Layer {idx} has unsupported attention type: {kind}")
        mod_name, proj_names = LORA_TARGETS[kind]
        block = getattr(layer, mod_name)
        for pname in proj_names:
            setattr(block, pname, LoRALinear(getattr(block, pname), rank, alpha))

    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    forbidden = [
        name for name in trainable
        if any(bad in name for bad in ("gate", "experts", "ngram", "visual", "lm_head"))
    ]
    if forbidden:
        raise RuntimeError(f"Forbidden parameters marked trainable: {forbidden[:5]}")
    return trainable


def save_lora_adapter(model: nn.Module, path: Path, is_rank0: bool, meta: dict | None = None) -> None:
    tensors = {}
    for name, weight in model.named_parameters():
        if weight.requires_grad:
            val = weight.detach()
            if hasattr(val, "full_tensor"):
                val = val.full_tensor()
            if is_rank0:
                tensors[name] = val.cpu().contiguous()
    if is_rank0:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.safetensors")
        save_file(tensors, str(tmp))
        tmp.rename(path)
        if meta is not None:
            (path.parent / "adapter_meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )


def load_lora_adapter(model: nn.Module, path: Path, rank: int, alpha: int) -> None:
    params = inject_attention_lora(model, rank, alpha)
    weights = load_file(str(path))
    if set(params.keys()) != set(weights.keys()):
        raise ValueError(f"Adapter key mismatch: {len(params)} vs {len(weights)}")
    with torch.no_grad():
        for k, p in params.items():
            if weights[k].shape != p.shape:
                raise ValueError(f"Shape mismatch on {k}: {weights[k].shape} != {p.shape}")
            p.copy_(weights[k])


def vision_batches(grid_thw: torch.Tensor, limit: int):
    batch = []
    size = offset = 0
    for times, height, width in grid_thw.tolist():
        plane = height * width
        capacity = limit // plane
        if capacity < 1:
            raise ValueError(f"Single temporal/image group has {plane} patches > limit {limit}")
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


def install_qwen4_vision_chunking(max_patches: int = 16384) -> None:
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel

    if getattr(Qwen4MoeModel, "_collab_chunked_installed", False):
        return
    orig_get_image_features = Qwen4MoeModel.get_image_features

    @wraps(orig_get_image_features)
    def chunked_get_image_features(self, pixel_values: torch.Tensor, image_grid_thw: torch.LongTensor | None = None, **kwargs):
        if (
            image_grid_thw is None
            or pixel_values.shape[0] <= max_patches
            or (torch.is_grad_enabled() and any(p.requires_grad for p in self.visual.parameters()))
        ):
            return orig_get_image_features(self, pixel_values, image_grid_thw, **kwargs)
        as_dict = kwargs.pop("return_dict", self.config.return_dict)
        with torch.no_grad():
            parts = [
                orig_get_image_features(self, pixel_values[patches], grid, return_dict=True, **kwargs)
                for patches, grid in vision_batches(image_grid_thw, max_patches)
            ]
        output = parts[0]
        pooled = torch.cat([t for part in parts for t in part.pooler_output], dim=0)
        sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size ** 2).tolist()
        output.pooler_output = torch.split(pooled, sizes)
        if getattr(output, "last_hidden_state", None) is not None:
            output.last_hidden_state = torch.cat([part.last_hidden_state for part in parts], dim=0)
        if getattr(output, "deepstack_features", None) is not None:
            output.deepstack_features = [
                torch.cat([part.deepstack_features[i] for part in parts], dim=0)
                for i in range(len(output.deepstack_features))
            ]
        return output if as_dict else output.to_tuple()

    Qwen4MoeModel.get_image_features = chunked_get_image_features
    Qwen4MoeModel._collab_chunked_installed = True


def blocked_sdpa(query, key, value, mask, *, scale: float, block_size: int):
    size = query.size(2)
    if (
        mask.dtype != torch.bool
        or mask.shape != (query.size(0), 1, size, size)
        or key.shape != value.shape
        or key.size(2) != size
        or block_size <= 0
    ):
        raise ValueError(f"Expected full causal QSA mask, got query={query.shape}, mask={mask.shape}")
    groups = query.size(1) // key.size(1)
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    chunks = []
    for lo in range(0, size, block_size):
        hi = min(lo + block_size, size)
        chunks.append(
            F.scaled_dot_product_attention(
                query[:, :, lo:hi],
                key[:, :, :hi],
                value[:, :, :hi],
                attn_mask=mask[:, :, lo:hi, :hi],
                dropout_p=0.0,
                is_causal=False,
                scale=scale,
            )
        )
    return torch.cat(chunks, dim=2).transpose(1, 2).contiguous()


def enable_qsa_training_backend(block_size: int = 4096) -> None:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        ALL_ATTENTION_FUNCTIONS,
        Qwen4MoeTextAttention,
        torch_chunk_gated_delta_rule,
    )

    fn = torch_chunk_gated_delta_rule
    if hasattr(fn, "forward"):
        fn = inspect.getclosurevars(fn.forward).nonlocals["func"]
    if inspect.getclosurevars(fn).nonlocals.get("implementation") is not chunk_gated_delta_rule:
        raise RuntimeError("Transformers did not bind FLA chunk_gated_delta_rule")
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def dispatch(module, query, key, value, attention_mask, **kwargs):
        if not isinstance(module, Qwen4MoeTextAttention):
            return original(module, query, key, value, attention_mask, **kwargs)
        if kwargs.get("indices") is None or kwargs.get("dropout", 0):
            raise ValueError("Expected dropout-free QSA with selected indices")
        return blocked_sdpa(query, key, value, attention_mask, scale=kwargs["scaling"], block_size=block_size), None

    ALL_ATTENTION_FUNCTIONS["sdpa"] = dispatch


class CollabJsonlDataset(Dataset):
    def __init__(self, jsonl_path: Path, limit: int | None = None):
        rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if limit is not None:
            rows = rows[:limit]
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]


class Qwen4CollabCollator:
    def __init__(self, processor, max_tokens: int = 65536):
        self.proc = processor
        self.max_tokens = max_tokens

    def __call__(self, batch_rows: list[dict]) -> dict:
        if len(batch_rows) != 1:
            raise ValueError(f"Expected micro_batch_size=1 per GPU, got {len(batch_rows)}")
        row = batch_rows[0]
        clip_path = row["videos"][0]
        vframes, vmeta = load_video(clip_path)
        imgs = load_keyframes(row.get("images") or [])
        for im in imgs:
            if im.size != KEYFRAME_SIZE:
                raise AssertionError(f"Keyframe size {im.size} != {KEYFRAME_SIZE}")

        user_txt = row["messages"][0]["content"]
        ans_txt = row["messages"][1]["content"]
        parts = []
        tokens = user_txt.replace("<image>", "\0IMG\0").replace("<video>", "\0VID\0").split("\0")
        img_cursor = 0
        for tok in tokens:
            if tok == "IMG":
                parts.append({"type": "image", "image": imgs[img_cursor]})
                img_cursor += 1
            elif tok == "VID":
                parts.append({"type": "video", "video": vframes})
            elif tok:
                parts.append({"type": "text", "text": tok})
        if img_cursor != len(imgs):
            raise ValueError(f"Image placeholder count {img_cursor} != {len(imgs)}")

        user_msgs = [{"role": "user", "content": parts}]
        full_msgs = [*user_msgs, {"role": "assistant", "content": [{"type": "text", "text": ans_txt}]}]
        prompt_only = self.proc.apply_chat_template(
            user_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full_rendered = self.proc.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        kw = dict(
            images=imgs if imgs else None,
            videos=[vframes],
            video_metadata=[vmeta],
            do_sample_frames=False,
            cap_pixels_per_frame=False,
            return_tensors="pt",
        )
        enc_prefix = self.proc(text=[prompt_only], **kw)
        enc_full = self.proc(text=[full_rendered], **kw)
        seq_len = int(enc_full["input_ids"].shape[1])
        cut = int(enc_prefix["input_ids"].shape[1])
        if not (1 <= cut < seq_len <= self.max_tokens):
            raise ValueError(f"Invalid sequence bounds: cut={cut}, seq_len={seq_len}, max={self.max_tokens}")

        target_tail = enc_full["input_ids"][:, cut:].clone()
        if target_tail.numel() == 0:
            raise ValueError("Empty supervised assistant tail!")

        out = {
            "input_ids": enc_full["input_ids"],
            "attention_mask": enc_full["attention_mask"],
            "pixel_values_videos": enc_full["pixel_values_videos"],
            "video_grid_thw": enc_full["video_grid_thw"],
            "target_tail": target_tail,
            "keep_k": seq_len - cut + 1,
            "seq_len": seq_len,
            "sup_tokens": int(target_tail.numel()),
        }
        if "pixel_values" in enc_full and enc_full["pixel_values"] is not None:
            out["pixel_values"] = enc_full["pixel_values"]
            out["image_grid_thw"] = enc_full["image_grid_thw"]
        if "mm_token_type_ids" in enc_full and enc_full["mm_token_type_ids"] is not None:
            out["mm_token_type_ids"] = enc_full["mm_token_type_ids"]
        return out


def compute_tail_ce_loss(model: nn.Module, batch: dict, device: torch.device) -> torch.Tensor:
    fwd_kwargs = {
        "input_ids": batch["input_ids"].to(device, non_blocking=True),
        "attention_mask": batch["attention_mask"].to(device, non_blocking=True),
        "pixel_values_videos": batch["pixel_values_videos"].to(device, dtype=torch.bfloat16, non_blocking=True),
        "video_grid_thw": batch["video_grid_thw"].to(device, non_blocking=True),
        "logits_to_keep": int(batch["keep_k"]),
        "use_cache": False,
        "output_router_logits": False,
    }
    if "pixel_values" in batch:
        fwd_kwargs["pixel_values"] = batch["pixel_values"].to(device, dtype=torch.bfloat16, non_blocking=True)
        fwd_kwargs["image_grid_thw"] = batch["image_grid_thw"].to(device, non_blocking=True)
    if "mm_token_type_ids" in batch:
        fwd_kwargs["mm_token_type_ids"] = batch["mm_token_type_ids"].to(device, non_blocking=True)

    outputs = model(**fwd_kwargs)
    # outputs.logits shape: [1, keep_k, vocab_size]; positions [:-1] predict target_tail (length keep_k - 1)
    pred_logits = outputs.logits[:, :-1, :].float()
    targets = batch["target_tail"].to(device, non_blocking=True)
    if pred_logits.shape[1] != targets.shape[1]:
        raise RuntimeError(f"Logits/target tail mismatch: {pred_logits.shape} vs {targets.shape}")
    return F.cross_entropy(pred_logits.reshape(-1, pred_logits.size(-1)), targets.reshape(-1), ignore_index=-100)


def cosine_lr_schedule(total_steps: int, base_lr: float, warmup_ratio: float = 0.05) -> list[float]:
    warmup = max(1, round(total_steps * warmup_ratio))
    rates = []
    for step in range(total_steps):
        if step < warmup:
            rates.append(base_lr * float(step + 1) / float(warmup))
        else:
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            rates.append(base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
    return rates


def append_metric(output_dir: Path, is_rank0: bool, payload: dict) -> None:
    if not is_rank0:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


@torch.no_grad()
def run_validation(model: nn.Module, val_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    loss_sum = torch.zeros(2, device=device, dtype=torch.float64)
    for batch in val_loader:
        loss = compute_tail_ce_loss(model, batch, device)
        n_tok = float(batch["sup_tokens"])
        loss_sum[0] += loss.detach().double() * n_tok
        loss_sum[1] += n_tok
    dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
    model.train()
    if hasattr(model.model, "visual"):
        model.model.visual.eval()
    return float((loss_sum[0] / loss_sum[1].clamp_min(1.0)).item())


def run_preflight(args: argparse.Namespace) -> int:
    from transformers import AutoConfig, AutoProcessor
    from check_v6_collab_datasets import check_structure

    report = check_structure(args.dataset.resolve())
    if not report.get("keyframes_enabled"):
        raise ValueError(f"Expected keyframe dataset for Exp 4, got {args.dataset}")

    tr_rows = sum(1 for ln in args.train_jsonl.open(encoding="utf-8") if ln.strip())
    va_rows = sum(1 for ln in args.val_jsonl.open(encoding="utf-8") if ln.strip())
    if tr_rows == 0 or tr_rows % args.world_size_expected != 0:
        raise ValueError(f"train_jsonl rows={tr_rows} not divisible by {args.world_size_expected}")

    cfg = AutoConfig.from_pretrained(str(args.model), trust_remote_code=True, local_files_only=True)
    layer_types = list(cfg.text_config.layer_types)
    unknown_types = [t for t in layer_types if t not in LORA_TARGETS]
    if unknown_types:
        raise ValueError(f"Unsupported Qwen4 layer_types: {set(unknown_types)}")
    proc = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True, local_files_only=True)
    proc.video_processor.size["longest_edge"] = 768 * 384 * 32 * 32

    steps_per_epoch = math.ceil((tr_rows // args.world_size_expected) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    summary = {
        "preflight": "ok",
        "experiment": "exp4_qwen4_35ba3b_kf1024_fsdp2",
        "job_name": args.job_name,
        "job_name_len": len(args.job_name),
        "model": str(args.model),
        "num_layers": len(layer_types),
        "linear_attn_layers": sum(1 for t in layer_types if t == "linear_attention"),
        "indexed_or_full_attn_layers": sum(1 for t in layer_types if t != "linear_attention"),
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_targets_exclude_moe_gate": True,
        "cpu_ngram": True,
        "backend": "FLA+blocked_sdpa",
        "block_size": args.block_size,
        "vision_chunk_patches": args.vision_chunk_patches,
        "train_jsonl": str(args.train_jsonl),
        "train_rows": tr_rows,
        "val_jsonl": str(args.val_jsonl),
        "val_rows": va_rows,
        "world_size_expected": args.world_size_expected,
        "grad_accum": args.grad_accum,
        "effective_global_batch": args.world_size_expected * args.grad_accum,
        "epochs": args.epochs,
        "estimated_total_steps": total_steps,
        "output_dir": str(args.output_dir),
    }
    assert len(args.job_name) <= 63
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--job-name", default="ei-songlinze-qwen35-sft-20261227-v6-qwen4-35ba3b-kf1024")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--staged-model", type=Path, default=None)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--world-size-expected", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=4096)
    ap.add_argument("--vision-chunk-patches", type=int, default=16384)
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--val-limit", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.check_only:
        return run_preflight(args)

    from torch.distributed.fsdp import fully_shard
    from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    is_rank0 = (rank == 0)
    device = torch.device("cuda", local_rank)

    try:
        if world_size != args.world_size_expected:
            raise RuntimeError(f"world_size={world_size} != expected {args.world_size_expected}")

        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        install_qwen4_vision_chunking(args.vision_chunk_patches)
        enable_qsa_training_backend(args.block_size)

        load_from = args.staged_model if (args.staged_model and args.staged_model.is_dir()) else args.model
        if is_rank0:
            _ = AutoProcessor.from_pretrained(str(load_from), trust_remote_code=True, local_files_only=True)
        dist.barrier()
        processor = AutoProcessor.from_pretrained(str(load_from), trust_remote_code=True, local_files_only=True)
        # Match ms-swift's video pixel ceiling so long 161..259-frame 512x448 videos stay [groups, 28, 32]
        processor.video_processor.size["longest_edge"] = 768 * 384 * 32 * 32

        train_ds = CollabJsonlDataset(args.train_jsonl)
        val_ds = CollabJsonlDataset(args.val_jsonl, limit=args.val_limit if args.val_limit > 0 else None)
        if len(train_ds) % world_size != 0:
            raise ValueError(f"Train dataset len={len(train_ds)} not divisible by world_size={world_size}")

        train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed, drop_last=False)
        val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
        collator = Qwen4CollabCollator(processor, max_tokens=65536)

        train_loader = DataLoader(
            train_ds,
            batch_size=1,
            sampler=train_sampler,
            num_workers=2,
            prefetch_factor=2,
            collate_fn=collator,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            sampler=val_sampler,
            num_workers=1,
            collate_fn=collator,
            pin_memory=True,
        )

        t0 = time.monotonic()
        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            str(load_from),
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.bfloat16,
            disable_mmap=False,
        )
        model.config.text_config.use_cache = False
        trainable_map = inject_attention_lora(model, args.lora_rank, args.lora_alpha)
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})

        ignored = {p for name, p in model.named_parameters() if name.endswith(".ngram_embedding.weight")}
        if not ignored or any(p.requires_grad or p.device.type != "cpu" for p in ignored):
            raise RuntimeError("Expected frozen CPU .ngram_embedding.weight for cpu_ngram=True")

        for layer in model.model.language_model.layers:
            fully_shard(layer, reshard_after_forward=True, ignored_params=ignored)
        fully_shard(model, ignored_params=ignored)
        model.train()
        if hasattr(model.model, "visual"):
            model.model.visual.eval()

        params = [p for p in model.parameters() if p.requires_grad]
        n_trainable_elems = sum(p.numel() for p in trainable_map.values())
        steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
        total_steps = args.max_steps if args.max_steps > 0 else (steps_per_epoch * args.epochs)
        lr_schedule = cosine_lr_schedule(total_steps, args.lr, args.warmup_ratio)
        optimizer = torch.optim.AdamW(params, lr=lr_schedule[0], weight_decay=args.weight_decay)

        adapter_meta = {
            "job_name": args.job_name,
            "base_model": str(args.model),
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "trainable_tensors": len(trainable_map),
            "trainable_elements_local_or_full": n_trainable_elems,
            "load_elapsed_s": round(time.monotonic() - t0, 2),
        }
        if is_rank0:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "run_config.json").write_text(
                json.dumps({**adapter_meta, "total_steps": total_steps}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        append_metric(
            args.output_dir,
            is_rank0,
            {
                "event": "train_start",
                "stage": "sft_qwen4_fsdp2",
                "total_steps": total_steps,
                "load_elapsed_s": round(time.monotonic() - t0, 2),
                "wall_time": time.time(),
            },
        )

        global_step = 0
        best_val_loss = float("inf")
        optimizer.zero_grad(set_to_none=True)

        for epoch in range(args.epochs):
            train_sampler.set_epoch(epoch)
            micro_in_step = 0
            accum_loss = torch.zeros(1, device=device, dtype=torch.float64)
            accum_tokens = torch.zeros(1, device=device, dtype=torch.float64)
            step_t0 = time.monotonic()
            total_micro = len(train_loader)

            for m_idx, batch in enumerate(train_loader, 1):
                is_step_boundary = (m_idx % args.grad_accum == 0) or (m_idx == total_micro)
                eff_div = (m_idx - ((m_idx - 1) // args.grad_accum) * args.grad_accum) if m_idx == total_micro and (total_micro % args.grad_accum != 0) else args.grad_accum

                loss = compute_tail_ce_loss(model, batch, device)
                (loss / float(eff_div)).backward()

                accum_loss += loss.detach().double()
                accum_tokens += float(batch["seq_len"])
                micro_in_step += 1

                if not is_step_boundary:
                    continue

                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item())
                cur_lr = lr_schedule[min(global_step, len(lr_schedule) - 1)]
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                stats = torch.tensor(
                    [
                        accum_loss.item() / max(1, micro_in_step),
                        accum_tokens.item(),
                        float(torch.cuda.max_memory_allocated(device)) / (1024 ** 3),
                    ],
                    device=device,
                    dtype=torch.float64,
                )
                dist.all_reduce(stats[:2], op=dist.ReduceOp.SUM)
                max_mem = stats[2].clone()
                dist.all_reduce(max_mem, op=dist.ReduceOp.MAX)

                mean_step_loss = float(stats[0].item() / world_size)
                step_sec = round(time.monotonic() - step_t0, 3)
                mem_gb = round(float(max_mem.item()), 2)

                append_metric(
                    args.output_dir,
                    is_rank0,
                    {
                        "event": "train_step",
                        "zero_based": False,
                        "stage": "sft_qwen4_fsdp2",
                        "step": global_step,
                        "total_steps": total_steps,
                        "epoch": round(epoch + m_idx / total_micro, 4),
                        "loss/total": round(mean_step_loss, 6),
                        "grad_norm": round(grad_norm, 4),
                        "lr": cur_lr,
                        "sec_per_step": step_sec,
                        "mem_alloc_gb": mem_gb,
                        "tokens_global": int(stats[1].item()),
                        "wall_time": time.time(),
                    },
                )
                if is_rank0:
                    print(
                        json.dumps({
                            "step": global_step,
                            "total_steps": total_steps,
                            "epoch": epoch + 1,
                            "loss": round(mean_step_loss, 5),
                            "grad_norm": round(grad_norm, 4),
                            "lr": round(cur_lr, 8),
                            "sec_per_step": step_sec,
                            "mem_alloc_gb": mem_gb,
                        }),
                        flush=True,
                    )

                accum_loss.zero_()
                accum_tokens.zero_()
                micro_in_step = 0
                step_t0 = time.monotonic()

                if args.eval_steps > 0 and (global_step % args.eval_steps == 0):
                    vloss = run_validation(model, val_loader, device)
                    append_metric(
                        args.output_dir,
                        is_rank0,
                        {
                            "event": "eval_step",
                            "step": global_step,
                            "total_steps": total_steps,
                            "eval_loss": round(vloss, 6),
                            "wall_time": time.time(),
                        },
                    )
                    if vloss < best_val_loss:
                        best_val_loss = vloss
                        save_lora_adapter(
                            model,
                            args.output_dir / "best_adapter.safetensors",
                            is_rank0,
                            {**adapter_meta, "step": global_step, "val_loss": vloss},
                        )
                    dist.barrier()
                    step_t0 = time.monotonic()

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

            # End-of-epoch checkpoint + validation
            ep_dir = args.output_dir / f"checkpoint-epoch{epoch + 1}"
            ep_adapter = ep_dir / "adapter.safetensors"
            vloss = run_validation(model, val_loader, device)
            save_lora_adapter(
                model,
                ep_adapter,
                is_rank0,
                {**adapter_meta, "epoch": epoch + 1, "step": global_step, "val_loss": vloss},
            )
            if vloss < best_val_loss:
                best_val_loss = vloss
                save_lora_adapter(
                    model,
                    args.output_dir / "best_adapter.safetensors",
                    is_rank0,
                    {**adapter_meta, "epoch": epoch + 1, "step": global_step, "val_loss": vloss},
                )
            if is_rank0:
                (args.output_dir / "latest_checkpoint.json").write_text(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            "adapter_path": str(ep_adapter),
                            "val_loss": round(vloss, 6),
                            "best_val_loss": round(best_val_loss, 6),
                            "wall_time": time.time(),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            append_metric(
                args.output_dir,
                is_rank0,
                {
                    "event": "eval_step",
                    "step": global_step,
                    "total_steps": total_steps,
                    "epoch": epoch + 1,
                    "eval_loss": round(vloss, 6),
                    "wall_time": time.time(),
                },
            )
            dist.barrier()
            gc.collect()
            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        append_metric(
            args.output_dir,
            is_rank0,
            {
                "event": "train_done",
                "stage": "sft_qwen4_fsdp2",
                "step": global_step,
                "total_steps": total_steps,
                "best_val_loss": round(best_val_loss, 6),
                "wall_time": time.time(),
            },
        )
        dist.barrier()
        return 0
    except Exception as exc:
        append_metric(
            args.output_dir,
            is_rank0,
            {
                "event": "train_failed",
                "error": f"{type(exc).__name__}: {exc}",
                "wall_time": time.time(),
            },
        )
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
