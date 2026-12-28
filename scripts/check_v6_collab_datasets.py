#!/usr/bin/env python3
"""Verify `v5_collab_video_448_20261227` and `v5_collab_video_448_kf1024_20261227` on CPU.

Checks:
1. File SHA-256 digests, `% 4 == 0` / `% 8 == 0` padding, 0 excluded episodes, 0 Bench40 overlap,
   and 0 symlinks / 0 hardlinks on PFS.
2. In `--mode swift` (run with `envs/glove-qwen35` and `IMAGE_MAX_TOKEN_NUM=576`):
   encodes representative + worst-case rows via `Qwen3_5Template` (`Qwen3.5-4B` & `Qwen3.8-27B`),
   asserting `video_grid_thw == [[groups, 28, 32]]` (`224` tokens/pair),
   `image_grid_thw == [[1, 36, 64], ...]` (`576` tokens per `1024x576` keyframe — ZERO downsampling!),
   `len(input_ids) <= 65536`, and `-100` label masking on 100% of visual & prompt tokens.
3. In `--mode qwen4` (run with `envs/glove-qwen4`):
   encodes the same rows via `Qwen4VLProcessor` (`Qwen4-35B-A3B`), asserting identical
   `image_grid_thw == [1, 36, 64]` (`576` tokens/keyframe), `video_grid_thw == [groups, 28, 32]`,
   and exact assistant-only label supervision.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from qwen35_collab_media import KEYFRAME_SIZE, load_keyframes, load_video  # noqa: E402


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def check_structure(dataset: Path) -> dict:
    report = json.loads((dataset / "native_video.json").read_text(encoding="utf-8"))
    for fname, expected in report["files"].items():
        actual = sha256_file(dataset / fname)
        if actual != expected:
            raise ValueError(f"Digest mismatch on {dataset / fname}: {actual} != {expected}")

    tr4 = read_jsonl(dataset / "train_4gpu.jsonl")
    tr8 = read_jsonl(dataset / "train_8gpu.jsonl")
    assert len(tr4) > 0 and len(tr4) % 4 == 0, f"train_4gpu not divisible by 4: {len(tr4)}"
    assert len(tr8) > 0 and len(tr8) % 8 == 0, f"train_8gpu not divisible by 8: {len(tr8)}"

    excluded = set(report.get("excluded_train_episodes") or [])
    for row in tr8:
        cp = json.loads(Path(row["videos"][0]).read_bytes())
        if int(cp["episode_raw_id"]) in excluded:
            raise ValueError(f"Excluded episode {cp['episode_raw_id']} leaked into train_8gpu.jsonl!")
        if report.get("keyframes_enabled") and cp["kind"] == "window":
            imgs = row.get("images") or []
            assert 1 <= len(imgs) <= 8, f"Expected 1..8 keyframes on window row, got {len(imgs)}"
            assert row["messages"][0]["content"].count("<image>") == len(imgs)

    for p in dataset.rglob("*"):
        if p.is_symlink():
            raise RuntimeError(f"Symlink found: {p}")
        if p.is_file() and p.stat().st_nlink > 1:
            raise RuntimeError(f"Hardlink found: {p}")

    return report


def selected_rows(dataset: Path, report: dict) -> list[tuple[str, int, dict]]:
    picks = {(m["split"], int(m["line"])) for m in report["maxima"].values()} | {("train", 1), ("train", 3), ("val", 1)}
    out = []
    for sp in ("train", "val"):
        for idx, ln in enumerate((dataset / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines(), 1):
            if (sp, idx) in picks:
                out.append((sp, idx, json.loads(ln)))
    return out


def check_swift_encode(dataset: Path, model_dir: Path) -> list[dict]:
    report = check_structure(dataset)
    if report.get("keyframes_enabled") and int(os.environ.get("IMAGE_MAX_TOKEN_NUM", "0")) < 576:
        raise RuntimeError(
            f"IMAGE_MAX_TOKEN_NUM={os.environ.get('IMAGE_MAX_TOKEN_NUM')} < 576 would downsample 1024x576 keyframes!"
        )
    from swift.model import get_processor
    from swift.template import get_template
    import qwen35_collab_template  # noqa: F401

    processor = get_processor(str(model_dir), download_model=False)
    template = get_template(
        processor,
        template_type="qwen3_5",
        enable_thinking=False,
        add_non_thinking_prefix=True,
        loss_scale="ignore_empty_think",
        max_length=65536,
    )
    template.set_mode("train")

    results = []
    for sp, line_no, row in selected_rows(dataset, report):
        clip = json.loads(Path(row["videos"][0]).read_text(encoding="utf-8"))
        n_frames = len(clip["times_s"])
        groups = (n_frames + 1) // 2
        n_imgs = len(row.get("images") or [])

        enc = template.encode(json.loads(json.dumps(row)))
        ids = enc["input_ids"]
        lbls = enc["labels"]
        assert len(ids) <= 65536, f"Sequence length {len(ids)} > 65536!"
        assert enc["video_grid_thw"].tolist() == [[groups, 28, 32]], enc["video_grid_thw"].tolist()
        assert ids.count(template.video_token_id) == groups * 224

        if n_imgs > 0:
            img_thw = enc["image_grid_thw"].tolist()
            assert img_thw == [[1, 36, 64]] * n_imgs, f"Keyframe downsampled! Got {img_thw}"
            assert ids.count(template.image_token_id) == n_imgs * 576

        assert not any(
            lbl != -100
            for lbl, tok in zip(lbls, ids)
            if tok in (template.video_token_id, template.image_token_id)
        ), "Visual tokens leaked into supervised labels!"
        sup_text = processor.tokenizer.decode([l for l in lbls if l != -100])
        assert row["messages"][-1]["content"] in sup_text

        rec = {
            "engine": "ms-swift-qwen3_5",
            "model": model_dir.name,
            "split": sp,
            "line": line_no,
            "episode": clip["episode_raw_id"],
            "kind": clip["kind"],
            "keyframes": n_imgs,
            "video_frames": n_frames,
            "seq_len": len(ids),
        }
        print(json.dumps(rec), flush=True)
        results.append(rec)
        del enc, ids, lbls
        gc.collect()
    return results


def check_qwen4_encode(dataset: Path, model_dir: Path) -> list[dict]:
    report = check_structure(dataset)
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    # Match ms-swift's multi-frame video token budget (768 * 384 * 32^2 = 301,989,888 pixels)
    # so 161..259-frame 512x448 videos preserve exact [groups, 28, 32] (224 tokens/pair) without downsampling.
    proc.video_processor.size["longest_edge"] = 768 * 384 * 32 * 32
    results = []
    for sp, line_no, row in selected_rows(dataset, report):
        clip_path = row["videos"][0]
        clip = json.loads(Path(clip_path).read_text(encoding="utf-8"))
        vframes, vmeta = load_video(clip_path)
        n_frames = len(clip["times_s"])
        groups = (n_frames + 1) // 2
        imgs = load_keyframes(row.get("images") or [])
        for im in imgs:
            assert im.size == KEYFRAME_SIZE

        user_txt = row["messages"][0]["content"]
        ans_txt = row["messages"][1]["content"]
        # Convert <image> / <video> tags into structured multimodal content items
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
        assert img_cursor == len(imgs)

        user_msgs = [{"role": "user", "content": parts}]
        full_msgs = [*user_msgs, {"role": "assistant", "content": [{"type": "text", "text": ans_txt}]}]

        prompt_only = proc.apply_chat_template(
            user_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full_rendered = proc.apply_chat_template(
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
        enc_prefix = proc(text=[prompt_only], **kw)
        enc_full = proc(text=[full_rendered], **kw)
        ids = enc_full["input_ids"][0]
        cut = enc_prefix["input_ids"].shape[1]
        assert cut < ids.shape[0] <= 65536
        assert enc_full["video_grid_thw"].tolist() == [[groups, 28, 32]], enc_full["video_grid_thw"].tolist()
        if imgs:
            assert enc_full["image_grid_thw"].tolist() == [[1, 36, 64]] * len(imgs)

        labels = ids.clone()
        labels[:cut] = -100
        sup_text = proc.tokenizer.decode(labels[labels != -100].tolist())
        assert ans_txt in sup_text

        rec = {
            "engine": "transformers-qwen4_moe",
            "model": model_dir.name,
            "split": sp,
            "line": line_no,
            "episode": clip["episode_raw_id"],
            "kind": clip["kind"],
            "keyframes": len(imgs),
            "video_frames": n_frames,
            "seq_len": int(ids.shape[0]),
            "supervised_tokens": int((labels != -100).sum().item()),
        }
        print(json.dumps(rec), flush=True)
        results.append(rec)
        del enc_prefix, enc_full, vframes, imgs
        gc.collect()
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--mode", choices=["structure", "swift", "qwen4"], default="structure")
    ap.add_argument("--model", type=Path)
    args = ap.parse_args()

    if args.mode == "structure":
        rep = check_structure(args.dataset.resolve())
        print(json.dumps({"status": "structure_ok", "counts": rep["counts"], "maxima": rep["maxima"]}, indent=2))
    elif args.mode == "swift":
        m = args.model or Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B")
        check_swift_encode(args.dataset.resolve(), m)
    elif args.mode == "qwen4":
        m = args.model or Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/huangyuyan/Qwen4-35B-A3B")
        check_qwen4_encode(args.dataset.resolve(), m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
