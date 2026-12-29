#!/usr/bin/env python3
"""Closed-loop Bench40 New GT (20261221 Notation A) evaluator for v6 Collaborative LoRA models.

Supports:
1. Multi-worker parallel episode sharding (`--worker-index` / `--num-workers`) + `--merge-only`.
2. `Qwen4-35B-A3B` FSDP2 LoRA `.safetensors` adapters (Exp 4) across 1xB200 (180GB) or 2xA800 (2x80GB=160GB)
   per worker (`device_map="auto"`, zero meta/offload tensors, KV cache enabled).
3. `ms-swift` LoRA checkpoints (`Qwen3.5-4B` Exp 1 & Exp 2, `Qwen3.8-27B` Exp 3) with `IMAGE_MAX_TOKEN_NUM=576`.
4. Exact `[512, 448]` (`224` tokens/pair) count-review & recovery descriptor upgrading and `1024x576` (`576`-token)
   high-res subtask keyframe symmetry.
5. Official `benchmark40_metrics` aggregation & scoring against `bench40_new_gt_20261221.json` (Notation A),
   plus live `<output_dir>/metrics.jsonl` progress tracking for `liber-train-ops` Feishu notifications.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
SEMANTIC_REPO = REPO.parent / "glove_quality_check_semantic_final_version"
DEFAULT_BUNDLE = REPO / "data" / "benchmark40_collab_20261227"

sys.path.insert(0, str(SEMANTIC_REPO))
sys.path.insert(0, str(REPO / "scripts"))


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def compute_prf1_acc(predictions: list[dict], gt_rows_raw: list[dict]) -> dict:
    """Exact line-for-line scoring match with `multi_model_bench40/scripts/run_bench40_eval.py`."""
    pred_by_eid = {int(p["episode_raw_id"]): p for p in predictions}
    gt_by_eid = {int(r["episode_raw_id"]): r["new_gt"] for r in gt_rows_raw}

    pred_key_map = {
        "e2e": "end_to_end_label",
        "object_error": "target_object_label",
        "object_visible": "visibility_label",
        "sop": "sop_label",
    }

    def norm_pred(row: dict | None, dim: str) -> str:
        if not row or row.get("status") not in ("ok", "completed"):
            return "missing"
        p = row.get("prediction") or {}
        v = p.get(pred_key_map[dim])
        if v is None:
            return "uncertain"
        return str(v).lower()

    dims = ["object_error", "object_visible", "sop", "e2e"]
    metrics = {}
    for dim in dims:
        tp = fp = fn = tn = eq = unc_pred = miss = unc_gt = 0
        for eid, gt in gt_by_eid.items():
            g = str(gt[dim]).lower()
            pr = norm_pred(pred_by_eid.get(eid), dim)
            if g == pr:
                eq += 1
            if g in ("uncertain", "unknown"):
                unc_gt += 1
                continue
            if pr == "missing":
                miss += 1
                if g == "fail":
                    fn += 1
                continue
            if pr in ("uncertain", "unknown"):
                unc_pred += 1
                if g == "fail":
                    fn += 1
                continue
            if g == "fail" and pr == "fail":
                tp += 1
            elif g == "pass" and pr == "fail":
                fp += 1
            elif g == "fail" and pr == "pass":
                fn += 1
            elif g == "pass" and pr == "pass":
                tn += 1
        n = len(gt_by_eid)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        metrics[dim] = {
            "Acc": round((eq / n) * 100.0, 2),
            "P": round(prec * 100.0, 2),
            "R": round(rec * 100.0, 2),
            "F1": round(f1 * 100.0, 2),
            "exact_match": eq,
            "total": n,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "uncertain_pred": unc_pred,
            "missing_pred": miss,
            "uncertain_gt": unc_gt,
        }

    core3 = ("object_error", "object_visible", "sop")
    metrics["macro_3dim"] = {
        "Acc": round(sum(metrics[d]["Acc"] for d in core3) / 3.0, 2),
        "P": round(sum(metrics[d]["P"] for d in core3) / 3.0, 2),
        "R": round(sum(metrics[d]["R"] for d in core3) / 3.0, 2),
        "F1": round(sum(metrics[d]["F1"] for d in core3) / 3.0, 2),
    }
    return {"summary_table": metrics}


def append_metric(output_dir: Path, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def upgrade_clip_descriptor_448(p_str: str) -> str:
    p = Path(p_str)
    if not p.name.endswith(".clip.json") or not p.is_file():
        return p_str
    obj = json.loads(p.read_text(encoding="utf-8"))
    if obj.get("frame_size") == [512, 448]:
        return p_str
    obj["frame_size"] = [512, 448]
    raw = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    new_p = p.parent / (hashlib.sha256(raw).hexdigest() + ".clip.json")
    if not new_p.exists():
        new_p.write_bytes(raw)
    return str(new_p)


def duration_balanced_shards(episodes_list: list[dict], windows_rows: list[dict], num_workers: int) -> list[list[int]]:
    dur_by_eid = {int(e["episode_raw_id"]): 0.0 for e in episodes_list}
    for w in windows_rows:
        eid = int(w["episode_raw_id"])
        if eid in dur_by_eid:
            win = w["window"]
            dur_by_eid[eid] += max(1.0, float(win["end_s"]) - float(win["start_s"]))
    shards: list[list[int]] = [[] for _ in range(num_workers)]
    loads = [0.0] * num_workers
    for eid in sorted(dur_by_eid, key=lambda x: (-dur_by_eid[x], x)):
        w_idx = min(range(num_workers), key=lambda i: loads[i])
        shards[w_idx].append(eid)
        loads[w_idx] += dur_by_eid[eid]
    return [sorted(s) for s in shards]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--engine", choices=["swift", "qwen4"], default="swift")
    ap.add_argument("--keyframes", action="store_true", help="Use inputs/video_kf1024.jsonl instead of video_only.jsonl")
    ap.add_argument("--base-model", type=Path, required=False)
    ap.add_argument("--adapter", type=Path, required=False)
    ap.add_argument("--output-dir", type=Path, required=False)
    ap.add_argument("--worker-index", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    args = ap.parse_args()

    if not (0 <= args.worker_index < args.num_workers):
        raise ValueError(f"Invalid worker_index={args.worker_index} / num_workers={args.num_workers}")

    meta = read_json(args.bundle / "dataset.json")
    input_file = args.bundle / "inputs" / ("video_kf1024.jsonl" if args.keyframes else "video_only.jsonl")
    rows = read_jsonl(input_file)
    gt_raw = read_jsonl(args.bundle / "ground_truth_new_gt_20261221.jsonl")
    episodes_list = read_jsonl(args.bundle / "episodes.jsonl")
    assert len(gt_raw) == 40 and len(episodes_list) == 40 and len(rows) == meta["window_count"]

    shards = duration_balanced_shards(episodes_list, rows, args.num_workers)

    if args.check_only:
        # Self-verify scoring alignment against stored original_astra_6_2 & original_qwen3_5_4b_v5
        ref_checks = {}
        for ref_key in ("original_astra_6_2", "original_qwen3_5_4b_v5"):
            fake_preds = [
                {
                    "episode_raw_id": int(r["episode_raw_id"]),
                    "status": "completed",
                    "prediction": {
                        "target_object_label": r[ref_key]["obj"],
                        "sop_label": r[ref_key]["sop"],
                        "visibility_label": r[ref_key]["vis"],
                        "end_to_end_label": r[ref_key]["e2e"],
                    },
                }
                for r in gt_raw
            ]
            ref_checks[ref_key] = compute_prf1_acc(fake_preds, gt_raw)["summary_table"]
        if args.adapter and not args.adapter.exists():
            raise FileNotFoundError(f"Missing adapter checkpoint: {args.adapter}")
        if args.base_model and not args.base_model.is_dir():
            raise FileNotFoundError(f"Missing base model directory: {args.base_model}")
        print(json.dumps({
            "status": "bench40_eval_preflight_ok",
            "bundle": str(args.bundle),
            "input_file": str(input_file),
            "episodes": len(gt_raw),
            "windows": len(rows),
            "keyframes_enabled": args.keyframes,
            "engine": args.engine,
            "num_workers": args.num_workers,
            "shards_count": [len(s) for s in shards],
            "reference_baselines_on_new_gt": ref_checks,
        }, ensure_ascii=False, indent=2))
        return 0

    if not args.output_dir:
        raise ValueError("--output-dir is required")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        preds = []
        missing = []
        for ep in episodes_list:
            eid = int(ep["episode_raw_id"])
            ep_pred_path = args.output_dir / "episodes" / str(eid) / "episode_prediction.json"
            if ep_pred_path.is_file():
                preds.append(read_json(ep_pred_path))
            else:
                missing.append(eid)
        if missing:
            raise RuntimeError(f"Cannot merge: {len(missing)} episodes missing predictions: {missing}")
        scored = compute_prf1_acc(preds, gt_raw)
        tab = scored["summary_table"]
        out_payload = {
            "overall": {
                "macro_3dim_F1": tab["macro_3dim"]["F1"],
                "macro_3dim_Acc": tab["macro_3dim"]["Acc"],
                "object_error_F1": tab["object_error"]["F1"],
                "object_error_Acc": tab["object_error"]["Acc"],
                "object_visible_F1": tab["object_visible"]["F1"],
                "object_visible_Acc": tab["object_visible"]["Acc"],
                "sop_F1": tab["sop"]["F1"],
                "sop_Acc": tab["sop"]["Acc"],
            },
            "summary_table": tab,
            "episodes_evaluated": len(preds),
            "adapter": str(args.adapter) if args.adapter else "",
            "base_model": str(args.base_model) if args.base_model else "",
            "keyframes_enabled": args.keyframes,
        }
        (args.output_dir / "bench40_new_gt_summary.json").write_text(
            json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (args.output_dir / "eval_summary.json").write_text(
            json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        append_metric(args.output_dir, {
            "event": "eval_done",
            "step": 40,
            "total_steps": 40,
            "overall": out_payload["overall"],
            "wall_time": time.time(),
        })
        append_metric(args.output_dir, {
            "event": "train_done",
            "stage": "bench40_eval",
            "step": 40,
            "total_steps": 40,
            "wall_time": time.time(),
        })
        print(json.dumps(tab, ensure_ascii=False, indent=2), flush=True)
        return 0

    if not args.base_model or not args.adapter:
        raise ValueError("--base-model and --adapter are required for live evaluation")
    if args.keyframes and args.engine == "swift" and int(os.environ.get("IMAGE_MAX_TOKEN_NUM", "0")) < 576:
        raise RuntimeError("Export IMAGE_MAX_TOKEN_NUM=576 before launching swift keyframe evaluation!")

    import qwen_protocol as protocol
    from benchmark40_metrics import aggregate
    from evaluate import parse_json_answer
    from predict_episode import predict_episode, validate_prediction
    from evaluate_v4_episodes import HISTORY_END, HISTORY_START, request_kind
    from prepare_v5_native_video import LAYOUT
    from v5_native_video_evaluation import EpisodeMedia
    from window_inputs import teacher_modules

    if args.worker_index == 0 and not (args.output_dir / "metrics.jsonl").exists():
        append_metric(args.output_dir, {
            "event": "train_start",
            "stage": "bench40_eval",
            "total_steps": 40,
            "wall_time": time.time(),
        })

    # Load inference backend
    if args.engine == "swift":
        import torch
        os.environ.setdefault("QWEN35_VISION_CHUNK_PATCHES", "16384")
        try:
            import qwen35_fla_fastpath  # noqa: F401
        except ImportError:
            pass
        import qwen35_collab_template  # noqa: F401
        import qwen35_collab_chunks  # noqa: F401
        from peft import PeftModel
        from swift import get_model_processor, get_template
        from swift.infer_engine import InferRequest, RequestConfig, TransformersEngine

        t_load = time.monotonic()
        model, processor = get_model_processor(str(args.base_model), torch_dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(model, str(args.adapter))
        template = get_template(
            processor,
            enable_thinking=False,
            add_non_thinking_prefix=True,
            max_length=65536,
            truncation_strategy="raise",
        )
        engine = TransformersEngine(model, template=template, max_batch_size=1)
        engine.max_model_len = 65536
        req_cfg = RequestConfig(max_tokens=args.max_new_tokens, temperature=0.0)
        print(
            f"[Worker {args.worker_index}] Loaded swift base={args.base_model.name} + adapter={args.adapter} "
            f"in {time.monotonic() - t_load:.1f}s (IMAGE_MAX_TOKEN_NUM={os.environ.get('IMAGE_MAX_TOKEN_NUM')})",
            flush=True,
        )

        def generate_reply(req_dict: dict) -> str:
            choice = engine.infer([InferRequest(**copy.deepcopy(req_dict))], request_config=req_cfg)[0].choices[0]
            return choice.message.content
    else:
        import torch
        from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration
        from qwen35_collab_media import load_keyframes, load_video
        from train_qwen4_collab_fsdp2 import install_qwen4_vision_chunking, load_lora_adapter

        n_gpus = torch.cuda.device_count()
        if n_gpus < 1:
            raise RuntimeError("No visible CUDA GPUs for Qwen4 Bench40 evaluation!")
        max_mem = {}
        for gi in range(n_gpus):
            total_gib = torch.cuda.get_device_properties(gi).total_memory / (1024 ** 3)
            max_mem[gi] = f"{max(40, int(total_gib * 0.90))}GiB"
        print(f"[Worker {args.worker_index}] Visible GPUs={n_gpus}, max_memory={max_mem}", flush=True)

        install_qwen4_vision_chunking(16384)
        proc = AutoProcessor.from_pretrained(str(args.base_model), trust_remote_code=True, local_files_only=True)
        proc.video_processor.size["longest_edge"] = 768 * 384 * 32 * 32
        t_load = time.monotonic()
        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            str(args.base_model),
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="auto" if n_gpus > 1 else {"": 0},
            max_memory=max_mem if n_gpus > 1 else None,
        )
        model.config.text_config.use_cache = True
        if hasattr(model, "hf_device_map"):
            bad_devs = [ (k, v) for k, v in model.hf_device_map.items() if v in ("cpu", "disk", "meta") ]
            if bad_devs:
                raise RuntimeError(f"Unexpected CPU/disk offload in hf_device_map: {bad_devs[:5]}")
        load_lora_adapter(model, args.adapter, args.lora_rank, args.lora_alpha)
        model.eval()
        in_device = next(model.model.visual.parameters()).device
        print(
            f"[Worker {args.worker_index}] Loaded Qwen4-35B-A3B + LoRA adapter in {time.monotonic() - t_load:.1f}s "
            f"(in_device={in_device})",
            flush=True,
        )

        @torch.no_grad()
        def generate_reply(req_dict: dict) -> str:
            user_txt = req_dict["messages"][0]["content"]
            vframes, vmeta = load_video(req_dict["videos"][0])
            imgs = load_keyframes(req_dict.get("images") or [])
            parts = []
            tokens = user_txt.replace("<image>", "\0IMG\0").replace("<video>", "\0VID\0").split("\0")
            ic = 0
            for tok in tokens:
                if tok == "IMG":
                    parts.append({"type": "image", "image": imgs[ic]})
                    ic += 1
                elif tok == "VID":
                    parts.append({"type": "video", "video": vframes})
                elif tok:
                    parts.append({"type": "text", "text": tok})
            msgs = [{"role": "user", "content": parts}]
            prompt_str = proc.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            enc = proc(
                text=[prompt_str],
                images=imgs if imgs else None,
                videos=[vframes],
                video_metadata=[vmeta],
                do_sample_frames=False,
                cap_pixels_per_frame=False,
                return_tensors="pt",
            )
            moved = {}
            for k in (
                "input_ids",
                "attention_mask",
                "mm_token_type_ids",
                "pixel_values",
                "image_grid_thw",
                "pixel_values_videos",
                "video_grid_thw",
            ):
                v = enc.get(k)
                if isinstance(v, torch.Tensor):
                    if k.startswith("pixel_values"):
                        moved[k] = v.to(in_device, dtype=torch.bfloat16)
                    else:
                        moved[k] = v.to(in_device)
            in_len = moved["input_ids"].shape[1]
            gen_ids = model.generate(**moved, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
            return proc.tokenizer.decode(gen_ids[0, in_len:], skip_special_tokens=True)

    old_bench = REPO / "data" / "benchmark_object_sop_visible_l2_40_20261209"
    old_img_rows = read_jsonl(old_bench / "inputs" / "v5-rank16.jsonl")
    boundaries = read_json(args.bundle / "source_boundaries.json")
    videos_map = {
        int(v["episode_raw_id"]): {k: Path(v[k]) for k in ("scene", "left", "right")}
        for v in read_jsonl(args.bundle / "video_manifest.jsonl")
    }
    upstream = teacher_modules(SEMANTIC_REPO)
    ep_by_eid = {int(e["episode_raw_id"]): e for e in episodes_list}
    my_eids = shards[args.worker_index]
    print(f"[Worker {args.worker_index}] Assigned {len(my_eids)} episodes: {my_eids}", flush=True)

    for local_idx, eid in enumerate(my_eids, 1):
        ep = ep_by_eid[eid]
        ep_dir = args.output_dir / "episodes" / str(eid)
        cached_calls: dict[tuple[str, str], str] = {}
        if (ep_dir / "episode_prediction.json").is_file():
            cached_pred = read_json(ep_dir / "episode_prediction.json")
            if cached_pred.get("status") == "completed":
                print(f"[Worker {args.worker_index}] Skip completed eid={eid}", flush=True)
                continue
        if (ep_dir / "calls.jsonl").is_file():
            for ln in (ep_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    c_obj = json.loads(ln)
                    if c_obj.get("raw"):
                        cached_calls[(str(c_obj["kind"]), str(c_obj["identity"]))] = str(c_obj["raw"])
                except Exception:
                    continue
        if ep_dir.exists():
            import shutil
            shutil.rmtree(ep_dir)
        ep_dir.mkdir(parents=True, exist_ok=True)
        ep_img_recs = [r for r in old_img_rows if int(r["episode_raw_id"]) == eid]
        ep_vid_recs = [r for r in rows if int(r["episode_raw_id"]) == eid]
        ep_events = boundaries.get(str(eid)) or boundaries[f"episode_raw_{eid}"]

        class CollabTransport:
            def __init__(self):
                self.eid = eid
                self.output = ep_dir / "inputs"
                self.images = ep_img_recs
                self.videos = ep_vid_recs

            def prepare_count(self, videos, requirements, windows, output, *, fps, **options):
                req_body, sampling = EpisodeMedia.prepare_count(
                    self, videos, requirements, windows, output, fps=fps, **options
                )
                if isinstance(sampling, dict) and "video_descriptors" in sampling:
                    sampling["video_descriptors"] = [
                        upgrade_clip_descriptor_448(d) for d in sampling["video_descriptors"]
                    ]
                    (Path(output) / "sampling.json").write_text(
                        json.dumps(sampling, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                return req_body, sampling

            def request(self, kind, identity, content, images):
                if kind == "window":
                    row, = [r for r in self.videos if int(r["window"]["index"]) == int(identity)]
                    history = json.loads(content.split(HISTORY_START, 1)[1].split(HISTORY_END, 1)[0])
                    bound = protocol.bind_handoff(row["messages"][0]["content"], history)
                    req = {"messages": [{"role": "user", "content": bound}], "videos": row["videos"]}
                    if row.get("images"):
                        req["images"] = row["images"]
                    return req
                if kind == "recovery":
                    row, = [r for r in self.images if r["images"] == list(images)]
                    vrow, = [r for r in self.videos if int(r["window"]["index"]) == int(row["window"]["index"])]
                    return {
                        "messages": [{"role": "user", "content": content.rstrip() + "\n" + LAYOUT + "\n<video>"}],
                        "videos": [upgrade_clip_descriptor_448(v) for v in vrow["videos"]],
                    }
                return {
                    "messages": [{"role": "user", "content": content}],
                    "videos": [upgrade_clip_descriptor_448(str(im)) for im in images],
                }

        transport = CollabTransport()
        count_results = {}
        result_path = ep_dir / "result.json"

        with (ep_dir / "calls.jsonl").open("a", encoding="utf-8") as call_sink:
            def infer_fn(content, images):
                kind, identity = request_kind(content)
                cache_key = (str(kind), str(identity))
                t_call = time.monotonic()
                if cache_key in cached_calls:
                    raw = cached_calls.pop(cache_key)
                    from_cache = True
                else:
                    req = transport.request(kind, identity, content, images)
                    raw = generate_reply(req)
                    from_cache = False
                call_sink.write(json.dumps({
                    "episode_raw_id": eid,
                    "kind": kind,
                    "identity": identity,
                    "from_cache": from_cache,
                    "elapsed_s": round(time.monotonic() - t_call, 2),
                    "raw": raw,
                }, ensure_ascii=False) + "\n")
                call_sink.flush()
                return validate_prediction(parse_json_answer, raw)

            def on_pred(kind, identity, prediction):
                if kind == "count":
                    count_results[identity] = prediction

            prepared_list = [(r["window"], [{"text": r["messages"][0]["content"]}], r["images"]) for r in ep_img_recs]
            t0 = time.monotonic()
            status, err_msg = "completed", None
            try:
                predict_episode(
                    ep_dir,
                    ep,
                    ep_events,
                    videos_map[eid],
                    "",
                    result_path,
                    infer_fn,
                    upstream,
                    work_dir=ep_dir / "inputs",
                    on_prediction=on_pred,
                    protocol="subtask_checks_v2",
                    window_protocol="strict80",
                    prepared_inputs=prepared_list,
                    count_preparer=transport.prepare_count,
                )
            except Exception as exc:
                status, err_msg = "invalid_or_failed", f"{type(exc).__name__}: {exc}"

        elapsed_ep = round(time.monotonic() - t0, 2)
        res_obj = read_json(result_path) if result_path.is_file() else {"episode_raw_id": eid, "windows": []}
        merged = {c["action_id"]: c for c in res_obj.get("count_review", [])}
        merged.update(count_results)
        res_obj.update(
            count_review=list(merged.values()),
            status=status,
            error=err_msg,
            elapsed_s=elapsed_ep,
            teacher_history_used=False,
        )
        result_path.write_text(json.dumps(res_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        agg = aggregate(res_obj, ep, len(ep_img_recs))
        tmp_pred = ep_dir / "episode_prediction.json.tmp"
        tmp_pred.write_text(json.dumps(agg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp_pred.rename(ep_dir / "episode_prediction.json")

        done_global = len(list((args.output_dir / "episodes").glob("*/episode_prediction.json")))
        print(
            f"[Worker {args.worker_index}] ({local_idx}/{len(my_eids)}, global={done_global}/40) "
            f"eid={eid} status={status} pred={agg['prediction']} ({elapsed_ep}s)",
            flush=True,
        )
        append_metric(args.output_dir, {
            "event": "train_step",
            "zero_based": False,
            "stage": "bench40_eval",
            "step": done_global,
            "total_steps": 40,
            "sec_per_step": round(elapsed_ep / max(1, args.num_workers), 2),
            "wall_time": time.time(),
        })

    if args.num_workers == 1:
        # Single-worker run merges immediately
        sys.argv = [sys.argv[0], "--merge-only", "--bundle", str(args.bundle), "--output-dir", str(args.output_dir)]
        if args.keyframes:
            sys.argv.append("--keyframes")
        if args.adapter:
            sys.argv.extend(["--adapter", str(args.adapter)])
        if args.base_model:
            sys.argv.extend(["--base-model", str(args.base_model)])
        return main()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
