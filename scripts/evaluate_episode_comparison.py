"""Evaluate complete episodes with each model's own history and count locations.

The parent launches four replicas, partitioned by episode. Workers reuse the
production predict_episode pipeline, never saved teacher history or locations.
Original validation row IDs are retained only for reference scoring.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from build_dataset import DEFAULT_TEACHER_REPO, read_json
from evaluate import inference_heartbeat, load_engine, parse_json_answer, progress
from predict_episode import InvalidPrediction, predict_episode, validate_prediction, write_result
from window_inputs import TEMPLATE_NAME, split_window, teacher_modules


PROTOCOL = "episode_closed_loop_v1"


def read_inputs(dataset, manifest):
    lines = dataset.read_text().splitlines(keepends=True)
    samples = [json.loads(line) for line in lines]
    records = [m for m in map(json.loads, manifest.read_text().splitlines()) if m["split"] == "val"]
    if len(records) != len(samples):
        raise ValueError("Validation manifest and dataset have different lengths")
    groups = {}
    for number, (sample, record, line) in enumerate(zip(samples, records, lines), 1):
        answer = json.loads(sample["messages"][-1]["content"])
        is_window = record["kind"] == "window"
        if is_window != ("l2_labels" in answer):
            raise ValueError(f"Manifest task mismatch at row {number}")
        if is_window:
            if record["core_l2_indexes"] != [r["l2_index"] for r in answer["l2_labels"]]:
                raise ValueError(f"Manifest L2 mismatch at row {number}")
        elif [c["action_id"] for c in answer["counts"]] != [record["action_id"]]:
            raise ValueError(f"Manifest action mismatch at row {number}")
        item = {"row": number, "manifest": record, "sample": sample,
                "sample_sha256": hashlib.sha256(line.encode()).hexdigest()}
        groups.setdefault(int(record["episode_raw_id"]), []).append(item)
    train_ids = {m["episode_raw_id"] for m in map(json.loads, manifest.read_text().splitlines())
                 if m["split"] == "train"}
    if train_ids & groups.keys():
        raise ValueError("Train/validation episode overlap")
    return groups


def source_paths(records):
    origins = set()
    for item in records:
        m = item["manifest"]
        source = m.get("source_request") or m.get("request")
        if source:
            path = Path(source).resolve()
            for parent in path.parents:
                if parent.parent.name == "episodes":
                    origins.add(parent)
                    break
    if len(origins) != 1:
        raise ValueError(f"Ambiguous original episode directories: {origins}")
    episode_dir = origins.pop()
    data_dir = next((parent for parent in episode_dir.parents
                     if (parent / "bench_selected.json").is_file()
                     and (parent / "neutral_l2_annotations.json").is_file()
                     and (parent / "video_manifest.jsonl").is_file()), None)
    if data_dir is None:
        raise ValueError(f"Missing source metadata for {episode_dir}")
    return episode_dir, data_dir


def build_catalog(groups, upstream):
    l2, _, sop, _, _ = upstream
    source_cache, catalog = {}, {}
    for eid, records in groups.items():
        episode_dir, data_dir = source_paths(records)
        if data_dir not in source_cache:
            episodes = read_json(data_dir / "bench_selected.json")
            source_cache[data_dir] = (
                {int(e["episode_raw_id"]): e for e in episodes},
                l2.load_boundaries(data_dir / "neutral_l2_annotations.json", episodes),
                sop.load_manifest(data_dir / "video_manifest.jsonl", None),
            )
        episodes, boundaries, all_videos = source_cache[data_dir]
        episode = episodes[eid]
        events = boundaries[episode["annotation_collect_id"]]
        videos = all_videos[eid]
        if any(not path.is_file() for path in videos.values()):
            raise FileNotFoundError(f"Source videos missing for episode {eid}")
        # Recreate only the plan here; actual image preparation belongs to the
        # production pipeline. Validate row alignment before any GPU is loaded.
        windows = []
        for directory in sorted((episode_dir / "windows").glob("[0-9][0-9][0-9]")):
            windows.extend(split_window(read_json(directory / "sampling.json"), events))
        rows = sorted((r for r in records if r["manifest"]["kind"] == "window"),
                      key=lambda r: r["manifest"]["window_index"])
        if len(rows) != len(windows) or any(
                r["manifest"]["window_index"] != i
                or r["manifest"]["core_l2_indexes"] != w["core_l2_indexes"]
                for i, (r, w) in enumerate(zip(rows, windows), 1)):
            raise ValueError(f"Production window plan differs from validation for episode {eid}")
        catalog[eid] = {"episode_dir": episode_dir, "data_dir": data_dir,
                        "episode": episode, "events": events, "videos": videos}
    return catalog


def partition(groups):
    loads, shards = [0, 0], [[], []]
    weights = [(sum(len(r["sample"]["images"]) * 256
                    + len(r["sample"]["messages"][-1]["content"]) for r in records), eid)
               for eid, records in groups.items()]
    for weight, eid in sorted(weights, reverse=True):
        worker = min(range(2), key=lambda i: loads[i])
        shards[worker].append(eid)
        loads[worker] += weight
    return [sorted(ids) for ids in shards]


def request_kind(content):
    if content.startswith("Review only the execution counts"):
        return "count", re.findall(r"^- (C\d+):", content, re.M)
    if content.startswith("Locate the listed SOP actions"):
        return "recovery", re.findall(r"^- (C\d+):", content, re.M)
    match = re.search(r"Call (\d+);", content)
    if not match:
        raise ValueError("Unknown production inference request")
    return "window", int(match.group(1))


def evaluate_worker(args, groups, catalog, upstream):
    from swift.infer_engine import InferRequest, RequestConfig

    ids = read_json(args.episode_ids_file)
    if (not isinstance(ids, list) or any(type(i) is not int or i not in groups for i in ids)
            or len(ids) != len(set(ids))):
        raise ValueError("Invalid episode shard")
    output = args.output_dir
    prefix = f"{args.worker_name}.worker{args.worker_number}"
    adapter = args.adapter if args.worker_name != "baseline" else None
    progress(f"Loading {args.worker_name}: episodes={len(ids)}, adapter={adapter}")
    with inference_heartbeat(f"{prefix}: model loading"):
        engine = load_engine(args.model, adapter)
    progress(f"{prefix}: engine ready")
    config = RequestConfig(max_tokens=args.max_new_tokens, temperature=0)
    template = (args.teacher_repo / "bench" / TEMPLATE_NAME).read_text()
    summary = Counter()
    with (output / f"{prefix}.jsonl").open("x") as sink, (output / f"{prefix}.calls.jsonl").open("x") as calls_sink:
        for ordinal, eid in enumerate(ids, 1):
            records, info = groups[eid], catalog[eid]
            episode_out = output / args.worker_name / "episodes" / str(eid)
            episode_out.mkdir(parents=True, exist_ok=True)
            result_path = episode_out / "result.json"
            accepted, calls = {}, []
            by_window = {r["manifest"]["window_index"]: r for r in records if r["manifest"]["kind"] == "window"}
            by_count = {r["manifest"]["action_id"]: r for r in records if r["manifest"]["kind"] == "count_review"}
            started = time.monotonic()
            progress(f"{prefix}: episode {eid} ({ordinal}/{len(ids)}) start")

            def infer(content, images):
                kind, identity = request_kind(content)
                tag = f"{prefix} episode={eid} {kind}={identity}"
                messages = [{"role": "user", "content": content}]
                call = {"episode_raw_id": eid, "kind": kind, "identity": identity,
                        "input_messages": messages, "input_images": images,
                        "protocol": PROTOCOL, "teacher_history_used": False}
                progress(f"{tag}: start, images={len(images)}")
                tick = time.monotonic()
                with inference_heartbeat(tag):
                    choice = engine.infer([InferRequest(messages=messages, images=images)],
                                          request_config=config)[0].choices[0]
                call.update(raw=choice.message.content, finish_reason=choice.finish_reason,
                            elapsed_s=time.monotonic() - tick)
                calls.append(call)
                calls_sink.write(json.dumps(call, ensure_ascii=False) + "\n")
                calls_sink.flush()
                progress(f"{tag}: saved raw, elapsed={call['elapsed_s']:.1f}s, finish={choice.finish_reason}")
                return validate_prediction(parse_json_answer, call["raw"])

            def on_prediction(kind, identity, prediction):
                item = (by_window if kind == "window" else by_count).get(identity)
                if item is None:
                    # Production may review additional SOP actions for which
                    # this fixed reference export has no teacher count answer.
                    return
                matches = [c for c in calls if c["kind"] == kind
                           and c["identity"] == (identity if kind == "window" else [identity])]
                call = matches[-1] if matches else None
                answer = prediction if kind == "window" else {"counts": [prediction]}
                accepted[item["row"]] = {
                    "row": item["row"], "episode_raw_id": eid, "sample_sha256": item["sample_sha256"],
                    "raw": call["raw"] if call else json.dumps(answer, ensure_ascii=False),
                    "finish_reason": call["finish_reason"] if call else "pipeline_result",
                    "prediction": answer, "valid": True, "protocol": PROTOCOL,
                    "input_messages": call["input_messages"] if call else [],
                    "input_images": call["input_images"] if call else [],
                    "source_kind": "model_generation" if call else "pipeline_count_result",
                }

            failure = None
            try:
                predict_episode(info["episode_dir"], info["episode"], info["events"], info["videos"],
                                template, result_path, infer, upstream,
                                work_dir=episode_out / "inputs", on_prediction=on_prediction)
            except InvalidPrediction as error:
                failure = str(error)
                summary["invalid_output_episodes"] += 1
                progress(f"{prefix}: episode {eid} invalid model output: {failure}")
                if calls:
                    call = calls[-1]
                    item = (by_window.get(call["identity"]) if call["kind"] == "window" else
                            by_count.get(call["identity"][0]) if call["kind"] == "count" and len(call["identity"]) == 1
                            else None)
                    if item is not None and item["row"] not in accepted:
                        accepted[item["row"]] = {
                            "row": item["row"], "episode_raw_id": eid,
                            "sample_sha256": item["sample_sha256"], "raw": call["raw"],
                            "finish_reason": call["finish_reason"], "valid": False,
                            "pipeline_error": failure, "protocol": PROTOCOL,
                            "input_messages": call["input_messages"], "input_images": call["input_images"],
                        }
            if failure is None and len(accepted) != len(records):
                raise RuntimeError(f"Episode {eid}: production result does not cover reference rows")
            result = read_json(result_path) if result_path.exists() else {"episode_raw_id": eid, "windows": []}
            result.update(status="invalid_model_output" if failure else "completed", error=failure,
                          protocol=PROTOCOL, teacher_history_used=False,
                          elapsed_s=time.monotonic() - started,
                          validation_rows=[r["row"] for r in records])
            write_result(result_path, result)
            for item in sorted(records, key=lambda r: r["row"]):
                row = accepted.get(item["row"], {
                    "row": item["row"], "episode_raw_id": eid, "sample_sha256": item["sample_sha256"],
                    "raw": "", "finish_reason": "not_run_dependency_failure", "valid": False,
                    "pipeline_error": f"Not run after invalid episode output: {failure}", "protocol": PROTOCOL,
                    "input_messages": [], "input_images": [],
                })
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                summary["reference_rows"] += 1
                summary["pipeline_valid_rows"] += row["valid"]
            sink.flush()
            summary["episodes"] += 1
            summary["completed_episodes"] += failure is None
            summary["generation_calls"] += len(calls)
            progress(f"{prefix}: episode {eid} finished status={result['status']}, "
                     f"calls={len(calls)}, elapsed={result['elapsed_s']:.1f}s")
    write_result(output / f"{prefix}.summary.json", {
        "protocol": PROTOCOL, "model": args.model, "adapter": str(adapter) if adapter else None,
        "image_max_token_num": args.image_max_token_num, "max_new_tokens": args.max_new_tokens,
        **summary,
    })


def merge_and_compare(args, groups):
    expected = {r["row"]: r["sample_sha256"] for records in groups.values() for r in records}
    for name in ("baseline", "checkpoint-258"):
        rows = {}
        for worker in range(2):
            path = args.output_dir / f"{name}.worker{worker}.jsonl"
            if not path.exists():
                continue
            for line in path.read_text().splitlines():
                row = json.loads(line)
                number = row["row"]
                if (number in rows or expected.get(number) != row["sample_sha256"]
                        or row.get("protocol") != PROTOCOL):
                    raise ValueError(f"Duplicate or mismatched row {number} in {path}")
                rows[number] = row
        if rows.keys() != expected.keys():
            raise ValueError(f"Missing {name} rows: {sorted(expected.keys() - rows.keys())}")
        target = args.output_dir / f"{name}.jsonl"
        pending = target.with_suffix(".jsonl.tmp")
        pending.write_text("".join(json.dumps(rows[i], ensure_ascii=False) + "\n" for i in sorted(rows)))
        pending.replace(target)
    subprocess.run([
        sys.executable, "scripts/compare_quality.py", "--dataset", str(args.dataset),
        "--baseline", str(args.output_dir / "baseline.jsonl"),
        "--checkpoint", str(args.output_dir / "checkpoint-258.jsonl"),
        "--output-dir", str(args.output_dir), "--protocol",
        "Each model uses its own cumulative actions and last_action; count intervals come from its own locations/recovery. "
        "All original validation reference decisions remain in denominator; invalid/dependent requests count as failures.",
    ], check=True)


def summarize_episodes(args, groups, catalog):
    """Aggregate teacher reference labels using the same deterministic rules."""
    _, _, _, pipeline, schema = teacher_modules(args.teacher_repo)
    matrices = {name: {} for name in ("baseline", "checkpoint-258")}
    rows = []
    for eid, records in groups.items():
        windows, teacher_counts = [], {}
        requirements = pipeline.count_requirements(catalog[eid]["episode"]["sop"])
        for item in records:
            answer = json.loads(item["sample"]["messages"][-1]["content"])
            if item["manifest"]["kind"] == "window":
                windows.append({"window_index": item["manifest"]["window_index"], "prediction": answer})
            else:
                teacher_counts.update({c["action_id"]: c for c in answer["counts"]})
        windows.sort(key=lambda w: w["window_index"])
        labels, events, locations = pipeline.aggregate_windows(windows, requirements)
        labels, events = copy.deepcopy(labels), copy.deepcopy(events)
        omission = copy.deepcopy(windows[-1]["prediction"]["final_omission"])
        omission.setdefault("unfinished_actions", [])
        for step in omission["missing_steps"]:
            events.append({"dimension": "sop", "error_type": "omitted_step", "sop_step": step["sop_step"]})
        schema.apply_final_unfinished(labels, events, omission, catalog[eid]["events"])
        for item in records:
            if item["manifest"]["kind"] == "count_review":
                locations[item["manifest"]["action_id"]] = item["manifest"]["l2_indexes"]
        for requirement in requirements:
            action_id = requirement["action_id"]
            teacher_counts.setdefault(action_id, {"action_id": action_id, "verdict": "uncertain",
                                                  "observed_count": None,
                                                  "evidence": "No count answer in the fixed teacher export."})
        schema.apply_count_review(labels, events, requirements, locations, teacher_counts, catalog[eid]["events"])
        teacher = schema.summarize(labels, events, omission)
        teacher["end_to_end"] = {"overall": pipeline.combined_verdict(*(v["overall"] for v in teacher.values()))}
        row = {"episode_raw_id": eid, "teacher": {k: v["overall"] for k, v in teacher.items()}}
        for name in matrices:
            path = args.output_dir / name / "episodes" / str(eid) / "result.json"
            result = read_json(path)
            completed = result["status"] == "completed"
            actual = {k: result["prediction"][k]["overall"] if completed else "INVALID" for k in teacher}
            row[name] = {"status": result["status"], "error": result.get("error"),
                         "verdicts": actual, "result_path": str(path)}
            for criterion, expected in row["teacher"].items():
                matrices[name].setdefault(criterion, Counter())[expected, actual[criterion]] += 1
        rows.append(row)
    metrics = {}
    for name, criteria in matrices.items():
        metrics[name] = {}
        for criterion, matrix in criteria.items():
            n = sum(matrix.values())
            tp = matrix["fail", "fail"]
            positive = sum(v for (t, p), v in matrix.items() if t == "fail")
            predicted = sum(v for (t, p), v in matrix.items() if p == "fail")
            metrics[name][criterion] = {
                "episodes": n, "agreement": sum(v for (t, p), v in matrix.items() if t == p) / n,
                "teacher_fail": positive, "true_positive": tp,
                "fail_precision": tp / predicted if predicted else 0,
                "fail_recall": tp / positive if positive else None,
                "invalid_episodes": sum(v for (t, p), v in matrix.items() if p == "INVALID"),
                "confusion": [{"teacher": t, "prediction": p, "count": v} for (t, p), v in sorted(matrix.items())],
            }
    write_result(args.output_dir / "episode_metrics.json", {
        "protocol": PROTOCOL, "episodes": len(groups),
        "reference": "Teacher export labels, omissions and count answers reaggregated with production rules; "
                     "SOP count actions absent from that export remain uncertain. Not human ground truth.",
        "metrics": metrics, "cases": rows,
    })
    with (args.output_dir / "episode_comparison.csv").open("w") as sink:
        writer = csv.writer(sink)
        writer.writerow(["episode_raw_id", "criterion", "teacher", "baseline", "checkpoint-258"])
        for row in rows:
            for criterion, verdict in row["teacher"].items():
                writer.writerow([row["episode_raw_id"], criterion, verdict,
                                 row["baseline"]["verdicts"][criterion], row["checkpoint-258"]["verdicts"][criterion]])


def orchestrate(args, groups, catalog):
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "episode_plan.json").exists() or any(output.glob("*.jsonl")):
        raise ValueError(f"Existing run in {output}; choose a new output directory")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else ["0", "1", "2", "3"]
    if len(devices) < 4:
        raise ValueError("Four visible GPUs required")
    if not args.plan_only:
        import torch
        if torch.cuda.device_count() < 4:
            raise RuntimeError("Four visible GPUs required")
    shards = partition(groups)
    plan = {"protocol": PROTOCOL, "teacher_history_used": False, "reuse_previous_generations": False,
            "model": args.model, "adapter": str(args.adapter),
            "dataset": str(args.dataset), "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "episodes_per_model": len(groups), "reference_requests_per_model": sum(map(len, groups.values())),
            "image_max_token_num": args.image_max_token_num, "max_new_tokens": args.max_new_tokens,
            "count_inputs": "Model locations and recovery, with production dense video sampling",
            "invalid_output_policy": "Abort the affected episode; retain validated prefix and raw failure; "
                                     "mark remaining references invalid; never substitute teacher history.",
            "source_episodes": {str(eid): {k: str(info[k]) for k in ("episode_dir", "data_dir")}
                                for eid, info in catalog.items()}, "workers": []}
    for name, offset in (("baseline", 0), ("checkpoint-258", 2)):
        for worker, ids in enumerate(shards):
            path = output / f"{name}.worker{worker}.episodes.json"
            path.write_text(json.dumps(ids) + "\n")
            plan["workers"].append({"name": name, "worker": worker, "gpu": devices[offset + worker],
                                    "episode_ids_file": str(path), "episodes": len(ids),
                                    "reference_rows": sum(len(groups[eid]) for eid in ids)})
    write_result(output / "episode_plan.json", plan)
    if args.plan_only:
        progress(f"Validated episode plan: {output / 'episode_plan.json'}")
        return
    children, handles = [], []

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        for worker in plan["workers"]:
            if not worker["episodes"]:
                continue
            log = output / f"{worker['name']}.worker{worker['worker']}.log"
            handle = log.open("x")
            handles.append(handle)
            command = [sys.executable, "-u", str(Path(__file__)), "--worker-name", worker["name"],
                       "--worker-number", str(worker["worker"]), "--episode-ids-file", worker["episode_ids_file"],
                       "--model", args.model, "--adapter", str(args.adapter), "--dataset", str(args.dataset),
                       "--manifest", str(args.manifest), "--teacher-repo", str(args.teacher_repo),
                       "--output-dir", str(output), "--image-max-token-num", str(args.image_max_token_num),
                       "--max-new-tokens", str(args.max_new_tokens)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=worker["gpu"], PYTHONUNBUFFERED="1")
            child = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
            children.append((child, worker))
            progress(f"Started {worker['name']} worker{worker['worker']}: GPU={worker['gpu']}, "
                     f"episodes={worker['episodes']}, log={log}")
        while children:
            for child, worker in list(children):
                code = child.poll()
                if code is None:
                    continue
                if code:
                    raise RuntimeError(f"{worker['name']} worker{worker['worker']} failed: exit={code}")
                children.remove((child, worker))
                progress(f"Finished {worker['name']} worker{worker['worker']}")
            if children:
                time.sleep(1)
    finally:
        for child, _ in children:
            if child.poll() is None:
                child.terminate()
        for child, _ in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for handle in handles:
            handle.close()
    merge_and_compare(args, groups)
    summarize_episodes(args, groups, catalog)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-repo", type=Path, default=DEFAULT_TEACHER_REPO)
    parser.add_argument("--image-max-token-num", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--worker-name", choices=("baseline", "checkpoint-258"))
    parser.add_argument("--worker-number", type=int, choices=(0, 1))
    parser.add_argument("--episode-ids-file", type=Path)
    args = parser.parse_args()
    args.manifest = args.manifest or args.dataset.with_name("manifest.jsonl")
    if args.image_max_token_num < 1 or args.max_new_tokens < 1:
        parser.error("Token budgets must be positive")
    if args.worker_name and (args.worker_number is None or args.episode_ids_file is None):
        parser.error("Worker number and episode IDs file required")
    os.environ["IMAGE_MAX_TOKEN_NUM"] = str(args.image_max_token_num)
    groups = read_inputs(args.dataset, args.manifest)
    upstream = teacher_modules(args.teacher_repo)
    catalog = build_catalog(groups, upstream)
    progress(f"Validated {len(groups)} held-out episodes and {sum(map(len, groups.values()))} reference rows")
    if args.worker_name:
        evaluate_worker(args, groups, catalog, upstream)
    else:
        orchestrate(args, groups, catalog)


if __name__ == "__main__":
    main()
