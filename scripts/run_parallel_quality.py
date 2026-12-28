"""Four single-GPU replicas: two base workers and two final-checkpoint workers.

Reuse completed generations (including invalid answers), balance remaining rows,
then merge by global row number and run deterministic label comparisons.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from evaluate import progress


def read_completed(path, hashes):
    if not path.exists():
        return {}
    # A stopped/active writer may leave an incomplete final line. Never reuse it.
    lines = path.read_bytes().splitlines(keepends=True)
    rows = {}
    for index, line in enumerate(lines):
        if index == len(lines) - 1 and not line.endswith(b"\n"):
            progress(f"Ignoring incomplete final record in {path}")
            continue
        row = json.loads(line)
        number = row["row"]
        if (type(number) is not int or not 1 <= number <= len(hashes)
                or number in rows or row.get("sample_sha256") != hashes[number - 1]
                or not isinstance(row.get("raw"), str)):
            raise ValueError(f"{path}: duplicate, mismatched, or invalid row {number}")
        rows[number] = row
    return rows


def partition(lines, completed):
    """Balance an input/output length proxy; each original row occurs once."""
    pending = []
    for number, line in enumerate(lines, 1):
        if number in completed:
            continue
        sample = json.loads(line)
        weight = len(sample["images"]) * 256 + len(sample["messages"][-1]["content"])
        pending.append((weight, number))
    shards, loads = [[], []], [0, 0]
    for weight, number in sorted(pending, reverse=True):
        worker = min(range(2), key=lambda i: loads[i])
        shards[worker].append(number)
        loads[worker] += weight
    return [sorted(shard) for shard in shards]


def merge_model(output, name, hashes):
    merged = read_completed(output / f"{name}.reused.jsonl", hashes)
    for worker in range(2):
        rows = read_completed(output / f"{name}.worker{worker}.jsonl", hashes)
        if merged.keys() & rows.keys():
            raise ValueError(f"Duplicate global rows while merging {name}")
        merged.update(rows)
    expected = set(range(1, len(hashes) + 1))
    if set(merged) != expected:
        raise ValueError(f"{name}: missing rows {sorted(expected - merged.keys())}")
    final = output / f"{name}.jsonl"
    temporary = final.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(merged[i], ensure_ascii=False) + "\n" for i in sorted(merged)))
    temporary.replace(final)
    progress(f"Merged {name}: {len(merged)} unique rows -> {final}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-baseline", type=Path)
    parser.add_argument("--reuse-checkpoint", type=Path)
    parser.add_argument("--plan-only", action="store_true", help="Create shards without importing CUDA or launching workers")
    args = parser.parse_args()
    lines = args.dataset.read_text().splitlines(keepends=True)
    hashes = [hashlib.sha256(line.encode()).hexdigest() for line in lines]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "parallel_plan.json"
    if plan_path.exists():
        raise ValueError(f"Existing run in {output}; choose a fresh EVAL_OUTPUT directory")
    if any(output.glob("*.jsonl")):
        raise ValueError(f"Existing prediction files in {output}; choose a fresh EVAL_OUTPUT directory")
    if not args.plan_only:
        import torch
        if torch.cuda.device_count() < 4:
            raise RuntimeError(f"Four visible GPUs required, found {torch.cuda.device_count()}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else ["0", "1", "2", "3"]
    if len(devices) < 4:
        raise ValueError("Four visible GPUs required")
    plan = {"dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            "model": args.model, "adapter": str(args.adapter), "samples_per_model": len(lines),
            "image_max_token_num": 256, "max_new_tokens": 8192, "temperature": 0,
            "workers": []}
    for name, reuse, offset in (("baseline", args.reuse_baseline, 0), ("checkpoint-258", args.reuse_checkpoint, 2)):
        completed = read_completed(reuse, hashes) if reuse else {}
        progress(f"{name}: reusing {len(completed)}/{len(lines)} completed answers")
        (output / f"{name}.reused.jsonl").write_text("".join(json.dumps(completed[i], ensure_ascii=False) + "\n" for i in sorted(completed)))
        for worker, row_ids in enumerate(partition(lines, completed)):
            row_path = output / f"{name}.worker{worker}.rows.json"
            row_path.write_text(json.dumps(row_ids) + "\n")
            plan["workers"].append({"name": name, "worker": worker, "gpu": devices[offset + worker],
                                    "rows_file": str(row_path), "samples": len(row_ids)})
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    if args.plan_only:
        progress(f"Plan ready: {plan_path}")
        return
    children, handles = [], []

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        for worker in plan["workers"]:
            name, number = worker["name"], worker["worker"]
            if not worker["samples"]:
                continue
            log_path = output / f"{name}.worker{number}.log"
            handle = log_path.open("w")
            handles.append(handle)
            command = [sys.executable, "-u", "scripts/evaluate.py", "--model", args.model,
                       "--dataset", str(args.dataset), "--rows-file", worker["rows_file"],
                       "--output", str(output / f"{name}.worker{number}.jsonl"),
                       "--image-max-token-num", "256", "--max-new-tokens", "8192"]
            if name != "baseline":
                command += ["--adapter", str(args.adapter)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=worker["gpu"], PYTHONUNBUFFERED="1")
            child = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
            children.append((child, worker))
            progress(f"Started {name} worker{number}, GPU={worker['gpu']}, samples={worker['samples']}, log={log_path}")
        while children:
            for child, worker in list(children):
                code = child.poll()
                if code is None:
                    continue
                if code:
                    raise RuntimeError(f"{worker['name']} worker{worker['worker']} failed with exit={code}; inspect worker log")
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
    for name in ("baseline", "checkpoint-258"):
        merge_model(output, name, hashes)
    subprocess.run([sys.executable, "scripts/compare_quality.py", "--dataset", str(args.dataset),
                    "--baseline", str(output / "baseline.jsonl"), "--checkpoint", str(output / "checkpoint-258.jsonl"),
                    "--output-dir", str(output)], check=True)


if __name__ == "__main__":
    main()
