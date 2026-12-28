"""Append a newly exported Astra v3 batch to the existing SFT dataset."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from build_dataset import PIPELINE_ID, read_json
from reexport_short_windows import read_rows, write_jsonl
from window_inputs import CAP_SECONDS


COUNT_PROMPT_VERSION = "motion_proxy_v1"


def episode_ids(groups):
    ids = {episode_id for _, episode_id in groups}
    if len(ids) != len(groups):
        raise ValueError("An episode appears in both train and validation")
    return ids


def write_four_gpu_train(stage, rows):
    # ms-swift rounds the training sampler down to an even split across GPUs.
    duplicated = random.Random(42).sample(range(len(rows)), -len(rows) % 4)
    padded = rows + [rows[index] for index in duplicated]
    write_jsonl(stage / "train_4gpu.jsonl", padded)
    return {"samples": len(padded), "padded_from_train_lines": [index + 1 for index in duplicated]}


def merge(base_dir, new_dir, results_path, output_dir):
    base_summary = read_json(base_dir / "summary.json")
    new_summary = read_json(new_dir / "summary.json")
    if (base_summary["count_prompt_version"] != COUNT_PROMPT_VERSION
            or any(summary["exclusive_window_seconds"] != CAP_SECONDS
                   for summary in (base_summary, new_summary))):
        raise ValueError("Expected short-window datasets and the current count prompt")

    base = read_rows(base_dir)
    new = read_rows(new_dir)
    base_ids, new_ids = episode_ids(base), episode_ids(new)
    if base_ids & new_ids:
        raise ValueError(f"Episode overlap between batches: {sorted(base_ids & new_ids)}")
    with results_path.open(encoding="utf-8") as stream:
        completed = {int(row["episode_raw_id"]) for row in map(json.loads, stream)
                     if row["status"] == "ok" and row["pipeline_id"] == PIPELINE_ID}
    if new_ids != completed:
        raise ValueError("New export and successful teacher results cover different episodes")

    source_images = new_dir / "images"
    for records in new.values():
        for manifest, row in records:
            if manifest["kind"] == "count_review":
                sampling = read_json(Path(manifest["request"]).with_name("sampling.json"))
                if sampling.get("prompt_version") != COUNT_PROMPT_VERSION:
                    raise ValueError(f"Unexpected count prompt: {manifest['request']}")
                manifest["count_prompt_version"] = COUNT_PROMPT_VERSION
            row["images"] = [str(output_dir / "images" / path.relative_to(source_images))
                             if path.is_relative_to(source_images) else str(path)
                             for path in map(Path, row["images"])]

    groups = {**base, **new}
    summary = {
        "pipeline_id": PIPELINE_ID,
        "exclusive_window_seconds": CAP_SECONDS,
        "count_prompt_version": COUNT_PROMPT_VERSION,
        "base_dataset": str(base_dir),
        "additional_teacher_results": str(results_path),
        "episodes": len(groups),
        "counts": {},
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        if source_images.is_dir():
            shutil.copytree(source_images, stage / "images")
        manifests = []
        for split in ("train", "val"):
            split_groups = {key: records for key, records in groups.items() if key[0] == split}
            records = [record for batch in split_groups.values() for record in batch]
            rows = [row for _, row in records]
            write_jsonl(stage / f"{split}.jsonl", rows)
            manifests.extend(manifest for manifest, _ in records)
            kinds = Counter(manifest["kind"] for manifest, _ in records)
            summary["counts"][split] = {
                "episodes": len(split_groups),
                "new_episodes": sum(key in new for key in split_groups),
                "windows": kinds["window"],
                "count_reviews": kinds["count_review"],
                "samples": len(rows),
            }
            if split == "train":
                summary["train_4gpu"] = write_four_gpu_train(stage, rows)
        write_jsonl(stage / "manifest.jsonl", manifests)
        (stage / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
        stage.rename(output_dir)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--new-dir", type=Path, required=True)
    parser.add_argument("--new-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    summary = merge(args.base_dir.resolve(), args.new_dir.resolve(), args.new_results.resolve(),
                    args.output_dir.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
