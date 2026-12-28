"""Export each count action as a separate SFT sample using the saved frames and labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from build_dataset import DEFAULT_BENCH, DEFAULT_TEACHER_REPO, read_json
from merge_datasets import COUNT_PROMPT_VERSION, write_four_gpu_train
from reexport_short_windows import read_rows, write_jsonl
from window_inputs import teacher_modules


DEFAULT_SOURCE = Path("data/v3_120s_motion_proxy_600episodes")
DEFAULT_OUTPUT = DEFAULT_SOURCE.with_name(f"{DEFAULT_SOURCE.name}_per_action")
BATCH2_BENCH = DEFAULT_BENCH.parent.with_name("fine_label_500_20261021_batch2") / "bench_selected.json"


def split_review(manifest, row, requirements, sop):
    request = Path(manifest.get("source_request") or manifest["request"]).resolve()
    sampling = read_json(request.with_name("sampling.json"))
    windows = sampling["windows"]
    ids = {window["action_id"] for window in windows}
    counts = json.loads(row["messages"][1]["content"])["counts"]
    answers = {answer["action_id"]: answer for answer in counts}
    selected = {item["action_id"]: item for item in requirements if item["action_id"] in ids}
    if not ids or len(ids) != len(windows) or len(ids) != len(counts) or ids != answers.keys() or ids != selected.keys():
        raise ValueError(f"Inconsistent count action IDs for {request}")
    original_prompt = sop.count_review_prompt(list(selected.values()), windows, cycle_units=True,
                                              motion_proxy_inference=True)
    content = row["messages"][0]["content"]
    if not content.startswith(original_prompt):
        raise ValueError(f"Count prompt differs from the saved sampling metadata for {request}")
    captions = content[len(original_prompt):].split("<image>")
    if (captions[-1] or len(captions) - 1 != len(row["images"])
            or sum(window["sheet_count"] for window in windows) != len(row["images"])):
        raise ValueError(f"Inconsistent image counts for {request}")

    offset = 0
    for window in windows:
        action_id = window["action_id"]
        end = offset + window["sheet_count"]
        action_captions = captions[offset:end]
        if any(not caption.startswith(f"{action_id}, sheet {i}: ")
               for i, caption in enumerate(action_captions, 1)):
            raise ValueError(f"Incorrect image group for {action_id} in {request}")
        prompt = sop.count_review_prompt([selected[action_id]], [window], cycle_units=True,
                                        motion_proxy_inference=True)
        yield (
            {**manifest, "request": None, "source_request": str(request), "action_id": action_id,
             "l2_indexes": window["l2_indexes"], "start_s": window["start_s"], "end_s": window["end_s"],
             "sample_fps": window["fps"]},
            {"messages": [{"role": "user", "content": prompt + "<image>".join([*action_captions, ""])},
                          {"role": "assistant", "content": json.dumps({"counts": [answers[action_id]]},
                                                                      ensure_ascii=False)}],
             "images": row["images"][offset:end]},
        )
        offset = end


def export(source, destination, benches, teacher_repo):
    _, _, sop, pipeline, _ = teacher_modules(teacher_repo)
    bench = {int(row["episode_raw_id"]): row["sop"] for path in benches for row in read_json(path)}
    summary = read_json(source / "summary.json")
    if summary.get("count_prompt_version") != COUNT_PROMPT_VERSION:
        raise ValueError(f"Expected {COUNT_PROMPT_VERSION} count prompts in {source}")
    summary.update(source_dataset=str(source), count_review_granularity="action")
    records = {"train": [], "val": []}
    for (split, episode_id), source_records in read_rows(source).items():
        for manifest, row in source_records:
            if manifest["kind"] == "count_review":
                requirements = pipeline.count_requirements(bench[episode_id])
                records[split].extend(split_review(manifest, row, requirements, sop))
            else:
                records[split].append((manifest, row))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        for split, entries in records.items():
            rows = [row for _, row in entries]
            write_jsonl(stage / f"{split}.jsonl", rows)
            review_sizes = [len(row["images"]) for manifest, row in entries if manifest["kind"] == "count_review"]
            stats = summary["counts"][split]
            stats.update(source_count_reviews=stats["count_reviews"], count_reviews=len(review_sizes),
                         max_count_review_images=max(review_sizes, default=0), samples=len(rows))
            if split == "train":
                summary["train_4gpu"] = write_four_gpu_train(stage, rows)
        write_jsonl(stage / "manifest.jsonl", (manifest for entries in records.values() for manifest, _ in entries))
        (stage / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bench", type=Path, action="append", help="Bench metadata, repeat for each source batch")
    parser.add_argument("--teacher-repo", type=Path, default=DEFAULT_TEACHER_REPO)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    summary = export(args.source_dir.resolve(), args.output_dir.resolve(), args.bench or (DEFAULT_BENCH, BATCH2_BENCH),
                     args.teacher_repo)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
