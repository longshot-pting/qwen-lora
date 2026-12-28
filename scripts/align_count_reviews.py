"""Use the current Astra v3 count prompt and saved refresh results with the short windows."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from build_dataset import DEFAULT_BENCH, DEFAULT_SOURCE, DEFAULT_TEACHER_REPO, PIPELINE_ID, read_json
from reexport_short_windows import write_jsonl
from window_inputs import CAP_SECONDS, teacher_modules


DEFAULT_OUTPUT = Path("data/v3_120s_motion_proxy")


def align_count(manifest, row, result, requirements, sop):
    request = Path(manifest["request"])
    sampling = read_json(request.with_name("sampling.json"))
    action_ids = {window["action_id"] for window in sampling["windows"]}
    selected = [item for item in requirements if item["action_id"] in action_ids]
    if {item["action_id"] for item in selected} != action_ids:
        raise ValueError(f"Count requirements differ for {request}")
    old_prompt = sop.count_review_prompt(selected, sampling["windows"], cycle_units=True)
    prompt = sop.count_review_prompt(selected, sampling["windows"], cycle_units=True,
                                    motion_proxy_inference=True)
    content = row["messages"][0]["content"]
    if not content.startswith(old_prompt) or request.with_name("prompt.txt").read_text() != old_prompt:
        raise ValueError(f"Unexpected original count prompt in {request}")

    reference = json.loads(row["messages"][-1]["content"])["counts"]
    latest = {item["action_id"]: item for item in result["count_review"]}
    refresh = result.get("count_review_refresh")
    uncertain = {item["action_id"] for item in reference if item["verdict"] == "uncertain"}
    if {item["action_id"] for item in reference} != action_ids or not action_ids <= latest.keys():
        raise ValueError(f"Count references differ for {request}")
    if refresh:
        response = Path(refresh["response_path"])
        if (refresh["prompt_version"] != "motion_proxy_v1"
                or refresh["original_request_sha256"] != sampling["request_sha256"]
                or set(refresh["baseline_uncertain_action_ids"]) != uncertain
                or response.with_name("prompt.txt").read_text() != prompt):
            raise ValueError(f"Astra refresh differs from its source request: {response}")
    elif uncertain or any(latest[item["action_id"]] != item for item in reference):
        raise ValueError(f"Missing refresh for uncertain or changed count: {request}")

    counts = [latest[item["action_id"]] for item in reference]
    messages = [{**row["messages"][0], "content": prompt + content[len(old_prompt):]},
                {**row["messages"][-1], "content": json.dumps({"counts": counts}, ensure_ascii=False)}]
    updated = {**manifest, "request": None, "source_request": str(request),
               "count_prompt_version": "motion_proxy_v1"}
    if refresh:
        updated["teacher_refresh_response"] = str(response)
    return updated, {**row, "messages": messages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/v3_120s"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    parser.add_argument("--teacher-repo", type=Path, default=DEFAULT_TEACHER_REPO)
    parser.add_argument("--refresh-results", type=Path,
                        default=DEFAULT_SOURCE / "count_motion_proxy_refresh/results.jsonl")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")

    _, _, sop, pipeline, _ = teacher_modules(args.teacher_repo)
    bench = {int(row["episode_raw_id"]): row for row in read_json(args.bench)}
    results = sop.load_latest_results(args.refresh_results)
    if set(results) != set(bench) or any(
        (row["status"], row["model"], row["pipeline_id"]) != ("ok", "gpt-6-astra", PIPELINE_ID)
        for row in results.values()
    ):
        raise ValueError("Expected a complete Astra v3 snapshot for the source benchmark")

    summary = read_json(args.source_dir / "summary.json")
    if summary.get("exclusive_window_seconds") != CAP_SECONDS:
        raise ValueError("Expected the v3 dataset with 120-second windows")
    output_manifest = []
    counts = {}
    with (args.source_dir / "manifest.jsonl").open(encoding="utf-8") as source:
        manifests = list(map(json.loads, source))
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        for split in ("train", "val"):
            stats = Counter()
            output_rows = []
            split_manifest = (item for item in manifests if item["split"] == split)
            with (args.source_dir / f"{split}.jsonl").open(encoding="utf-8") as source:
                for manifest, row in zip(split_manifest, map(json.loads, source), strict=True):
                    if manifest["kind"] == "count_review":
                        episode_id = manifest["episode_raw_id"]
                        requirements = pipeline.count_requirements(bench[episode_id]["sop"])
                        manifest, row = align_count(manifest, row, results[episode_id], requirements, sop)
                        stats["refreshed" if "teacher_refresh_response" in manifest else "inherited"] += 1
                    else:
                        stats["main_windows"] += 1
                    output_manifest.append(manifest)
                    output_rows.append(row)
            write_jsonl(stage / f"{split}.jsonl", output_rows)
            counts[split] = stats
        write_jsonl(stage / "manifest.jsonl", output_manifest)
        summary.update(source_dir=str(args.source_dir.resolve()),
                       count_prompt_version="motion_proxy_v1", count_alignment=counts,
                       teacher_refresh_results=str(args.refresh_results.resolve()))
        (stage / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        stage.rename(args.output_dir)
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
