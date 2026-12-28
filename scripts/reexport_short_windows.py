"""Rebuild v3 SFT windows with a duration cap, reusing the teacher annotations."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from build_dataset import DEFAULT_BENCH, DEFAULT_TEACHER_REPO, read_json
from window_inputs import (CAP_SECONDS, MAX_CORE_L2, PADDING_SECONDS, TEMPLATE_NAME, bind_handoff,
                           format_input, image_groups, render_images, split_window, teacher_modules, under_cap)


def read_rows(source_dir):
    episodes = defaultdict(list)
    for split in ("train", "val"):
        manifests = (m for m in map(json.loads, (source_dir / "manifest.jsonl").open())
                     if m["split"] == split)
        with (source_dir / f"{split}.jsonl").open() as dataset:
            for manifest, row in zip(manifests, map(json.loads, dataset), strict=True):
                episodes[split, manifest["episode_raw_id"]].append((manifest, row))
    return episodes


def reassign_answer(old, indexes, same_end, final):
    if same_end and [r["l2_index"] for r in old["l2_labels"]] == indexes:
        return old, False
    actions = [a for a in old["observed_actions"] if a["l2_index"] in indexes]
    missing_handoff = False
    if final:
        last_action = None
    elif same_end:
        last_action = old["last_action"]
    elif actions:
        action = actions[-1]
        last_action = f'{action["time_s"]:.2f}s: {action["action"]} (status: {action["status"]})'
    else:
        last_action = "The teacher did not report an observed action for this core."
        missing_handoff = True
    answer = {
        "l2_labels": [r for r in old["l2_labels"] if r["l2_index"] in indexes],
        "error_events": [e for e in old["error_events"] if int(e["anchor"].removeprefix("L2-")) in indexes],
        "count_locations": [{**r, "l2_indexes": [i for i in r["l2_indexes"] if i in indexes]}
                            for r in old["count_locations"]],
        "last_action": last_action,
        "observed_actions": actions,
        "final_omission": old["final_omission"] if final else None,
    }
    if final and "unfinished_actions" in old:
        answer["unfinished_actions"] = old["unfinished_actions"]
    return answer, missing_handoff


def export_episode(key, rows, bench_row, events, videos, template, stage, destination, upstream):
    l2, head, views, benchmark, schema = upstream
    episode_id = key[1]
    original_windows = [(m, r, read_json(Path(m["request"]).with_name("sampling.json")))
                        for m, r in rows if m["kind"] == "window"]
    plans = [(m, r, old, window) for m, r, old in original_windows for window in split_window(old, events)]
    count_rows = [(m, r) for m, r in rows if m["kind"] == "count_review"]
    counts = Counter(original_windows=len(original_windows), windows=len(plans), count_reviews=len(count_rows))
    counts["single_l2_over_cap"] = sum(not under_cap(w["start_s"], w["end_s"]) for _, _, _, w in plans)
    if all(old is w for _, _, old, w in plans):
        return rows, counts, []
    counts["episodes_rewindowed"] = 1
    counts["original_windows_split"] = sum(
        len(s["core_l2_indexes"]) > 1 and not under_cap(s["start_s"], s["end_s"])
        for _, _, s in original_windows)
    requirements = benchmark.count_requirements(bench_row["sop"])
    count_ids = {r["action_id"] for r in requirements}
    populated = benchmark.template_for(template, requirements)
    history = []
    previous_action = None
    issues = []
    result = []
    for index, (manifest, row, old, window) in enumerate(plans, 1):
        indexes = window["core_l2_indexes"]
        final = index == len(plans)
        same_end = indexes[-1] == old["core_l2_indexes"][-1]
        answer, missing = reassign_answer(json.loads(row["messages"][1]["content"]), indexes, same_end, final)
        where = {"episode_raw_id": episode_id, "split": key[0], "window_index": index,
                 "source_window_index": old["window_index"], "core_l2_indexes": indexes}
        if missing:
            issues.append({**where, "reason": "No prior teacher action available for the new handoff"})
        try:
            schema.parse_window(answer, indexes, window["start_s"], window["end_s"], final, count_ids,
                                window["core_start_s"], window["core_end_s"],
                                {i: (events[i - 1]["start_s"], events[i - 1]["end_s"]) for i in indexes})
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc
        groups = list(image_groups(row, old, window))
        if not groups:
            raise ValueError(f"{where}: no teacher frames in proposed window")
        times = [t for _, stamps, _, _ in groups for t in stamps]
        prompt = l2.window_prompt(populated, bench_row["sop"], events, {**window, "index": index},
                                  times, include_descriptions=False, three_views=True)
        prompt = bind_handoff(prompt, previous_action, history)
        content = format_input(prompt, groups)
        images = row["images"]
        if old is not window:
            counts["split_windows_exported"] += 1
            if stage is not None:
                relative = Path("images") / str(episode_id) / f"{index:03d}"
                images = render_images(row, old, window, groups, relative, stage, destination, videos, head, views)
        record = {"messages": [{"role": "user", "content": content},
                               {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False,
                                                                          separators=(",", ":"))}],
                  "images": images}
        new_manifest = {**manifest, **where, "request": None, "source_request": manifest["request"],
                        "start_s": window["start_s"], "end_s": window["end_s"],
                        "duration_limit_exception": not under_cap(window["start_s"], window["end_s"])}
        result.append((new_manifest, record))
        previous_action = answer["last_action"]
        history.extend({"window_index": index, **a} for a in answer["observed_actions"])
    return result + count_rows, counts, issues


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/v3"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/v3_120s"))
    parser.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    parser.add_argument("--teacher-repo", type=Path, default=DEFAULT_TEACHER_REPO)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--plan-only", action="store_true", help="Check the new windows and teacher answers without writing")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output_dir.resolve()
    if output.exists() and not args.plan_only:
        parser.error(f"Output directory exists: {output}")

    upstream = teacher_modules(args.teacher_repo)
    l2_windows, _, sop_correctness_benchmark, _, _ = upstream
    bench_rows = read_json(args.bench)
    bench = {int(row["episode_raw_id"]): row for row in bench_rows}
    events = l2_windows.load_boundaries(args.bench.with_name("neutral_l2_annotations.json"), bench_rows)
    videos = sop_correctness_benchmark.load_manifest(args.bench.with_name("video_manifest.jsonl"), None)
    template = (args.teacher_repo / "bench" / TEMPLATE_NAME).read_text(encoding="utf-8")
    episodes = read_rows(args.source_dir)

    def run(stage):
        splits = defaultdict(list)
        counts = defaultdict(Counter)
        issues = []

        def process(item):
            key, rows = item
            episode = bench[key[1]]
            exported = export_episode(key, rows, episode, events[episode["annotation_collect_id"]],
                                      videos[key[1]], template, stage, output, upstream)
            return key[0], *exported

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for n, (split, rows, stats, flags) in enumerate(pool.map(process, episodes.items()), 1):
                splits[split].extend(rows)
                counts[split].update(stats)
                counts[split]["episodes"] += 1
                issues.extend(flags)
                if stage is not None and n % 50 == 0:
                    print(f"Exported {n}/{len(episodes)} episodes", flush=True)
        report = {"source_dir": str(args.source_dir.resolve()), "exclusive_window_seconds": CAP_SECONDS,
                  "padding_seconds": PADDING_SECONDS, "max_core_l2": MAX_CORE_L2,
                  "allow_over_cap_for_single_l2": True, "teacher_calls": 0,
                  "handoff_fallbacks": len(issues), "counts": counts}
        if stage is not None:
            for split, records in splits.items():
                write_jsonl(stage / f"{split}.jsonl", (r for _, r in records))
            write_jsonl(stage / "manifest.jsonl", (m for records in splits.values() for m, _ in records))
            write_jsonl(stage / "review.jsonl", issues)
            (stage / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

    if args.plan_only:
        run(None)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
            stage = Path(temp) / "dataset"
            stage.mkdir()
            run(stage)
            stage.rename(output)


if __name__ == "__main__":
    main()
