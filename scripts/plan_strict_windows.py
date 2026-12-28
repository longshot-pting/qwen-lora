"""Plan sub-L2 windows without inventing per-fragment teacher supervision."""
import argparse
import json
from pathlib import Path

from build_dataset import DEFAULT_TEACHER_REPO, read_json
from prepare_observed_only import DEFAULT_OUTPUT, load_catalog
from reexport_short_windows import read_rows, write_jsonl
from window_inputs import image_groups, split_window, teacher_modules

DEFAULT_CAP_SECONDS = 80


def fragment_l2(event, episode_end, *, cap_seconds=DEFAULT_CAP_SECONDS, padding=4, fps=30):
    start, end = event["start_s"], event["end_s"]
    ticks = round((end - start) * fps)
    for count in range(1, ticks + 1):
        cuts = [start + round(ticks * i / count) / fps for i in range(count + 1)]
        cuts[0], cuts[-1] = start, end
        windows = [{"part_index": i + 1, "core_start_s": a, "core_end_s": b,
                    "start_s": max(0, a - padding), "end_s": min(episode_end, b + padding)}
                   for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]
        if all(w["end_s"] - w["start_s"] < cap_seconds - 1e-8 for w in windows):
            return windows
    raise ValueError("Duration cap is too small for one annotation frame plus context")


def plan(dataset, output, teacher_repo, *, cap_seconds=DEFAULT_CAP_SECONDS):
    groups = read_rows(dataset)
    catalog = load_catalog(groups, teacher_modules(teacher_repo))
    plans = []
    base_window_counts = {"train": 0, "val": 0}
    for key, rows in groups.items():
        _, events, _, requests = catalog[key]
        for request in requests:
            base_window_counts[key[0]] += len(list(split_window(
                read_json(request.with_name("sampling.json")), events,
                max_core_l2=4, cap_seconds=cap_seconds)))
        for manifest, row in rows:
            if manifest["kind"] != "window" or not manifest["duration_limit_exception"]:
                continue
            index = manifest["core_l2_indexes"][0]
            event = events[index - 1]
            windows = fragment_l2(event, events[-1]["end_s"], cap_seconds=cap_seconds)
            if len(windows) == 1:
                continue
            request = Path(manifest["source_request"])
            sampling = read_json(request.with_name("sampling.json"))
            images = [request.parent / "first_views.jpg",
                      *(request.parent / f"sheet_{i:03d}.jpg" for i in range(1, sampling["sheet_count"] + 1)),
                      request.parent / "last_views.jpg"]
            for window in windows:
                window["images"] = len(list(image_groups({"images": images}, sampling, window))) + 2
                window["visual_token_budget"] = window["images"] * 512
            plans.append({"episode_raw_id": key[1], "split": key[0], "original_l2_index": index,
                          "original_core_start_s": event["start_s"], "original_core_end_s": event["end_s"],
                          "original_shown_seconds": manifest["end_s"] - manifest["start_s"], "parts": windows,
                          "teacher_observed_actions": json.loads(row["messages"][1]["content"])["observed_actions"],
                          "teacher_response": manifest["teacher_response"]})
    summary = {"exclusive_window_seconds": cap_seconds, "padding_seconds": 4, "max_core_l2": 4,
               "affected_l2": len(plans), "affected_episodes": len({p["episode_raw_id"] for p in plans}),
               "parts_total": sum(len(p["parts"]) for p in plans),
               "max_shown_seconds": max((w["end_s"] - w["start_s"] for p in plans for w in p["parts"]), default=0),
               "max_images": max((w["images"] for p in plans for w in p["parts"]), default=0),
               "base_window_counts_before_sub_l2_split": base_window_counts,
               "window_counts_after_sub_l2_split": {
                   split: count + sum(len(p["parts"]) - 1 for p in plans if p["split"] == split)
                   for split, count in base_window_counts.items()},
               "teacher_calls": 0, "training_targets_created": False,
               "longest_episode_plan": max(plans, key=lambda p: p["original_shown_seconds"]) if plans else None}
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "split_plan.jsonl", plans)
    (output / "split_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=Path("output/preflight_20261120_strict80s"))
    parser.add_argument("--cap-seconds", type=float, default=DEFAULT_CAP_SECONDS)
    parser.add_argument("--teacher-repo", type=Path, default=DEFAULT_TEACHER_REPO)
    args = parser.parse_args()
    if args.cap_seconds <= 8 + 1 / 30:
        parser.error("Duration cap must allow both context margins and at least one annotation frame")
    print(json.dumps(plan(args.dataset_dir, args.output_dir, args.teacher_repo,
                          cap_seconds=args.cap_seconds), ensure_ascii=False, indent=2))
