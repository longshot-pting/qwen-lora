"""Read-only reuse of 600 teacher episodes for the core4/60s SFT experiment."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from build_dataset import DEFAULT_TEACHER_REPO, read_json, teacher_answer
from experiment_protocol import (CAP_SECONDS, IMAGE_MAX_TOKEN_NUM, MAX_CORE_L2, PROTOCOL,
                                 TEMPLATE, bind_observed, parse_stage_one, stage_one_answer)
from merge_datasets import write_four_gpu_train
from reexport_short_windows import read_rows, reassign_answer, write_jsonl
from window_inputs import (PADDING_SECONDS, format_input, image_groups, render_images,
                           split_window, teacher_modules, under_cap)

DEFAULT_SOURCE = Path("data/v3_120s_motion_proxy_600episodes_per_action")
DEFAULT_OUTPUT = Path("data/v3_60s_core4_observed_only_600episodes_per_action")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_catalog(groups, upstream):
    l2, _, sop, _, _ = upstream
    cache, catalog = {}, {}
    for key, rows in groups.items():
        requests = sorted({Path(m.get("source_request") or m["request"])
                           for m, _ in rows if m["kind"] == "window"})
        roots = {next(p for p in req.parents if (p / "neutral_l2_annotations.json").is_file()
                      and (p / "video_manifest.jsonl").is_file()) for req in requests}
        if len(roots) != 1:
            raise ValueError(f"Ambiguous metadata for {key}")
        root = roots.pop()
        if root not in cache:
            bench = read_json(root / "bench_selected.json")
            cache[root] = ({int(b["episode_raw_id"]): b for b in bench},
                           l2.load_boundaries(root / "neutral_l2_annotations.json", bench),
                           sop.load_manifest(root / "video_manifest.jsonl", None))
        bench, boundaries, videos = cache[root]
        ep = bench[key[1]]
        catalog[key] = (ep, boundaries[ep["annotation_collect_id"]], videos[key[1]], requests)
    return catalog


def export_episode(key, rows, info, stage, destination, upstream):
    l2, head, views, pipeline, schema = upstream
    ep, events, videos, requests = info
    plans, fingerprints = [], {}
    for request in requests:
        original = read_json(request.with_name("sampling.json"))
        response = request.with_name("response.json")
        answer = teacher_answer(response)
        if [r["l2_index"] for r in answer["l2_labels"]] != original["core_l2_indexes"]:
            raise ValueError(f"Teacher label/sampling mismatch: {request}")
        for path in (response, request.with_name("sampling.json")):
            fingerprints[str(path)] = sha256(path)
        images = [request.parent / "first_views.jpg",
                  *(request.parent / f"sheet_{i:03d}.jpg" for i in range(1, original["sheet_count"] + 1)),
                  request.parent / "last_views.jpg"]
        if any(not p.is_file() for p in images):
            raise FileNotFoundError(f"Missing teacher images: {request}")
        row = {"images": list(map(str, images))}
        for window in split_window(original, events, max_core_l2=MAX_CORE_L2, cap_seconds=CAP_SECONDS):
            plans.append((request, original, row, answer, window))
    if [i for *_, w in plans for i in w["core_l2_indexes"]] != [e["index"] for e in events]:
        raise ValueError(f"Incomplete/duplicate L2 coverage for {key}")
    requirements = pipeline.count_requirements(ep["sop"])
    count_ids = {r["action_id"] for r in requirements}
    template = pipeline.template_for(TEMPLATE.read_text(), requirements)
    history, records, exceptions = [], [], []
    stats = Counter(episodes=1, original_windows=len(requests), windows=len(plans))
    for index, (request, original, row, old_answer, window) in enumerate(plans, 1):
        indexes = window["core_l2_indexes"]
        final = index == len(plans)
        answer, _ = reassign_answer(copy.deepcopy(old_answer), indexes,
                                   indexes[-1] == original["core_l2_indexes"][-1], final)
        answer = stage_one_answer(answer)
        # Reused teacher evidence can cross a newly introduced window boundary.
        # Keep its original wording and intersect its time range with shown video.
        for event in answer["error_events"]:
            before = (event["evidence_start_s"], event["evidence_end_s"])
            event["evidence_start_s"] = max(before[0], window["start_s"])
            event["evidence_end_s"] = min(before[1], window["end_s"])
            stats["clipped_event_ranges"] += before != (event["evidence_start_s"], event["evidence_end_s"])
        parse_stage_one(schema, answer, indexes, window["start_s"], window["end_s"], final, count_ids,
                        window["core_start_s"], window["core_end_s"],
                        {i: (events[i - 1]["start_s"], events[i - 1]["end_s"]) for i in indexes})
        groups = list(image_groups(row, original, window))
        if not groups:
            raise ValueError(f"No teacher sample points: {key}, window {index}")
        times = [t for _, stamps, _, _ in groups for t in stamps]
        prompt = l2.window_prompt(template, ep["sop"], events, {**window, "index": index},
                                  times, include_descriptions=False, three_views=True)
        prompt = bind_observed(prompt, history)
        images = row["images"]
        relative = Path("images") / str(key[1]) / f"{index:03d}"
        if window is not original and stage is not None:
            images = render_images(row, original, window, groups, relative, stage, destination, videos, head, views)
        if stage is None:
            images = ["plan-only"] * (len(groups) + 2)
        record = {"messages": [{"role": "user", "content": format_input(prompt, groups)},
                               {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False,
                                                                          separators=(",", ":"))}],
                  "images": images}
        manifest = {"episode_raw_id": key[1], "split": key[0], "kind": "window",
                    "window_index": index, "core_l2_indexes": indexes, "request": None,
                    "source_request": str(request), "teacher_response": str(request.with_name("response.json")),
                    "source_window_index": original["window_index"], "protocol": PROTOCOL,
                    "start_s": window["start_s"], "end_s": window["end_s"],
                    "duration_limit_exception": not under_cap(window["start_s"], window["end_s"], CAP_SECONDS)}
        if manifest["duration_limit_exception"]:
            exceptions.append(manifest)
            stats["single_l2_over_cap"] += 1
        if stage is not None:
            folder = stage / relative
            folder.mkdir(parents=True, exist_ok=True)
            sampling = {**window, "window_index": index, "window_count": len(plans),
                        "protocol": PROTOCOL, "sample_times_s": times, "sheet_count": len(groups),
                        "image_paths": images, "source_request": str(request)}
            (folder / "sampling.json").write_text(json.dumps(sampling, ensure_ascii=False, indent=2) + "\n")
        records.append((manifest, record))
        history.extend({"window_index": index, **a} for a in answer["observed_actions"])
    for manifest, row in rows:
        if manifest["kind"] == "count_review":
            # Preserve the exact single-action teacher target, prompt and images.
            records.append((copy.deepcopy(manifest), copy.deepcopy(row)))
            stats["count_reviews"] += 1
    stats["samples"] = len(records)
    return records, stats, exceptions, fingerprints


def prepare(source, output, teacher_repo, workers=6, plan_only=False):
    upstream = teacher_modules(teacher_repo)
    groups = read_rows(source)
    ids = [eid for _, eid in groups]
    if len(ids) != 600 or len(set(ids)) != 600:
        raise ValueError("Expected exactly 600 isolated train/validation episodes")
    catalog = load_catalog(groups, upstream)

    def run(stage):
        splits = {"train": [], "val": []}
        stats = {"train": Counter(), "val": Counter()}
        exceptions, fingerprints = [], {}
        def process(item):
            key, rows = item
            return key, export_episode(key, rows, catalog[key], stage, output, upstream)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n, (key, (records, counts, flags, hashes)) in enumerate(pool.map(process, groups.items()), 1):
                splits[key[0]].extend(records)
                stats[key[0]].update(counts)
                exceptions.extend(flags)
                fingerprints.update(hashes)
                if n % 50 == 0:
                    print(f"Prepared {n}/600 episodes", flush=True)
        for path, digest in fingerprints.items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Teacher source changed during export: {path}")
        report = {"protocol": PROTOCOL, "source_dataset": str(source), "episodes": 600,
                  "max_core_l2": MAX_CORE_L2, "exclusive_window_seconds": CAP_SECONDS,
                  "padding_seconds": PADDING_SECONDS, "image_max_token_num": IMAGE_MAX_TOKEN_NUM,
                  "handoff": "cumulative_teacher_observed_actions_only", "teacher_calls": 0,
                  "stage_one_wrong_count": "omitted_label_and_reason",
                  "stage_two_wrong_count": "verdict pass/fail/uncertain -> 0/1/unknown at last located L2",
                  "unreviewed_wrong_count": "not_applicable", "counts": stats,
                  "source_teacher_files_verified_unchanged": len(fingerprints)}
        if stage is not None:
            lengths = []
            for split, records in splits.items():
                write_jsonl(stage / f"{split}.jsonl", (r for _, r in records))
                for line, (m, r) in enumerate(records, 1):
                    if r["messages"][0]["content"].count("<image>") != len(r["images"]):
                        raise ValueError(f"Image placeholder mismatch: {m}")
                    if any(not Path(p).is_file() for p in r["images"] if not Path(p).is_relative_to(output)):
                        raise FileNotFoundError(f"Missing image: {m}")
                    lengths.append({"split": split, "line": line, "episode_raw_id": m["episode_raw_id"],
                                    "kind": m["kind"], "images": len(r["images"]),
                                    "visual_token_budget": len(r["images"]) * IMAGE_MAX_TOKEN_NUM,
                                    "text_characters": sum(len(x["content"]) for x in r["messages"])})
            report["train_4gpu"] = write_four_gpu_train(stage, [r for _, r in splits["train"]])
            write_jsonl(stage / "manifest.jsonl", (m for records in splits.values() for m, _ in records))
            write_jsonl(stage / "duration_exceptions.jsonl", exceptions)
            write_jsonl(stage / "source_teacher_sha256.jsonl",
                        ({"path": p, "sha256": h} for p, h in sorted(fingerprints.items())))
            report["source_dataset_sha256"] = {name: sha256(source / name)
                                               for name in ("train.jsonl", "val.jsonl", "manifest.jsonl")}
            lengths.sort(key=lambda x: (x["visual_token_budget"], x["text_characters"]), reverse=True)
            write_jsonl(stage / "input_sizes.jsonl", lengths)
            # Include all over-cap windows plus the longest text and largest count
            # requests in a separate forward/backward smoke-test dataset.
            selected = []
            for split in splits:
                selected.extend([x for x in lengths if x["split"] == split][:8])
                selected.extend([x for x in lengths if x["split"] == split and x["kind"] == "count_review"][:4])
                selected.extend(sorted((x for x in lengths if x["split"] == split),
                                       key=lambda x: x["text_characters"], reverse=True)[:4])
            selected.extend(x for x in lengths if x["kind"] == "window" and
                            splits[x["split"]][x["line"] - 1][0]["duration_limit_exception"])
            unique = {(x["split"], x["line"]): x for x in selected}
            probe = [splits[x["split"]][x["line"] - 1][1] for x in unique.values()]
            write_jsonl(stage / "memory_probe.jsonl", probe)
            write_jsonl(stage / "memory_probe_4gpu.jsonl", probe + [probe[0]] * (-len(probe) % 4))
            write_jsonl(stage / "memory_probe_manifest.jsonl", unique.values())
            report["memory_probe_samples"] = len(probe)
            report["max_images"] = lengths[0]["images"]
            report["max_visual_token_budget"] = lengths[0]["visual_token_budget"]
            report["expected_optimizer_steps_per_epoch_4gpu_accum4"] = (report["train_4gpu"]["samples"] + 15) // 16
            (stage / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return report
    if plan_only:
        return run(None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        report = run(stage)
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--teacher-repo", type=Path, default=DEFAULT_TEACHER_REPO)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.output_dir.exists() and not args.plan_only:
        parser.error("Workers must be positive and output directory must be new")
    print(json.dumps(prepare(args.source_dir.resolve(), args.output_dir.resolve(), args.teacher_repo,
                             args.workers, args.plan_only), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
