"""Build v3 SFT with strict 80s windows and visually reviewed sub-L2 annotations."""
import argparse
import copy
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from build_dataset import DEFAULT_TEACHER_REPO, read_json, teacher_answer
from experiment_protocol import TEMPLATE, bind_observed, parse_stage_one
from merge_datasets import write_four_gpu_train
from prepare_observed_only import DEFAULT_SOURCE, load_catalog, sha256
from reexport_short_windows import read_rows, write_jsonl
from strict_windows import CAP_SECONDS, MAX_CORE_L2, PROTOCOL, effective_timeline, strict_window_plans
from window_inputs import format_input, image_groups, render_images, teacher_modules, under_cap

DEFAULT_OUTPUT = Path("data/v3_80s_core4_observed_only_600episodes_per_action")
DEFAULT_REVIEWS = Path("output/reannotation_v3_80s_20261123")


def load_reviews(folder):
    reviews = {}
    for path in sorted(folder.glob("*.review.json")):
        value = read_json(path)
        key = int(value["episode_raw_id"]), value["original_l2_index"]
        if key in reviews:
            raise ValueError(f"Duplicate reviewed L2: {key}")
        for part in value["parts"]:
            if not Path(value["overview"]).is_file() or not Path(value["frame_manifest"]).is_file():
                raise ValueError(f"Missing original-video review evidence: {path}")
        reviews[key] = (value, path.resolve())
    if len(reviews) != 23 or sum(len(v[0]["parts"]) for v in reviews.values()) != 47:
        raise ValueError("Expected all 23 L2 / 47 visually reviewed fragments")
    return reviews


def remap_omission(answer, parents):
    omission = copy.deepcopy(answer["final_omission"])
    if omission is None:
        raise ValueError("Final source window has no omission judgment")
    omission.setdefault("unfinished_actions", copy.deepcopy(answer.get("unfinished_actions", [])))
    for action in omission["unfinished_actions"]:
        action["l2_index"] = parents[action["l2_index"]][-1]["index"]
    return omission


def answer_for_window(old_answer, window, units, parents, reviews, episode_id, requirements, final):
    labels, errors, actions = [], [], []
    locations = {r["action_id"]: [] for r in requirements}
    old_labels = {r["l2_index"]: r for r in old_answer["l2_labels"]}
    origins = []
    for index in window["core_l2_indexes"]:
        unit = units[index - 1]
        parent = unit["original_l2_index"]
        if unit["part_count"] > 1:
            reviewed, review_path = reviews[episode_id, parent]
            part = reviewed["parts"][unit["part_index"] - 1]
            if (abs(part["core_start_s"] - unit["start_s"]) > 1e-6
                    or abs(part["core_end_s"] - unit["end_s"]) > 1e-6):
                raise ValueError(f"Review boundaries differ from the production plan: {episode_id}, {unit}")
            label = copy.deepcopy(part["label"])
            unit_events = copy.deepcopy(part["error_events"])
            unit_actions = copy.deepcopy(part["observed_actions"])
            for action_id in part["count_action_ids"]:
                locations[action_id].append(index)
            origins.append(str(review_path))
        else:
            label = copy.deepcopy(old_labels[parent])
            label["sop"].pop("wrong_count", None)
            label["reasons"]["sop"].pop("wrong_count", None)
            unit_events = [copy.deepcopy(e) for e in old_answer["error_events"]
                           if int(e["anchor"].removeprefix("L2-")) == parent]
            unit_actions = [copy.deepcopy(a) for a in old_answer["observed_actions"] if a["l2_index"] == parent]
            for location in old_answer["count_locations"]:
                if parent in location["l2_indexes"]:
                    locations[location["action_id"]].append(index)
        label["l2_index"] = index
        labels.append(label)
        for action in unit_actions:
            action["l2_index"] = index
            actions.append(action)
        for event in unit_events:
            event["anchor"] = f"L2-{index:02d}"
            event["evidence_start_s"] = max(event["evidence_start_s"], window["start_s"])
            event["evidence_end_s"] = min(event["evidence_end_s"], window["end_s"])
            errors.append(event)
    answer = {"l2_labels": labels, "error_events": errors,
              "count_locations": [{"action_id": r["action_id"], "l2_indexes": locations[r["action_id"]]}
                                  for r in requirements],
              "observed_actions": sorted(actions, key=lambda a: a["time_s"]),
              "final_omission": remap_omission(old_answer, parents) if final else None}
    return answer, sorted(set(origins))


def export_episode(key, source_rows, info, reviews, stage, output, upstream):
    l2, head, sop, pipeline, schema = upstream
    episode, events, videos, requests = info
    units, parents = effective_timeline(events)
    plans, hashes = [], {}
    for request in requests:
        request = request.resolve()
        sampling = read_json(request.with_name("sampling.json"))
        answer = teacher_answer(request.with_name("response.json"))
        for path in (request.with_name("sampling.json"), request.with_name("response.json")):
            hashes[str(path)] = sha256(path)
        images = [request.parent / "first_views.jpg",
                  *(request.parent / f"sheet_{i:03d}.jpg" for i in range(1, sampling["sheet_count"] + 1)),
                  request.parent / "last_views.jpg"]
        if any(not p.is_file() for p in images):
            raise FileNotFoundError(request)
        row = {"images": list(map(str, images))}
        plans.extend((request, sampling, row, answer, w)
                     for w in strict_window_plans(sampling, events, units, parents))
    if [i for *_, w in plans for i in w["core_l2_indexes"]] != [u["index"] for u in units]:
        raise ValueError(f"Effective L2 coverage differs: {key}")
    reqs = pipeline.count_requirements(episode["sop"])
    count_ids = {r["action_id"] for r in reqs}
    template = pipeline.template_for(TEMPLATE.read_text(), reqs)
    history, records = [], []
    counts = Counter(episodes=1, original_l2=len(events), effective_l2=len(units), windows=len(plans))
    counts["reviewed_original_l2"] = sum(len(v) > 1 for v in parents.values())
    counts["reviewed_parts"] = sum(len(v) for v in parents.values() if len(v) > 1)
    for index, (request, sampling, row, old_answer, window) in enumerate(plans, 1):
        indexes = window["core_l2_indexes"]
        if not under_cap(window["start_s"], window["end_s"], CAP_SECONDS):
            raise ValueError(f"Strict duration cap exceeded: {key}, {window}")
        answer, origins = answer_for_window(old_answer, window, units, parents, reviews, key[1], reqs,
                                            index == len(plans))
        parse_stage_one(schema, answer, indexes, window["start_s"], window["end_s"], index == len(plans), count_ids,
                        window["core_start_s"], window["core_end_s"],
                        {i: (units[i - 1]["start_s"], units[i - 1]["end_s"]) for i in indexes})
        groups = list(image_groups(row, sampling, window))
        times = [t for _, stamps, _, _ in groups for t in stamps]
        prompt = l2.window_prompt(template, episode["sop"], units, {**window, "index": index}, times,
                                  include_descriptions=False, three_views=True)
        prompt = bind_observed(prompt, history)
        relative = Path("images") / str(key[1]) / f"{index:03d}"
        images = render_images(row, sampling, window, groups, relative, stage, output, videos, head, sop)
        record = {"messages": [{"role": "user", "content": format_input(prompt, groups)},
                               {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False,
                                                                          separators=(",", ":"))}],
                  "images": images}
        manifest = {"episode_raw_id": key[1], "split": key[0], "kind": "window", "window_index": index,
                    "core_l2_indexes": indexes, "core_l2_mapping": [units[i - 1] for i in indexes],
                    "original_core_l2_indexes": sorted({units[i - 1]["original_l2_index"] for i in indexes}),
                    "request": None, "source_request": str(request), "teacher_response": str(request.with_name("response.json")),
                    "source_window_index": sampling["window_index"], "protocol": PROTOCOL,
                    "annotation_source": "codex_original_video_review" if origins else "original_teacher",
                    "fragment_review_files": origins, "start_s": window["start_s"], "end_s": window["end_s"],
                    "duration_limit_exception": False}
        folder = stage / relative
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "sampling.json").write_text(json.dumps(
            {**window, "window_index": index, "window_count": len(plans), "protocol": PROTOCOL,
             "sample_times_s": times, "sheet_count": len(groups), "image_paths": images,
             "source_request": str(request), "core_l2_mapping": manifest["core_l2_mapping"]},
            ensure_ascii=False, indent=2) + "\n")
        records.append((manifest, record))
        history.extend({"window_index": index, **a} for a in answer["observed_actions"])
    for manifest, row in source_rows:
        if manifest["kind"] != "count_review":
            continue
        m = copy.deepcopy(manifest)
        m["original_l2_indexes"] = m["l2_indexes"]
        action_id = m["action_id"]
        indexes = []
        for parent in m["original_l2_indexes"]:
            for unit in parents[parent]:
                if unit["part_count"] == 1 or action_id in reviews[key[1], parent][0]["parts"][unit["part_index"] - 1]["count_action_ids"]:
                    indexes.append(unit["index"])
        if m["original_l2_indexes"] and not indexes:
            raise ValueError(f"A saved count review lost its action location: {key}, {action_id}")
        m["l2_indexes"] = indexes
        m["protocol"] = PROTOCOL
        records.append((m, copy.deepcopy(row)))
        counts["count_reviews"] += 1
    counts["samples"] = len(records)
    return records, counts, hashes, {"episode_raw_id": key[1], "split": key[0], "units": units}


def export(source, output, review_dir, teacher_repo, workers):
    upstream = teacher_modules(teacher_repo)
    groups = read_rows(source)
    if len(groups) != 600 or len({eid for _, eid in groups}) != 600:
        raise ValueError("Expected 600 isolated episodes")
    catalog, reviews = load_catalog(groups, upstream), load_reviews(review_dir)
    review_hashes = {str(path): sha256(path) for _, path in reviews.values()}
    source_hashes = {name: sha256(source / name) for name in ("train.jsonl", "val.jsonl", "manifest.jsonl")}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        records, stats = {"train": [], "val": []}, {"train": Counter(), "val": Counter()}
        teacher_hashes, mappings = {}, []
        def process(item):
            key, rows = item
            return key, export_episode(key, rows, catalog[key], reviews, stage, output, upstream)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n, (key, (rows, counts, hashes, mapping)) in enumerate(pool.map(process, groups.items()), 1):
                records[key[0]].extend(rows)
                stats[key[0]].update(counts)
                teacher_hashes.update(hashes)
                mappings.append(mapping)
                if n % 50 == 0:
                    print(f"Exported {n}/600 strict80s episodes", flush=True)
        for path, digest in {**teacher_hashes, **review_hashes}.items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Source changed during export: {path}")
        if any(sha256(source / name) != digest for name, digest in source_hashes.items()):
            raise ValueError("Previous teacher export changed")
        for split in records:
            write_jsonl(stage / f"{split}.jsonl", (r for _, r in records[split]))
        padding = write_four_gpu_train(stage, [r for _, r in records["train"]])
        write_jsonl(stage / "manifest.jsonl", (m for rs in records.values() for m, _ in rs))
        write_jsonl(stage / "l2_mapping.jsonl", mappings)
        write_jsonl(stage / "source_teacher_sha256.jsonl", ({"path": p, "sha256": h} for p, h in sorted(teacher_hashes.items())))
        write_jsonl(stage / "source_reviews_sha256.jsonl", ({"path": p, "sha256": h} for p, h in sorted(review_hashes.items())))
        write_jsonl(stage / "fragment_reviews.jsonl", (r for r, _ in reviews.values()))
        summary = {"experiment_version": "v3", "protocol": PROTOCOL, "episodes": 600,
                   "source_dataset": str(source), "review_dir": str(review_dir), "teacher_calls": 0,
                   "fragment_annotation_method": "Codex visual review of original-video HEAD and both wrist frames, with SOP and original teacher reference",
                   "exclusive_window_seconds": CAP_SECONDS, "max_core_l2": MAX_CORE_L2, "padding_seconds": 4,
                   "image_max_token_num": 512, "handoff": "cumulative_observed_actions_only",
                   "stage_one_wrong_count": "omitted_label_and_reason", "stage_two_wrong_count": "verdict_mapping",
                   "unreviewed_wrong_count": "not_applicable", "counts": stats, "train_4gpu": padding,
                   "source_dataset_sha256": source_hashes, "source_teacher_files_verified_unchanged": len(teacher_hashes),
                   "review_files_verified_unchanged": len(review_hashes), "single_l2_over_cap": 0,
                   "expected_optimizer_steps_per_epoch_4gpu_accum4": (padding["samples"] + 15) // 16}
        (stage / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        stage.rename(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEWS)
    parser.add_argument("--teacher-repo", type=Path, default=DEFAULT_TEACHER_REPO)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output_dir.exists() or args.workers < 1:
        parser.error("Output must be new and workers must be positive")
    print(json.dumps(export(args.source_dir.resolve(), args.output_dir.resolve(), args.review_dir.resolve(),
                            args.teacher_repo, args.workers), ensure_ascii=False, indent=2))
