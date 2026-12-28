"""Predict a prepared v3 episode with the shortened Astra main-window and count inputs."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--adapter", type=Path)
    selected, _ = bootstrap.parse_known_args()
    if selected.adapter:
        adapter = selected.adapter.resolve()
        for parent in (adapter, *adapter.parents):
            archive = parent / "qwen_prompt_sources"
            if (parent / "prompt_contract.json").is_file() and archive.is_dir():
                sys.path.insert(0, str(archive))
                break

from build_dataset import DEFAULT_BENCH, DEFAULT_TEACHER_REPO, PIPELINE_ID, read_json
from count_sampling import count_fps_limit
from evaluate import load_engine, parse_json_answer
import experiment_protocol as experiment
import strict_windows as strict_inputs
import qwen_protocol as shared
import qwen_prompt_builders as qwen_prompts
import qwen_recovery
import qwen_fine_schema
SUBTASK_PROTOCOL = shared.PROTOCOL
from window_inputs import (MAX_CORE_L2, PADDING_SECONDS, TEMPLATE_NAME, bind_handoff,
                           image_groups, render_images, request_content, split_window,
                           teacher_modules, under_cap, window_parts)


class InvalidPrediction(ValueError):
    """A model answer cannot be used by the episode pipeline."""


def validate_prediction(validator, value, *args, **kwargs):
    try:
        return validator(value, *args, **kwargs)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        raise InvalidPrediction(str(error)) from error


def uses_strict_windows(episode_dir, protocol, window_protocol="auto"):
    if protocol == strict_inputs.PROTOCOL:
        return True
    if protocol != SUBTASK_PROTOCOL or window_protocol == "native120":
        return False
    if window_protocol == "strict80":
        return True
    return True


def episode_count_requirements(pipeline, sop, legacy_counts):
    if legacy_counts and hasattr(pipeline, "COUNT_REVIEW_REVISION"):
        return pipeline.legacy_count_requirements(sop)
    return pipeline.count_requirements(sop)


def prepare_episode_inputs(episode_dir, episode, events, videos, template, work, upstream, *, protocol=None,
                           window_protocol="auto", legacy_counts=False):
    l2, head, sop, pipeline, _ = upstream
    if protocol == SUBTASK_PROTOCOL:
        pipeline = qwen_prompts
    strict = uses_strict_windows(episode_dir, protocol, window_protocol)
    units, parents = strict_inputs.effective_timeline(events) if strict else (events, None)
    window_dirs = sorted((episode_dir / "windows").glob("[0-9][0-9][0-9]"))
    expected = l2.windows_for(events, context_seconds=PADDING_SECONDS, core_events=MAX_CORE_L2)
    source_pipeline = read_json(window_dirs[0] / "sampling.json")["pipeline_id"] if window_dirs else PIPELINE_ID
    native_subtasks = source_pipeline == shared.PIPELINE_ID or source_pipeline.startswith(shared.PIPELINE_ID + "_")
    if native_subtasks:
        limits = {"cap_seconds": float("inf")} if source_pipeline.endswith("_no_window_cap") else {}
        expected = shared.plan_windows(events, **limits)
    if len(window_dirs) != len(expected):
        raise ValueError(f"Incomplete v3 preparation in {episode_dir}")
    if protocol in (experiment.PROTOCOL, strict_inputs.PROTOCOL):
        template = experiment.TEMPLATE.read_text(encoding="utf-8")
    elif protocol == SUBTASK_PROTOCOL:
        template = shared.TEMPLATE.read_text(encoding="utf-8")
    populated = pipeline.template_for(template, episode_count_requirements(pipeline, episode["sop"], legacy_counts))
    index = 0
    for directory, original_plan in zip(window_dirs, expected, strict=True):
        original = read_json(directory / "sampling.json")
        if (int(original["episode_raw_id"]) != int(episode["episode_raw_id"])
                or original["pipeline_id"] != (source_pipeline if native_subtasks else PIPELINE_ID)
                or original["window_index"] != original_plan["index"]
                or original["window_count"] != len(expected)
                or original["camera"] != list(sop.CAMERAS) or original["sample_fps"] != l2.SAMPLE_FPS
                or any(original[key] != value for key, value in original_plan.items() if key != "index")):
            raise ValueError(f"Prepared sampling does not match the v3 benchmark metadata: {directory}")
        paths = [directory / "first_views.jpg",
                 *(directory / f"sheet_{i:03d}.jpg" for i in range(1, original["sheet_count"] + 1)),
                 directory / "last_views.jpg"]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        row = {"images": [str(path.resolve()) for path in paths]}
        options = ({"max_core_l2": experiment.MAX_CORE_L2, "cap_seconds": experiment.CAP_SECONDS}
                   if protocol == experiment.PROTOCOL else {})
        plans = (strict_inputs.strict_window_plans(original, events, units, parents) if strict else
                 split_window(original, events, **options))
        for window in plans:
            index += 1
            groups = list(image_groups(row, original, window))
            if not groups:
                raise ValueError(f"No teacher sampling points retained for window {index}")
            times = [t for _, stamps, _, _ in groups for t in stamps]
            prompt_builder = qwen_prompts.window_prompt if protocol == SUBTASK_PROTOCOL else l2.window_prompt
            prompt = prompt_builder(populated, episode["sop"], units, {**window, "index": index},
                                      times, include_descriptions=False, three_views=True)
            images = row["images"]
            if window is not original:
                images = render_images(row, original, window, groups, Path(f"{index:03d}"), work,
                                       work, videos, head, sop)
            yield {**window, "index": index}, window_parts(prompt, groups), images


def response_envelope(prediction):
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(prediction, ensure_ascii=False)}]}}]}


def review_counts(requirements, locations, events, inputs, sop_text, videos, work, infer, upstream,
                  on_prediction=None, *, reviewed=None, protocol=None, first_pass=None, legacy_counts=False,
                  count_preparer=None):
    _, _, sop, pipeline, _ = upstream
    if protocol == SUBTASK_PROTOCOL:
        pipeline = qwen_prompts
    current = protocol == SUBTASK_PROTOCOL and hasattr(pipeline, "COUNT_REVIEW_REVISION")
    observations = current and not legacy_counts
    candidate_indexes = None
    if observations:
        if first_pass is None:
            raise ValueError("Count localization needs the validated main-window results")
        candidate_indexes, blocked = pipeline.count_location_candidates(requirements, locations, *first_pass)
        if on_prediction:
            for item in requirements:
                aid = item["action_id"]
                if aid in blocked:
                    on_prediction("count", aid, dict(action_id=aid, verdict="uncertain", observed_count=None,
                        evidence="The main-window evidence ruled out this count location."))
        requirements = [item for item in requirements if item["action_id"] not in blocked]
    missing = [item for item in requirements if not locations[item["action_id"]]
               and (candidate_indexes is None or item["action_id"] in candidate_indexes)]
    if missing:
        recovered = {item["action_id"]: set() for item in missing}
        for window, parts, images in inputs:
            options = {"protocol": protocol} if protocol == SUBTASK_PROTOCOL else {}
            selected = missing
            if candidate_indexes is not None:
                core = set(window["core_l2_indexes"])
                candidates = {aid: indexes & core for aid, indexes in candidate_indexes.items()}
                selected = [item for item in missing if candidates[item["action_id"]]]
                if not selected:
                    continue
                options["candidate_indexes"] = candidates
                sampled = {"contents": [{"parts": parts}], "generationConfig": {"temperature": 0}}
                request = pipeline.recovery_request(sop_text, selected, events, window, sampled, **options)
            elif protocol == SUBTASK_PROTOCOL:
                request, images = qwen_recovery.prepare_request(
                    sop_text, missing, events, window, images, videos,
                    work / "recovery" / f"{window['index']:03d}", sop)
            else:
                sampled = {"contents": [{"parts": parts}], "generationConfig": {"temperature": 0}}
                # The current upstream builder requires an explicit candidate domain.
                options["candidate_indexes"] = {
                    item["action_id"]: set(window["core_l2_indexes"]) for item in selected}
                request = pipeline.recovery_request(sop_text, missing, events, window, sampled, **options)
            found = validate_prediction(pipeline.parse_recovery_response,
                response_envelope(infer(request_content(request["contents"][0]["parts"]), images)),
                selected, window["core_l2_indexes"], **options)
            for action, indexes in found.items():
                recovered[action].update(indexes)
        locations.update({action: sorted(indexes) for action, indexes in recovered.items()})

    review, results = pipeline.review_windows(requirements, locations, events,
                                              min(sop.duration(videos[camera]) for camera in sop.CAMERAS))
    if on_prediction:
        for action_id, result in results.items():
            on_prediction("count", action_id, result)
    longest = max((window["end_s"] - window["start_s"] for window in review), default=0)
    legacy_fps = (qwen_prompts.DEFAULT_FINE_FPS if protocol == SUBTASK_PROTOCOL else sop.DEFAULT_FINE_FPS) if longest <= 60 else 1
    by_id = {item["action_id"]: item for item in requirements}
    for window in review:
        action_id = window["action_id"]
        selected = [by_id[action_id]]
        count_dir = work / "count_review" / action_id
        fps = legacy_fps
        sheet_prefix = f"sheet_{action_id}"
        if observations:
            fps = count_fps_limit(window["end_s"] - window["start_s"])
            window = {**window, "sample_fps": fps}
            sheet_prefix += "_001"
        try:
            prepare_count = qwen_prompts.prepare_count_review if protocol == SUBTASK_PROTOCOL else sop.prepare_count_review
            if count_preparer is not None:
                prepare_count = count_preparer
            request, sampling = prepare_count(
                videos, selected, [window], count_dir, fps=fps, max_request_bytes=18 * 1024 * 1024,
                cycle_units=True, motion_proxy_inference=True,
                **({"protocol": None if current and legacy_counts else protocol, "video_backend": sop}
                   if protocol == SUBTASK_PROTOCOL else {}))
        except ValueError as error:
            if not str(error).startswith("Count review request is "):
                raise
            results[action_id] = {"action_id": action_id, "verdict": "uncertain", "observed_count": None,
                                  "evidence": str(error)}
            if on_prediction:
                on_prediction("count", action_id, results[action_id])
            continue
        sheets = sampling["windows"][0]["sheet_count"]
        images = [str(count_dir / f"{sheet_prefix}_{i:03d}.jpg") for i in range(1, sheets + 1)]
        if count_preparer is not None:
            images = sampling['video_descriptors']
        prediction = infer(request_content(request["contents"][0]["parts"]), images)
        count_parser = qwen_prompts.parse_count_review if protocol == SUBTASK_PROTOCOL else sop.parse_count_review
        parse_options = {"observations": True} if observations else {}
        results.update(validate_prediction(count_parser, response_envelope(prediction), selected, **parse_options))
        if reviewed is not None:
            reviewed.add(action_id)
        if on_prediction:
            on_prediction("count", action_id, results[action_id])
    return results


def write_result(path, result):
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        pending.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending.replace(path)


def predict_episode(episode_dir, episode, events, videos, template, output, infer, upstream,
                    *, work_dir=None, on_prediction=None, protocol=None, window_protocol="auto",
                    prepared_inputs=None, legacy_counts=False, count_preparer=None):
    if protocol not in (None, experiment.PROTOCOL, strict_inputs.PROTOCOL, SUBTASK_PROTOCOL):
        raise ValueError(f"Unsupported experiment protocol: {protocol}")
    observed_only = protocol in (experiment.PROTOCOL, strict_inputs.PROTOCOL)
    subtasks = protocol == SUBTASK_PROTOCOL
    strict = uses_strict_windows(episode_dir, protocol, window_protocol)
    source_events = events
    if strict:
        events, _ = strict_inputs.effective_timeline(source_events)
    _, _, _, pipeline, schema = upstream
    if subtasks:
        pipeline, schema = qwen_prompts, qwen_fine_schema
    requirements = episode_count_requirements(pipeline, episode["sop"], legacy_counts)
    count_ids = {item["action_id"] for item in requirements}
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {"episode_raw_id": int(episode["episode_raw_id"]), "windows": [], "l2_labels": []}
    if strict:
        result.update(protocol=protocol, l2_mapping=events)
    previous_action = None
    actions_so_far = []
    if work_dir is not None:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
    context = TemporaryDirectory(prefix="qwen-v3-") if work_dir is None else nullcontext(work_dir)
    with context as tmp:
        work = Path(tmp)
        options = {"protocol": protocol} if observed_only or subtasks else {}
        if subtasks:
            options["window_protocol"] = window_protocol
            if legacy_counts:
                options["legacy_counts"] = True
        # Evaluation may supply the exact held-out frames and unbound prompts.
        # History binding, validation, localization and count review stay here.
        inputs = (list(prepared_inputs) if prepared_inputs is not None else
                  list(prepare_episode_inputs(episode_dir, episode, source_events, videos, template, work, upstream, **options)))
        for window, parts, images in inputs:
            index = window["index"]
            indexes = window["core_l2_indexes"]
            prompt = (experiment.bind_observed(parts[0]["text"], actions_so_far) if observed_only else
                      bind_handoff(parts[0]["text"], previous_action, actions_so_far))
            validator = ((lambda value, *args: experiment.parse_stage_one(schema, value, *args))
                         if observed_only else schema.parse_window)
            if subtasks:
                validator = shared.parse_window
            prediction = validate_prediction(validator,
                infer(request_content([{"text": prompt}, *parts[1:]]), images), indexes,
                window["start_s"], window["end_s"], index == len(inputs), count_ids,
                window["core_start_s"], window["core_end_s"],
                {i: (events[i - 1]["start_s"], events[i - 1]["end_s"]) for i in indexes})
            previous_action = prediction.get("last_action") if not subtasks else None
            actions_so_far.extend({"window_index": index, **action} for action in prediction["observed_actions"])
            result["windows"].append({"window_index": index, "core_l2_indexes": indexes,
                                      "start_s": window["start_s"], "end_s": window["end_s"],
                                      "duration_limit_exception": not under_cap(window["start_s"], window["end_s"],
                                          strict_inputs.CAP_SECONDS if strict else experiment.CAP_SECONDS if observed_only else 120),
                                      "prediction": prediction})
            result["l2_labels"].extend(prediction["l2_labels"])
            write_result(output, result)
            if on_prediction:
                on_prediction("window", index, prediction)
            print(f"Window {index}/{len(inputs)} complete", flush=True)

        labels, errors, locations = pipeline.aggregate_windows(result["windows"], requirements)
        labels = copy.deepcopy(labels)
        omission = result["windows"][-1]["prediction"]["final_omission"]
        schema.apply_final_unfinished(labels, errors, omission, events)
        reviewed = set()
        review_options = {"reviewed": reviewed} if observed_only else {}
        if count_preparer is not None:
            review_options['count_preparer'] = count_preparer
        if subtasks:
            review_options.update(reviewed=reviewed, protocol=protocol)
            if legacy_counts:
                review_options["legacy_counts"] = True
            elif hasattr(pipeline, "COUNT_REVIEW_REVISION"):
                review_options["first_pass"] = (labels, errors, omission, actions_so_far)
        counts = (review_counts(requirements, locations, events, inputs, episode["sop"], videos, work,
                                infer, upstream, on_prediction, **review_options) if requirements else {})
        if observed_only or subtasks:
            experiment.apply_reviewed_counts(schema, labels, errors, requirements, locations, counts, events, reviewed)
            result.update(protocol=protocol, count_reviewed_action_ids=sorted(reviewed))
        else:
            schema.apply_count_review(labels, errors, requirements, locations, counts, events)
        verdicts = schema.summarize(labels, errors, omission)
        if (observed_only or subtasks) and counts:
            # Unreviewed L2s are not_applicable, while an unresolved required
            # count still makes the episode's SOP judgment uncertain.
            verdicts["sop_execution_correctness"]["overall"] = pipeline.combined_verdict(
                verdicts["sop_execution_correctness"]["overall"],
                *(item["verdict"] for item in counts.values()))
        verdicts["end_to_end"] = {"overall": pipeline.combined_verdict(
            *(item["overall"] for item in verdicts.values()))}
        result.update(l2_labels=labels, error_events=errors, count_locations=locations,
                      count_review=list(counts.values()), final_omission=omission, prediction=verdicts)
        if subtasks:
            result["prompt_contract"] = shared.contract()
            if not legacy_counts and hasattr(pipeline, "COUNT_REVIEW_REVISION"):
                result["count_review_revision"] = pipeline.COUNT_REVIEW_REVISION
            else:
                result["recovery_contract"] = qwen_recovery.contract()
        if strict:
            result["original_l2_labels"] = strict_inputs.merge_parent_labels(labels, events)
        write_result(output, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", type=Path, required=True,
                        help="episodes/<id> directory created by v3 prepare")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_BENCH.parent,
                        help="Directory with bench_selected.json, neutral_l2_annotations.json and video_manifest.jsonl")
    parser.add_argument("--teacher-repo", type=Path, default=DEFAULT_TEACHER_REPO)
    parser.add_argument("--adapter", type=Path, help="LoRA checkpoint; omit to use the base model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--protocol", choices=("legacy_v3", experiment.PROTOCOL, strict_inputs.PROTOCOL, SUBTASK_PROTOCOL), default=SUBTASK_PROTOCOL)
    parser.add_argument("--window-protocol", choices=("auto", "strict80", "native120"), default="auto",
                        help="Shared prompt: auto uses strict80 for legacy preparations and native120 for new Astra inputs")
    parser.add_argument("--image-max-token-num", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    args = parser.parse_args()
    upstream = teacher_modules(args.teacher_repo)
    if args.adapter and args.protocol == SUBTASK_PROTOCOL:
        contract_path = next((p / "prompt_contract.json" for p in
                              (args.adapter, *args.adapter.parents)
                              if (p / "prompt_contract.json").is_file()), None)
        if contract_path is None or read_json(contract_path) != shared.contract():
            parser.error("Adapter has no matching shared prompt contract; use its original protocol or a matching checkpoint")
    l2, _, sop, _, _ = upstream
    episodes = [item for item in read_json(args.data_dir / "bench_selected.json")
                if str(item["episode_raw_id"]) == args.episode_dir.name]
    if len(episodes) != 1:
        parser.error(f"Expected episode {args.episode_dir.name} in {args.data_dir / 'bench_selected.json'}")
    episode = episodes[0]
    events = l2.load_boundaries(args.data_dir / "neutral_l2_annotations.json", episodes)[episode["annotation_collect_id"]]
    videos = sop.load_manifest(args.data_dir / "video_manifest.jsonl", None)[int(episode["episode_raw_id"])]
    template = (shared.TEMPLATE if args.protocol == SUBTASK_PROTOCOL else
                args.teacher_repo / "bench" / TEMPLATE_NAME).read_text(encoding="utf-8")
    os.environ["IMAGE_MAX_TOKEN_NUM"] = str(args.image_max_token_num or
                                          (256 if args.protocol == "legacy_v3" else 512))

    from swift.infer_engine import InferRequest, RequestConfig

    engine = load_engine(args.model, args.adapter)
    config = RequestConfig(max_tokens=args.max_new_tokens, temperature=0)

    def infer(content, images):
        request = InferRequest(messages=[{"role": "user", "content": content}], images=images)
        raw = engine.infer([request], request_config=config)[0].choices[0].message.content
        return validate_prediction(parse_json_answer, raw)

    predict_episode(args.episode_dir, episode, events, videos, template, args.output, infer, upstream,
                    protocol=None if args.protocol == "legacy_v3" else args.protocol,
                    window_protocol=args.window_protocol)


if __name__ == "__main__":
    main()
