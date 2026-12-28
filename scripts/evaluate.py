"""Run teacher-conditioned validation examples and score structured labels.

Window prompts in exported data include the teacher's previous-window handoff.
Use the same samples to compare the base model and a LoRA checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path


LABEL_VALUES = (0, 1, "unknown", "not_applicable")


def progress(message: str) -> None:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[{timestamp}] {message}", flush=True)


@contextmanager
def inference_heartbeat(label: str, interval: float = 30):
    """Report a pending inference call, without implying token-level progress."""
    stopped = threading.Event()
    started = time.monotonic()

    def heartbeat():
        while not stopped.wait(interval):
            progress(f"{label}: inference pending, elapsed={time.monotonic() - started:.1f}s")

    worker = threading.Thread(target=heartbeat, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stopped.set()
        worker.join()


def load_engine(model_id: str, adapter: Path | None, *, torch_dtype=None,
                max_length=None, template_type=None, add_non_thinking_prefix=True,
                vision_chunk_patches=None, native_video=False):
    from swift import get_model_processor, get_template
    from swift.infer_engine import TransformersEngine

    if native_video:
        if not vision_chunk_patches:
            raise ValueError('Native video requires bounded ViT encoding')
        os.environ['QWEN35_VISION_CHUNK_PATCHES'] = str(vision_chunk_patches)
        import qwen35_native_template  # same descriptor/absolute-time loader as SFT
        import qwen35_native_chunks  # HF generation needs the video feature hook

    model_options = {}
    if torch_dtype is not None:
        if isinstance(torch_dtype, str):
            import torch
            torch_dtype = getattr(torch, torch_dtype)
        model_options['torch_dtype'] = torch_dtype
    model, processor = get_model_processor(model_id, **model_options)
    if vision_chunk_patches is not None:
        from qwen35_eval_vision import install
        install(model, vision_chunk_patches)
    if adapter is not None:
        from peft import PeftModel
        from qwen35_merger_inference import uses_full_merger, prepare_base, install as install_merger
        full_merger = uses_full_merger(adapter)
        if full_merger:
            prepare_base(model)
        model = PeftModel.from_pretrained(model, str(adapter))
        if full_merger:
            install_merger(model)
    template_options = {'enable_thinking': False, 'add_non_thinking_prefix': add_non_thinking_prefix}
    if max_length is not None:
        template_options.update(max_length=max_length, truncation_strategy='raise')
    if template_type is not None:
        template_options['template_type'] = template_type
    engine = TransformersEngine(model, template=get_template(processor, **template_options))
    if max_length is not None:
        # Bound prompt plus generated tokens, not just the encoded input.
        engine.max_model_len = max_length
    return engine


def parse_json_answer(text: str) -> dict:
    text = re.sub(r"^<think>.*?</think>\s*", "", text.strip(), flags=re.S)
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, flags=re.S | re.I)
    value = json.loads(fenced.group(1) if fenced else text)
    if not isinstance(value, dict):
        raise ValueError("Model answer is not a JSON object")
    return value


def scoring_window(value: dict) -> dict:
    """Normalize shared checks for metrics without adding a count target."""
    if "subtask_checks" not in value:
        return value
    import qwen_protocol as shared
    indexes = [row["subtask_index"] for row in value["subtask_checks"]]
    parsed = shared.parse_window(value, indexes, 0, float("inf"), value["final_omission"] is not None,
                                 {row["action_id"] for row in value["count_locations"]})
    for row in parsed["l2_labels"]:
        row["sop"].pop("wrong_count")
        row["reasons"]["sop"].pop("wrong_count")
    return parsed


def score_window(reference: dict, prediction: dict, scores: Counter) -> None:
    if "subtask_checks" in reference:
        if "subtask_checks" not in prediction:
            raise ValueError("Expected subtask_checks wire response")
        reference, prediction = scoring_window(reference), scoring_window(prediction)
    predicted_labels = prediction["l2_labels"]
    actual = {x["l2_index"]: x for x in predicted_labels}
    expected = {x["l2_index"]: x for x in reference["l2_labels"]}
    if (len(predicted_labels) != len(expected) or actual.keys() != expected.keys()
            or any(type(index) is not int for index in actual)):
        indexes = [row["l2_index"] for row in predicted_labels]
        raise ValueError(f"Core L2 indexes differ: expected {list(expected)}, got {indexes}")
    for index in expected:
        for dimension in ("object", "sop"):
            if actual[index][dimension].keys() != expected[index][dimension].keys():
                raise ValueError(f"L2 {index} {dimension} labels differ")
            for label, truth in expected[index][dimension].items():
                observed = actual[index][dimension][label]
                key = f"{dimension}.{label}"
                if type(observed) not in (int, str) or observed not in LABEL_VALUES:
                    raise ValueError(f"Invalid value for L2 {index} {key}: {observed!r}")
                scores[f"{key}.total"] += 1
                scores[f"{key}.correct"] += observed == truth
                scores[f"{key}.reference_positive"] += truth == 1
                scores[f"{key}.predicted_positive"] += observed == 1
                scores[f"{key}.true_positive"] += observed == truth == 1
                if observed == 1:
                    reason = actual[index]["reasons"][dimension][label]
                    scores[f"{key}.positive_reason_total"] += 1
                    scores[f"{key}.positive_reason_present"] += isinstance(reason, str) and bool(reason.strip())
    scores["windows.total"] += 1
    scores["windows.exact_labels"] += all(
        actual[i][d] == expected[i][d] for i in expected for d in ("object", "sop"))


def score_count(reference: dict, prediction: dict, scores: Counter) -> None:
    actual = {x["action_id"]: x for x in prediction["counts"]}
    expected = {x["action_id"]: x for x in reference["counts"]}
    if len(prediction["counts"]) != len(expected) or actual.keys() != expected.keys():
        raise ValueError("Count action IDs differ")
    for action in expected:
        scores["count.total"] += 1
        if "verdict" in expected[action]:
            scores["count.verdict_samples"] += 1
            scores["count.verdict_correct"] += actual[action]["verdict"] == expected[action]["verdict"]
        elif set(actual[action]) != {"action_id", "observed_count", "evidence"}:
            raise ValueError("Expected count observations with evidence")
        scores["count.observed_count_correct"] += actual[action]["observed_count"] == expected[action]["observed_count"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, help="LoRA checkpoint; omit to evaluate the base model")
    parser.add_argument("--dataset", type=Path,
                        default=Path("data/subtask_checks_v2_80s_core4_600episodes_per_action/val.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("output/validation_predictions.jsonl"))
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--image-max-token-num", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N samples")
    parser.add_argument("--rows-file", type=Path,
                        help="JSON list of 1-based global dataset row numbers for this worker")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    os.environ["IMAGE_MAX_TOKEN_NUM"] = str(args.image_max_token_num)

    from swift.infer_engine import InferRequest, RequestConfig

    with args.dataset.open(encoding="utf-8") as source:
        total = sum(1 for _ in source)
    if args.limit is not None:
        total = min(total, args.limit)
    selected = None
    if args.rows_file:
        row_ids = json.loads(args.rows_file.read_text())
        if (not isinstance(row_ids, list) or any(type(i) is not int or not 1 <= i <= total for i in row_ids)
                or len(set(row_ids)) != len(row_ids)):
            parser.error("--rows-file must contain unique valid global row numbers")
        selected = set(row_ids)
    progress(f"Starting evaluation: model={args.model}, adapter={args.adapter}, "
             f"samples={len(selected) if selected is not None else total}, output={args.output}")
    load_started = time.monotonic()
    progress("Loading inference engine")
    engine = load_engine(args.model, args.adapter)
    progress(f"Inference engine ready, load_elapsed={time.monotonic() - load_started:.1f}s")
    config = RequestConfig(max_tokens=args.max_new_tokens, temperature=0)
    scores = Counter()
    dataset_sha256 = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.dataset.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as sink:
        for row_number, line in enumerate(islice(source, args.limit), 1):
            if selected is not None and row_number not in selected:
                continue
            sample = json.loads(line)
            reference = json.loads(sample["messages"][-1]["content"])
            request = InferRequest(messages=sample["messages"][:-1], images=sample["images"])
            label = f"Sample {row_number}/{total}"
            task = "window" if "l2_labels" in reference or "subtask_checks" in reference else "count"
            started = time.monotonic()
            progress(f"{label}: start, task={task}, images={len(sample['images'])}")
            with inference_heartbeat(label):
                choice = engine.infer([request], request_config=config)[0].choices[0]
            response = choice.message.content
            output = {"row": row_number, "raw": response, "finish_reason": choice.finish_reason,
                      "sample_sha256": hashlib.sha256(line.encode()).hexdigest()}
            sample_scores = Counter()
            try:
                prediction = parse_json_answer(response)
                output["prediction"] = prediction
                scores["parsed_json"] += 1
                if "l2_labels" in reference or "subtask_checks" in reference:
                    score_window(reference, prediction, sample_scores)
                else:
                    score_count(reference, prediction, sample_scores)
                output["valid"] = True
                scores.update(sample_scores)
                scores["valid_json"] += 1
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                output["valid"] = False
                output["error"] = str(exc)
            scores["samples"] += 1
            sink.write(json.dumps(output, ensure_ascii=False) + "\n")
            sink.flush()
            progress(f"{label}: saved, elapsed={time.monotonic() - started:.1f}s, "
                     f"finish_reason={choice.finish_reason}, chars={len(response)}, valid={output['valid']}")
    report = {"model": args.model, "adapter": str(args.adapter) if args.adapter else None,
              "dataset": str(args.dataset), "image_max_token_num": args.image_max_token_num,
              "dataset_sha256": dataset_sha256,
              "rows_file": str(args.rows_file) if args.rows_file else None,
              "max_new_tokens": args.max_new_tokens, "parsed_json": scores["parsed_json"],
              "valid_json": scores["valid_json"], **scores}
    if scores["samples"]:
        report["parsed_json.rate"] = scores["parsed_json"] / scores["samples"]
        report["valid_json.rate"] = scores["valid_json"] / scores["samples"]
    for key, total in scores.items():
        if key.endswith(".total") and key not in {"windows.total", "count.total"}:
            base = key.removesuffix(".total")
            report[f"{base}.accuracy"] = scores[f"{base}.correct"] / total
            if scores[f"{base}.predicted_positive"]:
                report[f"{base}.positive_precision"] = (
                    scores[f"{base}.true_positive"] / scores[f"{base}.predicted_positive"])
            if scores[f"{base}.reference_positive"]:
                report[f"{base}.positive_recall"] = (
                    scores[f"{base}.true_positive"] / scores[f"{base}.reference_positive"])
    if scores["windows.total"]:
        report["windows.accuracy"] = scores["windows.exact_labels"] / scores["windows.total"]
    if scores["count.total"]:
        report["count.observed_count_accuracy"] = scores["count.observed_count_correct"] / scores["count.total"]
    if scores["count.verdict_samples"]:
        report["count.accuracy"] = scores["count.verdict_correct"] / scores["count.verdict_samples"]
    report_path = args.output.with_suffix(".summary.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    progress(f"Evaluation complete: predictions={args.output}, summary={report_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
