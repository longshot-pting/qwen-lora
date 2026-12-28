"""Compare saved base/SFT generations with teacher semantics, without a GPU.

All reference decisions enter the denominator, including invalid generations.
Text reasons are exported for human semantic review, never scored by string match.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from evaluate import parse_json_answer, score_count, score_window, scoring_window


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def decisions(answer):
    answer = scoring_window(answer)
    result = {}
    if "l2_labels" in answer:
        for row in answer["l2_labels"]:
            for dimension in ("object", "sop"):
                for label, value in row[dimension].items():
                    result[(f'{dimension}.{label}', row["l2_index"])] = value
        omission = answer.get("final_omission")
        if isinstance(omission, dict):
            result[("final_omission", "final")] = omission["label"]
    else:
        for row in answer["counts"]:
            number = row["observed_count"]
            if type(number) is float and number.is_integer():
                number = int(number)
            result[("count.observed_count", row["action_id"])] = number
            if "verdict" in row:
                result[("count.verdict", row["action_id"])] = row["verdict"]
    return result


def value_key(value):
    # Keep unknown, not_applicable, null, and integer values distinct.
    return json.dumps(value, ensure_ascii=False)


def load_predictions(path, references, sample_hashes=None):
    rows = read_jsonl(path)
    predictions = {}
    for row in rows:
        index = row["row"]
        if type(index) is not int or not 1 <= index <= len(references) or index in predictions:
            raise ValueError(f"{path}: duplicate or out-of-range row {index}")
        reference = references[index - 1]
        if sample_hashes is not None and row.get("sample_sha256") != sample_hashes[index - 1]:
            raise ValueError(f"{path}: row {index} has no matching input fingerprint")
        try:
            if row.get("pipeline_error"):
                raise ValueError(row["pipeline_error"])
            answer = parse_json_answer(row["raw"])
            # Validate L2/action alignment before accepting any label decisions.
            if "l2_labels" in reference or "subtask_checks" in reference:
                score_window(reference, answer, Counter())
            else:
                uses_verdict = any("verdict" in count for count in reference["counts"])
                if uses_verdict and any("verdict" not in count for count in answer["counts"]):
                    judged = row.get("prediction")
                    if not isinstance(judged, dict) or set(judged) != {"counts"}:
                        raise ValueError("Count verdict lacks a matching recorded observation")
                    recorded = [{k: v for k, v in count.items() if k != "verdict"} for count in judged["counts"]]
                    if answer != {"counts": recorded}:
                        raise ValueError("Count verdict lacks a matching recorded observation")
                    answer = judged
                score_count(reference, answer, Counter())
                for count in answer["counts"]:
                    n = count["observed_count"]
                    if uses_verdict:
                        verdict = count["verdict"]
                        if verdict not in ("pass", "fail", "uncertain") or (verdict == "uncertain") != (n is None):
                            raise ValueError("Invalid count verdict")
                    if n is not None and (type(n) not in (int, float) or n < 0
                                          or type(n) is float and not math.isfinite(n)):
                        raise ValueError("Invalid observed count")
            omission = answer.get("final_omission")
            if omission is not None and (
                not isinstance(omission, dict)
                or type(omission.get("label")) not in (int, str)
                or omission["label"] not in (0, 1, "unknown")
            ):
                raise ValueError("Invalid final omission")
            predictions[index] = {"answer": answer, "decisions": decisions(answer), "raw": row["raw"]}
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            predictions[index] = {"error": str(exc), "decisions": {}, "raw": row.get("raw")}
        for key in ("input_messages", "input_images", "protocol", "source_kind", "finish_reason"):
            if key in row:
                predictions[index][key] = row[key]
    return predictions


def summarize(references, predictions, *, decision_fn=decisions):
    matrices = defaultdict(Counter)
    truth_counts = defaultdict(Counter)
    all_correct = 0
    for index, reference in enumerate(references, 1):
        expected = decision_fn(reference)
        actual = predictions.get(index, {}).get("decisions", {})
        matches = []
        for key, truth in expected.items():
            metric, _ = key
            t = value_key(truth)
            p = value_key(actual[key]) if key in actual else "INVALID"
            matrices[metric][t, p] += 1
            truth_counts[metric][t] += 1
            matches.append(t == p)
        all_correct += bool(matches) and all(matches)
    report = {
        "expected_requests": len(references), "saved_records": len(predictions),
        "completed_requests": sum(p.get("finish_reason") != "not_run_dependency_failure" for p in predictions.values()),
        "not_run_dependency_failure_requests": sum(p.get("finish_reason") == "not_run_dependency_failure" for p in predictions.values()),
        "pipeline_count_results": sum(p.get("source_kind") == "pipeline_count_result" for p in predictions.values()),
        "valid_requests": sum("answer" in p for p in predictions.values()),
        "all_decisions_exact_rate": all_correct / len(references),
        "metrics": {},
    }
    for metric, matrix in sorted(matrices.items()):
        total = sum(matrix.values())
        support = truth_counts[metric]
        f1s = []
        per_class = {}
        for label, n in support.items():
            tp = matrix[label, label]
            predicted = sum(v for (t, p), v in matrix.items() if p == label)
            precision = tp / predicted if predicted else 0.0
            recall = tp / n
            f1 = 2 * tp / (n + predicted)
            f1s.append(f1)
            per_class[label] = {"support": n, "precision": precision, "recall": recall, "f1": f1}
        result = {
            "total": total, "accuracy": sum(v for (t, p), v in matrix.items() if t == p) / total,
            "invalid_or_missing": sum(v for (t, p), v in matrix.items() if p == "INVALID"),
            "majority_accuracy": max(support.values()) / total,
            "macro_f1": sum(f1s) / len(f1s), "per_class": per_class,
            "confusion": [{"teacher": t, "prediction": p, "count": v} for (t, p), v in sorted(matrix.items())],
        }
        positive = value_key("fail") if metric == "count.verdict" else "1"
        if metric != "count.observed_count":
            result["error_positive"] = per_class.get(positive, {"support": 0, "precision": None, "recall": None, "f1": None})
        report["metrics"][metric] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", default="Teacher previous-window handoff; fixed images and prompts; all reference decisions in denominator.")
    args = parser.parse_args()
    samples = read_jsonl(args.dataset)
    references = [json.loads(s["messages"][-1]["content"]) for s in samples]
    sample_hashes = [hashlib.sha256(line.encode()).hexdigest() for line in args.dataset.read_text().splitlines(keepends=True) if line.strip()]
    baseline = load_predictions(args.baseline, references, sample_hashes)
    checkpoint = load_predictions(args.checkpoint, references, sample_hashes)
    report = {
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "reference": "Exported Astra teacher answers; agreement is not human ground-truth accuracy.",
        "protocol": args.protocol,
        "reason_semantics": "Review reasons/evidence and video manually in semantic_review.jsonl; no automatic text-equivalence score.",
        "baseline": summarize(references, baseline), "checkpoint": summarize(references, checkpoint),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (args.output_dir / "comparison.csv").open("w") as sink:
        writer = csv.writer(sink)
        writer.writerow(["metric", "n", "majority_accuracy", "base_accuracy", "sft_accuracy", "accuracy_delta", "base_macro_f1", "sft_macro_f1", "positive_n", "base_positive_recall", "sft_positive_recall"])
        for metric, b in report["baseline"]["metrics"].items():
            s = report["checkpoint"]["metrics"][metric]
            bp, sp = b.get("error_positive", {}), s.get("error_positive", {})
            writer.writerow([metric, b["total"], b["majority_accuracy"], b["accuracy"], s["accuracy"], s["accuracy"] - b["accuracy"], b["macro_f1"], s["macro_f1"], bp.get("support"), bp.get("recall"), sp.get("recall")])
    with (args.output_dir / "semantic_review.jsonl").open("w") as sink:
        for index, (sample, reference) in enumerate(zip(samples, references), 1):
            expected = decisions(reference)
            b, s = baseline.get(index, {}), checkpoint.get(index, {})
            changes = []
            for key, truth in expected.items():
                bp, sp = b.get("decisions", {}).get(key, "INVALID"), s.get("decisions", {}).get(key, "INVALID")
                if value_key(bp) != value_key(truth) or value_key(sp) != value_key(truth):
                    changes.append({"metric": key[0], "anchor": key[1], "teacher": truth, "baseline": bp, "checkpoint": sp})
            # Keep all samples: matching labels can still have unsupported reasons.
            case = {"row": index, "differences": changes, "images": sample["images"],
                    "prompt": sample["messages"][:-1], "teacher": reference,
                    "baseline": b.get("answer", b.get("raw")), "checkpoint": s.get("answer", s.get("raw")),
                    "review_fields": {"error_type_and_action": None, "visual_evidence_and_time": None,
                                      "reason_supported_by_video": None, "teacher_disputed": None}}
            for name, prediction in (("baseline", b), ("checkpoint", s)):
                if "input_messages" in prediction:
                    case[f"{name}_input"] = {"messages": prediction["input_messages"],
                                             "images": prediction.get("input_images", []),
                                             "protocol": prediction.get("protocol"),
                                             "source_kind": prediction.get("source_kind"),
                                             "error": prediction.get("error"),
                                             "finish_reason": prediction.get("finish_reason")}
            if "baseline_input" in case or "checkpoint_input" in case:
                case["reference_input_note"] = ("Top-level prompt/images are the teacher reference input. "
                                                "Use baseline_input/checkpoint_input for each model's actual inputs.")
            sink.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("baseline", "checkpoint")}, ensure_ascii=False, indent=2))
    print(f"Comparison saved to {args.output_dir}")


if __name__ == "__main__":
    main()
