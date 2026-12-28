"""Audit the new export and estimate sequence budgets without a GPU or model load."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from build_dataset import read_json
from prepare_observed_only import DEFAULT_OUTPUT, sha256
from reexport_short_windows import read_rows, write_jsonl

MODEL = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B")
PREVIOUS = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/"
                "ei-songlinze-qwen35-sft-20261119-600episodes-v2/v1-20261119-131722/logging.jsonl")


def audit(dataset, model):
    summary = read_json(dataset / "summary.json")
    cap_seconds = summary["exclusive_window_seconds"]
    strict = summary["protocol"] == "observed_only_v2"
    source = Path(summary["source_dataset"])
    for name, digest in summary["source_dataset_sha256"].items():
        assert sha256(source / name) == digest, ("Changed previous export", name)
    for item in map(json.loads, (dataset / "source_teacher_sha256.jsonl").open()):
        assert sha256(Path(item["path"])) == item["sha256"], ("Changed teacher source", item["path"])
    review_hash_file = dataset / "source_reviews_sha256.jsonl"
    if review_hash_file.is_file():
        for item in map(json.loads, review_hash_file.open()):
            assert sha256(Path(item["path"])) == item["sha256"], ("Changed visual review", item["path"])
    original, groups = read_rows(source), read_rows(dataset)
    assert original.keys() == groups.keys(), "Episode split changed"
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    lengths, checked_images, stats = [], set(), Counter()
    line_numbers = Counter()
    for key, records in groups.items():
        history, indexes = [], []
        source_counts = {m["action_id"]: r for m, r in original[key] if m["kind"] == "count_review"}
        for m, row in records:
            split = key[0]
            line_numbers[split] += 1
            answer = json.loads(row["messages"][-1]["content"])
            prompt = row["messages"][0]["content"]
            if m["kind"] == "window":
                assert "last_action" not in answer and "last_action" not in prompt
                assert "{{" not in prompt, m
                handoff = re.search(r"Actual actions observed in earlier core windows,.*?:\n(.*?)\n\nL2 time boundaries",
                                    prompt, re.S)
                assert handoff and json.loads(handoff[1]) == history, ("Handoff mismatch", m)
                assert len(m["core_l2_indexes"]) <= 4, m
                if m["end_s"] - m["start_s"] >= cap_seconds - 1e-8:
                    assert not strict and len(m["core_l2_indexes"]) == 1 and m["duration_limit_exception"], m
                if strict:
                    assert not m["duration_limit_exception"], m
                    assert [u["index"] for u in m["core_l2_mapping"]] == m["core_l2_indexes"]
                for label in answer["l2_labels"]:
                    assert "wrong_count" not in label["sop"] and "wrong_count" not in label["reasons"]["sop"]
                    indexes.append(label["l2_index"])
                history.extend({"window_index": m["window_index"], **a} for a in answer["observed_actions"])
            else:
                assert row == source_counts.pop(m["action_id"]), ("Count sample changed", m)
            assert prompt.count("<image>") == len(row["images"]), m
            for path in row["images"]:
                if path not in checked_images:
                    assert Path(path).is_file(), path
                    checked_images.add(path)
            text_tokens = sum(len(tokenizer.encode(msg["content"], add_special_tokens=False).ids)
                              for msg in row["messages"])
            # Text includes literal placeholders; add image boundary tokens and
            # a generous allowance for ChatML/non-thinking wrappers. Vision is
            # a cap, since aspect-ratio rounding may use fewer than 512 tokens.
            estimate = text_tokens + len(row["images"]) * (512 + 2) + 128
            lengths.append({"split": split, "line": line_numbers[split], "episode_raw_id": key[1],
                            "kind": m["kind"], "images": len(row["images"]), "text_tokens": text_tokens,
                            "sequence_token_budget_estimate": estimate,
                            "duration_seconds": m.get("end_s", 0) - m.get("start_s", 0)})
            stats[f"{split}_{m['kind']}"] += 1
        assert not source_counts, ("Missing count sample", key)
        assert indexes == list(range(1, len(indexes) + 1)), ("Incomplete or duplicated L2s", key)
    lengths.sort(key=lambda r: r["sequence_token_budget_estimate"], reverse=True)
    write_jsonl(dataset / "sequence_budgets.jsonl", lengths)
    assert lengths[0]["sequence_token_budget_estimate"] < 65536, lengths[0]
    # Include the longest combined inputs and the largest dense count requests,
    # in addition to every over-cap L2 and the longest teacher histories.
    probe_manifest = dataset / "memory_probe_manifest.jsonl"
    selected = list(map(json.loads, probe_manifest.open())) if probe_manifest.exists() else []
    selected.extend(lengths[:8])
    for split in ("train", "val"):
        selected.extend([r for r in lengths if r["split"] == split and r["kind"] == "count_review"][:4])
        selected.extend(sorted((r for r in lengths if r["split"] == split),
                               key=lambda r: r["text_tokens"], reverse=True)[:4])
    if strict:
        lookup = {}
        for split in ("train", "val"):
            number = 0
            for key, records in groups.items():
                if key[0] != split:
                    continue
                for manifest, _ in records:
                    number += 1
                    lookup[split, number] = manifest
        selected.extend(r for r in lengths if lookup[r["split"], r["line"]].get("annotation_source") == "codex_original_video_review")
    unique = {(r["split"], r["line"]): r for r in selected}
    all_rows = {split: list(map(json.loads, (dataset / f"{split}.jsonl").open())) for split in ("train", "val")}
    probe = [all_rows[split][line - 1] for split, line in unique]
    write_jsonl(dataset / "memory_probe.jsonl", probe)
    write_jsonl(dataset / "memory_probe_manifest.jsonl", unique.values())
    write_jsonl(dataset / "memory_probe_4gpu.jsonl", probe + [probe[0]] * (-len(probe) % 4))
    summary["memory_probe_samples"] = len(probe)
    (dataset / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    logs = list(map(json.loads, PREVIOUS.open()))
    peak = max(r.get("memory(GiB)", 0) for r in logs)
    report = {"episodes": len(groups), "counts": stats, "unique_images_checked": len(checked_images),
              "teacher_source_hashes_unchanged": summary["source_teacher_files_verified_unchanged"],
              "previous_export_hashes_unchanged": True, "count_samples_exactly_preserved": sum(v for k, v in stats.items() if k.endswith("_count_review")),
              "exclusive_window_seconds": cap_seconds,
              "max_main_window_seconds": max(r["duration_seconds"] for r in lengths if r["kind"] == "window"),
              "max_sequence_token_budget_estimate": lengths[0], "max_length": 65536,
              "estimated_overlength_samples": sum(r["sequence_token_budget_estimate"] > 65536 for r in lengths),
              "previous_training_peak_reserved_gib_logged_main_rank": peak,
              "previous_training_log": str(PREVIOUS),
              "memory_probe_samples_unpadded": len(probe),
              "memory_probe_samples_4gpu": len(probe) + (-len(probe) % 4),
              "cuda_memory_test_run": False}
    (dataset / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset_dir, args.model_dir), ensure_ascii=False, indent=2))
