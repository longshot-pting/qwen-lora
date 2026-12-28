"""Export the v3 teacher requests and answers as ms-swift multimodal JSONL.

The source runs and their JPEGs are read only. One example corresponds to one
actual teacher request; image paths are references to the original JPEGs.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


PIPELINE_ID = "object_sop_visible_l2_core8_padding4s_three_views2fps_fine_actions_v3"
DEFAULT_BENCH = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/fine_label_500_20261021/bench_selected.json")
DEFAULT_SOURCE = DEFAULT_BENCH.parent / "fine_label_500_v3_runs"
DEFAULT_TEACHER_REPO = DEFAULT_BENCH.parent.parent / "glove_sop_nonsense_quality_check"
LABELS = ("target_object_label", "sop_label", "visibility_label")


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def teacher_answer(response_path: Path) -> dict:
    raw = read_json(response_path)
    if "status" in raw or "output" in raw:
        if raw.get("status") != "completed" or raw.get("error"):
            raise ValueError(f"Teacher response did not complete: {response_path}")
        answer = "".join(
            part.get("text", "")
            for item in raw.get("output", [])
            if item.get("type") == "message" and item.get("role") == "assistant"
            for part in item.get("content", [])
            if part.get("type") == "output_text"
        ).strip()
    else:
        candidates = raw.get("candidates") or []
        if not candidates:
            raise ValueError(f"Teacher response has no candidates: {response_path}")
        answer = "".join(
            part.get("text", "") for part in candidates[0].get("content", {}).get("parts", [])
            if not part.get("thought")
        ).strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", answer, re.S | re.I)
    value = json.loads(fenced.group(1) if fenced else answer)
    if not isinstance(value, dict):
        raise ValueError(f"Teacher answer is not an object: {response_path}")
    return value


def request_example(request_path: Path, response_path: Path, image_paths: list[Path],
                    *, verify_images: bool) -> dict:
    request = read_json(request_path)
    parts = request["contents"][0]["parts"]
    if not parts or "text" not in parts[0]:
        raise ValueError(f"Missing first prompt part: {request_path}")
    images = [part["inlineData"] for part in parts if "inlineData" in part]
    if len(images) != len(image_paths):
        raise ValueError(f"Image count mismatch: {request_path}: {len(images)} vs {len(image_paths)}")
    for image, path in zip(images, image_paths):
        if image.get("mimeType") != "image/jpeg" or not path.is_file():
            raise ValueError(f"Missing or non-JPEG image: {path}")
        if verify_images and base64.b64decode(image["data"], validate=True) != path.read_bytes():
            raise ValueError(f"Request image bytes differ from JPEG: {path}")
    content = "".join(part["text"] if "text" in part else "<image>" for part in parts)
    answer = teacher_answer(response_path)
    return {"messages": [{"role": "user", "content": content},
                         {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False,
                                                                      separators=(",", ":"))}],
            "images": [str(path.resolve()) for path in image_paths]}


def window_example(window_dir: Path, expected_index: int, *, verify_images: bool) -> dict:
    sampling = read_json(window_dir / "sampling.json")
    if sampling["pipeline_id"] != PIPELINE_ID or sampling["window_index"] != expected_index:
        raise ValueError(f"Sampling metadata mismatch: {window_dir}")
    if sampling["camera"] != ["scene", "left", "right"] or sampling["sample_fps"] != 2:
        raise ValueError(f"Not a three-view 2 fps window: {window_dir}")
    sheets = [window_dir / f"sheet_{i:03d}.jpg" for i in range(1, sampling["sheet_count"] + 1)]
    paths = [window_dir / "first_views.jpg", *sheets, window_dir / "last_views.jpg"]
    request_path = window_dir / "inference_request.json"
    if not request_path.is_file():
        raise FileNotFoundError(request_path)
    example = request_example(request_path, window_dir / "response.json", paths,
                              verify_images=verify_images)
    prompt = read_json(request_path)["contents"][0]["parts"][0]["text"]
    if (window_dir / "inference_prompt.txt").read_text(encoding="utf-8") != prompt:
        raise ValueError(f"Inference prompt differs from request: {window_dir}")
    answer = json.loads(example["messages"][1]["content"])
    required = {"l2_labels", "error_events", "count_locations", "last_action",
                "observed_actions", "final_omission"}
    if not required <= set(answer) or set(answer) - required - {"unfinished_actions"}:
        raise ValueError(f"Unexpected window answer schema: {window_dir}")
    if [x["l2_index"] for x in answer["l2_labels"]] != sampling["core_l2_indexes"]:
        raise ValueError(f"Core L2 labels differ from sampling: {window_dir}")
    return example


def count_example(count_dir: Path, *, verify_images: bool) -> dict:
    # The request builder saves action groups in order, each with numbered sheets.
    sampling = read_json(count_dir / "sampling.json")
    paths = []
    for window_number, window in enumerate(sampling["windows"], 1):
        action = window["action_id"]
        for sheet_number in range(1, window["sheet_count"] + 1):
            name = (f"sheet_{action}_{window_number:03d}_{sheet_number:03d}.jpg"
                    if "sample_fps" in window else f"sheet_{action}_{sheet_number:03d}.jpg")
            paths.append(count_dir / name)
    example = request_example(count_dir / "request.json", count_dir / "response.json", paths,
                              verify_images=verify_images)
    answer = json.loads(example["messages"][1]["content"])
    if set(answer) != {"counts"}:
        raise ValueError(f"Unexpected count answer schema: {count_dir}")
    return example


def load_completed(source_root: Path) -> dict[int, tuple[dict, Path]]:
    completed = {}
    for path in sorted(source_root.glob("batch_*/run/results.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                episode_id = int(row["episode_raw_id"])
                if row.get("status") == "ok" and row.get("pipeline_id") == PIPELINE_ID:
                    # An episode may have retries; the latest successful record wins.
                    completed[episode_id] = (row, path.parent / "episodes" / str(episode_id))
    return completed


def split_episodes(ids: list[int], bench: dict[int, dict], val_ratio: float) -> dict[int, str]:
    """Stable assignment even while more teacher results arrive."""
    splits = {}
    for episode_id in ids:
        row = bench[episode_id]
        key = "".join("F" if row[name] == "fail" else "P" for name in LABELS)
        digest = hashlib.sha256(f"v3:{key}:{episode_id}".encode()).digest()
        fraction = int.from_bytes(digest[:8], "big") / 2**64
        splits[episode_id] = "val" if fraction < val_ratio else "train"
    return splits


def build(args: argparse.Namespace) -> dict:
    bench_rows = read_json(args.bench)
    bench = {int(row["episode_raw_id"]): row for row in bench_rows}
    completed = load_completed(args.source_root)
    unknown = set(completed) - set(bench)
    if unknown:
        raise ValueError(f"Teacher result outside the 500 episode benchmark: {sorted(unknown)}")
    ids = sorted(completed)
    if args.max_episodes:
        ids = ids[:args.max_episodes]
    if not ids:
        raise ValueError("No completed teacher results found")
    splits = split_episodes(ids, bench, args.val_ratio)
    if len(set(splits.values())) != 2:
        raise ValueError("Split produced an empty train or validation set; use more completed episodes")
    rows = {"train": [], "val": []}
    summary = Counter()
    manifest = []
    for episode_id in ids:
        result, episode_dir = completed[episode_id]
        split = splits[episode_id]
        for window in result["windows"]:
            index = window["window_index"]
            path = episode_dir / "windows" / f"{index:03d}"
            example = window_example(path, index, verify_images=args.verify_images)
            rows[split].append(example)
            manifest.append({"episode_raw_id": episode_id, "split": split, "kind": "window",
                             "window_index": index, "core_l2_indexes": window["core_l2_indexes"],
                             "request": str(path / "inference_request.json"),
                             "teacher_model": result["model"]})
            summary[f"{split}_windows"] += 1
        count_dir = episode_dir / "count_review"
        if result.get("count_review_sampling") and (count_dir / "response.json").is_file():
            example = count_example(count_dir, verify_images=args.verify_images)
            rows[split].append(example)
            manifest.append({"episode_raw_id": episode_id, "split": split, "kind": "count_review",
                             "request": str(count_dir / "request.json"),
                             "teacher_model": result["model"]})
            summary[f"{split}_count_reviews"] += 1
        summary[f"{split}_episodes"] += 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in rows:
        with (args.output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows[split]:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output_dir / "manifest.jsonl").open("w", encoding="utf-8") as stream:
        for row in manifest:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"pipeline_id": PIPELINE_ID, "source_root": str(args.source_root.resolve()),
              "bench": str(args.bench.resolve()), "val_ratio": args.val_ratio,
              "verified_image_bytes": args.verify_images, "counts": dict(summary)}
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    parser.add_argument("--output-dir", type=Path, default=Path("data/v3"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--max-episodes", type=int, default=None, help="Smoke-test limit")
    parser.add_argument("--verify-images", action="store_true", help="Compare every JPEG with request base64")
    args = parser.parse_args()
    if not 0 < args.val_ratio < 1 or args.max_episodes is not None and args.max_episodes < 1:
        parser.error("--val-ratio must be in (0,1), and --max-episodes must be positive")
    print(json.dumps(build(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
