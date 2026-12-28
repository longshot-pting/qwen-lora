#!/usr/bin/env python3
"""Build train-test symmetric Bench40 evaluation bundle (`data/benchmark40_collab_20261227`).

Uses the exact same:
1. Updated mechanism-mismatch exemption prompt (`scripts/prompts/qwen_subtask_checks_v2_20261227.md`)
2. `[512, 448]` 2 FPS native three-view video descriptors (`.clip.json`)
3. Deterministic 1~2 `1024x576` (`576`-token) high-res subtask keyframe descriptors (`.kf.json`)
   from `qwen35_collab_media.py` (`subtask_keyframe_specs` + `format_keyframe_section`)
4. Revised `Bench40 New GT` (`bench40_new_gt_20261221.json`, Notation A)

Produces:
  - `inputs/video_only.jsonl` (95 windows across 40 episodes, for Exp 1)
  - `inputs/video_kf1024.jsonl` (95 windows across 40 episodes with `.kf.json` keyframes, for Exp 2, 3, 4)
  - `ground_truth_new_gt_20261221.jsonl`
  - `dataset.json` (with SHA-256 digests and zero-link verification)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
SEMANTIC_REPO = REPO.parent / "glove_quality_check_semantic_final_version"
OLD_BENCH_DIR = REPO / "data" / "benchmark_object_sop_visible_l2_40_20261209"
NEW_BENCH_DIR = REPO / "data" / "benchmark40_collab_20261227"
NEW_PROMPT_PATH = REPO / "scripts" / "prompts" / "qwen_subtask_checks_v2_20261227.md"
NEW_GT_PATH = SEMANTIC_REPO / "bench40_new_gt_20261221.json"

sys.path.insert(0, str(SEMANTIC_REPO))
sys.path.insert(0, str(REPO / "scripts"))
from prepare_v5_native_video import LAYOUT, OLD_WINDOW  # noqa: E402
from qwen35_collab_media import KEYFRAME_SIZE, format_keyframe_section, subtask_keyframe_specs  # noqa: E402
import qwen_prompt_builders as prompts  # noqa: E402
from strict_windows import effective_timeline  # noqa: E402


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def json_line(v) -> str:
    return json.dumps(v, ensure_ascii=False, separators=(",", ":")) + "\n"


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_descriptor(folder: Path, final_folder: Path, payload: dict, suffix: str) -> str:
    raw = json_line(payload).encode("utf-8")
    name = hashlib.sha256(raw).hexdigest() + suffix
    dest = folder / name
    if not dest.exists():
        dest.write_bytes(raw)
    return str(final_folder / name)


def convert_unbound_window_prompt(prompt_text: str) -> str:
    if prompt_text.count(OLD_WINDOW) != 1:
        raise ValueError("Expected OLD_WINDOW sentence once")
    out = prompt_text.replace(OLD_WINDOW, LAYOUT)
    out, n = re.subn(
        r"Frame layout and sampling interval:\n[^\n]+",
        "Frame sequence:\nThe video includes the sampled start and end poses.",
        out,
    )
    if n != 1:
        raise ValueError("Missing Frame layout and sampling interval block")
    return out.rstrip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=NEW_BENCH_DIR)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.out.exists():
        if args.overwrite:
            shutil.rmtree(args.out)
        else:
            raise FileExistsError(f"Exists (pass --overwrite): {args.out}")

    main_template_text = NEW_PROMPT_PATH.read_text(encoding="utf-8")
    if "mark `object_error=1` ONLY and set `wrong_execution=0`" not in main_template_text:
        raise RuntimeError("Missing mechanism-mismatch exemption rule in prompt!")

    episodes = {int(e["episode_raw_id"]): e for e in read_jsonl(OLD_BENCH_DIR / "episodes.jsonl")}
    source_boundaries = read_json(OLD_BENCH_DIR / "source_boundaries.json")
    old_video_rows = read_jsonl(OLD_BENCH_DIR / "inputs" / "v5-video.jsonl")
    cameras_by_eid = {}
    for v in read_jsonl(OLD_BENCH_DIR / "video_manifest.jsonl"):
        eid = int(v["episode_raw_id"])
        cams = {k: v[k] for k in ("scene", "left", "right")}
        for cp in cams.values():
            if not Path(cp).is_file():
                raise FileNotFoundError(f"Missing Bench40 camera MP4: {cp}")
        cameras_by_eid[eid] = cams

    new_gt_raw = read_json(NEW_GT_PATH)["episodes"]
    assert len(episodes) == 40 and len(new_gt_raw) == 40

    # Verify zero overlap with v6 collab train/val
    for ds_name in ("v5_collab_video_448_20261227", "v5_collab_video_448_kf1024_20261227"):
        ds_dir = REPO / "data" / ds_name
        for sp in ("train", "val"):
            for r in read_jsonl(ds_dir / f"{sp}.jsonl"):
                cp = read_json(Path(r["videos"][0]))
                if int(cp["episode_raw_id"]) in episodes:
                    raise RuntimeError(f"Bench40 overlap detected in {ds_name}/{sp}: {cp['episode_raw_id']}")

    with TemporaryDirectory(dir=args.out.parent, prefix=".bench40-collab-") as tmp:
        stage = Path(tmp) / "bundle"
        clips_dir = stage / "clips"
        kfs_dir = stage / "keyframes"
        inputs_dir = stage / "inputs"
        clips_dir.mkdir(parents=True)
        kfs_dir.mkdir(parents=True)
        inputs_dir.mkdir(parents=True)

        final_clips = args.out / "clips"
        final_kfs = args.out / "keyframes"

        rows_vid = []
        rows_kf = []
        total_kfs = 0

        for old_r in old_video_rows:
            eid = int(old_r["episode_raw_id"])
            ep = episodes[eid]
            sop_text = ep["sop"]
            cams = cameras_by_eid[eid]
            raw_bounds = source_boundaries.get(str(eid)) or source_boundaries[f"episode_raw_{eid}"]
            units, _ = effective_timeline(raw_bounds)
            win = dict(old_r["window"])
            win["window_index"] = int(win["index"])
            times_s = list(old_r["sample_times_s"])

            reqs = prompts.count_requirements(sop_text)
            tmpl = prompts.template_for(main_template_text, reqs)
            unbound_raw = prompts.window_prompt(tmpl, sop_text, units, win, times_s)
            if "{{OBSERVED_ACTIONS_HANDOFF}}" not in unbound_raw:
                raise RuntimeError(f"Expected {{{{OBSERVED_ACTIONS_HANDOFF}}}} placeholder on Bench40 eid={eid}")
            unbound_native = convert_unbound_window_prompt(unbound_raw)

            clip_payload = {
                "cameras": cams,
                "times_s": times_s,
                "kind": "window",
                "episode_raw_id": eid,
                "frame_size": [512, 448],
            }
            clip_ref = write_descriptor(clips_dir, final_clips, clip_payload, ".clip.json")

            base_rec = {
                "episode_raw_id": eid,
                "window": old_r["window"],
                "sample_times_s": times_s,
                "endpoint_sample_times_s": old_r["endpoint_sample_times_s"],
                "sampling": old_r["sampling"],
            }
            rows_vid.append({
                **base_rec,
                "messages": [{"role": "user", "content": unbound_native + "\n<video>"}],
                "videos": [clip_ref],
            })

            kf_specs = []
            kf_refs = []
            for uidx in win["core_l2_indexes"]:
                u = units[uidx - 1]
                for sp_item in subtask_keyframe_specs(uidx, u["start_s"], u["end_s"]):
                    kf_specs.append(sp_item)
                    kf_payload = {
                        "cameras": cams,
                        "time_s": sp_item["time_s"],
                        "layout": sp_item["layout"],
                        "size": list(KEYFRAME_SIZE),
                        "episode_raw_id": eid,
                        "subtask_index": uidx,
                        "slot": sp_item["slot"],
                    }
                    kf_refs.append(write_descriptor(kfs_dir, final_kfs, kf_payload, ".kf.json"))
            total_kfs += len(kf_refs)
            kf_block = format_keyframe_section(kf_specs)
            user_kf = unbound_native + "\n\n" + kf_block + "\n\nSynchronized 2 FPS three-view video stream:\n<video>"
            assert user_kf.count("<image>") == len(kf_refs) and user_kf.count("<video>") == 1
            rows_kf.append({
                **base_rec,
                "messages": [{"role": "user", "content": user_kf}],
                "images": kf_refs,
                "videos": [clip_ref],
            })

        (inputs_dir / "video_only.jsonl").write_text("".join(json_line(r) for r in rows_vid), encoding="utf-8")
        (inputs_dir / "video_kf1024.jsonl").write_text("".join(json_line(r) for r in rows_kf), encoding="utf-8")
        shutil.copy2(OLD_BENCH_DIR / "episodes.jsonl", stage / "episodes.jsonl")
        shutil.copy2(OLD_BENCH_DIR / "windows.jsonl", stage / "windows.jsonl")
        shutil.copy2(OLD_BENCH_DIR / "source_boundaries.json", stage / "source_boundaries.json")
        shutil.copy2(OLD_BENCH_DIR / "video_manifest.jsonl", stage / "video_manifest.jsonl")
        shutil.copy2(NEW_PROMPT_PATH, stage / "prompt_template_20261227.md")

        gt_lines = [json_line(ep_gt) for ep_gt in new_gt_raw]
        (stage / "ground_truth_new_gt_20261221.jsonl").write_text("".join(gt_lines), encoding="utf-8")

        files_sha = {
            str(p.relative_to(stage)): sha256_file(p)
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        }
        meta = {
            "version": "bench40_collab_20261227",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "episode_count": 40,
            "window_count": len(rows_vid),
            "total_keyframes": total_kfs,
            "frame_size": [512, 448],
            "keyframe_size": list(KEYFRAME_SIZE),
            "image_max_token_num_required": 576,
            "prompt_template": str(NEW_PROMPT_PATH),
            "prompt_template_sha256": sha256_file(NEW_PROMPT_PATH),
            "new_gt_source": str(NEW_GT_PATH),
            "new_gt_sha256": sha256_file(NEW_GT_PATH),
            "history_policy": "Closed-loop: bind {{OBSERVED_ACTIONS_HANDOFF}} exclusively from model outputs.",
            "files": files_sha,
        }
        (stage / "dataset.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.out)

    n_files = 0
    for p in args.out.rglob("*"):
        if p.is_symlink():
            raise RuntimeError(f"Symlink prohibited: {p}")
        if p.is_file():
            n_files += 1
            if p.stat().st_nlink > 1:
                raise RuntimeError(f"Hardlink prohibited: {p}")

    print(json.dumps({
        "bench40_bundle": str(args.out),
        "episodes": 40,
        "windows": len(rows_vid),
        "total_keyframes": total_kfs,
        "files_zero_links": n_files,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
