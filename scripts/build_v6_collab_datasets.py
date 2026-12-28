#!/usr/bin/env python3
"""Build two clean collaborative-arbitration Qwen SFT datasets (zero symlinks/hardlinks):

1. `data/v5_collab_video_448_20261227`
   - Experiment 1: Dual-model (`gpt-6.2-astra` + `gpt-6.3-astra (high)`) cleaned labels +
     updated mechanism-mismatch exemption prompt (`qwen_subtask_checks_v2_20261227.md`),
     pure `512x448` 2 FPS native three-view video stream.
2. `data/v5_collab_video_448_kf1024_20261227`
   - Experiments 2, 3, 4: Identical splits, windows, video clips, and supervised targets,
     augmented with 1~2 deterministic `1024x576` (`576`-token) high-res keyframes per `JUDGE`
     subtask placed before `<video>` via content-addressed `.kf.json` descriptors.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
GLOVE_ROOT = REPO.parent
SEMANTIC_REPO = GLOVE_ROOT / "glove_quality_check_semantic_final_version"
INTEGRATED_DIR = GLOVE_ROOT / "fine_label_integrated_20261125"
ARB_DIR = SEMANTIC_REPO / "runs" / "arbitration_63astra_high_20261223"
MERGED_SOURCE_JSONL = ARB_DIR / "merged_v5_source_results_62_63high.jsonl"
UPDATED_TEACHER_PROMPT = SEMANTIC_REPO / "bench" / "object_sop_visible_subtask_prompt.md"

V5_IMG_DIR = REPO / "data" / "fine_label_v5_20261202_count_fps421"
V5_BASE_DIR = REPO / "data" / "fine_label_v5_20261202"
V5_448_DIR = REPO / "data" / "v5_native_video_512x448_20261214"
EXCLUSIONS_JSON = REPO / "data" / "training_exclusions.json"

NEW_PROMPT_PATH = REPO / "scripts" / "prompts" / "qwen_subtask_checks_v2_20261227.md"
OUT_VIDEO_ONLY = REPO / "data" / "v5_collab_video_448_20261227"
OUT_WITH_KF = REPO / "data" / "v5_collab_video_448_kf1024_20261227"

sys.path.insert(0, str(SEMANTIC_REPO))
sys.path.insert(0, str(REPO / "scripts"))
from count_sampling import count_fps_limit  # noqa: E402
from export_completed_qwen_batch import source_count_locations, source_count_map  # noqa: E402
from prepare_v5_native_video import LAYOUT, OLD_COUNT, OLD_WINDOW  # noqa: E402
from qwen35_collab_media import KEYFRAME_SIZE, format_keyframe_section, subtask_keyframe_specs  # noqa: E402
import qwen_prompt_builders as prompts  # noqa: E402
import qwen_protocol as protocol  # noqa: E402


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def json_line(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def migrate_cam_path(raw_path: str) -> str:
    p = raw_path.replace(
        "/mnt/pfs/pfs-yc2F4O/modelTeam/code/songlinze/fine_label_integrated_20261125/",
        "/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/fine_label_integrated_20261125/",
    )
    if not Path(p).is_file():
        raise FileNotFoundError(f"Missing migrated camera MP4: {p}")
    return p


def write_descriptor(folder: Path, final_folder: Path, payload: dict, suffix: str) -> str:
    raw = json_line(payload).encode("utf-8")
    name = hashlib.sha256(raw).hexdigest() + suffix
    dest = folder / name
    if not dest.exists():
        dest.write_bytes(raw)
    return str(final_folder / name)


def merged_check_priority(values: list) -> int | str:
    return next(v for v in (1, "unknown", 0, "not_applicable") if v in values)


def convert_window_prompt_to_native(prompt_text: str) -> str:
    if prompt_text.count(OLD_WINDOW) != 1:
        raise ValueError("Expected OLD_WINDOW layout sentence once in window prompt")
    out = prompt_text.replace(OLD_WINDOW, LAYOUT)
    out, n = re.subn(
        r"Frame layout and sampling interval:\n[^\n]+",
        "Frame sequence:\nThe video includes the sampled start and end poses.",
        out,
    )
    if n != 1:
        raise ValueError("Missing Frame layout and sampling interval block")
    return out.rstrip()


def convert_count_prompt_to_native(content_text: str) -> str:
    m = re.search(r"C\d+, sheet 1:", content_text)
    prompt = content_text[: m.start()] if m else content_text
    if prompt.count(OLD_COUNT) != 1:
        raise ValueError("Expected OLD_COUNT layout sentence once in count prompt")
    return prompt.replace(OLD_COUNT, LAYOUT).rstrip()


def resample_count_times(times: list[float], start_s: float, end_s: float) -> list[float]:
    fps_cap = count_fps_limit(end_s - start_s)
    target = math.ceil((end_s - start_s) * fps_cap) + 1
    if len(times) <= target or target < 2:
        return list(times)
    idxs = [round(i * (len(times) - 1) / (target - 1)) for i in range(target)]
    dedup = []
    for idx in idxs:
        t = times[idx]
        if not dedup or t > dedup[-1]:
            dedup.append(t)
    return dedup


def build_unit_wire_for_window(
    result: dict,
    win_meta: dict,
    units: list[dict],
    parents: dict[int, list[dict]],
    requirements: list[dict],
    locations_parent: dict[str, list[int]],
    frag_reviews: dict[tuple[int, int], dict],
    final: bool,
) -> dict:
    eid = int(result["episode_raw_id"])
    core_unit_idxs = list(win_meta["core_l2_indexes"])
    parent_l2_map = {int(r["l2_index"]): r for r in result["l2_labels"]}
    parent_events = result.get("error_events") or []
    parent_obs = result.get("observed_actions") or []

    subtask_checks = []
    win_obs_actions = []
    action_ids = [r["action_id"] for r in requirements]
    win_count_locs: dict[str, list[int]] = {aid: [] for aid in action_ids}

    for uidx in core_unit_idxs:
        u = units[uidx - 1]
        parent_idx = int(u["original_l2_index"])
        p_row = parent_l2_map[parent_idx]

        if u["part_count"] == 1:
            row_wire = {"subtask_index": uidx}
            for ck, dim in protocol.CHECKS.items():
                lbl = p_row[dim][ck]
                chk_obj: dict = {"label": lbl}
                if lbl == 1:
                    pairs = list(dict.fromkeys(
                        (ev["expected"], ev["observed"])
                        for ev in parent_events
                        if ev.get("anchor") == f"L2-{parent_idx:02d}"
                        and ev.get("dimension") == dim
                        and ev.get("error_type") == ck
                    ))
                    if not pairs:
                        rsn = ((p_row.get("reasons") or {}).get(dim) or {}).get(ck) or "Observed SOP/visibility violation."
                        pairs = [(f"Comply with {ck} rule", str(rsn))]
                    chk_obj["evidence"] = [{"expected": a, "observed": b} for a, b in pairs]
                row_wire[ck] = chk_obj
            subtask_checks.append(row_wire)

            for oa in parent_obs:
                if int(oa["l2_index"]) == parent_idx:
                    win_obs_actions.append({
                        "subtask_index": uidx,
                        "action": oa["action"],
                        "sop_step": oa.get("sop_step"),
                        "status": oa["status"],
                    })
            for aid in action_ids:
                if parent_idx in locations_parent.get(aid, []):
                    win_count_locs[aid].append(uidx)
        else:
            rev = frag_reviews[(eid, parent_idx)]
            part = rev["parts"][u["part_index"] - 1]
            is_last_part = (u["part_index"] == u["part_count"])
            row_wire = {"subtask_index": uidx}
            for ck, dim in protocol.CHECKS.items():
                parent_lbl = p_row[dim][ck]
                old_part_lbls = [pt["label"][dim][ck] for pt in rev["parts"]]
                old_merged = merged_check_priority(old_part_lbls)
                if parent_lbl == old_merged:
                    lbl = part["label"][dim][ck]
                    chk_obj = {"label": lbl}
                    if lbl == 1:
                        pairs = list(dict.fromkeys(
                            (ev["expected"], ev["observed"])
                            for ev in part["error_events"]
                            if ev["dimension"] == dim and ev["error_type"] == ck
                        ))
                        chk_obj["evidence"] = [{"expected": a, "observed": b} for a, b in pairs]
                elif parent_lbl in (0, "not_applicable", "unknown"):
                    # Cleared or non-positive under 6.3-astra arbitration
                    lbl = parent_lbl if (parent_lbl in (0, "not_applicable") or is_last_part) else 0
                    chk_obj = {"label": lbl}
                else:
                    # parent_lbl == 1 newly detected under 6.3-astra (verified in final part)
                    lbl = 1 if is_last_part else 0
                    chk_obj = {"label": lbl}
                    if lbl == 1:
                        pairs = list(dict.fromkeys(
                            (ev["expected"], ev["observed"])
                            for ev in parent_events
                            if ev.get("anchor") == f"L2-{parent_idx:02d}"
                            and ev.get("dimension") == dim
                            and ev.get("error_type") == ck
                        ))
                        chk_obj["evidence"] = [{"expected": a, "observed": b} for a, b in pairs]
                row_wire[ck] = chk_obj
            subtask_checks.append(row_wire)

            # Use arbitrated observed_actions on final part if arbitrated, else fragment's localized actions
            if "arbitration_meta" in result:
                if is_last_part:
                    for oa in parent_obs:
                        if int(oa["l2_index"]) == parent_idx:
                            win_obs_actions.append({
                                "subtask_index": uidx,
                                "action": oa["action"],
                                "sop_step": oa.get("sop_step"),
                                "status": oa["status"],
                            })
            else:
                for oa in part["observed_actions"]:
                    win_obs_actions.append({
                        "subtask_index": uidx,
                        "action": oa["action"],
                        "sop_step": oa.get("sop_step"),
                        "status": oa["status"],
                    })

            for aid in action_ids:
                if parent_idx in locations_parent.get(aid, []):
                    if aid in part.get("count_action_ids", []) or (
                        is_last_part and not any(aid in pt.get("count_action_ids", []) for pt in rev["parts"])
                    ):
                        win_count_locs[aid].append(uidx)

    final_omission = None
    if final:
        final_omission = copy.deepcopy(result["final_omission"])
        for uf in final_omission.get("unfinished_actions", []):
            p_sub = int(uf.get("subtask_index", uf.get("l2_index", 1)))
            uf.pop("l2_index", None)
            uf["subtask_index"] = parents[p_sub][-1]["index"]

    wire = {
        "subtask_checks": subtask_checks,
        "count_locations": [{"action_id": aid, "subtask_indexes": sorted(set(win_count_locs[aid]))} for aid in action_ids],
        "observed_actions": win_obs_actions,
        "final_omission": final_omission,
    }
    intervals = {u["index"]: (u["start_s"], u["end_s"]) for u in units}
    protocol.parse_window(
        wire,
        core_unit_idxs,
        win_meta["start_s"],
        win_meta["end_s"],
        final,
        set(action_ids),
        win_meta["core_start_s"],
        win_meta["core_end_s"],
        intervals,
    )
    return wire


def find_arb_count_sampling(eid: int, old_action: str, result: dict) -> tuple[list[dict], list[float]] | None:
    ep_cr = ARB_DIR / "episodes" / str(eid) / "count_review"
    if not ep_cr.is_dir():
        return None
    candidates = []
    if (ep_cr / "sampling.json").is_file():
        candidates.append(ep_cr / "sampling.json")
    candidates.extend(sorted(ep_cr.glob("*/sampling.json")))
    candidates.extend(sorted(ep_cr.glob("*/fps_*/sampling.json")))

    canonical = result.get("count_review_sampling")
    if canonical is not None:
        canonical = canonical.get("per_action", canonical.get("groups", [canonical]))

    for cand in candidates:
        sample = read_json(cand)
        matched = [w for w in sample.get("windows", []) if w.get("action_id") == old_action]
        if not matched:
            continue
        if canonical is not None:
            req_hash = sample.get("request_sha256")
            comp = [s for s in canonical if req_hash and s.get("request_sha256") == req_hash]
            vkeys = ("action_id", "start_s", "end_s", "sample_times_s", "sheet_count")
            layout = [tuple(w[k] for k in vkeys) for w in matched]
            if comp and not any(
                [tuple(w[k] for k in vkeys) for w in src.get("windows", []) if w.get("action_id") == old_action] == layout
                for src in comp
            ):
                continue
        if len(matched) == 1:
            w0 = copy.deepcopy(matched[0])
            resampled = resample_count_times(w0["sample_times_s"], float(w0["start_s"]), float(w0["end_s"]))
            w0["sample_times_s"] = resampled
            return [w0], resampled
        else:
            all_t = sorted({t for w in matched for t in w["sample_times_s"]})
            s_min = min(float(w["start_s"]) for w in matched)
            e_max = max(float(w["end_s"]) for w in matched)
            resampled = resample_count_times(all_t, s_min, e_max)
            merged_w = {
                "action_id": old_action,
                "start_s": s_min,
                "end_s": e_max,
                "l2_indexes": sorted({i for w in matched for i in w.get("l2_indexes", [])}),
                "sample_times_s": resampled,
            }
            return [merged_w], resampled
    return None


def pad_lines_divisible(lines: list[str], divisor: int) -> tuple[list[str], list[int]]:
    rem = (-len(lines)) % divisor
    if rem == 0:
        return list(lines), []
    # Deterministically pick evenly spaced indices across the training set
    step = max(1, len(lines) // (rem + 1))
    pad_1idx = [min(len(lines), (i + 1) * step) for i in range(rem)]
    return list(lines) + [lines[idx - 1] for idx in pad_1idx], pad_1idx


def verify_zero_links(directory: Path) -> int:
    file_count = 0
    for p in directory.rglob("*"):
        if p.is_symlink():
            raise RuntimeError(f"Symlink prohibited on PFS: {p}")
        if p.is_file():
            file_count += 1
            st = p.stat()
            if st.st_nlink > 1:
                raise RuntimeError(f"Hardlink prohibited on PFS ({st.st_nlink}): {p}")
    return file_count


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-video", type=Path, default=OUT_VIDEO_ONLY)
    ap.add_argument("--out-kf", type=Path, default=OUT_WITH_KF)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    for d in (args.out_video, args.out_kf):
        if d.exists():
            if args.overwrite:
                shutil.rmtree(d)
            else:
                raise FileExistsError(f"Output exists (pass --overwrite to rebuild): {d}")

    # 1. Sync updated prompt template without touching legacy qwen_subtask_checks_v2.md
    prompt_body = UPDATED_TEACHER_PROMPT.read_text(encoding="utf-8")
    if "mark `object_error=1` ONLY and set `wrong_execution=0`" not in prompt_body:
        raise RuntimeError("Updated teacher prompt missing mechanism-mismatch exemption rule!")
    NEW_PROMPT_PATH.write_text(prompt_body, encoding="utf-8")
    main_template_text = prompt_body

    # 2. Load splits, exclusions, cameras, boundaries, fragment reviews, and merged labels
    excluded_eids = {int(e["episode_raw_id"]) for e in read_json(EXCLUSIONS_JSON)["episodes"]}
    bench40_eids = {
        int(e["episode_raw_id"])
        for e in read_json(SEMANTIC_REPO / "bench40_new_gt_20261221.json")["episodes"]
    }
    train_eids = [int(x) for x in read_json(V5_IMG_DIR / "train_episode_ids.json") if int(x) not in excluded_eids]
    val_eids = [int(x) for x in read_json(V5_IMG_DIR / "val_episode_ids.json")]
    assert not (set(train_eids) & set(val_eids)), "Train/Val overlap!"
    assert not ((set(train_eids) | set(val_eids)) & bench40_eids), "Bench40 leak into Train/Val!"

    bench_by_eid = {int(r["episode_raw_id"]): r for r in read_json(V5_IMG_DIR / "bench_selected.json")}
    unit_boundaries = read_json(V5_IMG_DIR / "source_unit_boundaries.json")
    cameras_by_eid = {}
    for row in read_jsonl(V5_IMG_DIR / "video_manifest.jsonl"):
        eid = int(row["episode_raw_id"])
        if eid in excluded_eids:
            continue
        cameras_by_eid[eid] = {k: migrate_cam_path(row[k]) for k in ("scene", "left", "right")}

    frag_reviews: dict[tuple[int, int], dict] = {}
    for fm in read_jsonl(V5_IMG_DIR / "fragment_review_manifest.jsonl"):
        rev_path = V5_BASE_DIR / fm["path"]
        frag_reviews[(int(fm["episode_raw_id"]), int(fm["original_l2_index"]))] = read_json(rev_path)

    merged_results = {int(r["episode_raw_id"]): r for r in read_jsonl(MERGED_SOURCE_JSONL)}

    # Index frozen v5_native_video_512x448_20261214 window & count clips + rows
    v5_manifests = read_jsonl(V5_IMG_DIR / "manifest.jsonl")
    v5_448_rows = {
        "train": read_jsonl(V5_448_DIR / "train.jsonl"),
        "val": read_jsonl(V5_448_DIR / "val.jsonl"),
    }
    split_manifests = {
        "train": [m for m in v5_manifests if m["split"] == "train"],
        "val": [m for m in v5_manifests if m["split"] == "val"],
    }

    old_windows_by_eid: dict[int, list[tuple[dict, list[float]]]] = defaultdict(list)
    old_counts_by_eid: dict[int, list[tuple[dict, dict, list[float]]]] = defaultdict(list)
    for sp in ("train", "val"):
        assert len(split_manifests[sp]) == len(v5_448_rows[sp])
        for m, r448 in zip(split_manifests[sp], v5_448_rows[sp], strict=True):
            eid = int(m["episode_raw_id"])
            if eid in excluded_eids:
                continue
            clip_old = read_json(Path(r448["videos"][0]))
            times_s = clip_old["times_s"]
            if m["kind"] == "window":
                old_windows_by_eid[eid].append((m, times_s))
            else:
                old_counts_by_eid[eid].append((m, r448, times_s))

    print(
        f"[INIT] train_eps={len(train_eids)} (excluded {len(excluded_eids)}), "
        f"val_eps={len(val_eids)}, cameras_verified={len(cameras_by_eid)*3}",
        flush=True,
    )

    with (
        TemporaryDirectory(dir=args.out_video.parent, prefix=".v6-vid-") as tmp_vid,
        TemporaryDirectory(dir=args.out_kf.parent, prefix=".v6-kf-") as tmp_kf,
    ):
        stage_vid = Path(tmp_vid) / "dataset"
        stage_kf = Path(tmp_kf) / "dataset"
        stage_vid.mkdir()
        stage_kf.mkdir()

        counts_vid, counts_kf = Counter(), Counter()
        maxima_vid, maxima_kf = {}, {}
        probes_vid, probes_kf = {}, {}
        omitted_counts = 0

        for split, eid_list in (("train", train_eids), ("val", val_eids)):
            clip_dir_vid = stage_vid / "clips" / split
            clip_dir_kf = stage_kf / "clips" / split
            kf_dir_kf = stage_kf / "keyframes" / split
            clip_dir_vid.mkdir(parents=True)
            clip_dir_kf.mkdir(parents=True)
            kf_dir_kf.mkdir(parents=True)

            final_clip_vid = args.out_video / "clips" / split
            final_clip_kf = args.out_kf / "clips" / split
            final_kf_kf = args.out_kf / "keyframes" / split

            lines_vid: list[str] = []
            lines_kf: list[str] = []

            for eid in eid_list:
                ep = bench_by_eid[eid]
                sop_text = ep["sop"]
                cams = cameras_by_eid[eid]
                res = merged_results[eid]
                units = unit_boundaries[str(eid)]
                parents: dict[int, list[dict]] = defaultdict(list)
                for u in units:
                    parents[int(u["original_l2_index"])].append(u)

                if isinstance(res.get("count_locations"), list):
                    res = copy.deepcopy(res)
                    res["count_locations"] = {
                        x["action_id"]: x.get("l2_indexes", x.get("subtask_indexes", []))
                        for x in res["count_locations"]
                    }

                main_reqs = prompts.count_requirements(sop_text)
                src_map = source_count_map(res, sop_text, prompts)
                locs_parent, blocked = source_count_locations(res, main_reqs, src_map, prompts)

                win_entries = sorted(old_windows_by_eid[eid], key=lambda x: int(x[0]["window_index"]))
                history: list[dict] = []

                for w_pos, (w_meta, times_s) in enumerate(win_entries, 1):
                    is_final = (w_pos == len(win_entries))
                    shown_idxs = [
                        u["index"] for u in units
                        if u["end_s"] > w_meta["start_s"] and u["start_s"] < w_meta["end_s"]
                    ]
                    win_plan = {
                        "index": w_pos,
                        "window_index": w_pos,
                        "start_s": w_meta["start_s"],
                        "end_s": w_meta["end_s"],
                        "core_start_s": w_meta["core_start_s"],
                        "core_end_s": w_meta["core_end_s"],
                        "core_l2_indexes": list(w_meta["core_l2_indexes"]),
                        "shown_l2_indexes": shown_idxs,
                    }
                    wire = build_unit_wire_for_window(
                        res, win_plan, units, parents, main_reqs, locs_parent, frag_reviews, is_final
                    )
                    tmpl = prompts.template_for(main_template_text, main_reqs)
                    raw_prompt = prompts.window_prompt(tmpl, sop_text, units, win_plan, times_s)
                    bound_prompt = protocol.bind_handoff(raw_prompt, history)
                    native_prompt = convert_window_prompt_to_native(bound_prompt)
                    ans_str = json.dumps(wire, ensure_ascii=False, separators=(",", ":"))

                    clip_payload = {
                        "cameras": cams,
                        "times_s": times_s,
                        "kind": "window",
                        "episode_raw_id": eid,
                        "frame_size": [512, 448],
                    }
                    clip_ref_vid = write_descriptor(clip_dir_vid, final_clip_vid, clip_payload, ".clip.json")
                    clip_ref_kf = write_descriptor(clip_dir_kf, final_clip_kf, clip_payload, ".clip.json")

                    row_vid = {
                        "messages": [
                            {"role": "user", "content": native_prompt + "\n<video>"},
                            {"role": "assistant", "content": ans_str},
                        ],
                        "videos": [clip_ref_vid],
                    }
                    line_vid = json_line(row_vid)
                    lines_vid.append(line_vid)
                    line_no_vid = len(lines_vid)

                    # Build deterministic 1~2 1024x576 keyframes per JUDGE subtask for Dataset 2
                    kf_specs = []
                    kf_refs = []
                    for uidx in win_plan["core_l2_indexes"]:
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
                            kf_refs.append(write_descriptor(kf_dir_kf, final_kf_kf, kf_payload, ".kf.json"))

                    kf_block = format_keyframe_section(kf_specs)
                    user_kf = native_prompt + "\n\n" + kf_block + "\n\nSynchronized 2 FPS three-view video stream:\n<video>"
                    assert user_kf.count("<image>") == len(kf_refs) and user_kf.count("<video>") == 1
                    row_kf = {
                        "messages": [
                            {"role": "user", "content": user_kf},
                            {"role": "assistant", "content": ans_str},
                        ],
                        "images": kf_refs,
                        "videos": [clip_ref_kf],
                    }
                    line_kf = json_line(row_kf)
                    lines_kf.append(line_kf)
                    line_no_kf = len(lines_kf)

                    n_frames = len(times_s)
                    approx_txt = (len(native_prompt) + len(ans_str)) // 3 + 512
                    bud_vid = approx_txt + math.ceil(n_frames / 2) * 236
                    bud_kf = bud_vid + len(kf_refs) * 584 + 256
                    if bud_vid > 65536 or bud_kf > 65536:
                        raise ValueError(f"Window sequence budget > 65536 on eid={eid}: {bud_vid} / {bud_kf}")

                    counts_vid[f"{split}_window"] += 1
                    counts_kf[f"{split}_window"] += 1
                    for m_key, val in (("window_frames", n_frames), ("window_sequence_budget", bud_vid)):
                        if val > maxima_vid.get(m_key, {}).get("value", -1):
                            maxima_vid[m_key] = {"value": val, "split": split, "line": line_no_vid, "episode": eid}
                            probes_vid[m_key] = line_vid
                    for m_key, val in (
                        ("window_frames", n_frames),
                        ("window_keyframes", len(kf_refs)),
                        ("window_sequence_budget", bud_kf),
                    ):
                        if val > maxima_kf.get(m_key, {}).get("value", -1):
                            maxima_kf[m_key] = {"value": val, "split": split, "line": line_no_kf, "episode": eid}
                            probes_kf[m_key] = line_kf

                    history.extend({"window_index": w_pos, **a} for a in wire["observed_actions"])

                # Count-review rows
                if "arbitration_meta" not in res:
                    for m_cnt, r448_cnt, cnt_times in old_counts_by_eid.get(eid, []):
                        clip_payload = {
                            "cameras": cams,
                            "times_s": cnt_times,
                            "kind": "count_review",
                            "episode_raw_id": eid,
                            "frame_size": [512, 448],
                        }
                        c_vid = write_descriptor(clip_dir_vid, final_clip_vid, clip_payload, ".clip.json")
                        c_kf = write_descriptor(clip_dir_kf, final_clip_kf, clip_payload, ".clip.json")
                        r_v = {"messages": r448_cnt["messages"], "videos": [c_vid]}
                        r_k = {"messages": r448_cnt["messages"], "videos": [c_kf]}
                        lv, lk = json_line(r_v), json_line(r_k)
                        lines_vid.append(lv)
                        lines_kf.append(lk)
                        counts_vid[f"{split}_count_review"] += 1
                        counts_kf[f"{split}_count_review"] += 1
                        nf = len(cnt_times)
                        bud = (len(r448_cnt["messages"][0]["content"]) + len(r448_cnt["messages"][1]["content"])) // 3 + 512 + math.ceil(nf / 2) * 236
                        for mk, val in (("count_review_frames", nf), ("count_review_sequence_budget", bud)):
                            if val > maxima_vid.get(mk, {}).get("value", -1):
                                maxima_vid[mk] = {"value": val, "split": split, "line": len(lines_vid), "episode": eid}
                                probes_vid[mk] = lv
                            if val > maxima_kf.get(mk, {}).get("value", -1):
                                maxima_kf[mk] = {"value": val, "split": split, "line": len(lines_kf), "episode": eid}
                                probes_kf[mk] = lk
                else:
                    used_actions = set()
                    for ans in res.get("count_review") or []:
                        old_act = ans["action_id"]
                        req_item = src_map.get(old_act)
                        if req_item is None:
                            omitted_counts += 1
                            continue
                        act_id = req_item["action_id"]
                        if act_id in blocked or act_id in used_actions:
                            omitted_counts += 1
                            continue
                        try:
                            prompts.parse_count_review({"counts": [{**ans, "action_id": act_id}]}, [req_item])
                        except ValueError:
                            omitted_counts += 1
                            continue
                        found = find_arb_count_sampling(eid, old_act, res)
                        if found is None:
                            omitted_counts += 1
                            continue
                        win_list, cnt_times = found
                        if len(cnt_times) < 2 or any(a >= b for a, b in zip(cnt_times, cnt_times[1:])):
                            omitted_counts += 1
                            continue
                        used_actions.add(act_id)
                        raw_cnt_prompt = prompts.count_observation_content(
                            [req_item], [{**w, "action_id": act_id} for w in win_list]
                        )
                        native_cnt_prompt = convert_count_prompt_to_native(raw_cnt_prompt) + "\n<video>"
                        cnt_target = prompts.observation_target(ans, act_id)
                        cnt_ans_str = json.dumps({"counts": [cnt_target]}, ensure_ascii=False, separators=(",", ":"))

                        clip_payload = {
                            "cameras": cams,
                            "times_s": cnt_times,
                            "kind": "count_review",
                            "episode_raw_id": eid,
                            "frame_size": [512, 448],
                        }
                        c_vid = write_descriptor(clip_dir_vid, final_clip_vid, clip_payload, ".clip.json")
                        c_kf = write_descriptor(clip_dir_kf, final_clip_kf, clip_payload, ".clip.json")
                        msgs_cnt = [
                            {"role": "user", "content": native_cnt_prompt},
                            {"role": "assistant", "content": cnt_ans_str},
                        ]
                        lv = json_line({"messages": msgs_cnt, "videos": [c_vid]})
                        lk = json_line({"messages": msgs_cnt, "videos": [c_kf]})
                        lines_vid.append(lv)
                        lines_kf.append(lk)
                        counts_vid[f"{split}_count_review"] += 1
                        counts_kf[f"{split}_count_review"] += 1
                        nf = len(cnt_times)
                        bud = (len(native_cnt_prompt) + len(cnt_ans_str)) // 3 + 512 + math.ceil(nf / 2) * 236
                        if bud > 65536:
                            raise ValueError(f"Count review exceeds 65536 on eid={eid}: {bud}")
                        for mk, val in (("count_review_frames", nf), ("count_review_sequence_budget", bud)):
                            if val > maxima_vid.get(mk, {}).get("value", -1):
                                maxima_vid[mk] = {"value": val, "split": split, "line": len(lines_vid), "episode": eid}
                                probes_vid[mk] = lv
                            if val > maxima_kf.get(mk, {}).get("value", -1):
                                maxima_kf[mk] = {"value": val, "split": split, "line": len(lines_kf), "episode": eid}
                                probes_kf[mk] = lk

            (stage_vid / f"{split}.jsonl").write_text("".join(lines_vid), encoding="utf-8")
            (stage_kf / f"{split}.jsonl").write_text("".join(lines_kf), encoding="utf-8")

            if split == "train":
                tr4_vid, pad4_vid = pad_lines_divisible(lines_vid, 4)
                tr8_vid, pad8_vid = pad_lines_divisible(lines_vid, 8)
                (stage_vid / "train_4gpu.jsonl").write_text("".join(tr4_vid), encoding="utf-8")
                (stage_vid / "train_8gpu.jsonl").write_text("".join(tr8_vid), encoding="utf-8")

                tr4_kf, pad4_kf = pad_lines_divisible(lines_kf, 4)
                tr8_kf, pad8_kf = pad_lines_divisible(lines_kf, 8)
                (stage_kf / "train_4gpu.jsonl").write_text("".join(tr4_kf), encoding="utf-8")
                (stage_kf / "train_8gpu.jsonl").write_text("".join(tr8_kf), encoding="utf-8")

        # Write 4-GPU & 8-GPU memory probes and native_video.json reports
        for stg, out_p, cnts, maxs, prbs, pad4, pad8, has_kf in (
            (stage_vid, args.out_video, counts_vid, maxima_vid, probes_vid, pad4_vid, pad8_vid, False),
            (stage_kf, args.out_kf, counts_kf, maxima_kf, probes_kf, pad4_kf, pad8_kf, True),
        ):
            uniq_probes = list(dict.fromkeys(prbs.values()))
            (stg / "memory_probe_4gpu.jsonl").write_text("".join(ln * 4 for ln in uniq_probes), encoding="utf-8")
            (stg / "memory_probe_8gpu.jsonl").write_text("".join(ln * 8 for ln in uniq_probes), encoding="utf-8")
            shutil.copy2(NEW_PROMPT_PATH, stg / "prompt_template_20261227.md")
            report = {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "protocol": "subtask_checks_v2",
                "prompt_template": str(NEW_PROMPT_PATH),
                "prompt_template_sha256": sha256_file(NEW_PROMPT_PATH),
                "merged_teacher_source": str(MERGED_SOURCE_JSONL),
                "merged_teacher_sha256": sha256_file(MERGED_SOURCE_JSONL),
                "active_train_episodes": len(train_eids),
                "active_val_episodes": len(val_eids),
                "excluded_train_episodes": sorted(excluded_eids),
                "frame_size": [512, 448],
                "video_spatial_tokens": 224,
                "keyframes_enabled": has_kf,
                "keyframe_size": list(KEYFRAME_SIZE) if has_kf else None,
                "keyframe_tokens_each": 576 if has_kf else 0,
                "image_max_token_num_required": 576 if has_kf else 512,
                "counts": dict(cnts),
                "omitted_count_reviews": omitted_counts,
                "padding_4gpu": pad4,
                "padding_8gpu": pad8,
                "maxima": maxs,
                "files": {p.name: sha256_file(p) for p in sorted(stg.glob("*.jsonl"))},
            }
            (stg / "native_video.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            stg.rename(out_p)

    n_files_vid = verify_zero_links(args.out_video)
    n_files_kf = verify_zero_links(args.out_kf)
    print(json.dumps({
        "video_only_dataset": str(args.out_video),
        "video_only_files_zero_links": n_files_vid,
        "video_only_counts": dict(counts_vid),
        "keyframe_dataset": str(args.out_kf),
        "keyframe_files_zero_links": n_files_kf,
        "keyframe_counts": dict(counts_kf),
        "keyframe_maxima": maxima_kf,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
