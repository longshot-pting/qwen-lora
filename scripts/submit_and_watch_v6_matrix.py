#!/usr/bin/env python3
"""Submit the 4 preflighted v6 Collaborative LoRA experiments to Baidu AIHC B20Z and register 2h Feishu cards."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

REPO = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen")
OPS_DIR = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/liber-train-ops")
AIHC_BIN = "/mnt/pfs/pfs-yc2F4O/modelTeam/code/songlinze/bin/aihc"
ACCESS_JSON = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/songlinze/bin/Baidu-Access.json")
MANIFEST_PATH = REPO / "tmp/v6_collab_matrix_20261227.json"
SUBMITTED_PATH = REPO / "tmp/v6_collab_submitted_20261227.json"

CHAT_ID = "oc_481df255643affdd16cb65b6192c4a59"
OWNER_OPEN_ID = "ou_68a2f8628a9fd9c49b01301aa5e01a05"


def make_temp_aihc_config() -> Path:
    access = json.loads(ACCESS_JSON.read_text(encoding="utf-8"))
    fd, tmp_name = tempfile.mkstemp(prefix="glove-aihc-", suffix=".json")
    os.chmod(tmp_name, 0o600)
    payload = {
        "region": "cn-bj",
        "credentials": {
            "accesskey": access["AK"],
            "secretkey": access["SK"],
        },
    }
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return Path(tmp_name)


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    existing = {}
    if SUBMITTED_PATH.is_file():
        for row in json.loads(SUBMITTED_PATH.read_text(encoding="utf-8")):
            if row.get("job_id"):
                existing[row["job_name"]] = row

    cfg_path = make_temp_aihc_config()
    try:
        submitted = []
        for item in manifest:
            jname = item["job_name"]
            if jname in existing:
                print(f"[SKIP EXISTING] {jname} -> {existing[jname]['job_id']}", flush=True)
                submitted.append(existing[jname])
                continue

            cmd = [
                AIHC_BIN,
                "-C",
                str(cfg_path),
                "job",
                "create",
                "-p",
                item["pool_id"],
                "-q",
                item["queue_id"],
                "-f",
                item["job_json"],
            ]
            print(f"[SUBMIT] {jname} ({item['gpus']}x B200)...", flush=True)
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
            print(combined, flush=True)
            if res.returncode != 0:
                raise RuntimeError(f"aihc job create failed for {jname} (rc={res.returncode})")

            m = re.search(r"\b(job-[a-z0-9]+)\b", combined)
            if not m:
                raise RuntimeError(f"Could not parse job-id from output: {combined}")
            job_id = m.group(1)

            watch_cmd = [
                "/root/miniforge/bin/python3",
                "-m",
                "liber_train",
                "watch",
                "--platform",
                "baidu_aihc",
                "--queue",
                item["queue_id"],
                "--job-name",
                jname,
                "--external-id",
                job_id,
                "--task-desc",
                item["desc"],
                "--run-dir",
                item["output_dir"],
                "--log-file",
                f"{item['output_dir']}/train.log",
                "--gpu-spec",
                f"1x{item['gpus']} NVIDIA B20Z (B200 180GB)",
                "--nodes",
                "1",
                "--gpus",
                str(item["gpus"]),
                "--total-steps",
                str(item["total_steps"]),
                "--chat-id",
                CHAT_ID,
                "--owner-open-id",
                OWNER_OPEN_ID,
                "--report-interval-hours",
                "2",
                "--notify-now",
            ]
            wres = subprocess.run(watch_cmd, cwd=str(OPS_DIR), capture_output=True, text=True, check=False)
            wout = ((wres.stdout or "") + " " + (wres.stderr or "")).strip()
            print(f"[WATCH] {job_id} rc={wres.returncode}: {wout}", flush=True)
            if wres.returncode != 0:
                raise RuntimeError(f"liber_train watch failed for {job_id}: {wout}")

            rec = {
                **item,
                "job_id": job_id,
                "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            submitted.append(rec)

        SUBMITTED_PATH.write_text(json.dumps(submitted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        print(f"[SAVED] {SUBMITTED_PATH}", flush=True)
        time.sleep(8)
        print("=== LIVE CLUSTER STATUS AFTER 8s ===", flush=True)
        for rec in submitted:
            gres = subprocess.run(
                [AIHC_BIN, "-C", str(cfg_path), "job", "get", "-p", rec["pool_id"], rec["job_id"]],
                capture_output=True,
                text=True,
                check=False,
            )
            print(f"--- {rec['job_id']} ({rec['job_name']}) ---", flush=True)
            for ln in (gres.stdout or "").splitlines()[:20]:
                print(ln, flush=True)
        return 0
    finally:
        cfg_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
