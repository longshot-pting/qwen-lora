#!/usr/bin/env python3
"""Stop/clean any ms-swift jobs that started before `liber_metrics_callback.py` upload, clean sqlite, and resubmit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile

REPO = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen")
AIHC_BIN = "/mnt/pfs/pfs-yc2F4O/modelTeam/code/songlinze/bin/aihc"
ACCESS_JSON = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/songlinze/bin/Baidu-Access.json")
SUBMITTED_PATH = REPO / "tmp/v6_collab_submitted_20261227.json"
SQLITE_DB = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/liber-train-ops/feishu_app/state/train_jobs.sqlite")


def make_temp_cfg() -> Path:
    access = json.loads(ACCESS_JSON.read_text(encoding="utf-8"))
    fd, tmp = tempfile.mkstemp(suffix=".json")
    os.chmod(tmp, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"region": "cn-bj", "credentials": {"accesskey": access["AK"], "secretkey": access["SK"]}}, f)
    return Path(tmp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resubmit-ids", nargs="+", required=True, help="Experiment IDs to stop/clean/resubmit")
    args = ap.parse_args()

    targets = set(args.resubmit_ids)
    cfg = make_temp_cfg()
    try:
        rows = json.loads(SUBMITTED_PATH.read_text(encoding="utf-8"))
        keep = []
        drop_job_ids = []
        for r in rows:
            if r["id"] not in targets:
                keep.append(r)
                continue
            jid = r["job_id"]
            drop_job_ids.append(jid)
            # Stop if still active on AIHC
            sres = subprocess.run(
                [AIHC_BIN, "-C", str(cfg), "job", "stop", "-p", r["pool_id"], "-q", r["queue_id"], jid],
                capture_output=True,
                text=True,
                check=False,
            )
            print(f"[STOP AIHC] {r['id']} ({jid}): rc={sres.returncode} {(sres.stdout or sres.stderr).strip()[:160]}", flush=True)
            out_dir = Path(r["output_dir"])
            if out_dir.exists():
                shutil.rmtree(out_dir)
                print(f"[CLEAN DIR] {out_dir}", flush=True)

        if drop_job_ids:
            conn = sqlite3.connect(str(SQLITE_DB))
            placeholders = ",".join("?" for _ in drop_job_ids)
            cur = conn.execute(f"DELETE FROM jobs WHERE external_job_id IN ({placeholders})", tuple(drop_job_ids))
            conn.commit()
            print(f"[CLEAN SQLITE] deleted {cur.rowcount} rows for {drop_job_ids}", flush=True)
            conn.close()

        SUBMITTED_PATH.write_text(json.dumps(keep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    finally:
        cfg.unlink(missing_ok=True)

    # Re-run submit_and_watch_v6_matrix.py to submit missing experiments & register in train_jobs.sqlite
    res = subprocess.run(
        ["/root/miniforge/bin/python3", str(REPO / "scripts/submit_and_watch_v6_matrix.py")],
        check=True,
    )
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
