#!/usr/bin/env python3
"""Generate explicit-resource Baidu AIHC B20Z job JSON specs for the 4 v6 LoRA experiments.

Writes `tmp/<job_name>/baige_job.json` ONLY — never submits jobs.
Mounts only required paths via `pfsl2` (`pfs-yc2F4O`):
  - `/modelTeam/code/panting` -> `/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting` (RW)
  - `/modelTeam/liberai-checkpoint/panting` -> `/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting` (RW)
  - `/modelTeam/liberai-checkpoint/huangyuyan` -> `/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/huangyuyan` (RO)
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shlex

REPO = Path(__file__).resolve().parents[1]
CKPT_ROOT = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora")

POOL_ID = "aihc-97flmc2j4hm6"
QUEUE_ID = "aihcq-91xvvs6bot18"
GPU_RESOURCE = "baidu.com/b20z_180g_cgpu"
IMAGE = "ccr-registry.baidubce.com/aihc/nvcr.io/nvidia/pytorch:2.11.0-cu13.1.1-py3.12-ubuntu24.04"

EXPERIMENTS = [
    {
        "id": "exp1_4b_vid448",
        "name": "ei-songlinze-qwen35-sft-20261227-v6-4b-vid448",
        "desc": "Exp1 Qwen3.5-4B LoRA (双模型6.2+6.3-high清洗数据消融, 512x448 2FPS纯视频, 4xB200)",
        "gpus": 4,
        "cpus": 64,
        "memory_gib": 900,
        "shm_gib": 256,
        "total_steps": 1407,
        "command": f"cd {shlex.quote(str(REPO))} && exec bash scripts/run_v6_swift_exp.sh exp1_4b_vid448 train",
    },
    {
        "id": "exp2_4b_kf1024",
        "name": "ei-songlinze-qwen35-sft-20261227-v6-4b-kf1024",
        "desc": "Exp2 Qwen3.5-4B LoRA (512x448 2FPS视频 + 1024x576高清子任务关键帧, IMAGE_MAX_TOKEN_NUM=576, 4xB200)",
        "gpus": 4,
        "cpus": 64,
        "memory_gib": 900,
        "shm_gib": 256,
        "total_steps": 1407,
        "command": f"cd {shlex.quote(str(REPO))} && exec bash scripts/run_v6_swift_exp.sh exp2_4b_kf1024 train",
    },
    {
        "id": "exp3_27b_kf1024_hsdp2",
        "name": "ei-songlinze-qwen35-sft-20261227-v6-27b-kf1024-hsdp2",
        "desc": "Exp3 Qwen3.8-27B HSDP2 LoRA (512x448 2FPS视频 + 1024x576高清子任务关键帧, IMAGE_MAX_TOKEN_NUM=576, 4xB200)",
        "gpus": 4,
        "cpus": 64,
        "memory_gib": 900,
        "shm_gib": 256,
        "total_steps": 1407,
        "command": f"cd {shlex.quote(str(REPO))} && exec bash scripts/run_v6_swift_exp.sh exp3_27b_kf1024_hsdp2 train",
    },
    {
        "id": "exp4_qwen4_35ba3b_kf1024",
        "name": "ei-songlinze-qwen35-sft-20261227-v6-qwen4-35ba3b-kf1024",
        "desc": "Exp4 Qwen4-35B-A3B MoE FSDP2+cpu_ngram LoRA (512x448 2FPS视频 + 1024x576高清子任务关键帧, 8xB200)",
        "gpus": 8,
        "cpus": 128,
        "memory_gib": 1536,
        "shm_gib": 384,
        "total_steps": 1407,
        "command": f"cd {shlex.quote(str(REPO))} && exec bash scripts/run_v6_qwen4_35b_kf1024.sh train",
    },
]


def _pfsl2_entry(source_path: str, mount_path: str, *, read_only: bool) -> dict:
    return {
        "type": "pfsl2",
        "name": "pfs-yc2F4O",
        "sourcePath": source_path,
        "mountPath": mount_path,
        "options": {
            "readOnly": read_only,
            "pfsL1ClusterPort": "8888",
            "pfsL2MountTargetId": ["mt-Rh3kpJ"],
            "pfsL2HostMountPath": "/pfs/pfs-MkT1MB",
        },
    }


def build_datasources() -> list[dict]:
    return [
        _pfsl2_entry("/modelTeam/code/panting", "/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting", read_only=False),
        _pfsl2_entry("/modelTeam/liberai-checkpoint/panting", "/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting", read_only=False),
        _pfsl2_entry("/modelTeam/liberai-checkpoint/huangyuyan", "/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/huangyuyan", read_only=True),
    ]


def main() -> int:
    manifest = []
    for exp in EXPERIMENTS:
        name = exp["name"]
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,61}[a-z0-9]", name):
            raise ValueError(f"Invalid AIHC job name ({len(name)} chars): {name}")
        wrapped_cmd = "bash -c " + shlex.quote(exp["command"])
        job = {
            "name": name,
            "queue": QUEUE_ID,
            "jobType": "PyTorchJob",
            "jobFramework": "pytorch",
            "command": wrapped_cmd,
            "priority": "normal",
            "faultTolerance": False,
            "datasources": build_datasources(),
            "jobSpec": {
                "command": wrapped_cmd,
                "image": IMAGE,
                "replicas": 1,
                "enableRDMA": False,
                "hostNetwork": False,
                "resources": [
                    {"name": GPU_RESOURCE, "quantity": exp["gpus"]},
                    {"name": "cpu", "quantity": exp["cpus"]},
                    {"name": "memory", "quantity": exp["memory_gib"]},
                    {"name": "sharedMemory", "quantity": exp["shm_gib"]},
                ],
                "envs": [
                    {"name": "AIHC_JOB_NAME", "value": name},
                    {"name": "ALLOW_CLUSTER_CONTAINER", "value": "1"},
                    {"name": "NVIDIA_DRIVER_CAPABILITIES", "value": "compute,utility,video"},
                    {"name": "NCCL_NET", "value": "Socket"},
                    {"name": "NCCL_NET_PLUGIN", "value": "none"},
                    {"name": "WANDB_MODE", "value": "offline"},
                ],
            },
        }
        out_path = REPO / "tmp" / name / "baige_job.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest.append({
            "id": exp["id"],
            "job_name": name,
            "job_name_len": len(name),
            "pool_id": POOL_ID,
            "queue_id": QUEUE_ID,
            "gpu_resource": GPU_RESOURCE,
            "gpus": exp["gpus"],
            "cpus": exp["cpus"],
            "memory_gib": exp["memory_gib"],
            "shm_gib": exp["shm_gib"],
            "output_dir": str(CKPT_ROOT / name),
            "total_steps": exp["total_steps"],
            "desc": exp["desc"],
            "job_json": str(out_path),
        })
    manifest_path = REPO / "tmp" / "v6_collab_matrix_20261227.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest_path": str(manifest_path), "jobs": manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
