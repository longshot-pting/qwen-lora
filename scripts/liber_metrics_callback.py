"""ms-swift TrainerCallback writing `metrics.jsonl` for `liber-train-ops` Feishu 2h cards.

Dual-writes `metrics.jsonl` and `latest_checkpoint.json` to both `args.output_dir` (which ms-swift
versions as `v0-YYYYMMDD-HHMMSS`) and `LIBER_METRICS_DIR` / parent `<QWEN_CHECKPOINT_ROOT>/<job_name>`,
so `liber-train-ops watch --run-dir <QWEN_CHECKPOINT_ROOT>/<job_name>` reads live metrics immediately.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time

import torch
from swift.callbacks import TrainerCallback, callbacks_map

_SWIFT_VER_RE = re.compile(r"^v\d+-\d{8}-\d{6}$")


class LiberMetricsCallback(TrainerCallback):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_step_time: float | None = None

    @staticmethod
    def _is_rank0() -> bool:
        return int(os.environ.get("RANK", "0")) == 0

    @staticmethod
    def _target_dirs(output_dir: str) -> list[Path]:
        out = Path(output_dir).resolve()
        dirs = [out]
        env_dir = os.environ.get("LIBER_METRICS_DIR")
        if env_dir:
            ep = Path(env_dir).resolve()
            if ep not in dirs:
                dirs.append(ep)
        if _SWIFT_VER_RE.match(out.name) and out.parent not in dirs:
            dirs.append(out.parent)
        return dirs

    def _append(self, output_dir: str, payload: dict) -> None:
        if not self._is_rank0():
            return
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        for d in self._target_dirs(output_dir):
            d.mkdir(parents=True, exist_ok=True)
            with (d / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(line)

    def _write_latest_ckpt(self, output_dir: str, payload: dict) -> None:
        if not self._is_rank0():
            return
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        for d in self._target_dirs(output_dir):
            d.mkdir(parents=True, exist_ok=True)
            (d / "latest_checkpoint.json").write_text(text, encoding="utf-8")

    def on_train_begin(self, args, state, control, **kwargs):
        self._last_step_time = time.monotonic()
        self._append(
            args.output_dir,
            {
                "event": "train_start",
                "stage": "sft",
                "total_steps": int(state.max_steps),
                "swift_output_dir": str(args.output_dir),
                "wall_time": time.time(),
            },
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or not self._is_rank0():
            return
        now = time.monotonic()
        if "loss" in logs:
            sec_per_step = (
                round(now - self._last_step_time, 3)
                if self._last_step_time is not None and now > self._last_step_time
                else None
            )
            self._last_step_time = now
            mem_gb = (
                round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
                if torch.cuda.is_available()
                else None
            )
            self._append(
                args.output_dir,
                {
                    "event": "train_step",
                    "zero_based": False,
                    "stage": "sft",
                    "step": int(state.global_step),
                    "total_steps": int(state.max_steps),
                    "epoch": round(float(state.epoch or 0.0), 4),
                    "loss/total": float(logs["loss"]),
                    "lr": logs.get("learning_rate"),
                    "grad_norm": logs.get("grad_norm"),
                    "sec_per_step": sec_per_step,
                    "mem_alloc_gb": mem_gb,
                    "wall_time": time.time(),
                },
            )
        elif "eval_loss" in logs:
            self._append(
                args.output_dir,
                {
                    "event": "eval_step",
                    "step": int(state.global_step),
                    "total_steps": int(state.max_steps),
                    "eval_loss": float(logs["eval_loss"]),
                    "wall_time": time.time(),
                },
            )

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        self._write_latest_ckpt(
            args.output_dir,
            {
                "global_step": int(state.global_step),
                "checkpoint_dir": str(ckpt_dir),
                "wall_time": time.time(),
            },
        )

    def on_train_end(self, args, state, control, **kwargs):
        event_name = "sft_done" if os.environ.get("LIBER_CHAINED_EVAL") == "1" else "train_done"
        self._append(
            args.output_dir,
            {
                "event": event_name,
                "stage": "sft",
                "step": int(state.global_step),
                "total_steps": int(state.max_steps),
                "swift_output_dir": str(args.output_dir),
                "wall_time": time.time(),
            },
        )


callbacks_map["liber_metrics"] = LiberMetricsCallback
