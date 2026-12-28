#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/full_episode_probe_config.sh"
mode="${1:-memory-probe}"
case "$mode" in
  preflight|memory-probe) ;;
  *) echo 'Usage: run_full_episode_probe.sh {preflight|memory-probe}' >&2; exit 2 ;;
esac
probe_python="${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}"
export DATASET_DIR="${DATASET_DIR:-$QWEN_FULL_PROBE_DATASET}"
"$probe_python" "$repo_root/scripts/full_episode_probe.py" check --dataset "$DATASET_DIR"
if [[ "$mode" == preflight ]]; then exit 0; fi
# This resource probe has a separate immutable contract, not window_checks_v1.
unset QWEN_TRAINING_PROTOCOL
export QWEN35_NATIVE_VIDEO=0
export MODEL_ID=/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B
export TRAIN_DATASET="$DATASET_DIR/memory_probe_4gpu.jsonl"
export OUTPUT_DIR="${MEMORY_PROBE_OUTPUT:-$repo_root/output/$QWEN_FULL_PROBE_JOB_NAME}"
export MEMORY_LOG_DIR="$OUTPUT_DIR"
export TUNER_TYPE=lora LORA_RANK=16 LORA_ALPHA=64 NPROC_PER_NODE=4
export TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUM=1 EPOCHS=1 MAX_STEPS=2
export LEARNING_RATE=1e-4 LR_SCHEDULER_TYPE=constant WARMUP_RATIO=0
export OPTIM=adamw_torch WEIGHT_DECAY=0.1 MAX_GRAD_NORM=1.0 SEED=42 DATA_SEED=42
export GRADIENT_CHECKPOINTING=true PACKING=false USE_LOGITS_TO_KEEP=true
export IMAGE_MAX_TOKEN_NUM=512 MAX_LENGTH="$QWEN_FULL_PROBE_MAX_LENGTH" QWEN35_VISION_CHUNK_PATCHES=16384
export SAVE_STRATEGY=no EVAL_STRATEGY=no TRAIN_SHUFFLE=false RECORD_RANK_MEMORY=1
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  if [[ -e "$OUTPUT_DIR/train.completed" || -e "$OUTPUT_DIR/train.failed" ]]; then
    echo 'Existing probe run found; use an independent retry task name/output directory.' >&2
    exit 2
  fi
  "$probe_python" "$repo_root/scripts/full_episode_probe.py" pin --dataset "$DATASET_DIR" --output "$OUTPUT_DIR"
  # Driver memory includes allocations not visible in PyTorch's allocator metrics.
  monitor_pid=
  if command -v nvidia-smi >/dev/null; then
    (
      while true; do
        nvidia-smi --query-gpu=timestamp,index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits
        sleep 5
      done
    ) >>"$OUTPUT_DIR/nvidia_smi.csv" 2>&1 &
    monitor_pid=$!
  fi
  finish_probe() {
    local exit_status=$?
    trap - EXIT
    if [[ -n "$monitor_pid" ]]; then kill "$monitor_pid" 2>/dev/null || true; fi
    if [[ "$exit_status" == 0 ]]; then
      date -u +%FT%TZ >"$OUTPUT_DIR/train.completed"
    else
      printf '%s\n' "$exit_status" >"$OUTPUT_DIR/train.failed"
    fi
    exit "$exit_status"
  }
  trap finish_probe EXIT
fi
bash "$repo_root/scripts/train.sh"
