#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/v8_training_config.sh"
mode="${1:-preflight}"
case "$mode" in preflight|train|memory-probe) ;;
  *) echo 'Usage: run_v8_experiment.sh {preflight|train|memory-probe}' >&2; exit 2 ;;
esac
protocol_python="${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}"
export DATASET_DIR="${DATASET_DIR:-$QWEN_V8_DATASET_DIR}"
export QWEN_TRAINING_PROTOCOL=fullvideo_binary_v8_v1 QWEN35_NATIVE_VIDEO=0
export MODEL_ID=/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B
export TUNER_TYPE=lora LORA_RANK=16 LORA_ALPHA=64 NPROC_PER_NODE=4
export TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUM=4 EPOCHS=3
export LEARNING_RATE=1e-4 LR_SCHEDULER_TYPE=cosine WARMUP_RATIO=0.05
export OPTIM=adamw_torch WEIGHT_DECAY=0.1 MAX_GRAD_NORM=1.0 SEED=42 DATA_SEED=42
export GRADIENT_CHECKPOINTING=true PACKING=false USE_LOGITS_TO_KEEP=true
export IMAGE_MAX_TOKEN_NUM=512 MAX_LENGTH="$QWEN_V8_MAX_LENGTH" QWEN35_VISION_CHUNK_PATCHES=16384
# Equal check weights; error prose is auxiliary. Count-review LM weight stays 1.
export QWEN_JOINT_CLS_WEIGHT=1.0 QWEN_JOINT_LM_WEIGHT=0.2
export SAVE_STRATEGY=epoch SAVE_TOTAL_LIMIT=3 EVAL_STRATEGY=steps EVAL_STEPS=100
export RECORD_RANK_MEMORY=1
"$protocol_python" "$repo_root/scripts/fullvideo_binary_dataset.py" check --dataset "$DATASET_DIR"
if [[ "$mode" == preflight ]]; then
  exec "$protocol_python" "$repo_root/scripts/preflight_v8.py" --dataset "$DATASET_DIR"
fi
if [[ "$mode" == train ]]; then
  export TRAIN_DATASET="$DATASET_DIR/train_4gpu.jsonl"
  export OUTPUT_DIR="${OUTPUT_DIR:-$QWEN_CHECKPOINT_ROOT/$QWEN_V8_TRAIN_JOB_NAME}"
  case "$OUTPUT_DIR/" in "$QWEN_CHECKPOINT_ROOT/"*) ;;
    *) echo 'Formal v8 checkpoints must use QWEN_CHECKPOINT_ROOT.' >&2; exit 2 ;;
  esac
  unset MAX_STEPS TRAIN_SHUFFLE
else
  export TRAIN_DATASET="$DATASET_DIR/memory_probe_4gpu.jsonl"
  export OUTPUT_DIR="${MEMORY_PROBE_OUTPUT:-$repo_root/output/$QWEN_V8_PROBE_JOB_NAME}"
  export GRAD_ACCUM=1 EPOCHS=1 MAX_STEPS=2 WARMUP_RATIO=0 LR_SCHEDULER_TYPE=constant
  export SAVE_STRATEGY=no EVAL_STRATEGY=no TRAIN_SHUFFLE=false
fi
export MEMORY_LOG_DIR="$OUTPUT_DIR"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  # Independent experiments only. Resume requires a separate explicit entry.
  if [[ -e "$OUTPUT_DIR/train.started" || -e "$OUTPUT_DIR/train.completed" || -e "$OUTPUT_DIR/train.failed" ]]; then
    echo 'Existing v8 run found; use an independent retry task name/output directory.' >&2
    exit 2
  fi
  mkdir -p "$OUTPUT_DIR"
  date -u +%FT%TZ >"$OUTPUT_DIR/train.started"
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
  finish_run() {
    local status=$?
    trap - EXIT
    if [[ -n "$monitor_pid" ]]; then kill "$monitor_pid" 2>/dev/null || true; fi
    if [[ "$status" == 0 ]]; then date -u +%FT%TZ >"$OUTPUT_DIR/train.completed"
    else printf '%s\n' "$status" >"$OUTPUT_DIR/train.failed"; fi
    exit "$status"
  }
  trap finish_run EXIT
fi
bash "$repo_root/scripts/train_v8.sh"
