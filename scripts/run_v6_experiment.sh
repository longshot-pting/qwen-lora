#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/v6_training_config.sh"
mode="${1:-train}"
case "$mode" in
  train) ;;
  memory-probe) export EVAL_STRATEGY=no ;;
  *) echo 'Usage: run_v6_experiment.sh {train|memory-probe}' >&2; exit 2 ;;
esac
export DATASET_DIR="${DATASET_DIR:-$QWEN_V6_DATASET_DIR}"
export OUTPUT_DIR="${OUTPUT_DIR:-$QWEN_CHECKPOINT_ROOT/$QWEN_V6_TRAIN_JOB_NAME}"
export MEMORY_PROBE_OUTPUT="${MEMORY_PROBE_OUTPUT:-$repo_root/output/$QWEN_V6_PROBE_JOB_NAME}"
export QWEN_TRAINING_PROTOCOL=window_checks_v1 QWEN35_NATIVE_VIDEO=0
export TUNER_TYPE=lora LORA_RANK=16 LORA_ALPHA=64 NPROC_PER_NODE=4
export TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUM=4 EPOCHS=3
export LEARNING_RATE=1e-4 LR_SCHEDULER_TYPE=cosine WARMUP_RATIO=0.05
export OPTIM=adamw_torch WEIGHT_DECAY=0.1 MAX_GRAD_NORM=1.0 SEED=42 DATA_SEED=42
export GRADIENT_CHECKPOINTING=true PACKING=false USE_LOGITS_TO_KEEP=true
export IMAGE_MAX_TOKEN_NUM=512 MAX_LENGTH=65536 QWEN35_VISION_CHUNK_PATCHES=16384
export SAVE_STRATEGY=epoch SAVE_TOTAL_LIMIT=3 EVAL_STEPS=100
if [[ "$mode" == train ]]; then
  export EVAL_STRATEGY=steps
  unset MAX_STEPS TRAIN_SHUFFLE
  case "$OUTPUT_DIR/" in "$QWEN_CHECKPOINT_ROOT/"*) ;;
    *) echo 'Formal v6 checkpoints must use QWEN_CHECKPOINT_ROOT.' >&2; exit 2 ;;
  esac
fi
exec bash "$repo_root/scripts/run_observed_only_experiment.sh" "$mode"
