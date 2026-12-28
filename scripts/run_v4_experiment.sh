#!/usr/bin/env bash
# Defaults match the actual 600-episode v3 args.json; start from the base model.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/v4_training_config.sh"
case "${1:-train}" in
  train|memory-probe) ;;
  *) echo 'Usage: bash scripts/run_v4_experiment.sh {train|memory-probe}' >&2; exit 2 ;;
esac
export DATASET_DIR="${DATASET_DIR:-$QWEN_V4_DATASET_DIR}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-$QWEN_V4_IMAGE_MAX_TOKEN_NUM}"
export MODEL_ID="${MODEL_ID:-/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}" EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
export GRAD_ACCUM="${GRAD_ACCUM:-4}" EPOCHS="${EPOCHS:-3}"
export LEARNING_RATE="${LEARNING_RATE:-1e-4}" LR_SCHEDULER_TYPE="${LR_SCHEDULER_TYPE:-cosine}"
export WARMUP_RATIO="${WARMUP_RATIO:-0.05}" OPTIM="${OPTIM:-adamw_torch}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}" MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
export SEED="${SEED:-42}" DATA_SEED="${DATA_SEED:-42}"
export LORA_RANK="${LORA_RANK:-8}" LORA_ALPHA="${LORA_ALPHA:-32}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}" PACKING="${PACKING:-false}"
export MAX_LENGTH="${MAX_LENGTH:-65536}" USE_LOGITS_TO_KEEP="${USE_LOGITS_TO_KEEP:-true}"
export SAVE_STRATEGY="${SAVE_STRATEGY:-epoch}" EVAL_STEPS="${EVAL_STEPS:-50}"
export TRAIN_DATASET="${TRAIN_DATASET:-$DATASET_DIR/train_4gpu.jsonl}"
export OUTPUT_DIR="${OUTPUT_DIR:-$QWEN_CHECKPOINT_ROOT/$QWEN_V4_TRAIN_JOB_NAME}"
export MEMORY_PROBE_OUTPUT="${MEMORY_PROBE_OUTPUT:-$repo_root/output/$QWEN_V4_PROBE_JOB_NAME}"
"${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/check_v4_training.py" \
  --dataset "$DATASET_DIR" --image-max-tokens "$IMAGE_MAX_TOKEN_NUM" --max-length "$MAX_LENGTH"
exec bash "$repo_root/scripts/run_observed_only_experiment.sh" "${1:-train}"
