#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/v5_training_config.sh"
mode="${1:-train}"
case "$mode" in
  train|memory-probe) ;;
  *) echo 'Usage: bash scripts/run_v5_experiment.sh {train|memory-probe} [rank16|full|full-3ep]' >&2; exit 2 ;;
esac
train_job_name="$QWEN_V5_TRAIN_JOB_NAME"
probe_job_name="$QWEN_V5_PROBE_JOB_NAME"
case "${2:-}" in
  '') ;;
  rank16)
    export LORA_RANK="$QWEN_V5_RANK16_LORA_RANK" LORA_ALPHA="$QWEN_V5_RANK16_LORA_ALPHA"
    train_job_name="$QWEN_V5_RANK16_TRAIN_JOB_NAME"
    probe_job_name="$QWEN_V5_RANK16_PROBE_JOB_NAME"
    ;;
  full|full-3ep)
    export TUNER_TYPE=full NPROC_PER_NODE=8 TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUM=2
    export EPOCHS=1 LEARNING_RATE=1e-5 QWEN35_NATIVE_VIDEO=0
    train_job_name="$QWEN_V5_FULL_TRAIN_JOB_NAME"
    probe_job_name="$QWEN_V5_FULL_PROBE_JOB_NAME"
    if [[ "${2:-}" == full-3ep ]]; then
      export EPOCHS=3
      train_job_name="$QWEN_V5_FULL_3EP_TRAIN_JOB_NAME"
    fi
    ;;
  *) echo 'Usage: bash scripts/run_v5_experiment.sh {train|memory-probe} [rank16|full|full-3ep]' >&2; exit 2 ;;
esac

export DATASET_DIR="${DATASET_DIR:-$QWEN_V5_DATASET_DIR}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-$QWEN_V5_IMAGE_MAX_TOKEN_NUM}"
export MAX_LENGTH="${MAX_LENGTH:-$QWEN_V5_MAX_LENGTH}"
export QWEN35_VISION_CHUNK_PATCHES="${QWEN35_VISION_CHUNK_PATCHES:-$QWEN_V5_VISION_CHUNK_PATCHES}"
export OUTPUT_DIR="${OUTPUT_DIR:-$QWEN_CHECKPOINT_ROOT/$train_job_name}"
export MEMORY_PROBE_OUTPUT="${MEMORY_PROBE_OUTPUT:-$repo_root/output/$probe_job_name}"
export EVAL_STEPS="${EVAL_STEPS:-100}" SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-3}"
if [[ "$mode" == memory-probe ]]; then
  # ms-swift forces final-step evaluation whenever an evaluation strategy is enabled.
  export EVAL_STRATEGY=no
fi

"${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/check_v5_training.py" \
  --dataset "$DATASET_DIR" --image-max-tokens "$IMAGE_MAX_TOKEN_NUM" --max-length "$MAX_LENGTH"
exec bash "$repo_root/scripts/run_observed_only_experiment.sh" "$mode"
