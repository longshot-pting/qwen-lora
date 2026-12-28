#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/current_training_dataset.sh"
mode="${1:-train}"
case "$mode" in
  train|memory-probe) ;;
  *) echo "Usage: bash scripts/run_observed_only_experiment.sh {train|memory-probe}" >&2; exit 2 ;;
esac
export DATASET_DIR="${DATASET_DIR:-$QWEN_DEFAULT_DATASET_DIR}"
export MODEL_ID="${MODEL_ID:-/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-$QWEN_DEFAULT_IMAGE_MAX_TOKEN_NUM}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
export GRAD_ACCUM="${GRAD_ACCUM:-4}" EPOCHS="${EPOCHS:-3}"
export SAVE_STRATEGY="${SAVE_STRATEGY:-epoch}" EVAL_STEPS="${EVAL_STEPS:-50}"
export MAX_LENGTH="${MAX_LENGTH:-65536}" RECORD_RANK_MEMORY=1
export TRAIN_DATASET="${TRAIN_DATASET:-$DATASET_DIR/train_4gpu.jsonl}"
export OUTPUT_DIR="${OUTPUT_DIR:-$QWEN_CHECKPOINT_ROOT/$QWEN_DEFAULT_TRAIN_JOB_NAME}"
if [[ "$mode" == memory-probe ]]; then
  export TRAIN_DATASET="$DATASET_DIR/memory_probe_4gpu.jsonl"
  export EPOCHS=1 SAVE_STRATEGY=no EVAL_STEPS=1000000 TRAIN_SHUFFLE=false
  export OUTPUT_DIR="${MEMORY_PROBE_OUTPUT:-$repo_root/output/$QWEN_DEFAULT_PROBE_JOB_NAME}"
  if [[ "${TUNER_TYPE:-lora}" == full ]]; then
    # Replay the same 16 long samples after AdamW has initialized its state.
    export MAX_STEPS=2
  else
    export GRAD_ACCUM=1
    # Every selected request runs a full forward/backward pass once.
    export MAX_STEPS
    MAX_STEPS="$(python3 - "$TRAIN_DATASET" "$NPROC_PER_NODE" <<'PY'
import sys
n = sum(1 for _ in open(sys.argv[1]))
world = int(sys.argv[2])
assert n and n % world == 0, (n, world)
print(n // world)
PY
)"
  fi
fi
exec bash "$repo_root/scripts/train.sh"
