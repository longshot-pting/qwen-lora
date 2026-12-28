#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/scripts/v5_training_config.sh"
mode="${1:-preflight}"
case "$mode" in preflight|train|memory-probe) ;;
  *) echo 'Expected preflight, train or memory-probe' >&2; exit 2 ;;
esac
export DATASET_DIR="${DATASET_DIR:-$root/data/v5_native_video_rank16}"
export MODEL_ID=/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B
export QWEN35_NATIVE_VIDEO=1 QWEN35_MERGER_TRAINING=1
export NPROC_PER_NODE=4 LORA_RANK=16 LORA_ALPHA=64
export TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUM=4 EPOCHS=3
export LEARNING_RATE=1e-4 ALIGNER_LR=1e-5 LR_SCHEDULER_TYPE=cosine WARMUP_RATIO=0.05
export OPTIM=adamw_torch WEIGHT_DECAY=0.1 MAX_GRAD_NORM=1.0 SEED=42 DATA_SEED=42
export GRADIENT_CHECKPOINTING=true PACKING=false USE_LOGITS_TO_KEEP=true
export IMAGE_MAX_TOKEN_NUM=512 MAX_LENGTH=65536 QWEN35_VISION_CHUNK_PATCHES=16384
export SAVE_STRATEGY=epoch SAVE_TOTAL_LIMIT=3 EVAL_STRATEGY=steps EVAL_STEPS=100
export RECORD_RANK_MEMORY=1
python="${PROTOCOL_PYTHON:-$root/.venv/bin/python}"
"$python" "$root/scripts/check_v5_native_video.py" --dataset "$DATASET_DIR"
if [[ "$mode" == preflight ]]; then
  exec "$python" "$root/scripts/preflight_v5_video_merger.py" --dataset "$DATASET_DIR" \
    --output "$QWEN_V5_VIDEO_MERGER_PREFLIGHT_DIR"
fi
if [[ "$mode" == train ]]; then
  export TRAIN_DATASET="$DATASET_DIR/train_4gpu.jsonl"
  export OUTPUT_DIR="${OUTPUT_DIR:-$QWEN_CHECKPOINT_ROOT/$QWEN_V5_VIDEO_MERGER_TRAIN_JOB_NAME}"
  case "$OUTPUT_DIR/" in "$QWEN_CHECKPOINT_ROOT/"*) ;;
    *) echo 'Formal checkpoints must use QWEN_CHECKPOINT_ROOT.' >&2; exit 2 ;;
  esac
  unset MAX_STEPS TRAIN_SHUFFLE
else
  export TRAIN_DATASET="$DATASET_DIR/memory_probe_4gpu.jsonl"
  export OUTPUT_DIR="${MEMORY_PROBE_OUTPUT:-$root/output/$QWEN_V5_VIDEO_MERGER_PROBE_JOB_NAME}"
  # Same long-sample probe as v5-video; repeat once to include AdamW state.
  export GRAD_ACCUM=1 EPOCHS=2 SAVE_STRATEGY=no EVAL_STRATEGY=no TRAIN_SHUFFLE=false
  MAX_STEPS="$("$python" - "$TRAIN_DATASET" <<'PY'
import sys
n = sum(1 for s in open(sys.argv[1]) if s.strip())
assert n > 0 and n % 4 == 0
print(2 * n // 4)
PY
)"
  export MAX_STEPS
fi
export MEMORY_LOG_DIR="$OUTPUT_DIR"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  if [[ -e "$OUTPUT_DIR/merger_experiment_snapshot" ]]; then
    echo 'Existing merger experiment found; use an independent retry directory.' >&2; exit 2
  fi
  "$python" "$root/scripts/preflight_v5_video_merger.py" --dataset "$DATASET_DIR" \
    --output "$OUTPUT_DIR/merger_experiment_snapshot" --snapshot-only
fi
exec bash "$root/scripts/train_v5_video_merger.sh"
