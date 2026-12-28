#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/scripts/v5_training_config.sh"
mode="${1:-train}"
case "$mode" in
  memory-probe) export EVAL_STRATEGY=no ;;
  train) ;;
  *) echo 'Expected train or memory-probe' >&2; exit 2 ;;
esac
export DATASET_DIR="${DATASET_DIR:-$root/data/v5_native_video_rank16}"
export OUTPUT_DIR="${OUTPUT_DIR:-$QWEN_CHECKPOINT_ROOT/ei-songlinze-qwen35-sft-20261204-v5-video-rank16}"
export MEMORY_PROBE_OUTPUT="${MEMORY_PROBE_OUTPUT:-$root/output/ei-songlinze-qwen35-test-20261204-v5-video-rank16}"
export QWEN35_NATIVE_VIDEO=1
export LORA_RANK="$QWEN_V5_RANK16_LORA_RANK" LORA_ALPHA="$QWEN_V5_RANK16_LORA_ALPHA"
export QWEN35_VISION_CHUNK_PATCHES="${QWEN35_VISION_CHUNK_PATCHES:-$QWEN_V5_VISION_CHUNK_PATCHES}"
export MAX_LENGTH="$QWEN_V5_MAX_LENGTH" EVAL_STEPS="${EVAL_STEPS:-100}" SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-3}"
"${PROTOCOL_PYTHON:-$root/.venv/bin/python}" "$root/scripts/check_v5_native_video.py" --dataset "$DATASET_DIR"
exec bash "$root/scripts/run_observed_only_experiment.sh" "$mode"
