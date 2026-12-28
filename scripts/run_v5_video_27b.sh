#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/scripts/v5_video_27b_config.sh"
variant="${QWEN27B_PARALLEL:-ddp}"
case "$variant" in ddp|hsdp2) ;;
  *) echo 'QWEN27B_PARALLEL must be ddp or hsdp2' >&2; exit 2 ;;
esac
train_name="$QWEN_V5_27B_TRAIN_JOB_NAME"
probe_name="$QWEN_V5_27B_PROBE_JOB_NAME"
preflight_dir="$QWEN_V5_27B_PREFLIGHT_DIR"
if [[ "$variant" == hsdp2 ]]; then
  train_name="$QWEN_V5_27B_HSDP_TRAIN_JOB_NAME"
  probe_name="$QWEN_V5_27B_HSDP_PROBE_JOB_NAME"
  preflight_dir="$QWEN_V5_27B_HSDP_PREFLIGHT_DIR"
fi
mode="${1:-preflight}"
case "$mode" in preflight|train|memory-probe) ;;
  *) echo 'Expected preflight, train or memory-probe' >&2; exit 2 ;;
esac
export DATASET_DIR="${DATASET_DIR:-$QWEN_V5_27B_DATASET}" MODEL_ID="$QWEN_V5_27B_MODEL"
export QWEN35_NATIVE_VIDEO=1 NPROC_PER_NODE=4 TUNER_TYPE=lora
export LORA_RANK=16 LORA_ALPHA=64 TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUM=4 EPOCHS=3
export LEARNING_RATE=1e-4 LR_SCHEDULER_TYPE=cosine WARMUP_RATIO=0.05
export OPTIM=adamw_torch WEIGHT_DECAY=0.1 MAX_GRAD_NORM=1.0 SEED=42 DATA_SEED=42
export GRADIENT_CHECKPOINTING=true PACKING=false USE_LOGITS_TO_KEEP=true
export IMAGE_MAX_TOKEN_NUM=512 MAX_LENGTH=65536 QWEN35_VISION_CHUNK_PATCHES=16384
export SAVE_STRATEGY=epoch SAVE_TOTAL_LIMIT=3 EVAL_STRATEGY=steps EVAL_STEPS=100 RECORD_RANK_MEMORY=1
if [[ "$variant" == hsdp2 ]]; then
  export QWEN27B_HSDP2=1 FSDP_CONFIG="$root/scripts/v5_video_27b_hsdp2.json"
  export GRADIENT_CHECKPOINTING=false
  export ACCELERATE_USE_PARALLELISM_CONFIG=true
  export PARALLELISM_CONFIG_DP_REPLICATE_SIZE=2 PARALLELISM_CONFIG_DP_SHARD_SIZE=2
  export PARALLELISM_CONFIG_TP_SIZE=1 PARALLELISM_CONFIG_CP_SIZE=1 PARALLELISM_CONFIG_SP_SIZE=1
  # The installed Trainer forwards only part of fsdp_config to Accelerate.
  export FSDP_STATE_DICT_TYPE=SHARDED_STATE_DICT FSDP_IGNORED_MODULES='.*\.visual(?:\..*)?'
  export FSDP_OFFLOAD_PARAMS=false FSDP_ACTIVATION_CHECKPOINTING_OFFLOAD=false
  export FSDP_TRANSFORMER_CLS_TO_WRAP=Qwen3_5DecoderLayer
  if [[ -z "${CC:-}" && -x "$root/.cache/triton-toolchain/bin/cc" ]]; then
    export CC="$root/.cache/triton-toolchain/bin/cc"
  fi
fi
python="${PROTOCOL_PYTHON:-$root/.venv/bin/python}"
"$python" "$root/scripts/check_v5_native_video.py" --dataset "$DATASET_DIR"
"$python" - "$DATASET_DIR/native_video.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
assert report['frame_size'] == [512, 448] and report['video_spatial_tokens'] == 224
PY
if [[ "$mode" == preflight ]]; then
  exec "$python" "$root/scripts/preflight_v5_video_27b.py" --dataset "$DATASET_DIR" \
    --output "$preflight_dir" --variant "$variant"
fi
if [[ "$mode" == train ]]; then
  export TRAIN_DATASET="$DATASET_DIR/train_4gpu.jsonl"
  export VAL_DATASET="$DATASET_DIR/val.jsonl"
  export OUTPUT_DIR="${OUTPUT_DIR:-$QWEN_CHECKPOINT_ROOT/$train_name}"
  case "$OUTPUT_DIR/" in "$QWEN_CHECKPOINT_ROOT/"*) ;;
    *) echo 'Formal checkpoints must use QWEN_CHECKPOINT_ROOT.' >&2; exit 2 ;;
  esac
  unset MAX_STEPS TRAIN_SHUFFLE
else
  export TRAIN_DATASET="$DATASET_DIR/memory_probe_4gpu.jsonl"
  export VAL_DATASET="$DATASET_DIR/memory_probe_4gpu.jsonl"
  export OUTPUT_DIR="${MEMORY_PROBE_OUTPUT:-$root/output/$probe_name}"
  # Replay every long input after AdamW initializes its state. Validate the
  # long validation count example too; no checkpoint is saved by the probe.
  export GRAD_ACCUM=1 EPOCHS=2 SAVE_STRATEGY=no EVAL_STEPS=1 TRAIN_SHUFFLE=false
  MAX_STEPS="$("$python" - "$TRAIN_DATASET" <<'PY'
import sys
n = sum(1 for line in open(sys.argv[1]) if line.strip())
assert n > 0 and n % 4 == 0
print(2 * n // 4)
PY
)"
  export MAX_STEPS
  if [[ "$variant" == hsdp2 ]]; then
    "$python" "$root/scripts/hsdp2_experiment.py" prepare-probe \
      --source "$TRAIN_DATASET" --output "$QWEN_V5_27B_HSDP_PROBE_INPUT"
    export TRAIN_DATASET="$QWEN_V5_27B_HSDP_PROBE_INPUT" GRAD_ACCUM=4
    # Four microbatches per long sample; replay after optimizer state exists.
  fi
fi
export MEMORY_LOG_DIR="$OUTPUT_DIR"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  if [[ -e "$OUTPUT_DIR/experiment_snapshot" ]]; then
    echo 'Existing experiment found; select an independent retry directory.' >&2; exit 2
  fi
  "$python" "$root/scripts/preflight_v5_video_27b.py" --dataset "$DATASET_DIR" \
    --output "$OUTPUT_DIR/experiment_snapshot" --variant "$variant" --snapshot-only
fi
exec bash "$root/scripts/train.sh"
