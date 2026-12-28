#!/usr/bin/env bash
set -euo pipefail
# Fork of the frozen shared launcher; keep v5/v6 source contracts unchanged.
[[ "${QWEN_TRAINING_PROTOCOL:-}" == fullvideo_joint_v7_v1 ]] || {
  echo 'Use run_v7_experiment.sh to configure this dedicated launcher.' >&2
  exit 2
}

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/current_training_dataset.sh"
dataset_dir="${DATASET_DIR:-$QWEN_DEFAULT_DATASET_DIR}"
train_dataset="${TRAIN_DATASET:-${dataset_dir}/train.jsonl}"
output_dir="${OUTPUT_DIR:-$QWEN_CHECKPOINT_ROOT/qwen3_5_4b_subtask_checks_v2}"
model_id="${MODEL_ID:-Qwen/Qwen3.5-4B}"
# Keep hub downloads and ms-swift's lock files on a writable filesystem.
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${repo_root}/.cache/modelscope}"
export HF_HOME="${HF_HOME:-${repo_root}/.cache/huggingface}"
if [[ -n "${SWIFT_BIN:-}" ]]; then
  swift_bin="${SWIFT_BIN}"
elif [[ -x "${repo_root}/.venv/bin/swift" ]]; then
  swift_bin="${repo_root}/.venv/bin/swift"
else
  swift_bin=swift
fi

if [[ ! -s "$train_dataset" || ! -s "${dataset_dir}/val.jsonl" ]]; then
  echo "Missing training or validation JSONL: $train_dataset or ${dataset_dir}/val.jsonl." >&2
  exit 1
fi

# Exported data must match the Qwen-owned prompt contract before training.
if [[ "${QWEN_TRAINING_PROTOCOL:-}" == fullvideo_joint_v7_v1 ]]; then
  protocol_python="${PROTOCOL_PYTHON:-${repo_root}/.venv/bin/python}"
  "$protocol_python" "$repo_root/scripts/fullvideo_joint_dataset.py" check \
    --dataset "$dataset_dir" --train-dataset "$train_dataset" \
    --image-max-tokens "${IMAGE_MAX_TOKEN_NUM:-512}" --max-length "${MAX_LENGTH:-131072}"
elif [[ "${QWEN_TRAINING_PROTOCOL:-}" == window_checks_v1 ]]; then
  protocol_python="${PROTOCOL_PYTHON:-${repo_root}/.venv/bin/python}"
  "${protocol_python}" "${repo_root}/scripts/v6_dataset.py" check \
    --dataset "$dataset_dir" --train-dataset "$train_dataset" \
    --image-max-tokens "${IMAGE_MAX_TOKEN_NUM:-512}" --max-length "${MAX_LENGTH:-65536}"
elif [[ -f "${dataset_dir}/prompt_contract.json" ]] || \
   { [[ -f "${dataset_dir}/summary.json" ]] && grep -q '"protocol": "subtask_checks_v2"' "${dataset_dir}/summary.json"; }; then
  protocol_python="${PROTOCOL_PYTHON:-${repo_root}/.venv/bin/python}"
  "${protocol_python}" "${repo_root}/scripts/subtask_dataset.py" check \
    --dataset-dir "${dataset_dir}" --train-dataset "${train_dataset}"
fi

# Apply the same episode exclusions as the shared v1-v6 launcher.
exclusion_python="${PROTOCOL_PYTHON:-${repo_root}/.venv/bin/python}"
train_dataset="$("$exclusion_python" "$repo_root/scripts/training_exclusions.py" --input "$train_dataset")"

# Every original frame sheet is retained. This caps model-side image tokens per
# sheet; increase together with MAX_LENGTH if GPU memory permits.
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-$QWEN_DEFAULT_IMAGE_MAX_TOKEN_NUM}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Accelerate imports an installed DeepSpeed while unwrapping LoRA models too.
cuda_root="${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}"
if [[ ! -x "$cuda_root/bin/nvcc" ]]; then
  cuda_root="$repo_root/.cache/cuda-11.8"
  if [[ ! -x "$cuda_root/bin/nvcc" ]] && nvcc_bin=$(command -v nvcc); then
    cuda_root=$(dirname "$(dirname "$(readlink -f "$nvcc_bin")")")
  fi
fi
if [[ -x "$cuda_root/bin/nvcc" ]]; then
  export CUDA_HOME="$cuda_root"
  printf 'CUDA_HOME=%s\n' "$CUDA_HOME"
elif [[ "${TUNER_TYPE:-lora}" == full && "${DRY_RUN:-0}" != 1 ]]; then
  echo 'Missing nvcc for DeepSpeed. Run .venv/bin/python scripts/prepare_v5_full_cuda.py on the shared volume or set CUDA_HOME.' >&2
  exit 1
fi

case "${TUNER_TYPE:-lora}" in
  lora)
    tuner_args=(--tuner_type lora --lora_rank "${LORA_RANK:-8}" --lora_alpha "${LORA_ALPHA:-32}"
      --target_modules all-linear)
    ;;
  full)
    tuner_args=(--tuner_type full --freeze_llm false --deepspeed zero2)
    ;;
  *) echo "Unsupported TUNER_TYPE: $TUNER_TYPE" >&2; exit 2 ;;
esac

command=(
  "${swift_bin}" sft
  --model "${model_id}"
  "${tuner_args[@]}"
  --dataset "$train_dataset"
  --val_dataset "${dataset_dir}/val.jsonl"
  --enable_thinking false
  --add_non_thinking_prefix true
  --loss_scale ignore_empty_think
  # Skip the vocabulary projection for positions with no supervised target.
  --use_logits_to_keep "${USE_LOGITS_TO_KEEP:-true}"
  --torch_dtype bfloat16
  --num_train_epochs "${EPOCHS:-3}"
  --per_device_train_batch_size "${TRAIN_BATCH_SIZE:-1}"
  --per_device_eval_batch_size "${EVAL_BATCH_SIZE:-1}"
  --gradient_accumulation_steps "${GRAD_ACCUM:-4}"
  --learning_rate "${LEARNING_RATE:-1e-4}"
  --lr_scheduler_type "${LR_SCHEDULER_TYPE:-cosine}"
  --optim "${OPTIM:-adamw_torch}"
  --weight_decay "${WEIGHT_DECAY:-0.1}"
  --max_grad_norm "${MAX_GRAD_NORM:-1.0}"
  --seed "${SEED:-42}"
  --data_seed "${DATA_SEED:-42}"
  --gradient_checkpointing "${GRADIENT_CHECKPOINTING:-true}"
  --packing "${PACKING:-false}"
  --freeze_vit true
  --freeze_aligner true
  --max_length "${MAX_LENGTH:-65536}"
  --truncation_strategy delete
  --save_strategy "${SAVE_STRATEGY:-steps}"
  --save_steps "${SAVE_STEPS:-10}"
  --eval_strategy "${EVAL_STRATEGY:-steps}"
  --eval_steps "${EVAL_STEPS:-10}"
  --save_total_limit "${SAVE_TOTAL_LIMIT:-2}"
  --logging_steps 1
  --warmup_ratio "${WARMUP_RATIO:-0.05}"
  --dataset_num_proc 1
  --dataloader_num_workers 2
  --output_dir "${output_dir}"
)

if [[ -n "${MAX_STEPS:-}" ]]; then
  command+=(--max_steps "${MAX_STEPS}")
fi
if [[ -n "${TRAIN_SHUFFLE:-}" ]]; then
  command+=(--train_dataloader_shuffle "$TRAIN_SHUFFLE")
fi
plugins=()
callbacks=()
if [[ "${QWEN_TRAINING_PROTOCOL:-}" == fullvideo_joint_v7_v1 ]]; then
  plugins+=("${repo_root}/scripts/fullvideo_joint_plugin.py")
  callbacks+=(joint_head_contract)
  command+=(--modules_to_save quality_head --padding_free false
    --remove_unused_columns false --prediction_loss_only true)
fi
if [[ "${RECORD_RANK_MEMORY:-0}" == 1 ]]; then
  plugins+=("${repo_root}/scripts/gpu_memory_callback.py")
  callbacks+=(rank_memory)
fi
if [[ -n "${QWEN35_VISION_CHUNK_PATCHES:-}" ]]; then
  [[ "$QWEN35_VISION_CHUNK_PATCHES" =~ ^[1-9][0-9]*$ ]] || {
    echo 'QWEN35_VISION_CHUNK_PATCHES must be a positive integer.' >&2
    exit 2
  }
  export QWEN35_VISION_CHUNK_PATCHES
  if [[ "${QWEN35_NATIVE_VIDEO:-0}" == 1 ]]; then
    plugins+=("${repo_root}/scripts/qwen35_native_template.py" "${repo_root}/scripts/qwen35_native_chunks.py")
  else
    plugins+=("${repo_root}/scripts/qwen35_chunked_vision.py")
  fi
  printf 'QWEN35_VISION_CHUNK_PATCHES=%s\n' "$QWEN35_VISION_CHUNK_PATCHES"
fi
if (( ${#plugins[@]} )); then
  command+=(--external_plugins "${plugins[@]}")
fi
if (( ${#callbacks[@]} )); then
  command+=(--callbacks "${callbacks[@]}")
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${command[@]}"
  printf '\nIMAGE_MAX_TOKEN_NUM=%s\n' "${IMAGE_MAX_TOKEN_NUM}"
  if [[ -n "${NPROC_PER_NODE:-}" ]]; then printf 'NPROC_PER_NODE=%s\n' "$NPROC_PER_NODE"; fi
else
  "$exclusion_python" "$repo_root/scripts/training_exclusions.py" \
    --input "$train_dataset" --pin-output "$output_dir"
  if [[ "${QWEN_TRAINING_PROTOCOL:-}" == fullvideo_joint_v7_v1 ]]; then
    "$protocol_python" "$repo_root/scripts/fullvideo_joint_dataset.py" pin-training \
      --dataset "$dataset_dir" --output "$output_dir"
  elif [[ "${QWEN_TRAINING_PROTOCOL:-}" == window_checks_v1 ]]; then
    "${protocol_python}" "${repo_root}/scripts/v6_dataset.py" pin-training \
      --dataset "$dataset_dir" --output "$output_dir"
  elif [[ -f "${dataset_dir}/prompt_contract.json" ]]; then
    "${protocol_python}" "${repo_root}/scripts/subtask_dataset.py" pin-training \
      --dataset-dir "${dataset_dir}" --training-output "${output_dir}"
  fi
  exec "${command[@]}"
fi
