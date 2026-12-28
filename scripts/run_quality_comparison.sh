#!/usr/bin/env bash
# Four single-GPU replicas: two baseline and two final-checkpoint workers.
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "${BASH_SOURCE[0]}")/.."
model="${MODEL_ID:-/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B}"
adapter="${ADAPTER:-/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261119-600episodes-v2/v1-20261119-131722/checkpoint-258}"
dataset="${EVAL_DATASET:-data/v3_120s_motion_proxy_600episodes_per_action/val.jsonl}"
output="${EVAL_OUTPUT:-output/quality_comparison_20261119_v2_4gpu}"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$PWD/.cache/modelscope}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ -z "${CC:-}" && -x "$PWD/.cache/triton-toolchain/bin/cc" ]]; then
  export CC="$PWD/.cache/triton-toolchain/bin/cc"
fi
test -s "$dataset"
test -s "$adapter/adapter_model.safetensors"
args=(--model "$model" --adapter "$adapter" --dataset "$dataset" --output-dir "$output")
if [[ -n "${EVAL_REUSE_BASELINE:-}" ]]; then
  test -s "$EVAL_REUSE_BASELINE"
  args+=(--reuse-baseline "$EVAL_REUSE_BASELINE")
elif [[ -s output/ei-songlinze-qwen35-eval-20261120-600episodes/baseline.jsonl ]]; then
  args+=(--reuse-baseline output/ei-songlinze-qwen35-eval-20261120-600episodes/baseline.jsonl)
fi
if [[ -n "${EVAL_REUSE_CHECKPOINT:-}" ]]; then
  test -s "$EVAL_REUSE_CHECKPOINT"
  args+=(--reuse-checkpoint "$EVAL_REUSE_CHECKPOINT")
fi
exec "$python_bin" -u scripts/run_parallel_quality.py "${args[@]}"
