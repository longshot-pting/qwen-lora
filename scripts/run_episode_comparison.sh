#!/usr/bin/env bash
# Two baseline replicas and two SFT replicas, with whole episodes as work units.
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "${BASH_SOURCE[0]}")/.."
model="${MODEL_ID:-/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B}"
adapter="${ADAPTER:-/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261119-600episodes-v2/v1-20261119-131722/checkpoint-258}"
dataset="${EVAL_DATASET:-data/v3_120s_motion_proxy_600episodes_per_action/val.jsonl}"
output="${EVAL_OUTPUT:-output/quality_comparison_20261120_600episodes_closedloop}"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
source scripts/activate_ffmpeg.sh
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$PWD/.cache/modelscope}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ -z "${CC:-}" && -x "$PWD/.cache/triton-toolchain/bin/cc" ]]; then
  export CC="$PWD/.cache/triton-toolchain/bin/cc"
fi
test -s "$dataset"
test -s "$adapter/adapter_model.safetensors"
exec "$python_bin" -u scripts/evaluate_episode_comparison.py \
  --model "$model" --adapter "$adapter" --dataset "$dataset" --output-dir "$output" \
  --image-max-token-num "${IMAGE_MAX_TOKEN_NUM:-256}" \
  --max-new-tokens "${EVAL_MAX_NEW_TOKENS:-8192}"
