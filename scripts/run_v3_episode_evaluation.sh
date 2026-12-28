#!/usr/bin/env bash
# One model replica per GPU; whole episodes are serial work units.
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON_BIN:-.venv/bin/python}"
model="${MODEL_ID:-/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B}"
role="${EVAL_MODEL_ROLE:-v3}"
case "$role" in v3|baseline) ;; *) echo 'EVAL_MODEL_ROLE must be v3 or baseline' >&2; exit 2 ;; esac
adapter="${ADAPTER:-/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261123-600episodes-v3/v0-20261123-125959/checkpoint-351}"
dataset="${EVAL_DATASET:-$PWD/data/subtask_checks_v2_80s_core4_600episodes_per_action/val.jsonl}"
reference="${EVAL_REFERENCE_DATASET:-$PWD/data/v3_120s_motion_proxy_600episodes_per_action/val.jsonl}"
previous="${EVAL_PREVIOUS_PLAN:-$PWD/output/ei-songlinze-qwen35-test-20261120-600episodes-closedloop-retry1/episode_plan.json}"
suffix=closedloop
if [[ "$role" == baseline ]]; then suffix=baseline; fi
output="${EVAL_OUTPUT:-$PWD/output/ei-songlinze-qwen35-test-20261124-600episodes-v3-$suffix-retry1}"
source scripts/activate_ffmpeg.sh
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$PWD/.cache/modelscope}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -z "${CC:-}" && -x "$PWD/.cache/triton-toolchain/bin/cc" ]]; then
  export CC="$PWD/.cache/triton-toolchain/bin/cc"
fi
command=("$python_bin" -u scripts/evaluate_v3_episodes.py --model "$model"
  --dataset "$dataset" --reference-dataset "$reference" --previous-plan "$previous" --output-dir "$output"
  --max-new-tokens "${EVAL_MAX_NEW_TOKENS:-8192}")
if [[ "$role" == baseline ]]; then command+=(--baseline); else command+=(--adapter "$adapter"); fi
if [[ -n "${EVAL_DEVICES:-}" ]]; then command+=(--devices "$EVAL_DEVICES"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
if [[ "${MERGE_ONLY:-0}" == 1 ]]; then command+=(--merge-only); fi
exec "${command[@]}"
