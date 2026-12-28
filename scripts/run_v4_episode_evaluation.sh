#!/usr/bin/env bash
# Four single-GPU replicas, partitioned by full episode.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export IMAGE_MAX_TOKEN_NUM=512
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$PWD/.cache/modelscope}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -z "${CC:-}" && -x "$PWD/.cache/triton-toolchain/bin/cc" ]]; then
  export CC="$PWD/.cache/triton-toolchain/bin/cc"
fi
command=("${PYTHON_BIN:-.venv/bin/python}" -u scripts/evaluate_v4_episodes.py
  --output-dir "${EVAL_OUTPUT:-$PWD/output/ei-songlinze-qwen35-test-20261130-1000episodes-v4-closedloop}"
  --max-new-tokens "${EVAL_MAX_NEW_TOKENS:-8192}")
if [[ -n "${MODEL_ID:-}" ]]; then command+=(--model "$MODEL_ID"); fi
if [[ -n "${ADAPTER:-}" ]]; then command+=(--adapter "$ADAPTER"); fi
if [[ -n "${EVAL_DATASET_DIR:-}" ]]; then command+=(--dataset-dir "$EVAL_DATASET_DIR"); fi
if [[ -n "${EVAL_DEVICES:-}" ]]; then command+=(--devices "$EVAL_DEVICES"); fi
case "${1:-run}" in
  plan) command+=(--plan-only) ;;
  resume) command+=(--resume) ;;
  merge) command+=(--merge-only) ;;
  run) if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi ;;
  *) echo 'Usage: bash scripts/run_v4_episode_evaluation.sh {run|plan|resume|merge}' >&2; exit 2 ;;
esac
if [[ " ${command[*]} " != *' --plan-only '* && "${1:-run}" != merge ]]; then
  source scripts/activate_ffmpeg.sh
fi
exec "${command[@]}"
