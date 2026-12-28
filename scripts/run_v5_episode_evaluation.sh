#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
action="${1:-run}"
variant="${2:-rank8}"
if [[ "$action" == run && "${DRY_RUN:-0}" == 1 ]]; then action=preflight; fi
case "$action" in
  run|resume) source scripts/activate_ffmpeg.sh ;;
  preflight|merge) ;;
  *) echo 'Usage: bash scripts/run_v5_episode_evaluation.sh {run|preflight|resume|merge} [rank8|rank16|full]' >&2; exit 2 ;;
esac
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export IMAGE_MAX_TOKEN_NUM=512
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$PWD/.cache/modelscope}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
if [[ ! -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" && -x "$PWD/.cache/cuda-11.8/bin/nvcc" ]]; then
  export CUDA_HOME="$PWD/.cache/cuda-11.8"
fi
if [[ -z "${CC:-}" && -x "$PWD/.cache/triton-toolchain/bin/cc" ]] \
    && ! command -v gcc >/dev/null && ! command -v clang >/dev/null; then
  export CC="$PWD/.cache/triton-toolchain/bin/cc"
fi
command=("${PYTHON_BIN:-.venv/bin/python}" -u scripts/v5_episode_evaluation.py "$action"
  --variant "$variant" --max-new-tokens "${EVAL_MAX_NEW_TOKENS:-8192}")
if [[ -n "${EVAL_OUTPUT:-}" ]]; then command+=(--output-dir "$EVAL_OUTPUT"); fi
if [[ -n "${EVAL_BUNDLE_DIR:-}" ]]; then command+=(--bundle-dir "$EVAL_BUNDLE_DIR"); fi
if [[ -n "${EVAL_DEVICES:-}" ]]; then command+=(--devices "$EVAL_DEVICES"); fi
exec "${command[@]}"
