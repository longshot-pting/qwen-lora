#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
action="${1:-run}"
if [[ "$action" == run && "${DRY_RUN:-0}" == 1 ]]; then action=preflight; fi
case "$action" in
  # Native decoding uses PyAV, but count localization still probes source durations.
  run|resume) source scripts/activate_ffmpeg.sh ;;
  preflight|merge) ;;
  *) echo 'Expected preflight, run, resume or merge' >&2; exit 2 ;;
esac
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$PWD/.cache/modelscope}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
# The shared environment contains DeepSpeed, which Accelerate may import for LoRA.
if [[ ! -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" && -x "$PWD/.cache/cuda-11.8/bin/nvcc" ]]; then
  export CUDA_HOME="$PWD/.cache/cuda-11.8"
fi
if [[ -z "${CC:-}" && -x "$PWD/.cache/triton-toolchain/bin/cc" ]] \
    && ! command -v gcc >/dev/null && ! command -v clang >/dev/null; then
  export CC="$PWD/.cache/triton-toolchain/bin/cc"
fi
command=("${PYTHON_BIN:-.venv/bin/python}" -u scripts/v5_native_video_evaluation.py "$action"
  --max-new-tokens "${EVAL_MAX_NEW_TOKENS:-8192}")
if [[ -n "${EVAL_OUTPUT:-}" ]]; then command+=(--output-dir "$EVAL_OUTPUT"); fi
if [[ -n "${EVAL_BUNDLE_DIR:-}" ]]; then command+=(--bundle-dir "$EVAL_BUNDLE_DIR"); fi
if [[ -n "${EVAL_ADAPTER:-}" ]]; then command+=(--adapter "$EVAL_ADAPTER"); fi
if [[ -n "${EVAL_VIDEO_DATASET:-}" ]]; then command+=(--dataset-dir "$EVAL_VIDEO_DATASET"); fi
if [[ -n "${EVAL_DEVICES:-}" ]]; then command+=(--devices "$EVAL_DEVICES"); fi
exec "${command[@]}"
