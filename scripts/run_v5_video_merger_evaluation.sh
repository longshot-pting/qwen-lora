#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
suite="${1:-validation}"
action="${2:-preflight}"
if [[ "$action" == run && "${DRY_RUN:-0}" == 1 ]]; then action=preflight; fi
case "$action" in run|resume) source scripts/activate_ffmpeg.sh ;;
  preflight|describe|merge) ;;
  *) echo 'Expected describe, preflight, run, resume or merge' >&2; exit 2 ;;
esac
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 IMAGE_MAX_TOKEN_NUM=512
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$PWD/.cache/modelscope}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ ! -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" && -x "$PWD/.cache/cuda-11.8/bin/nvcc" ]]; then
  export CUDA_HOME="$PWD/.cache/cuda-11.8"
fi
if [[ -z "${CC:-}" && -x "$PWD/.cache/triton-toolchain/bin/cc" ]] \
    && ! command -v gcc >/dev/null && ! command -v clang >/dev/null; then
  export CC="$PWD/.cache/triton-toolchain/bin/cc"
fi
adapter="${EVAL_ADAPTER:-/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261211-v5-video-r16-merger/v0-20261212-061202/checkpoint-1407}"
case "$suite" in
  validation)
    command=("${PYTHON_BIN:-.venv/bin/python}" -u scripts/v5_native_video_evaluation.py "$action"
      --full-merger --adapter "$adapter"
      --bundle-dir "${EVAL_BUNDLE_DIR:-$PWD/data/fine_label_v5_eval_20261203}"
      --dataset-dir "${EVAL_VIDEO_DATASET:-$PWD/data/v5_native_video_rank16}"
      --output-dir "${EVAL_OUTPUT:-$PWD/output/ei-songlinze-qwen35-test-20261213-v5-merger-closedloop-retry1}")
    ;;
  benchmark)
    command=("${PYTHON_BIN:-.venv/bin/python}" -u scripts/v5_video_merger_benchmark.py "$action"
      --adapter "$adapter" --bundle "${EVAL_BUNDLE_DIR:-$PWD/data/benchmark_object_sop_visible_l2_40_20261209}"
      --output "${EVAL_OUTPUT:-$PWD/output/ei-songlinze-qwen35-test-20261213-v5-video-merger-bench40}")
    ;;
  *) echo 'Expected validation or benchmark' >&2; exit 2 ;;
esac
command+=(--max-new-tokens "${EVAL_MAX_NEW_TOKENS:-8192}")
if [[ -n "${EVAL_DEVICES:-}" ]]; then command+=(--devices "$EVAL_DEVICES"); fi
exec "${command[@]}"
