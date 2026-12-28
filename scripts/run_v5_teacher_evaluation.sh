#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
action="${1:-run}"
if [[ "$action" == run && "${DRY_RUN:-0}" == 1 ]]; then action=preflight; fi
case "$action" in preflight|run|resume|merge) ;; *) echo 'Usage: run_v5_teacher_evaluation.sh {preflight|run|resume|merge}' >&2; exit 2 ;; esac
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export IMAGE_MAX_TOKEN_NUM=512
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$PWD/.cache/modelscope}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -z "${CC:-}" && -x "$PWD/.cache/triton-toolchain/bin/cc" ]] \
    && ! command -v gcc >/dev/null && ! command -v clang >/dev/null; then
  export CC="$PWD/.cache/triton-toolchain/bin/cc"
fi
command=("${PYTHON_BIN:-.venv/bin/python}" -u scripts/evaluate_v5_teacher.py "$action"
  --max-new-tokens "${EVAL_MAX_NEW_TOKENS:-8192}")
if [[ -n "${EVAL_OUTPUT:-}" ]]; then command+=(--output-dir "$EVAL_OUTPUT"); fi
if [[ -n "${EVAL_BUNDLE_DIR:-}" ]]; then command+=(--bundle-dir "$EVAL_BUNDLE_DIR"); fi
if [[ -n "${EVAL_DEVICES:-}" ]]; then command+=(--devices "$EVAL_DEVICES"); fi
exec "${command[@]}"
