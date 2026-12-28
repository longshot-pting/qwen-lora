#!/usr/bin/env bash
# Base Qwen3.5-4B, with the same v3 prompts, images and closed-loop pipeline.
set -euo pipefail
export EVAL_MODEL_ROLE=baseline
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_v3_episode_evaluation.sh"
