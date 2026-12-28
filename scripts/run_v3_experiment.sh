#!/usr/bin/env bash
# Qwen-owned v3 prompts, strict80/core4 windows and 512 visual tokens per sheet.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$repo_root/scripts/run_observed_only_experiment.sh" "${1:-train}"
