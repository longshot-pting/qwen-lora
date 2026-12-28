#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export QWEN27B_PARALLEL=hsdp2
exec bash "$root/scripts/run_v5_video_27b.sh" "${1:-preflight}"
