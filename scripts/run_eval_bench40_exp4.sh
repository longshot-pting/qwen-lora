#!/usr/bin/env bash
# Closed-loop Bench40 New GT evaluation launcher for Exp 4 (`Qwen4-35B-A3B` best_adapter.safetensors).
# Auto-detects CUDA driver major version (loads NVIDIA cuda-compat-13-1 on driver 535/570/580 A800 nodes;
# native driver on B200/B300 nodes) and shards 40 episodes across parallel GPU workers:
#   - 4x A800-80GB -> 2 parallel workers (2 GPUs = 160 GiB VRAM per worker, 20 episodes/worker)
#   - 2x A800-80GB -> 1 worker (2 GPUs = 160 GiB VRAM, 40 episodes)
#   - N x B200-180GB -> N parallel workers (1 GPU = 180 GiB VRAM per worker)
set -euo pipefail

action="${1:---check-only}"
case "$action" in
  --check-only|--dry-run|run) ;;
  *)
    echo "Usage: bash scripts/run_eval_bench40_exp4.sh {--check-only|--dry-run|run}" >&2
    exit 2
    ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_dir="/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/envs/glove-qwen4"
py_bin="$env_dir/bin/python"
compat_dir="/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/envs/dagger-a800-cu130-compat-20261111/compat-package/usr/local/cuda-13.1/compat"

base_model="/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/huangyuyan/Qwen4-35B-A3B"
adapter="${EVAL_ADAPTER:-/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261227-v6-qwen4-35ba3b-kf1024/best_adapter.safetensors}"
bundle="$repo_root/data/benchmark40_collab_20261227"
job_name="ei-songlinze-qwen35-test-20261228-bench40-exp4-qwen4"
output_dir="${EVAL_OUTPUT:-$repo_root/output/$job_name}"

ffmpeg_bin_dir="/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/envs/obj4d-track/bin"
export PATH="$env_dir/bin:$ffmpeg_bin_dir:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=0
export FLA_TILELANG=0
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

test -x "$py_bin" || { echo "Missing Python: $py_bin" >&2; exit 1; }
command -v ffprobe >/dev/null || { echo "Missing ffprobe on PATH" >&2; exit 1; }
test -d "$base_model" || { echo "Missing base model: $base_model" >&2; exit 1; }
test -s "$adapter" || { echo "Missing adapter checkpoint: $adapter" >&2; exit 1; }
test -s "$bundle/dataset.json" || { echo "Missing Bench40 bundle: $bundle" >&2; exit 1; }

if [[ "$action" == --check-only || "$action" == --dry-run ]]; then
  "$py_bin" "$repo_root/scripts/eval_bench40_collab.py" \
    --check-only \
    --bundle "$bundle" \
    --engine qwen4 \
    --keyframes \
    --base-model "$base_model" \
    --adapter "$adapter" \
    --output-dir "$output_dir" \
    --num-workers "${NUM_EVAL_WORKERS:-2}"
  exit 0
fi

host_name="$(hostname)"
if [[ "$host_name" == *DevMachine* || -z "${AIHC_JOB_ID:-}${SLURM_JOB_ID:-}${ALLOW_CLUSTER_CONTAINER:-}" ]]; then
  echo "Refusing to run GPU evaluation on development machine ($host_name)." >&2
  exit 2
fi

driver_major="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk 'NR == 1 { split($0, v, "."); print v[1] }')"
case "$driver_major" in
  535|550|560|570|575|580)
    if [[ -d "$compat_dir" ]]; then
      export LD_LIBRARY_PATH="$compat_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    elif [[ -d "/usr/local/cuda-13.1/compat" ]]; then
      export LD_LIBRARY_PATH="/usr/local/cuda-13.1/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    ;;
esac

mkdir -p "$output_dir"
lock_file="$output_dir/.eval.lock"
exec 9>"$lock_file"
if ! flock -n 9; then
  echo "Another evaluation process holds lock $lock_file" >&2
  exit 2
fi

export HF_HOME="$output_dir/.cache/hf"
export TRITON_CACHE_DIR="$output_dir/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$output_dir/.cache/inductor"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

exec > >(tee -a "$output_dir/eval.log") 2>&1

stage_tmp=""
cleanup_eval() {
  local code=$?
  trap - EXIT
  if [[ -n "$stage_tmp" && -d "$stage_tmp" ]]; then
    rm -rf -- "$stage_tmp" || true
  fi
  if (( code != 0 )); then
    "$py_bin" - "$output_dir" "$code" <<'PY' || true
import json, sys, time
from pathlib import Path
with (Path(sys.argv[1]) / "metrics.jsonl").open("a", encoding="utf-8") as f:
    f.write(json.dumps({"event": "train_failed", "error": f"Bench40 eval exited with code {sys.argv[2]}", "wall_time": time.time()}) + "\n")
PY
  fi
  printf 'END %s exit=%d\n' "$(date -Is)" "$code"
  sleep 0.2
  exit "$code"
}
trap cleanup_eval EXIT

printf 'START %s job=%s driver_major=%s adapter=%s\n' "$(date -Is)" "$job_name" "$driver_major" "$adapter"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | awk 'END { print NR }')"
vram_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk 'NR == 1 { gsub(/ /, ""); print }')"

load_model="$base_model"
shm_avail="$(df -B1 --output=avail /dev/shm 2>/dev/null | tail -1 | tr -d ' ' || echo 0)"
if [[ "$shm_avail" =~ ^[0-9]+$ ]] && (( shm_avail >= 150 * 1024 * 1024 * 1024 )); then
  stage_tmp="$(mktemp -d /dev/shm/qwen4-eval-XXXXXXXX)"
  printf '[STAGE] Staging Qwen4-35B-A3B to %s\n' "$stage_tmp"
  cp -a "$base_model/." "$stage_tmp/"
  load_model="$stage_tmp"
fi

if (( vram_mib >= 140000 )); then
  gpus_per_worker=1
else
  gpus_per_worker=2
fi
num_workers=$(( gpu_count / gpus_per_worker ))
if (( num_workers < 1 )); then
  echo "Insufficient GPUs ($gpu_count x ${vram_mib}MiB) for Qwen4-35B-A3B (needs >=140GiB per worker)" >&2
  exit 2
fi

printf '[PLAN] gpu_count=%d vram_mib=%d gpus_per_worker=%d num_workers=%d\n' "$gpu_count" "$vram_mib" "$gpus_per_worker" "$num_workers"

pids=()
for (( w = 0; w < num_workers; w++ )); do
  if (( gpus_per_worker == 1 )); then
    vis="$w"
  else
    g0=$(( w * 2 ))
    g1=$(( w * 2 + 1 ))
    vis="${g0},${g1}"
  fi
  CUDA_VISIBLE_DEVICES="$vis" "$py_bin" "$repo_root/scripts/eval_bench40_collab.py" \
    --bundle "$bundle" \
    --engine qwen4 \
    --keyframes \
    --base-model "$load_model" \
    --adapter "$adapter" \
    --output-dir "$output_dir" \
    --worker-index "$w" \
    --num-workers "$num_workers" \
    --lora-rank 32 \
    --lora-alpha 64 \
    > "$output_dir/worker_${w}.log" 2>&1 &
  pids+=("$!")
done

status=0
for (( w = 0; w < num_workers; w++ )); do
  if ! wait "${pids[$w]}"; then
    echo "[ERROR] Worker $w failed; tail of worker_${w}.log:" >&2
    tail -n 40 "$output_dir/worker_${w}.log" >&2 || true
    status=1
  fi
done
if (( status != 0 )); then
  exit "$status"
fi

"$py_bin" "$repo_root/scripts/eval_bench40_collab.py" \
  --merge-only \
  --bundle "$bundle" \
  --keyframes \
  --base-model "$base_model" \
  --adapter "$adapter" \
  --output-dir "$output_dir"
