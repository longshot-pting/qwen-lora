#!/usr/bin/env bash
# Launcher for Experiment 4 (`Qwen4-35B-A3B` FSDP2 + cpu_ngram + 1024x576 keyframes on 8xB200).
# Supports:
#   bash scripts/run_v6_qwen4_35b_kf1024.sh --check-only
#   bash scripts/run_v6_qwen4_35b_kf1024.sh --dry-run
#   bash scripts/run_v6_qwen4_35b_kf1024.sh memory-probe
#   bash scripts/run_v6_qwen4_35b_kf1024.sh train
set -euo pipefail

action="${1:---check-only}"
case "$action" in
  --check-only|--dry-run|memory-probe|train) ;;
  *)
    echo "Usage: bash scripts/run_v6_qwen4_35b_kf1024.sh {--check-only|--dry-run|memory-probe|train}" >&2
    exit 2
    ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_dir="/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/envs/glove-qwen4"
py_bin="$env_dir/bin/python"
model_dir="/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/huangyuyan/Qwen4-35B-A3B"
dataset_dir="$repo_root/data/v5_collab_video_448_kf1024_20261227"
ckpt_root="/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora"
job_name="ei-songlinze-qwen35-sft-20261227-v6-qwen4-35ba3b-kf1024"
probe_name="ei-songlinze-qwen35-test-20261227-v6-qwen4-35ba3b-kf1024"

nproc="${NPROC_PER_NODE:-8}"
if [[ "$nproc" == 8 ]]; then
  train_jsonl="$dataset_dir/train_8gpu.jsonl"
  probe_jsonl="$dataset_dir/memory_probe_8gpu.jsonl"
  grad_accum="${GRAD_ACCUM:-2}"
elif [[ "$nproc" == 4 ]]; then
  train_jsonl="$dataset_dir/train_4gpu.jsonl"
  probe_jsonl="$dataset_dir/memory_probe_4gpu.jsonl"
  grad_accum="${GRAD_ACCUM:-4}"
else
  echo "Expected NPROC_PER_NODE=8 (or 4), got $nproc" >&2
  exit 2
fi
val_jsonl="$dataset_dir/val.jsonl"

if [[ "$action" == memory-probe ]]; then
  output_dir="${OUTPUT_DIR:-$repo_root/output/$probe_name}"
  active_train="$probe_jsonl"
  active_val="$probe_jsonl"
  epochs=1
  grad_accum=1
  max_steps=6
  val_limit=16
else
  output_dir="${OUTPUT_DIR:-$ckpt_root/$job_name}"
  case "$output_dir/" in
    "$ckpt_root/"*) ;;
    *)
      echo "Formal checkpoint output_dir must reside under $ckpt_root, got $output_dir" >&2
      exit 2
      ;;
  esac
  active_train="$train_jsonl"
  active_val="$val_jsonl"
  epochs="${EPOCHS:-3}"
  max_steps=0
  val_limit="${VAL_LIMIT:-256}"
fi

if [[ "$action" == train || "$action" == memory-probe ]]; then
  host_name="$(hostname)"
  if [[ "$host_name" == *DevMachine* || -z "${AIHC_JOB_ID:-}${SLURM_JOB_ID:-}${ALLOW_CLUSTER_CONTAINER:-}" ]]; then
    echo "Refusing to run GPU training outside AIHC/Slurm job container (hostname=$host_name)." >&2
    exit 2
  fi
fi

export PATH="$env_dir/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=0
export FLA_TILELANG=0
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

test -x "$py_bin" || { echo "Missing Python: $py_bin" >&2; exit 1; }
test -d "$model_dir" || { echo "Missing Qwen4-35B-A3B model dir: $model_dir" >&2; exit 1; }
test -s "$active_train" || { echo "Missing train JSONL: $active_train" >&2; exit 1; }
test -s "$active_val" || { echo "Missing val JSONL: $active_val" >&2; exit 1; }
test -d "$ckpt_root" && test -w "$ckpt_root" || { echo "Checkpoint root not writable: $ckpt_root" >&2; exit 1; }

common_args=(
  --job-name "$job_name"
  --model "$model_dir"
  --dataset "$dataset_dir"
  --train-jsonl "$active_train"
  --val-jsonl "$active_val"
  --output-dir "$output_dir"
  --world-size-expected "$nproc"
  --epochs "$epochs"
  --grad-accum "$grad_accum"
  --lr "${LEARNING_RATE:-1e-4}"
  --lora-rank "${LORA_RANK:-32}"
  --lora-alpha "${LORA_ALPHA:-64}"
  --block-size 4096
  --vision-chunk-patches 16384
  --eval-steps "${EVAL_STEPS:-100}"
  --val-limit "$val_limit"
  --max-steps "$max_steps"
)

if [[ "$action" == --check-only || "$action" == --dry-run ]]; then
  "$py_bin" "$repo_root/scripts/train_qwen4_collab_fsdp2.py" --check-only "${common_args[@]}"
  if [[ "$action" == --dry-run ]]; then
    printf 'COMMAND: %q -m torch.distributed.run --standalone --nproc_per_node=%q %q ' "$py_bin" "$nproc" "$repo_root/scripts/train_qwen4_collab_fsdp2.py"
    printf '%q ' "${common_args[@]}"
    printf '\n'
  fi
  exit 0
fi

unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE

mkdir -p "$output_dir"
lock_file="$output_dir/.train.lock"
exec 9>"$lock_file"
if ! flock -n 9; then
  echo "Another training process already holds lock $lock_file" >&2
  exit 2
fi

cp -f "$repo_root/data/training_exclusions.json" "$output_dir/training_exclusions.json"
cp -f "$dataset_dir/native_video.json" "$output_dir/native_video.json"
export HF_HOME="$output_dir/.cache/hf"
export TRITON_CACHE_DIR="$output_dir/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$output_dir/.cache/inductor"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

exec > >(tee -a "$output_dir/train.log") 2>&1

stage_tmp=""
cleanup_stage() {
  local code=$?
  trap - EXIT
  if [[ -n "$stage_tmp" && -d "$stage_tmp" ]]; then
    rm -rf -- "$stage_tmp" || true
  fi
  printf 'END %s exit=%d\n' "$(date -Is)" "$code"
  exit "$code"
}
trap cleanup_stage EXIT

staged_args=()
shm_avail="$(df -B1 --output=avail /dev/shm 2>/dev/null | tail -1 | tr -d ' ' || echo 0)"
if [[ "$shm_avail" =~ ^[0-9]+$ ]] && (( shm_avail >= 170 * 1024 * 1024 * 1024 )); then
  stage_tmp="$(mktemp -d /dev/shm/qwen4-stage-XXXXXXXX)"
  printf '[STAGE] Staging Qwen4-35B-A3B to %s (/dev/shm avail=%s bytes)\n' "$stage_tmp" "$shm_avail"
  cp -a "$model_dir/." "$stage_tmp/"
  staged_args=(--staged-model "$stage_tmp")
  printf '[STAGE] Completed local RAM staging at %s\n' "$(date -Is)"
fi

printf '[START] %s job=%s nproc=%s output_dir=%s\n' "$(date -Is)" "$job_name" "$nproc" "$output_dir"
"$py_bin" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="$nproc" \
  "$repo_root/scripts/train_qwen4_collab_fsdp2.py" \
  "${common_args[@]}" \
  "${staged_args[@]}"
