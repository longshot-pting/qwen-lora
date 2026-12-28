#!/usr/bin/env bash
# Unified launcher for v6 Collaborative LoRA Experiments 1, 2, and 3 (ms-swift 4.1.3 on envs/glove-qwen35).
# Supports:
#   bash scripts/run_v6_swift_exp.sh <exp1_4b_vid448|exp2_4b_kf1024|exp3_27b_kf1024_hsdp2> --check-only
#   bash scripts/run_v6_swift_exp.sh <exp1_4b_vid448|exp2_4b_kf1024|exp3_27b_kf1024_hsdp2> --dry-run
#   bash scripts/run_v6_swift_exp.sh <exp1_4b_vid448|exp2_4b_kf1024|exp3_27b_kf1024_hsdp2> memory-probe
#   bash scripts/run_v6_swift_exp.sh <exp1_4b_vid448|exp2_4b_kf1024|exp3_27b_kf1024_hsdp2> train
set -euo pipefail

exp="${1:-}"
action="${2:---check-only}"

case "$exp" in
  exp1_4b_vid448|exp2_4b_kf1024|exp3_27b_kf1024_hsdp2) ;;
  *)
    echo "Usage: bash scripts/run_v6_swift_exp.sh {exp1_4b_vid448|exp2_4b_kf1024|exp3_27b_kf1024_hsdp2} {--check-only|--dry-run|memory-probe|train}" >&2
    exit 2
    ;;
esac

case "$action" in
  --check-only|--dry-run|memory-probe|train) ;;
  *)
    echo "Invalid action '$action'. Expected --check-only, --dry-run, memory-probe, or train." >&2
    exit 2
    ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_dir="/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/envs/glove-qwen35"
py_bin="$env_dir/bin/python"
swift_bin="$env_dir/bin/swift"
ckpt_root="/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora"
base_root="/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models"

use_hsdp2=0
case "$exp" in
  exp1_4b_vid448)
    job_name="ei-songlinze-qwen35-sft-20261227-v6-4b-vid448"
    probe_name="ei-songlinze-qwen35-test-20261227-v6-4b-vid448"
    model_id="$base_root/Qwen3.5-4B"
    dataset_dir="$repo_root/data/v5_collab_video_448_20261227"
    image_max_tokens=512
    ;;
  exp2_4b_kf1024)
    job_name="ei-songlinze-qwen35-sft-20261227-v6-4b-kf1024"
    probe_name="ei-songlinze-qwen35-test-20261227-v6-4b-kf1024"
    model_id="$base_root/Qwen3.5-4B"
    dataset_dir="$repo_root/data/v5_collab_video_448_kf1024_20261227"
    image_max_tokens=576
    ;;
  exp3_27b_kf1024_hsdp2)
    job_name="ei-songlinze-qwen35-sft-20261227-v6-27b-kf1024-hsdp2"
    probe_name="ei-songlinze-qwen35-test-20261227-v6-27b-kf1024-hsdp2"
    model_id="$base_root/Qwen3.8-27B"
    dataset_dir="$repo_root/data/v5_collab_video_448_kf1024_20261227"
    image_max_tokens=576
    use_hsdp2=1
    ;;
esac

nproc="${NPROC_PER_NODE:-4}"
if [[ "$use_hsdp2" == 1 && "$nproc" != 4 ]]; then
  echo "HSDP2 (dp_replicate=2, dp_shard=2) requires NPROC_PER_NODE=4, got $nproc" >&2
  exit 2
fi

if [[ "$nproc" == 4 ]]; then
  train_jsonl="$dataset_dir/train_4gpu.jsonl"
  probe_jsonl="$dataset_dir/memory_probe_4gpu.jsonl"
  grad_accum="${GRAD_ACCUM:-4}"
elif [[ "$nproc" == 8 ]]; then
  train_jsonl="$dataset_dir/train_8gpu.jsonl"
  probe_jsonl="$dataset_dir/memory_probe_8gpu.jsonl"
  grad_accum="${GRAD_ACCUM:-2}"
else
  echo "Unsupported NPROC_PER_NODE=$nproc (expected 4 or 8)" >&2
  exit 2
fi
val_jsonl="$dataset_dir/val.jsonl"

if [[ "$action" == memory-probe ]]; then
  output_dir="${OUTPUT_DIR:-$repo_root/output/$probe_name}"
  active_train="$probe_jsonl"
  active_val="$probe_jsonl"
  epochs=2
  save_strategy=no
  eval_steps=1
  train_shuffle=false
  if [[ "$use_hsdp2" == 1 ]]; then
    probe_hsdp="$repo_root/output/$probe_name/hsdp2_probe_input.jsonl"
    mkdir -p "$(dirname "$probe_hsdp")"
    "$py_bin" "$repo_root/scripts/hsdp2_experiment.py" prepare-probe --source "$probe_jsonl" --output "$probe_hsdp"
    active_train="$probe_hsdp"
    grad_accum=4
  else
    grad_accum=1
  fi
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
  save_strategy=epoch
  eval_steps="${EVAL_STEPS:-100}"
  train_shuffle=true
fi

# Guard against running live GPU training on Baidu development machines (a800-1763 etc.)
if [[ "$action" == train || "$action" == memory-probe ]]; then
  host_name="$(hostname)"
  if [[ "$host_name" == *DevMachine* || -z "${AIHC_JOB_ID:-}${SLURM_JOB_ID:-}${ALLOW_CLUSTER_CONTAINER:-}" ]]; then
    echo "Refusing to run GPU training outside AIHC/Slurm job container (hostname=$host_name)." >&2
    exit 2
  fi
fi

# Clear any pod-level single-process RANK/WORLD_SIZE injected by AIHC PyTorchJob replicas=1
# so ms-swift spawns a clean NPROC_PER_NODE local torchrun group.
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE

export PATH="$env_dir/bin:$PATH"
export IMAGE_MAX_TOKEN_NUM="$image_max_tokens"
export MAX_LENGTH=65536
export QWEN35_VISION_CHUNK_PATCHES="${QWEN35_VISION_CHUNK_PATCHES:-16384}"
export NPROC_PER_NODE="$nproc"
export HF_HUB_OFFLINE=1
export MODELSCOPE_CACHE="$repo_root/.cache/modelscope"
export HF_HOME="$repo_root/.cache/huggingface"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MEMORY_LOG_DIR="$output_dir"
export LIBER_METRICS_DIR="$output_dir"

test -x "$py_bin" || { echo "Missing Python: $py_bin" >&2; exit 1; }
test -x "$swift_bin" || { echo "Missing swift CLI: $swift_bin" >&2; exit 1; }
test -d "$model_id" || { echo "Missing base model directory: $model_id" >&2; exit 1; }
test -s "$active_train" || { echo "Missing train JSONL: $active_train" >&2; exit 1; }
test -s "$active_val" || { echo "Missing val JSONL: $active_val" >&2; exit 1; }
test -d "$ckpt_root" && test -w "$ckpt_root" || { echo "Checkpoint root not writable: $ckpt_root" >&2; exit 1; }

# Full 46k-file rglob link scan runs during --check-only / --dry-run; in container train, verify JSONL SHA-256 digests fast
if [[ "$action" == --check-only || "$action" == --dry-run ]]; then
  "$py_bin" "$repo_root/scripts/check_v6_collab_datasets.py" --dataset "$dataset_dir" --mode structure >/dev/null
else
  "$py_bin" - "$dataset_dir" <<'PY'
import hashlib, json, sys
from pathlib import Path
ds = Path(sys.argv[1])
rep = json.loads((ds / "native_video.json").read_text(encoding="utf-8"))
for fn, exp in rep["files"].items():
    with (ds / fn).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == exp, f"SHA mismatch: {fn}"
PY
fi

total_steps="$("$py_bin" - "$active_train" "$nproc" "$grad_accum" "$epochs" <<'PY'
import math, sys
rows = sum(1 for ln in open(sys.argv[1], encoding="utf-8") if ln.strip())
nproc, accum, epochs = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
assert rows > 0 and rows % nproc == 0, f"rows={rows} not divisible by nproc={nproc}"
batches_per_rank = rows // nproc
steps_per_epoch = math.ceil(batches_per_rank / accum)
print(steps_per_epoch * epochs)
PY
)"

plugins=(
  "$repo_root/scripts/qwen35_collab_template.py"
  "$repo_root/scripts/qwen35_collab_chunks.py"
  "$repo_root/scripts/gpu_memory_callback.py"
  "$repo_root/scripts/liber_metrics_callback.py"
)
callbacks=(rank_memory liber_metrics)
extra_args=()
grad_ckpt=true

if [[ "$use_hsdp2" == 1 ]]; then
  fsdp_cfg="$repo_root/scripts/v5_video_27b_hsdp2.json"
  test -s "$fsdp_cfg" || { echo "Missing HSDP2 config: $fsdp_cfg" >&2; exit 1; }
  grad_ckpt=false
  export ACCELERATE_USE_PARALLELISM_CONFIG=true
  export PARALLELISM_CONFIG_DP_REPLICATE_SIZE=2
  export PARALLELISM_CONFIG_DP_SHARD_SIZE=2
  export PARALLELISM_CONFIG_TP_SIZE=1
  export PARALLELISM_CONFIG_CP_SIZE=1
  export PARALLELISM_CONFIG_SP_SIZE=1
  export FSDP_STATE_DICT_TYPE=SHARDED_STATE_DICT
  export FSDP_IGNORED_MODULES='.*\.visual(?:\..*)?'
  export FSDP_OFFLOAD_PARAMS=false
  export FSDP_ACTIVATION_CHECKPOINTING_OFFLOAD=false
  export FSDP_TRANSFORMER_CLS_TO_WRAP=Qwen3_5DecoderLayer
  plugins+=("$repo_root/scripts/hsdp2_runtime.py")
  callbacks=(rank_memory hsdp2_contract liber_metrics)
  extra_args+=(--fsdp "$fsdp_cfg" --save_only_model false)
fi

cmd=(
  "$swift_bin" sft
  --model "$model_id"
  --tuner_type lora
  --lora_rank 16
  --lora_alpha 64
  --target_modules all-linear
  --dataset "$active_train"
  --val_dataset "$active_val"
  --enable_thinking false
  --add_non_thinking_prefix true
  --loss_scale ignore_empty_think
  --use_logits_to_keep true
  --torch_dtype bfloat16
  --num_train_epochs "$epochs"
  --per_device_train_batch_size 1
  --per_device_eval_batch_size 1
  --gradient_accumulation_steps "$grad_accum"
  --learning_rate "${LEARNING_RATE:-1e-4}"
  --lr_scheduler_type cosine
  --warmup_ratio 0.05
  --optim adamw_torch
  --weight_decay 0.1
  --max_grad_norm 1.0
  --seed 42
  --data_seed 42
  --gradient_checkpointing "$grad_ckpt"
  --packing false
  --freeze_vit true
  --freeze_aligner true
  --max_length 65536
  --save_strategy "$save_strategy"
  --save_total_limit 3
  --eval_strategy steps
  --eval_steps "$eval_steps"
  --logging_steps 1
  --dataset_num_proc 1
  --dataloader_num_workers 2
  --train_dataloader_shuffle "$train_shuffle"
  --output_dir "$output_dir"
  "${extra_args[@]}"
  --callbacks "${callbacks[@]}"
  --external_plugins "${plugins[@]}"
)

if [[ "$action" == --check-only || "$action" == --dry-run ]]; then
  "$py_bin" - "$exp" "$job_name" "$model_id" "$dataset_dir" "$active_train" "$active_val" "$output_dir" "$nproc" "$grad_accum" "$epochs" "$total_steps" "$image_max_tokens" "$use_hsdp2" <<'PY'
import json, sys
exp, job_name, model_id, dataset_dir, tr, va, out, nproc, accum, epochs, steps, img_tok, hsdp2 = sys.argv[1:]
assert len(job_name) <= 63, f"Job name > 63 chars: {job_name}"
print(json.dumps({
    "preflight": "ok",
    "experiment": exp,
    "job_name": job_name,
    "job_name_len": len(job_name),
    "model": model_id,
    "dataset_dir": dataset_dir,
    "train_jsonl": tr,
    "val_jsonl": va,
    "output_dir": out,
    "nproc_per_node": int(nproc),
    "grad_accum": int(accum),
    "effective_global_batch": int(nproc) * int(accum),
    "epochs": int(epochs),
    "estimated_total_steps": int(steps),
    "image_max_token_num": int(img_tok),
    "hsdp2": bool(int(hsdp2)),
}, ensure_ascii=False, indent=2))
PY
  if [[ "$action" == --dry-run ]]; then
    printf 'COMMAND: '
    printf '%q ' "${cmd[@]}"
    printf '\n'
  fi
  exit 0
fi

mkdir -p "$output_dir"
lock_file="$output_dir/.train.lock"
exec 9>"$lock_file"
if ! flock -n 9; then
  echo "Another training process already holds lock $lock_file" >&2
  exit 2
fi

cp -f "$repo_root/data/training_exclusions.json" "$output_dir/training_exclusions.json"
cp -f "$dataset_dir/native_video.json" "$output_dir/native_video.json"
exec > >(tee -a "$output_dir/train.log") 2>&1
printf 'START %s job=%s total_steps=%s output_dir=%s\n' "$(date -Is)" "$job_name" "$total_steps" "$output_dir"
status=0
"${cmd[@]}" || status=$?
if (( status != 0 )); then
  "$py_bin" - "$output_dir" "$status" <<'PY'
import json, sys, time
from pathlib import Path
p = Path(sys.argv[1]) / "metrics.jsonl"
with p.open("a", encoding="utf-8") as f:
    f.write(json.dumps({"event": "train_failed", "error": f"swift sft exited with code {sys.argv[2]}", "wall_time": time.time()}) + "\n")
PY
fi
printf 'END %s exit=%d\n' "$(date -Is)" "$status"
exit "$status"
