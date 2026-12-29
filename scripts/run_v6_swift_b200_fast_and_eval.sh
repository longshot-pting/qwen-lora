#!/usr/bin/env bash
# B200-180GB High-Throughput Launcher (FLA Triton linear attention + disabled/selective checkpointing
# + unsharded forward ZeRO-2 + 65536-patch ViT batching + 6x persistent prefetch workers)
# chained with automatic 4-GPU Bench40 New GT closed-loop evaluation.
#
# Leaves existing `run_v6_swift_resume_and_eval.sh` and `envs/glove-qwen35` untouched so any live
# running container (`Exp 1`) continues completely undisturbed.
#
# Usage:
#   bash scripts/run_v6_swift_b200_fast_and_eval.sh <exp1_4b_vid448|exp2_4b_kf1024|exp3_27b_kf1024_hsdp2> --check-only
#   bash scripts/run_v6_swift_b200_fast_and_eval.sh <exp1_4b_vid448|exp2_4b_kf1024|exp3_27b_kf1024_hsdp2> --dry-run
#   bash scripts/run_v6_swift_b200_fast_and_eval.sh <exp1_4b_vid448|exp2_4b_kf1024|exp3_27b_kf1024_hsdp2> run
#   bash scripts/run_v6_swift_b200_fast_and_eval.sh <exp1_4b_vid448|exp2_4b_kf1024|exp3_27b_kf1024_hsdp2> eval-only
set -euo pipefail

exp="${1:-}"
action="${2:---check-only}"

case "$exp" in
  exp1_4b_vid448|exp2_4b_kf1024|exp3_27b_kf1024_hsdp2) ;;
  *)
    echo "Usage: bash scripts/run_v6_swift_b200_fast_and_eval.sh {exp1_4b_vid448|exp2_4b_kf1024|exp3_27b_kf1024_hsdp2} {--check-only|--dry-run|run|eval-only}" >&2
    exit 2
    ;;
esac

case "$action" in
  --check-only|--dry-run|run|eval-only) ;;
  *)
    echo "Invalid action '$action'. Expected --check-only, --dry-run, run, or eval-only." >&2
    exit 2
    ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_dir="/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/envs/glove-qwen35"
fla_overlay="/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/envs/qwen35-fla-overlay"
py_bin="$env_dir/bin/python"
swift_bin="$env_dir/bin/swift"
ffmpeg_bin_dir="/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/envs/obj4d-track/bin"
compat_dir="/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/envs/dagger-a800-cu130-compat-20261111/compat-package/usr/local/cuda-13.1/compat"
ckpt_root="/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora"
base_root="/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models"
bundle="$repo_root/data/benchmark40_collab_20261227"

use_hsdp2=0
use_keyframes=0
seed_resume_ckpt=""

case "$exp" in
  exp1_4b_vid448)
    job_name="ei-panting-qwen35-sft-20261229-v6-4b-vid448-fast"
    eval_job_name="ei-panting-qwen35-test-20261229-bench40-exp1-4b-vid448"
    model_id="$base_root/Qwen3.5-4B"
    dataset_dir="$repo_root/data/v5_collab_video_448_20261227"
    image_max_tokens=512
    use_keyframes=0
    if [[ -d "$ckpt_root/ei-panting-qwen35-sft-20261229-v6-4b-vid448/checkpoint-1000" ]]; then
      seed_resume_ckpt="$ckpt_root/ei-panting-qwen35-sft-20261229-v6-4b-vid448/checkpoint-1000"
    else
      seed_resume_ckpt="$ckpt_root/ei-songlinze-qwen35-sft-20261227-v6-4b-vid448/v0-20261227-094121/checkpoint-938"
    fi
    ;;
  exp2_4b_kf1024)
    job_name="ei-panting-qwen35-sft-20261229-v6-4b-kf1024-fast"
    eval_job_name="ei-panting-qwen35-test-20261229-bench40-exp2-4b-kf1024"
    model_id="$base_root/Qwen3.5-4B"
    dataset_dir="$repo_root/data/v5_collab_video_448_kf1024_20261227"
    image_max_tokens=576
    use_keyframes=1
    ;;
  exp3_27b_kf1024_hsdp2)
    job_name="ei-panting-qwen35-sft-20261229-v6-27b-kf1024-fast"
    eval_job_name="ei-panting-qwen35-test-20261229-bench40-exp3-27b-kf1024"
    model_id="$base_root/Qwen3.8-27B"
    dataset_dir="$repo_root/data/v5_collab_video_448_kf1024_20261227"
    image_max_tokens=576
    use_hsdp2=1
    use_keyframes=1
    ;;
esac

nproc="${NPROC_PER_NODE:-4}"
if [[ "$use_hsdp2" == 1 && "$nproc" != 4 ]]; then
  echo "HSDP2 (dp_replicate=2, dp_shard=2) requires NPROC_PER_NODE=4, got $nproc" >&2
  exit 2
fi

if [[ "$nproc" == 4 ]]; then
  train_jsonl="$dataset_dir/train_4gpu.jsonl"
  grad_accum="${GRAD_ACCUM:-4}"
elif [[ "$nproc" == 8 ]]; then
  train_jsonl="$dataset_dir/train_8gpu.jsonl"
  grad_accum="${GRAD_ACCUM:-2}"
else
  echo "Unsupported NPROC_PER_NODE=$nproc (expected 4 or 8)" >&2
  exit 2
fi
val_jsonl="$dataset_dir/val.jsonl"

output_dir="${OUTPUT_DIR:-$ckpt_root/$job_name}"
eval_output_dir="${EVAL_OUTPUT:-$repo_root/output/$eval_job_name}"
case "$output_dir/" in
  "$ckpt_root/"*) ;;
  *)
    echo "Formal checkpoint output_dir must reside under $ckpt_root, got $output_dir" >&2
    exit 2
    ;;
esac

epochs="${EPOCHS:-3}"
save_steps="${SAVE_STEPS:-200}"
eval_steps="${EVAL_STEPS:-100}"
dl_workers="${DATALOADER_NUM_WORKERS:-6}"

if [[ "$action" == run || "$action" == eval-only ]]; then
  host_name="$(hostname)"
  if [[ "$host_name" == *DevMachine* || -z "${AIHC_JOB_ID:-}${SLURM_JOB_ID:-}${ALLOW_CLUSTER_CONTAINER:-}" ]]; then
    echo "Refusing to run GPU training/eval outside AIHC/Slurm job container (hostname=$host_name)." >&2
    exit 2
  fi
fi

unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE

export PATH="$env_dir/bin:$ffmpeg_bin_dir:$PATH"
export PYTHONPATH="$fla_overlay${PYTHONPATH:+:$PYTHONPATH}"
export FLA_TILELANG=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export IMAGE_MAX_TOKEN_NUM="$image_max_tokens"
export MAX_LENGTH=65536
export QWEN35_VISION_CHUNK_PATCHES="${QWEN35_VISION_CHUNK_PATCHES:-65536}"
export NPROC_PER_NODE="$nproc"
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export MODELSCOPE_CACHE="$repo_root/.cache/modelscope"
export HF_HOME="$repo_root/.cache/huggingface"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MEMORY_LOG_DIR="$output_dir"
export LIBER_METRICS_DIR="$output_dir"
export LIBER_CHAINED_EVAL=1

test -x "$py_bin" || { echo "Missing Python: $py_bin" >&2; exit 1; }
test -x "$swift_bin" || { echo "Missing swift CLI: $swift_bin" >&2; exit 1; }
test -d "$fla_overlay/fla" || { echo "Missing FLA Triton overlay: $fla_overlay/fla" >&2; exit 1; }
command -v ffprobe >/dev/null || { echo "Missing ffprobe on PATH" >&2; exit 1; }
test -d "$model_id" || { echo "Missing base model directory: $model_id" >&2; exit 1; }
test -s "$train_jsonl" || { echo "Missing train JSONL: $train_jsonl" >&2; exit 1; }
test -s "$val_jsonl" || { echo "Missing val JSONL: $val_jsonl" >&2; exit 1; }
test -s "$bundle/dataset.json" || { echo "Missing Bench40 bundle: $bundle" >&2; exit 1; }
test -d "$ckpt_root" && test -w "$ckpt_root" || { echo "Checkpoint root not writable: $ckpt_root" >&2; exit 1; }

if [[ -n "$seed_resume_ckpt" ]]; then
  for req_f in adapter_model.safetensors adapter_config.json optimizer.pt scheduler.pt trainer_state.json; do
    test -s "$seed_resume_ckpt/$req_f" || { echo "Missing $req_f in seed resume checkpoint: $seed_resume_ckpt" >&2; exit 1; }
  done
fi

resolve_resume_ckpt() {
  "$py_bin" - "$output_dir" "$seed_resume_ckpt" "$use_hsdp2" <<'PY'
import glob, os, re, sys
out_dir, seed_ckpt, hsdp2 = sys.argv[1], sys.argv[2], int(sys.argv[3])
cands = []
for p in glob.glob(os.path.join(out_dir, "checkpoint-*")):
    m = re.search(r"checkpoint-(\d+)$", p)
    if not m:
        continue
    step = int(m.group(1))
    if not os.path.isfile(os.path.join(p, "trainer_state.json")):
        continue
    if hsdp2:
        if not os.path.isdir(os.path.join(p, "pytorch_model_fsdp_0")):
            continue
    else:
        if not os.path.isfile(os.path.join(p, "adapter_model.safetensors")):
            continue
    cands.append((step, p))
if cands:
    cands.sort()
    print(cands[-1][1])
elif seed_ckpt:
    print(seed_ckpt)
else:
    print("")
PY
}

resume_ckpt="$(resolve_resume_ckpt)"

total_steps="$("$py_bin" - "$train_jsonl" "$nproc" "$grad_accum" "$epochs" <<'PY'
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
  "$repo_root/scripts/qwen35_fla_fastpath.py"
  "$repo_root/scripts/qwen35_collab_template.py"
  "$repo_root/scripts/qwen35_collab_chunks.py"
  "$repo_root/scripts/gpu_memory_callback.py"
  "$repo_root/scripts/liber_metrics_callback.py"
)
callbacks=(rank_memory fla_fastpath_audit liber_metrics)
extra_args=()

# B200-180GB memory-safe acceleration:
# - 4B DDP: `--gradient_checkpointing true` + `QWEN35_DDP_AC_STRIDE=2` (16/32 layers checkpointed, 16/32 un-checkpointed;
#   cuts recomputation by 50% while bounding worst-case 31,052-token peak VRAM to ~127 GiB / 180 GiB) + ddp_find_unused_parameters=false
# - 27B HSDP2: `reshard_after_forward=true` (30ms NVLink5) + `QWEN27B_AC_SKIP_STRIDE=8` (56/64 layers checkpointed, 8/64 un-checkpointed;
#   bounds worst-case 31,923-token peak VRAM to ~144 GiB / 180 GiB)
if [[ "$use_hsdp2" == 1 ]]; then
  grad_ckpt=false
  fsdp_cfg="$repo_root/scripts/v6_video_27b_hsdp2_b200_fast.json"
  test -s "$fsdp_cfg" || { echo "Missing fast HSDP2 config: $fsdp_cfg" >&2; exit 1; }
  export QWEN27B_HSDP2_FAST=1
  export QWEN27B_AC_SKIP_STRIDE="${QWEN27B_AC_SKIP_STRIDE:-8}"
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
  plugins+=("$repo_root/scripts/hsdp2_b200_fast_runtime.py")
  callbacks=(rank_memory fla_fastpath_audit hsdp2_b200_fast_contract liber_metrics)
  extra_args+=(--fsdp "$fsdp_cfg" --save_only_model false)
else
  grad_ckpt=true
  export QWEN35_DDP_AC_STRIDE="${QWEN35_DDP_AC_STRIDE:-2}"
  extra_args+=(--ddp_find_unused_parameters false)
fi

if [[ -n "$resume_ckpt" ]]; then
  extra_args+=(--resume_from_checkpoint "$resume_ckpt")
fi

cmd=(
  "$swift_bin" sft
  --model "$model_id"
  --attn_impl sdpa
  --tuner_type lora
  --lora_rank 16
  --lora_alpha 64
  --target_modules all-linear
  --dataset "$train_jsonl"
  --val_dataset "$val_jsonl"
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
  --add_version false
  --save_strategy steps
  --save_steps "$save_steps"
  --save_total_limit 3
  --eval_strategy steps
  --eval_steps "$eval_steps"
  --logging_steps 1
  --dataset_num_proc 1
  --dataloader_num_workers "$dl_workers"
  --dataloader_persistent_workers true
  --dataloader_prefetch_factor 2
  --train_dataloader_shuffle true
  --output_dir "$output_dir"
  "${extra_args[@]}"
  --callbacks "${callbacks[@]}"
  --external_plugins "${plugins[@]}"
)

eval_kf_args=()
if [[ "$use_keyframes" == 1 ]]; then
  eval_kf_args+=(--keyframes)
fi

if [[ "$action" == --check-only || "$action" == --dry-run ]]; then
  "$py_bin" - "$dataset_dir" <<'PY'
import hashlib, json, sys
from pathlib import Path
ds = Path(sys.argv[1])
rep = json.loads((ds / "native_video.json").read_text(encoding="utf-8"))
for fn, exp_sha in rep["files"].items():
    with (ds / fn).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == exp_sha, f"SHA mismatch: {fn}"
PY
  # Verify FLA overlay files exist cleanly without triggering 40s cold torch import on dev machine
  "$py_bin" - "$fla_overlay" <<'PY'
from pathlib import Path
import sys
ov = Path(sys.argv[1])
for rel in ("fla/__init__.py", "fla/ops/gated_delta_rule/__init__.py", "fla_core-0.6.1.dist-info/METADATA"):
    assert (ov / rel).is_file(), f"Missing FLA overlay file: {ov / rel}"
PY
  "$py_bin" "$repo_root/scripts/eval_bench40_collab.py" \
    --check-only \
    --bundle "$bundle" \
    --engine swift \
    "${eval_kf_args[@]}" \
    --base-model "$model_id" \
    --output-dir "$eval_output_dir" \
    --num-workers 4 >/dev/null
  "$py_bin" - "$exp" "$job_name" "$eval_job_name" "$model_id" "$dataset_dir" "$train_jsonl" "$val_jsonl" "$output_dir" "$eval_output_dir" "$nproc" "$grad_accum" "$epochs" "$total_steps" "$save_steps" "$image_max_tokens" "$use_hsdp2" "$use_keyframes" "$resume_ckpt" "$dl_workers" <<'PY'
import json, os, sys
(
    exp, job_name, eval_job_name, model_id, dataset_dir, tr, va, out, eval_out,
    nproc, accum, epochs, steps, save_steps, img_tok, hsdp2, kf, resume_ckpt, dl_workers
) = sys.argv[1:]
assert len(job_name) <= 63, f"Job name > 63 chars: {job_name}"
assert len(eval_job_name) <= 63, f"Eval job name > 63 chars: {eval_job_name}"
print(json.dumps({
    "preflight": "ok",
    "mode": "b200_fast_fla",
    "experiment": exp,
    "job_name": job_name,
    "job_name_len": len(job_name),
    "eval_job_name": eval_job_name,
    "model": model_id,
    "output_dir": out,
    "eval_output_dir": eval_out,
    "nproc_per_node": int(nproc),
    "grad_accum": int(accum),
    "effective_global_batch": int(nproc) * int(accum),
    "estimated_total_steps": int(steps),
    "fla_triton_fastpath": True,
    "gradient_checkpointing": (
        f"ddp_selective_16_of_32_stride_{os.environ.get('QWEN35_DDP_AC_STRIDE', '2')}"
        if not int(hsdp2)
        else f"hsdp2_selective_56_of_64_skip_stride_{os.environ.get('QWEN27B_AC_SKIP_STRIDE', '8')}"
    ),
    "hsdp2_reshard_after_forward": True if int(hsdp2) else None,
    "vision_chunk_patches": int(os.environ.get("QWEN35_VISION_CHUNK_PATCHES", "65536")),
    "dataloader_num_workers": int(dl_workers),
    "image_max_token_num": int(img_tok),
    "bench40_keyframes": bool(int(kf)),
    "resume_from_checkpoint": resume_ckpt or None,
}, ensure_ascii=False, indent=2))
PY
  if [[ "$action" == --dry-run ]]; then
    printf 'TRAIN_COMMAND: '
    printf '%q ' "${cmd[@]}"
    printf '\n'
  fi
  exit 0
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

"$py_bin" - "$dataset_dir" <<'PY'
import hashlib, json, sys
from pathlib import Path
ds = Path(sys.argv[1])
rep = json.loads((ds / "native_video.json").read_text(encoding="utf-8"))
for fn, exp_sha in rep["files"].items():
    with (ds / fn).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == exp_sha, f"SHA mismatch: {fn}"
PY

mkdir -p "$output_dir" "$eval_output_dir"
lock_file="$output_dir/.train.lock"
exec 9>"$lock_file"
if ! flock -n 9; then
  echo "Another training/eval process already holds lock $lock_file" >&2
  exit 2
fi

cp -f "$repo_root/data/training_exclusions.json" "$output_dir/training_exclusions.json"
cp -f "$dataset_dir/native_video.json" "$output_dir/native_video.json"
exec > >(tee -a "$output_dir/train.log") 2>&1

final_ckpt="$output_dir/checkpoint-${total_steps}"

if [[ "$action" != eval-only ]]; then
  if [[ -s "$final_ckpt/adapter_model.safetensors" && -s "$final_ckpt/adapter_config.json" ]]; then
    printf '[SKIP_SFT] Final checkpoint already present: %s\n' "$final_ckpt"
  else
    printf 'START_SFT_FAST %s job=%s total_steps=%s resume=%s vision_chunks=%s dl_workers=%s output_dir=%s\n' \
      "$(date -Is)" "$job_name" "$total_steps" "${resume_ckpt:-none}" "$QWEN35_VISION_CHUNK_PATCHES" "$dl_workers" "$output_dir"
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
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
      printf 'END_SFT_FAILED %s exit=%d\n' "$(date -Is)" "$status"
      exit "$status"
    fi
  fi
fi

test -s "$final_ckpt/adapter_model.safetensors" || { echo "Missing final adapter: $final_ckpt/adapter_model.safetensors" >&2; exit 1; }
test -s "$final_ckpt/adapter_config.json" || { echo "Missing final adapter_config.json: $final_ckpt/adapter_config.json" >&2; exit 1; }

printf 'START_BENCH40_EVAL %s exp=%s adapter=%s eval_output_dir=%s IMAGE_MAX_TOKEN_NUM=%s\n' \
  "$(date -Is)" "$exp" "$final_ckpt" "$eval_output_dir" "$IMAGE_MAX_TOKEN_NUM"

gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | awk 'END { print NR }')"
vram_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk 'NR == 1 { gsub(/ /, ""); print }')"

if [[ "$use_hsdp2" == 1 ]] && (( vram_mib < 120000 )); then
  gpus_per_worker=2
else
  gpus_per_worker=1
fi
num_workers=$(( gpu_count / gpus_per_worker ))
if (( num_workers < 1 )); then
  echo "Insufficient GPUs ($gpu_count x ${vram_mib}MiB) for Bench40 evaluation of $exp" >&2
  exit 2
fi

printf '[BENCH40_PLAN] gpu_count=%d vram_mib=%d gpus_per_worker=%d num_workers=%d\n' \
  "$gpu_count" "$vram_mib" "$gpus_per_worker" "$num_workers"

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
    --engine swift \
    "${eval_kf_args[@]}" \
    --base-model "$model_id" \
    --adapter "$final_ckpt" \
    --output-dir "$eval_output_dir" \
    --worker-index "$w" \
    --num-workers "$num_workers" \
    > "$eval_output_dir/worker_${w}.log" 2>&1 &
  pids+=("$!")
done

eval_status=0
for (( w = 0; w < num_workers; w++ )); do
  if ! wait "${pids[$w]}"; then
    echo "[ERROR] Bench40 worker $w failed; tail of worker_${w}.log:" >&2
    tail -n 40 "$eval_output_dir/worker_${w}.log" >&2 || true
    eval_status=1
  fi
done
if (( eval_status != 0 )); then
  "$py_bin" - "$output_dir" "$eval_status" <<'PY' || true
import json, sys, time
from pathlib import Path
with (Path(sys.argv[1]) / "metrics.jsonl").open("a", encoding="utf-8") as f:
    f.write(json.dumps({"event": "train_failed", "error": f"Bench40 eval failed with code {sys.argv[2]}", "wall_time": time.time()}) + "\n")
PY
  exit "$eval_status"
fi

"$py_bin" "$repo_root/scripts/eval_bench40_collab.py" \
  --merge-only \
  --bundle "$bundle" \
  "${eval_kf_args[@]}" \
  --base-model "$model_id" \
  --adapter "$final_ckpt" \
  --output-dir "$eval_output_dir"

cp -f "$eval_output_dir/bench40_new_gt_summary.json" "$output_dir/bench40_new_gt_summary.json"
cp -f "$eval_output_dir/eval_summary.json" "$output_dir/eval_summary.json"

"$py_bin" - "$output_dir" "$eval_output_dir/bench40_new_gt_summary.json" "$total_steps" <<'PY'
import json, sys, time
from pathlib import Path
out_dir = Path(sys.argv[1])
summary = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
total_steps = int(sys.argv[3])
with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
    f.write(json.dumps({
        "event": "eval_done",
        "stage": "bench40_eval",
        "step": total_steps,
        "total_steps": total_steps,
        "overall": summary.get("overall"),
        "wall_time": time.time(),
    }, ensure_ascii=False) + "\n")
    f.write(json.dumps({
        "event": "train_done",
        "stage": "sft_and_bench40_eval",
        "step": total_steps,
        "total_steps": total_steps,
        "overall": summary.get("overall"),
        "wall_time": time.time(),
    }, ensure_ascii=False) + "\n")
PY

printf 'END_ALL_SUCCEEDED %s exp=%s final_ckpt=%s eval_summary=%s\n' \
  "$(date -Is)" "$exp" "$final_ckpt" "$eval_output_dir/bench40_new_gt_summary.json"
