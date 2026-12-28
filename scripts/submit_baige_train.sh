#!/usr/bin/env bash
set -euo pipefail

mode="${1:-}"
case "$mode" in
  train-v3) mode=train-observed-only ;;
  probe-v3) mode=probe-observed-only ;;
esac
case "$mode" in
  inspect|dev|smoke|train|train-v4|probe-v4|train-v8|probe-v8|train-v7|probe-v7|train-v6|probe-v6|probe-v6-full2fps|train-v5|probe-v5|train-v5-full|train-v5-full-3ep|probe-v5-full|train-v5-rank16|probe-v5-rank16|train-v5-video-27b-hsdp2|probe-v5-video-27b-hsdp2|train-v5-video-27b|probe-v5-video-27b|train-v5-video-merger|probe-v5-video-merger|train-v5-video-rank16|probe-v5-video-rank16|train-observed-only|probe-observed-only|eval|eval-episode|eval-v3|eval-v3-baseline|eval-v4|eval-v6|eval-v8|eval-v7|eval-v5|eval-v5-full|eval-v5-rank16|eval-v5-rank16-teacher|eval-v5-video-rank16|eval-v5-video-merger|eval-bench40-v5-video-merger|eval-bench40|eval-bench40-v8|eval-bench40-v7|list|stop|status|logs) ;;
  *) echo "Usage: bash scripts/submit_baige_train.sh {inspect|dev [instance-id]|smoke|train|train-v3|probe-v3|train-v4|probe-v4|train-v8|probe-v8|train-v7|probe-v7|train-v6|probe-v6|probe-v6-full2fps|train-v5|probe-v5|train-v5-full|train-v5-full-3ep|probe-v5-full|train-v5-rank16|probe-v5-rank16|train-v5-video-27b-hsdp2|probe-v5-video-27b-hsdp2|train-v5-video-27b|probe-v5-video-27b|train-v5-video-merger|probe-v5-video-merger|train-v5-video-rank16|probe-v5-video-rank16|train-observed-only|probe-observed-only|eval|eval-episode|eval-v3|eval-v3-baseline|eval-v4|eval-v6|eval-v8|eval-v7|eval-v5|eval-v5-full|eval-v5-rank16|eval-v5-rank16-teacher|eval-v5-video-rank16|eval-v5-video-merger|eval-bench40-v5-video-merger|eval-bench40|eval-bench40-v8|eval-bench40-v7|list [name]|stop job-id|status job-id|logs job-id pod-name [namespace]}" >&2; exit 2 ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/current_training_dataset.sh"
source "$repo_root/scripts/v4_training_config.sh"
source "$repo_root/scripts/v5_training_config.sh"
source "$repo_root/scripts/v5_video_27b_config.sh"
source "$repo_root/scripts/v6_training_config.sh"
source "$repo_root/scripts/v7_training_config.sh"
source "$repo_root/scripts/v8_training_config.sh"
source "$repo_root/scripts/full_episode_probe_config.sh"
eval_details=""
eval_variant=""
eval_bundle=""
case "$mode" in
  eval-bench40-v8)
    eval_variant=v8-bench40-fullvideo
    eval_bundle="${BAIGE_EVAL_BUNDLE_DIR:-$repo_root/data/benchmark40_v8_fullvideo_20261213}"
    [[ "$eval_bundle" == /* ]] || { echo 'BAIGE_EVAL_BUNDLE_DIR must be absolute.' >&2; exit 2; }
    export BAIGE_IMAGE_MAX_TOKEN_NUM=512
    bench_v8_options=()
    if [[ -n "${BAIGE_EVAL_OUTPUT:-}" ]]; then bench_v8_options+=(--output-dir "$BAIGE_EVAL_OUTPUT"); fi
    eval_details="$("${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/v8_benchmark40.py" describe --bundle-dir "$eval_bundle" "${bench_v8_options[@]}")"
    ;;
  eval-v8)
    eval_variant=v8-fullvideo-binary12-final
    eval_bundle="${BAIGE_EVAL_BUNDLE_DIR:-$repo_root/data/fine_label_v8_eval_20261213}"
    [[ "$eval_bundle" == /* ]] || { echo 'BAIGE_EVAL_BUNDLE_DIR must be absolute.' >&2; exit 2; }
    export BAIGE_IMAGE_MAX_TOKEN_NUM=512
    eval_details="$("${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/v8_episode_evaluation.py" describe --bundle-dir "$eval_bundle")"
    ;;
  eval-bench40-v7)
    eval_variant=v7-bench40-fullvideo
    eval_bundle="${BAIGE_EVAL_BUNDLE_DIR:-$repo_root/data/benchmark40_v7_fullvideo_20261210}"
    [[ "$eval_bundle" == /* ]] || { echo 'BAIGE_EVAL_BUNDLE_DIR must be absolute.' >&2; exit 2; }
    export BAIGE_IMAGE_MAX_TOKEN_NUM=512
    bench_v7_options=()
    if [[ -n "${BAIGE_EVAL_OUTPUT:-}" ]]; then bench_v7_options+=(--output-dir "$BAIGE_EVAL_OUTPUT"); fi
    eval_details="$("${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/v7_benchmark40.py" describe --bundle-dir "$eval_bundle" "${bench_v7_options[@]}")"
    ;;
  eval-bench40)
    eval_variant=bench40-four-models
    eval_bundle="${BAIGE_EVAL_BUNDLE_DIR:-$repo_root/data/benchmark_object_sop_visible_l2_40_20261209}"
    [[ "$eval_bundle" == /* ]] || { echo 'BAIGE_EVAL_BUNDLE_DIR must be absolute.' >&2; exit 2; }
    export BAIGE_IMAGE_MAX_TOKEN_NUM=512
    bench40_options=()
    if [[ -n "${BAIGE_EVAL_OUTPUT:-}" ]]; then bench40_options+=(--output "$BAIGE_EVAL_OUTPUT"); fi
    eval_details="$("${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/benchmark40_evaluation.py" describe --bundle "$eval_bundle" "${bench40_options[@]}")"
    ;;
  eval-v7)
    eval_variant=v7-fullvideo-joint23-final
    eval_bundle="${BAIGE_EVAL_BUNDLE_DIR:-$repo_root/data/fine_label_v7_eval_20261210}"
    [[ "$eval_bundle" == /* ]] || { echo 'BAIGE_EVAL_BUNDLE_DIR must be absolute.' >&2; exit 2; }
    export BAIGE_IMAGE_MAX_TOKEN_NUM=512
    eval_details="$("${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/v7_episode_evaluation.py" describe --bundle-dir "$eval_bundle")"
    ;;
  eval-v6)
    eval_variant=v6-window-rank16
    eval_bundle="${BAIGE_EVAL_BUNDLE_DIR:-$repo_root/data/fine_label_v6_eval_20261209}"
    [[ "$eval_bundle" == /* ]] || { echo 'BAIGE_EVAL_BUNDLE_DIR must be absolute.' >&2; exit 2; }
    eval_details="$("${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/v6_episode_evaluation.py" describe --bundle-dir "$eval_bundle")"
    ;;
  eval-v5-video-merger|eval-bench40-v5-video-merger)
    eval_variant=video-rank16-merger
    merger_suite=validation
    eval_bundle="${BAIGE_EVAL_BUNDLE_DIR:-$repo_root/data/fine_label_v5_eval_20261203}"
    if [[ "$mode" == eval-bench40-v5-video-merger ]]; then
      merger_suite=benchmark
      eval_variant=v5-video-merger
      eval_bundle="${BAIGE_EVAL_BUNDLE_DIR:-$repo_root/data/benchmark_object_sop_visible_l2_40_20261209}"
    fi
    [[ "$eval_bundle" == /* ]] || { echo 'BAIGE_EVAL_BUNDLE_DIR must be absolute.' >&2; exit 2; }
    export BAIGE_IMAGE_MAX_TOKEN_NUM=512
    export EVAL_BUNDLE_DIR="$eval_bundle"
    if [[ -n "${BAIGE_EVAL_ADAPTER:-}" ]]; then export EVAL_ADAPTER="$BAIGE_EVAL_ADAPTER"; fi
    if [[ -n "${BAIGE_EVAL_OUTPUT:-}" ]]; then export EVAL_OUTPUT="$BAIGE_EVAL_OUTPUT"; fi
    eval_details="$(bash "$repo_root/scripts/run_v5_video_merger_evaluation.sh" "$merger_suite" describe)"
    ;;
  eval-v5-video-rank16)
    eval_variant=video-rank16
    eval_bundle="${BAIGE_EVAL_BUNDLE_DIR:-$repo_root/data/fine_label_v5_eval_20261203}"
    [[ "$eval_bundle" == /* ]] || { echo 'BAIGE_EVAL_BUNDLE_DIR must be absolute.' >&2; exit 2; }
    # Forward the persistent video snapshot explicitly into the evaluation container.
    export BAIGE_EVAL_VIDEO_DATASET="${BAIGE_EVAL_VIDEO_DATASET:-$repo_root/data/v5_native_video_rank16}"
    video_eval_options=()
    if [[ -n "${BAIGE_EVAL_ADAPTER:-}" ]]; then
      [[ "$BAIGE_EVAL_ADAPTER" == /* ]] || { echo 'BAIGE_EVAL_ADAPTER must be absolute.' >&2; exit 2; }
      video_eval_options+=(--adapter "$BAIGE_EVAL_ADAPTER")
    fi
    if [[ -n "${BAIGE_EVAL_VIDEO_DATASET:-}" ]]; then
      [[ "$BAIGE_EVAL_VIDEO_DATASET" == /* ]] || { echo 'BAIGE_EVAL_VIDEO_DATASET must be absolute.' >&2; exit 2; }
      video_eval_options+=(--dataset-dir "$BAIGE_EVAL_VIDEO_DATASET")
    fi
    eval_details="$("${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/v5_native_video_evaluation.py" \
      describe --bundle-dir "$eval_bundle" "${video_eval_options[@]}")"
    ;;
  eval-v5|eval-v5-full|eval-v5-rank16|eval-v5-rank16-teacher)
    eval_variant=rank8
    if [[ "$mode" == eval-v5-full ]]; then eval_variant=full; fi
    if [[ "$mode" == eval-v5-rank16* ]]; then eval_variant=rank16; fi
    eval_bundle="${BAIGE_EVAL_BUNDLE_DIR:-$repo_root/data/fine_label_v5_eval_20261203}"
    [[ "$eval_bundle" == /* ]] || { echo 'BAIGE_EVAL_BUNDLE_DIR must be absolute.' >&2; exit 2; }
    checkpoint_check=()
    if [[ "${DRY_RUN:-0}" != 1 ]]; then checkpoint_check=(--require-checkpoint); fi
    eval_details="$("${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/v5_episode_evaluation.py" \
      describe --variant "$eval_variant" --bundle-dir "$eval_bundle" "${checkpoint_check[@]}")"
    ;;
  train-v8|probe-v8)
    export BAIGE_DATASET_DIR="${BAIGE_DATASET_DIR:-$QWEN_V8_DATASET_DIR}"
    export BAIGE_IMAGE_MAX_TOKEN_NUM=512
    "${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/fullvideo_binary_dataset.py" check --dataset "$BAIGE_DATASET_DIR" >/dev/null
    ;;
  train-v7|probe-v7)
    export BAIGE_DATASET_DIR="${BAIGE_DATASET_DIR:-$QWEN_V7_DATASET_DIR}"
    export BAIGE_IMAGE_MAX_TOKEN_NUM=512
    "${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/fullvideo_joint_dataset.py" check --dataset "$BAIGE_DATASET_DIR" >/dev/null
    ;;
  probe-v6-full2fps)
    export BAIGE_DATASET_DIR="${BAIGE_DATASET_DIR:-$QWEN_FULL_PROBE_DATASET}"
    export BAIGE_IMAGE_MAX_TOKEN_NUM=512
    "${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/full_episode_probe.py" check --dataset "$BAIGE_DATASET_DIR" >/dev/null
    ;;
  train-v6|probe-v6)
    export BAIGE_DATASET_DIR="${BAIGE_DATASET_DIR:-$QWEN_V6_DATASET_DIR}"
    export BAIGE_IMAGE_MAX_TOKEN_NUM=512
    "${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/v6_dataset.py" check --dataset "$BAIGE_DATASET_DIR" >/dev/null
    ;;
  train-v5-video-27b-hsdp2|probe-v5-video-27b-hsdp2|train-v5-video-27b|probe-v5-video-27b)
    export BAIGE_DATASET_DIR="${BAIGE_DATASET_DIR:-$QWEN_V5_27B_DATASET}"
    export BAIGE_IMAGE_MAX_TOKEN_NUM=512
    "${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/check_v5_native_video.py" --dataset "$BAIGE_DATASET_DIR" >/dev/null
    ;;
  train-v5-video-merger|probe-v5-video-merger|train-v5-video-rank16|probe-v5-video-rank16)
    export BAIGE_DATASET_DIR="${BAIGE_DATASET_DIR:-$repo_root/data/v5_native_video_rank16}"
    if [[ "$mode" == *-video-merger ]]; then export BAIGE_IMAGE_MAX_TOKEN_NUM=512; fi
    "${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/check_v5_native_video.py" --dataset "$BAIGE_DATASET_DIR" >/dev/null
    ;;
  train-v5|probe-v5|train-v5-full|train-v5-full-3ep|probe-v5-full|train-v5-rank16|probe-v5-rank16)
    export BAIGE_DATASET_DIR="${BAIGE_DATASET_DIR:-$QWEN_V5_DATASET_DIR}"
    export BAIGE_IMAGE_MAX_TOKEN_NUM="${BAIGE_IMAGE_MAX_TOKEN_NUM:-$QWEN_V5_IMAGE_MAX_TOKEN_NUM}"
    "${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/check_v5_training.py" \
      --dataset "$BAIGE_DATASET_DIR" --image-max-tokens "$BAIGE_IMAGE_MAX_TOKEN_NUM" \
      --max-length "$QWEN_V5_MAX_LENGTH" >/dev/null
    ;;
  train-v4|probe-v4)
    export BAIGE_DATASET_DIR="${BAIGE_DATASET_DIR:-$QWEN_V4_DATASET_DIR}"
    export BAIGE_IMAGE_MAX_TOKEN_NUM="${BAIGE_IMAGE_MAX_TOKEN_NUM:-$QWEN_V4_IMAGE_MAX_TOKEN_NUM}"
    ;;
  train|train-observed-only|probe-observed-only)
    export BAIGE_DATASET_DIR="${BAIGE_DATASET_DIR:-$QWEN_DEFAULT_DATASET_DIR}"
    export BAIGE_IMAGE_MAX_TOKEN_NUM="${BAIGE_IMAGE_MAX_TOKEN_NUM:-$QWEN_DEFAULT_IMAGE_MAX_TOKEN_NUM}"
    ;;
esac
credentials="${BAIGE_CREDENTIALS_FILE:-${repo_root}/../bin/Baidu-Access.json}"
queue_id=aihcq-7b1htq4f369f
pool_id="${BAIGE_POOL_ID:-aihc-97flmc2j4hm6}"
pfs_id="${BAIGE_PFS_ID:-pfs-yc2F4O}"
endpoint=https://aihc.bj.baidubce.com/
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  case "$mode" in smoke|train|train-v4|probe-v4|train-v8|probe-v8|train-v7|probe-v7|train-v6|probe-v6|probe-v6-full2fps|train-v5|probe-v5|train-v5-full|train-v5-full-3ep|probe-v5-full|train-v5-rank16|probe-v5-rank16|train-v5-video-27b-hsdp2|probe-v5-video-27b-hsdp2|train-v5-video-27b|probe-v5-video-27b|train-v5-video-merger|probe-v5-video-merger|train-v5-video-rank16|probe-v5-video-rank16|train-observed-only|probe-observed-only|eval|eval-episode|eval-v3|eval-v3-baseline|eval-v4|eval-v6|eval-v8|eval-v7|eval-v5|eval-v5-full|eval-v5-rank16|eval-v5-rank16-teacher|eval-v5-video-rank16|eval-v5-video-merger|eval-bench40-v5-video-merger|eval-bench40|eval-bench40-v8|eval-bench40-v7) ;;
    *) echo 'DRY_RUN supports job-creation modes only.' >&2; exit 2 ;;
  esac
  aihc_bin=aihc
  config=""
else
if ! aihc_bin="$(command -v aihc)"; then
  for candidate in "$repo_root/../bin/aihc" "${HOME}/.local/bin/aihc"; do
    if [[ -x "$candidate" ]]; then
      aihc_bin="$candidate"
      break
    fi
  done
  [[ -n "$aihc_bin" ]] || {
    echo "Install the official AIHC CLI in $repo_root/../bin/aihc or add it to PATH. See README.md." >&2
    exit 127
  }
fi

config="$(mktemp "${TMPDIR:-/tmp}/glove-aihc.XXXXXXXX")"
trap 'rm -f -- "$config"' EXIT
python3 - "$credentials" >"$config" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as source:
    access = json.load(source)
json.dump({
    "region": "cn-bj",
    "credentials": {"accesskey": access["AK"], "secretkey": access["SK"]},
}, sys.stdout)
PY

fi

if [[ "$mode" == inspect ]]; then
  "$aihc_bin" -C "$config" curl "${endpoint}?action=DescribeQueue&queueId=${queue_id}" -H 'version: v2'
  "$aihc_bin" -C "$config" curl "${endpoint}?action=DescribeResourcePool&resourcePoolId=${pool_id}" -H 'version: v2'
  exit
fi

if [[ "$mode" == dev ]]; then
  dev_id="${2:-}"
  if [[ -z "$dev_id" && "${JUPYTER_URL:-}" =~ /webide/(dv-[[:alnum:]]+)/ ]]; then
    dev_id="${BASH_REMATCH[1]}"
  fi
  [[ "$dev_id" =~ ^dv-[a-z0-9]+$ ]] || { echo 'Pass the development instance ID as dev dv-…' >&2; exit 2; }
  if ! response="$("$aihc_bin" -C "$config" curl "${endpoint}?action=DescribeDevInstance&devInstanceId=${dev_id}" -H 'version: v2')"; then
    echo 'The AIHC CLI could not complete the development instance query.' >&2
    exit 1
  fi
  python3 -c '
import json
import sys

payload = sys.stdin.read().split("\n---\n", 1)[-1]
if not payload.strip():
    raise SystemExit("The development instance query returned no data.")
try:
    result = json.loads(payload)
except json.JSONDecodeError:
    raise SystemExit("The development instance query did not return JSON.")
instance = result.get("devInstance")
if not instance:
    error_code = result.get("code", "missing devInstance")
    raise SystemExit(f"DescribeDevInstance failed: {error_code}")
conf = instance.get("conf") or {}
pool = conf.get("resourcePool") or {}
service = instance.get("serviceInstanceInfo") or {}
print(json.dumps({
    "id": instance.get("id"),
    "name": instance.get("name"),
    "imageUrl": (conf.get("image") or {}).get("imageUrl"),
    "resourcePoolId": pool.get("resourcePoolId"),
    "queueName": pool.get("queueName"),
    "nodeIP": service.get("nodeIP"),
    "podName": service.get("podName"),
}, ensure_ascii=False, indent=2))
' <<< "$response"
  exit
fi

if [[ "$mode" == status ]]; then
  "$aihc_bin" -C "$config" job get "${2:?Pass the job ID}" -p "$pool_id" -q "$queue_id" --pods
  exit
fi

if [[ "$mode" == list ]]; then
  "$aihc_bin" -C "$config" job list -p "$pool_id" -q "$queue_id" --name "${2:-ei-songlinze-qwen35}"
  exit
fi

if [[ "$mode" == stop ]]; then
  "$aihc_bin" -C "$config" job stop "${2:?Pass the exact job ID}" -p "$pool_id" -q "$queue_id"
  exit
fi

if [[ "$mode" == logs ]]; then
  "$aihc_bin" -C "$config" job logs "${2:?Pass the job ID}" -p "$pool_id" -q "$queue_id" \
    --podname "${3:?Pass the pod name shown by status}" --namespace "${4:-default}" --max-lines 100
  exit
fi

dev_image=registry.baidubce.com/inference/aibox-ubuntu:v2.0-24.04
image="${BAIGE_IMAGE:-$dev_image}"
swift_bin="${BAIGE_SWIFT_BIN:-swift}"
if [[ "$image" == "$dev_image" ]]; then
  swift_bin="${BAIGE_SWIFT_BIN:-.venv/bin/swift}"
fi
gpus=1
default_job_name=ei-songlinze-qwen35-sft-20261119-test
if [[ "$mode" == train ]]; then
  gpus=4
  default_job_name="$QWEN_DEFAULT_TRAIN_JOB_NAME"
fi
if [[ "$mode" == train-observed-only || "$mode" == probe-observed-only ]]; then
  gpus=4
  default_job_name="$QWEN_DEFAULT_TRAIN_JOB_NAME"
  if [[ "$mode" == probe-observed-only ]]; then
    default_job_name="$QWEN_DEFAULT_PROBE_JOB_NAME"
  fi
fi
if [[ "$mode" == eval ]]; then
  gpus=4
  default_job_name="ei-songlinze-qwen35-test-20261120-600episodes-4gpu"
fi
if [[ "$mode" == eval-episode ]]; then
  gpus=4
  default_job_name="ei-songlinze-qwen35-test-20261120-600episodes-closedloop"
fi
if [[ "$mode" == eval-v3 ]]; then
  gpus=4
  default_job_name=ei-songlinze-qwen35-test-20261124-600episodes-v3-closedloop-retry1
fi
if [[ "$mode" == eval-v3-baseline ]]; then
  gpus=4
  default_job_name=ei-songlinze-qwen35-test-20261124-600episodes-v3-baseline-retry1
fi
if [[ "$mode" == eval-v4 ]]; then
  gpus=4
  default_job_name=ei-songlinze-qwen35-test-20261130-1000episodes-v4-closedloop
fi
if [[ -n "$eval_variant" ]]; then
  gpus=4
  eval_suffix=""
  if [[ "$eval_variant" == rank16 ]]; then eval_suffix=-rank16; fi
  default_job_name="ei-songlinze-qwen35-test-20261203-2300episodes-v5${eval_suffix}-closedloop"
  if [[ "$mode" == eval-bench40-v8 ]]; then
    default_job_name=ei-songlinze-qwen35-test-20261213-v8-bench40-full2fps
  fi
  if [[ "$mode" == eval-v8 ]]; then
    default_job_name=ei-songlinze-qwen35-test-20261213-v8-binary12-final-closedloop
  fi
  if [[ "$mode" == eval-bench40-v7 ]]; then
    default_job_name=ei-songlinze-qwen35-test-20261210-v7-bench40-full2fps
  fi
  if [[ "$mode" == eval-bench40 ]]; then
    default_job_name=ei-songlinze-qwen35-test-20261209-bench40-v5-v6-closedloop
  fi
  if [[ "$mode" == eval-v7 ]]; then
    default_job_name=ei-songlinze-qwen35-test-20261210-v7-joint23-final-closedloop
  fi
  if [[ "$mode" == eval-v6 ]]; then
    default_job_name=ei-songlinze-qwen35-test-20261209-v6-window-rank16-closedloop
  fi
  if [[ "$mode" == eval-v5-full ]]; then
    default_job_name=ei-songlinze-qwen35-test-20261208-v5-full-epoch2-closedloop
  fi
  if [[ "$mode" == eval-v5-rank16-teacher ]]; then
    default_job_name=ei-songlinze-qwen35-test-20261204-2300episodes-v5-rank16-teacher
  fi
  if [[ "$mode" == eval-v5-video-merger ]]; then
    default_job_name=ei-songlinze-qwen35-test-20261213-v5-merger-closedloop-retry1
  fi
  if [[ "$mode" == eval-bench40-v5-video-merger ]]; then
    default_job_name=ei-songlinze-qwen35-test-20261213-v5-video-merger-bench40
  fi
  if [[ "$mode" == eval-v5-video-rank16 ]]; then
    default_job_name=ei-songlinze-qwen35-test-20261207-v5-video-rank16-closedloop-retry1
  fi
fi
if [[ "$mode" == train-v4 || "$mode" == probe-v4 ]]; then
  gpus=4
  default_job_name="$QWEN_V4_TRAIN_JOB_NAME"
  if [[ "$mode" == probe-v4 ]]; then
    default_job_name="$QWEN_V4_PROBE_JOB_NAME"
  fi
fi
if [[ "$mode" == train-v5 || "$mode" == probe-v5 ]]; then
  gpus=4
  default_job_name="$QWEN_V5_TRAIN_JOB_NAME"
  if [[ "$mode" == probe-v5 ]]; then
    default_job_name="$QWEN_V5_PROBE_JOB_NAME"
  fi
fi
case "$mode" in
  train-v8|probe-v8)
    gpus=4
    default_job_name="$QWEN_V8_TRAIN_JOB_NAME"
    if [[ "$mode" == probe-v8 ]]; then default_job_name="$QWEN_V8_PROBE_JOB_NAME"; fi
    ;;
  train-v7|probe-v7)
    gpus=4
    default_job_name="$QWEN_V7_TRAIN_JOB_NAME"
    if [[ "$mode" == probe-v7 ]]; then default_job_name="$QWEN_V7_PROBE_JOB_NAME"; fi
    ;;
  probe-v6-full2fps)
    gpus=4
    default_job_name="$QWEN_FULL_PROBE_JOB_NAME"
    ;;
  train-v6|probe-v6)
    gpus=4
    default_job_name="$QWEN_V6_TRAIN_JOB_NAME"
    if [[ "$mode" == probe-v6 ]]; then default_job_name="$QWEN_V6_PROBE_JOB_NAME"; fi
    ;;
  train-v5-video-27b-hsdp2|probe-v5-video-27b-hsdp2)
    gpus=4
    default_job_name="$QWEN_V5_27B_HSDP_TRAIN_JOB_NAME"
    if [[ "$mode" == probe-* ]]; then default_job_name="$QWEN_V5_27B_HSDP_PROBE_JOB_NAME"; fi
    ;;
  train-v5-video-27b|probe-v5-video-27b)
    gpus=4
    default_job_name="$QWEN_V5_27B_TRAIN_JOB_NAME"
    if [[ "$mode" == probe-* ]]; then default_job_name="$QWEN_V5_27B_PROBE_JOB_NAME"; fi
    ;;
  train-v5-video-merger|probe-v5-video-merger)
    gpus=4
    default_job_name="$QWEN_V5_VIDEO_MERGER_TRAIN_JOB_NAME"
    if [[ "$mode" == probe-* ]]; then default_job_name="$QWEN_V5_VIDEO_MERGER_PROBE_JOB_NAME"; fi
    ;;
  train-v5-video-rank16|probe-v5-video-rank16)
    gpus=4
    default_job_name=ei-songlinze-qwen35-sft-20261204-v5-video-rank16
    if [[ "$mode" == probe-* ]]; then default_job_name=ei-songlinze-qwen35-test-20261204-v5-video-rank16; fi
    ;;
  train-v5-full|train-v5-full-3ep|probe-v5-full)
    gpus=8
    default_job_name="$QWEN_V5_FULL_TRAIN_JOB_NAME"
    if [[ "$mode" == train-v5-full-3ep ]]; then default_job_name="$QWEN_V5_FULL_3EP_TRAIN_JOB_NAME"; fi
    if [[ "$mode" == probe-* ]]; then default_job_name="$QWEN_V5_FULL_PROBE_JOB_NAME"; fi
    ;;
  train-v5-rank16)
    gpus=4
    default_job_name="$QWEN_V5_RANK16_TRAIN_JOB_NAME"
    ;;
  probe-v5-rank16)
    gpus=4
    default_job_name="$QWEN_V5_RANK16_PROBE_JOB_NAME"
    ;;
esac
job_name="${BAIGE_JOB_NAME:-$default_job_name}"
resource="${BAIGE_GPU_RESOURCE:-baidu.com/a800_80g_cgpu}"
storage_args=(--ds-type pfs --ds-name "$pfs_id")
if [[ -n "${BAIGE_PFS_L3_MOUNT_POINT:-}" ]]; then
  storage_args=(--ds-type pfsl3 --ds-pfsl3-instance-id "$pfs_id"
    --ds-pfsl3-mount-point "$BAIGE_PFS_L3_MOUNT_POINT")
fi

# Forward the selected current dataset and visual budget into the container.
dataset_env_args=()
if [[ "$mode" == eval-v4 || -n "$eval_variant" ]]; then
  case "${BAIGE_EVAL_ACTION:-run}" in run|resume|merge) ;;
    *) echo 'BAIGE_EVAL_ACTION must be run, resume or merge.' >&2; exit 2 ;;
  esac
  dataset_env_args+=(--env "EVAL_ACTION=${BAIGE_EVAL_ACTION:-run}")
  if [[ -n "${BAIGE_EVAL_OUTPUT:-}" ]]; then
    [[ "$BAIGE_EVAL_OUTPUT" == /* ]] || { echo 'BAIGE_EVAL_OUTPUT must be absolute.' >&2; exit 2; }
    dataset_env_args+=(--env "EVAL_OUTPUT=$BAIGE_EVAL_OUTPUT")
  fi
fi
if [[ -n "$eval_variant" ]]; then
  dataset_env_args+=(--env "EVAL_VARIANT=$eval_variant" --env "EVAL_BUNDLE_DIR=$eval_bundle")
fi
if [[ "$mode" == eval-v5-video-rank16 || "$mode" == eval-v5-video-merger || "$mode" == eval-bench40-v5-video-merger ]]; then
  if [[ -n "${BAIGE_EVAL_ADAPTER:-}" ]]; then dataset_env_args+=(--env "EVAL_ADAPTER=$BAIGE_EVAL_ADAPTER"); fi
  if [[ -n "${BAIGE_EVAL_VIDEO_DATASET:-}" ]]; then dataset_env_args+=(--env "EVAL_VIDEO_DATASET=$BAIGE_EVAL_VIDEO_DATASET"); fi
fi
if [[ -n "${BAIGE_DATASET_DIR:-}" ]]; then
  case "$mode" in train|train-v4|probe-v4|train-v8|probe-v8|train-v7|probe-v7|train-v6|probe-v6|probe-v6-full2fps|train-v5|probe-v5|train-v5-full|train-v5-full-3ep|probe-v5-full|train-v5-rank16|probe-v5-rank16|train-v5-video-27b-hsdp2|probe-v5-video-27b-hsdp2|train-v5-video-27b|probe-v5-video-27b|train-v5-video-merger|probe-v5-video-merger|train-v5-video-rank16|probe-v5-video-rank16|train-observed-only|probe-observed-only) ;;
    *) echo 'BAIGE_DATASET_DIR supports training and memory-probe modes only.' >&2; exit 2 ;;
  esac
  [[ "$BAIGE_DATASET_DIR" == /* && -s "$BAIGE_DATASET_DIR/train_4gpu.jsonl" && -s "$BAIGE_DATASET_DIR/val.jsonl" ]] || {
    echo 'BAIGE_DATASET_DIR must name an absolute dataset directory containing train_4gpu.jsonl and val.jsonl.' >&2
    exit 2
  }
  dataset_env_args=(--env "DATASET_DIR=$BAIGE_DATASET_DIR")
fi

if [[ -n "${BAIGE_IMAGE_MAX_TOKEN_NUM:-}" ]]; then
  [[ "$BAIGE_IMAGE_MAX_TOKEN_NUM" =~ ^[1-9][0-9]*$ ]] || {
    echo 'BAIGE_IMAGE_MAX_TOKEN_NUM must be a positive integer.' >&2; exit 2
  }
  dataset_env_args+=(--env "IMAGE_MAX_TOKEN_NUM=$BAIGE_IMAGE_MAX_TOKEN_NUM")
fi

training_command=$(cat <<'BASH'
set -euo pipefail
cd /mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen
source scripts/current_training_dataset.sh
checkpoint_root=/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check
run_dir="$PWD/output/$AIHC_JOB_NAME"
case "$BAIGE_TRAIN_MODE" in train|train-*|smoke) run_dir="$QWEN_CHECKPOINT_ROOT/$AIHC_JOB_NAME" ;; esac
export MODEL_ID="$checkpoint_root/Qwen3.5-4B"
export HF_HOME="$run_dir/cache/huggingface"
export MODELSCOPE_CACHE="$run_dir/cache/modelscope"
if [[ -z "${CC:-}" && -x "$PWD/.cache/triton-toolchain/bin/cc" ]] \
    && ! command -v gcc >/dev/null && ! command -v clang >/dev/null; then
  export CC="$PWD/.cache/triton-toolchain/bin/cc"
  printf "Triton C compiler: %s\n" "$CC"
fi
SWIFT_BIN=$(command -v "${BAIGE_SWIFT_BIN:-swift}")
export SWIFT_BIN
export NNODES=1 NODE_RANK=0
experiment_script=
experiment_args=()
case "$BAIGE_TRAIN_MODE" in
  train-observed-only|probe-observed-only) experiment_script=scripts/run_v3_experiment.sh ;;
  train-v4|probe-v4) experiment_script=scripts/run_v4_experiment.sh ;;
  train-v8|probe-v8) experiment_script=scripts/run_v8_experiment.sh ;;
  train-v7|probe-v7) experiment_script=scripts/run_v7_experiment.sh ;;
  train-v6|probe-v6) experiment_script=scripts/run_v6_experiment.sh ;;
  probe-v6-full2fps) experiment_script=scripts/run_full_episode_probe.sh ;;
  train-v5-video-27b-hsdp2|probe-v5-video-27b-hsdp2)
    export MODEL_ID="$checkpoint_root/Qwen3.8-27B"
    experiment_script=scripts/run_v5_video_27b_hsdp2.sh
    ;;
  train-v5-video-27b|probe-v5-video-27b)
    export MODEL_ID="$checkpoint_root/Qwen3.8-27B"
    experiment_script=scripts/run_v5_video_27b.sh
    ;;
  train-v5-video-merger|probe-v5-video-merger) experiment_script=scripts/run_v5_video_merger.sh ;;
  train-v5-video-rank16|probe-v5-video-rank16) experiment_script=scripts/run_v5_native_video.sh ;;
  train-v5|probe-v5) experiment_script=scripts/run_v5_experiment.sh ;;
  train-v5-full|train-v5-full-3ep|probe-v5-full)
    experiment_script=scripts/run_v5_experiment.sh
    experiment_args=(full)
    if [[ "$BAIGE_TRAIN_MODE" == train-v5-full-3ep ]]; then experiment_args=(full-3ep); fi
    ;;
  train-v5-rank16|probe-v5-rank16)
    experiment_script=scripts/run_v5_experiment.sh
    experiment_args=(rank16)
    ;;
esac
if [[ -n "$experiment_script" ]]; then
  mkdir -p "$run_dir"
  exec > >(tee "$run_dir/train.log") 2>&1
  export OUTPUT_DIR="$run_dir" MEMORY_PROBE_OUTPUT="$run_dir" MEMORY_LOG_DIR="$run_dir"
  experiment_mode=train
  if [[ "$BAIGE_TRAIN_MODE" == probe-* ]]; then
    experiment_mode=memory-probe
  fi
  exec bash "$experiment_script" "$experiment_mode" "${experiment_args[@]}"
fi
if [[ "$BAIGE_TRAIN_MODE" == smoke ]]; then
  export OUTPUT_DIR="$run_dir"
  export NPROC_PER_NODE=1 DATASET_DIR="$PWD/data/smoke"
  export MAX_STEPS=1 GRAD_ACCUM=1 SAVE_STRATEGY=steps SAVE_STEPS=1 EVAL_STEPS=1
else
  export OUTPUT_DIR="$run_dir"
  export NPROC_PER_NODE=4 DATASET_DIR="${DATASET_DIR:-$QWEN_DEFAULT_DATASET_DIR}"
  export TRAIN_DATASET="$DATASET_DIR/train_4gpu.jsonl"
  export GRAD_ACCUM=4 SAVE_STRATEGY=epoch EVAL_STEPS=50
  unset MAX_STEPS
fi
test -d "$MODEL_ID"
exec bash scripts/train.sh
BASH
)

if [[ "$mode" == eval ]]; then
  training_command=$(cat <<'BASH'
set -euo pipefail
cd /mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen
export EVAL_OUTPUT="$PWD/output/$AIHC_JOB_NAME"
mkdir -p "$EVAL_OUTPUT"
exec > >(tee "$EVAL_OUTPUT/eval.log") 2>&1
exec bash scripts/run_quality_comparison.sh
BASH
)
fi

if [[ "$mode" == eval-episode ]]; then
  training_command=$(cat <<'BASH'
set -euo pipefail
cd /mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen
export EVAL_OUTPUT="$PWD/output/$AIHC_JOB_NAME"
mkdir -p "$EVAL_OUTPUT"
exec > >(tee -a "$EVAL_OUTPUT/eval.log") 2>&1
exec bash scripts/run_episode_comparison.sh
BASH
)
fi

if [[ "$mode" == eval-v3 ]]; then
  training_command=$(cat <<'BASH'
set -euo pipefail
cd /mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen
export EVAL_OUTPUT="$PWD/output/$AIHC_JOB_NAME"
mkdir -p "$EVAL_OUTPUT"
exec > >(tee -a "$EVAL_OUTPUT/eval.log") 2>&1
exec bash scripts/run_v3_episode_evaluation.sh
BASH
)
fi

if [[ "$mode" == eval-v3-baseline ]]; then
  training_command=$(cat <<'BASH'
set -euo pipefail
cd /mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen
export EVAL_OUTPUT="$PWD/output/$AIHC_JOB_NAME"
mkdir -p "$EVAL_OUTPUT"
exec > >(tee -a "$EVAL_OUTPUT/eval.log") 2>&1
exec bash scripts/run_v3_baseline_evaluation.sh
BASH
)
fi

if [[ "$mode" == eval-v4 ]]; then
  training_command=$(cat <<'BASH'
set -euo pipefail
cd /mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen
export EVAL_OUTPUT="${EVAL_OUTPUT:-$PWD/output/$AIHC_JOB_NAME}"
mkdir -p "$EVAL_OUTPUT"
exec > >(tee -a "$EVAL_OUTPUT/eval.log") 2>&1
exec bash scripts/run_v4_episode_evaluation.sh "${EVAL_ACTION:-run}"
BASH
)
fi
if [[ -n "$eval_variant" ]]; then
  training_command=$(cat <<'BASH'
set -euo pipefail
cd /mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen
export EVAL_OUTPUT="${EVAL_OUTPUT:-$PWD/output/$AIHC_JOB_NAME}"
mkdir -p "$EVAL_OUTPUT"
exec > >(tee -a "$EVAL_OUTPUT/eval.log") 2>&1
if [[ "$BAIGE_TRAIN_MODE" == eval-bench40-v8 ]]; then
  exec bash scripts/run_v8_benchmark40.sh "${EVAL_ACTION:-run}"
fi
if [[ "$BAIGE_TRAIN_MODE" == eval-v8 ]]; then
  exec bash scripts/run_v8_episode_evaluation.sh "${EVAL_ACTION:-run}"
fi
if [[ "$BAIGE_TRAIN_MODE" == eval-v5-video-merger ]]; then
  exec bash scripts/run_v5_video_merger_evaluation.sh validation "${EVAL_ACTION:-run}"
fi
if [[ "$BAIGE_TRAIN_MODE" == eval-bench40-v5-video-merger ]]; then
  exec bash scripts/run_v5_video_merger_evaluation.sh benchmark "${EVAL_ACTION:-run}"
fi
if [[ "$BAIGE_TRAIN_MODE" == eval-bench40-v7 ]]; then
  exec bash scripts/run_v7_benchmark40.sh "${EVAL_ACTION:-run}"
fi
if [[ "$BAIGE_TRAIN_MODE" == eval-bench40 ]]; then
  exec bash scripts/run_benchmark40_evaluation.sh "${EVAL_ACTION:-run}"
fi
if [[ "$BAIGE_TRAIN_MODE" == eval-v7 ]]; then
  exec bash scripts/run_v7_episode_evaluation.sh "${EVAL_ACTION:-run}"
fi
if [[ "$BAIGE_TRAIN_MODE" == eval-v6 ]]; then
  exec bash scripts/run_v6_episode_evaluation.sh "${EVAL_ACTION:-run}"
fi
if [[ "$BAIGE_TRAIN_MODE" == eval-v5-video-rank16 ]]; then
  exec bash scripts/run_v5_native_video_evaluation.sh "${EVAL_ACTION:-run}"
fi
if [[ "$BAIGE_TRAIN_MODE" == eval-v5-rank16-teacher ]]; then
  exec bash scripts/run_v5_teacher_evaluation.sh "${EVAL_ACTION:-run}"
fi
exec bash scripts/run_v5_episode_evaluation.sh "${EVAL_ACTION:-run}" "$EVAL_VARIANT"
BASH
)
fi

job_file=""
if [[ "$mode" == train-v5-video-27b-hsdp2 || "$mode" == probe-v5-video-27b-hsdp2 ]]; then
  job_file="$("${PROTOCOL_PYTHON:-$repo_root/.venv/bin/python}" "$repo_root/scripts/baige_hsdp_job.py" \
    --repo "$repo_root" --name "$job_name" --queue "$queue_id" --image "$image" \
    --command "$training_command" --gpu-resource "$resource" --gpus "$gpus" \
    --cpu-cores "$QWEN_V5_27B_HSDP_CPU_CORES" --memory-gib "$QWEN_V5_27B_HSDP_MEMORY_GIB" \
    --shared-memory-gib "$QWEN_V5_27B_HSDP_SHARED_MEMORY_GIB" \
    --pfs-id "$pfs_id" --pfs-source "${BAIGE_PFS_SOURCE:-/modelTeam}" \
    --pfs-l3-mount-point "${BAIGE_PFS_L3_MOUNT_POINT:-}" \
    --swift-bin "$swift_bin" --mode "$mode" "${dataset_env_args[@]}")"
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  python3 - "$job_name" "$gpus" "$image" "$queue_id" "$pool_id" "$training_command" "${BAIGE_DATASET_DIR:-}" "${BAIGE_IMAGE_MAX_TOKEN_NUM:-}" "${BAIGE_EVAL_ACTION:-run}" "${BAIGE_EVAL_OUTPUT:-}" "$mode" "$QWEN_V5_RANK16_LORA_RANK" "$QWEN_V5_RANK16_LORA_ALPHA" "$eval_details" "$job_file" <<'PY_PLAN'
import json
import sys
name, gpus, image, queue, pool, command, dataset, visual_tokens, eval_action, eval_output, mode, rank, alpha, eval_details, job_file = sys.argv[1:]
plan = {"dry_run": True, "submitted": False, "job_name": name, "gpus": int(gpus),
        "image": image, "queue_id": queue, "pool_id": pool, "command": command, "dataset_dir": dataset or None,
        "image_max_token_num": int(visual_tokens) if visual_tokens else None,
        "eval_action": eval_action, "eval_output": eval_output or None}
if mode in ("train-v5-video-merger", "probe-v5-video-merger", "train-v5-video-rank16", "probe-v5-video-rank16"):
    plan.update(video_spatial_tokens=256, vision_chunk_patches=16384)
if mode in ("train-v8", "probe-v8", "train-v7", "probe-v7", "train-v6", "probe-v6", "probe-v6-full2fps", "train-v5-rank16", "probe-v5-rank16", "train-v5-video-rank16", "probe-v5-video-rank16"):
    plan.update(lora_rank=int(rank), lora_alpha=int(alpha))
if mode in ("train-v8", "probe-v8", "train-v7", "probe-v7"):
    is_v8 = mode.endswith("v8")
    is_probe = mode.startswith("probe-")
    if is_v8:
        plan.update(lora_rank=16, lora_alpha=64)
    plan.update(max_length=131072, sample_fps=2, time_columns=4,
                classification_dim=12 if is_v8 else 23,
                classification_groups=[2]*6 if is_v8 else [4,4,4,4,4,3],
                pooling="last_prefix_token_before_assistant_body",
                classification_weight=1.0, episode_lm_weight=0.2, count_lm_weight=1.0,
                modules_to_save=["quality_head"], per_device_train_batch_size=1,
                gradient_accumulation_steps=1 if is_probe else 4,
                epochs=1 if is_probe else 3,
                max_steps=2 if is_probe else None,
                save_strategy="no" if is_probe else "epoch", save_total_limit=3,
                eval_strategy="no" if is_probe else "steps", eval_steps=100,
                vision_chunk_patches=16384,
                model="/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B")
if mode == "probe-v6-full2fps":
    plan.update(max_length=131072, sample_fps=2, time_columns=4,
                per_device_train_batch_size=1, gradient_accumulation_steps=1, max_steps=2,
                save_strategy="no", eval_strategy="no", vision_chunk_patches=16384,
                model="/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B")
if mode in ("train-v5-video-27b", "probe-v5-video-27b", "train-v5-video-27b-hsdp2", "probe-v5-video-27b-hsdp2"):
    is_probe = mode.startswith("probe-")
    plan.update(model="/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.8-27B",
                distributed="ddp", lora_rank=16, lora_alpha=64, frame_size=[512, 448],
                video_spatial_tokens=224, vision_chunk_patches=16384,
                freeze_vit=True, freeze_aligner=True, learning_rate=1e-4,
                max_length=65536, per_device_train_batch_size=1,
                gradient_accumulation_steps=1 if is_probe else 4,
                epochs=2 if is_probe else 3,
                save_strategy="no" if is_probe else "epoch", save_total_limit=3,
                eval_strategy="steps", eval_steps=1 if is_probe else 100,
                gpu_resource=__import__('os').environ.get('BAIGE_GPU_RESOURCE', 'baidu.com/a800_80g_cgpu'),
                output_dir=("/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen/output/" if is_probe
                    else "/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/") + name)
if mode in ("train-v5-video-27b-hsdp2", "probe-v5-video-27b-hsdp2"):
    plan.update(distributed="fsdp2_hsdp", dp_shard_size=2, dp_replicate_size=2,
                shard_groups=[[0,1],[2,3]], replicate_groups=[[0,2],[1,3]],
                gradient_accumulation_steps=4, effective_batch=16,
                gradient_checkpointing=False, activation_checkpointing=True,
                frozen_vision_replicated=True, save_only_model=False,
                checkpoint_format="sharded DCP states plus standard LoRA adapter",
                fsdp_config="/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen/scripts/v5_video_27b_hsdp2.json")
if mode in ("train-v5-video-merger", "probe-v5-video-merger"):
    is_probe = mode.startswith("probe-")
    plan.update(lora_rank=16, lora_alpha=64, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, merger_training="full",
                modules_to_save=["model.visual.merger"], optimizer="multimodal",
                learning_rate=1e-4, aligner_lr=1e-5,
                max_length=65536, per_device_train_batch_size=1,
                gradient_accumulation_steps=1 if is_probe else 4,
                epochs=2 if is_probe else 3,
                save_strategy="no" if is_probe else "epoch", save_total_limit=3,
                eval_strategy="no" if is_probe else "steps", eval_steps=100,
                output_dir=("/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen/output/" if is_probe
                    else "/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/") + name,
                model="/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B")
if eval_details:
    plan["evaluation"] = json.loads(eval_details)
    if mode == "eval-v5-rank16-teacher":
        plan["evaluation"].update(protocol="qwen_v5_teacher_history_fixed_inputs_v1", teacher_history_used=True,
                                  count_inputs="frozen SFT validation images and prompts")
    plan["environment"] = {"EVAL_VARIANT": plan["evaluation"]["variant"],
                           "EVAL_BUNDLE_DIR": plan["evaluation"]["bundle"],
                           "EVAL_ACTION": eval_action}
    if eval_output:
        plan["environment"]["EVAL_OUTPUT"] = eval_output
    if mode == "eval-v5-video-rank16":
        plan["environment"].update(EVAL_ADAPTER=plan["evaluation"]["checkpoint"],
                                   EVAL_VIDEO_DATASET=plan["evaluation"]["video_dataset"])
    if mode in ("eval-v5-video-merger", "eval-bench40-v5-video-merger"):
        plan["environment"]["EVAL_ADAPTER"] = plan["evaluation"]["checkpoint"]
        if mode == "eval-v5-video-merger":
            plan["environment"]["EVAL_VIDEO_DATASET"] = plan["evaluation"]["video_dataset"]
if job_file:
    with open(job_file) as source:
        job_spec = json.load(source)
    resources = {r['name']: r['quantity'] for r in job_spec['jobSpec']['resources']}
    plan.update(job_file=job_file, resources=resources, replicas=job_spec['jobSpec']['replicas'],
                cpu_cores=resources['cpu'], memory_gib=resources['memory'],
                shared_memory_gib=resources['sharedMemory'])
print(json.dumps(plan, indent=2))
PY_PLAN
  exit 0
fi

if [[ -n "$job_file" ]]; then
  "$aihc_bin" -C "$config" job create -p "$pool_id" -q "$queue_id" -f "$job_file"
  exit 0
fi

"$aihc_bin" -C "$config" job create \
  -p "$pool_id" -q "$queue_id" \
  --name "$job_name" --framework pytorch --replicas 1 \
  --image "$image" --gpu "${resource}=${gpus}" \
  "${storage_args[@]}" --ds-sourcepath "${BAIGE_PFS_SOURCE:-/modelTeam}" \
  --ds-mountpath /mnt/pfs/pfs-yc2F4O/modelTeam \
  --env "BAIGE_SWIFT_BIN=${swift_bin}" --env "BAIGE_TRAIN_MODE=${mode}" "${dataset_env_args[@]}" \
  --command "bash -c '$training_command'"
