# Independent Qwen3.8-27B experiment; retain the project's qwen35 task prefix.
source "$(dirname "${BASH_SOURCE[0]}")/v5_training_config.sh"
QWEN_V5_27B_MODEL=/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.8-27B
QWEN_V5_27B_DATASET="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/v5_native_video_512x448_20261214"
QWEN_V5_27B_TRAIN_JOB_NAME=ei-songlinze-qwen35-sft-20261214-v5-27b-r16-448-ddp
QWEN_V5_27B_PROBE_JOB_NAME=ei-songlinze-qwen35-test-20261214-v5-27b-r16-448-ddp-memory
QWEN_V5_27B_PREFLIGHT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/tmp/$QWEN_V5_27B_TRAIN_JOB_NAME"
QWEN_V5_27B_HSDP_TRAIN_JOB_NAME=ei-songlinze-qwen35-sft-20261214-v5-27b-r16-448-hsdp2-retry1
QWEN_V5_27B_HSDP_PROBE_JOB_NAME=ei-songlinze-qwen35-test-20261214-v5-27b-r16-448-hsdp2-memory
QWEN_V5_27B_HSDP_PREFLIGHT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/tmp/$QWEN_V5_27B_HSDP_TRAIN_JOB_NAME"
QWEN_V5_27B_HSDP_PROBE_INPUT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/tmp/$QWEN_V5_27B_HSDP_PROBE_JOB_NAME/inputs/memory_probe_4gpu.jsonl"
# Single-node Baige allocation: half of a 128-core / 1-TiB / 8-GPU host.
QWEN_V5_27B_HSDP_CPU_CORES=64
QWEN_V5_27B_HSDP_MEMORY_GIB=512
QWEN_V5_27B_HSDP_SHARED_MEMORY_GIB=64
