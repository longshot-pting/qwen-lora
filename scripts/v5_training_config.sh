# v5 baseline uses the v4 optimization settings and a separate output directory.
source "$(dirname "${BASH_SOURCE[0]}")/current_training_dataset.sh"
QWEN_V5_DATASET_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/fine_label_v5_20261202_count_fps421"
QWEN_V5_IMAGE_MAX_TOKEN_NUM=512
QWEN_V5_MAX_LENGTH=65536
QWEN_V5_VISION_CHUNK_PATCHES=16384
QWEN_V5_TRAIN_JOB_NAME=ei-songlinze-qwen35-sft-20261203-2300episodes-v5
QWEN_V5_PROBE_JOB_NAME=ei-songlinze-qwen35-test-20261203-2300episodes-v5-memory
QWEN_V5_RANK16_TRAIN_JOB_NAME="${QWEN_V5_TRAIN_JOB_NAME}-rank16"
QWEN_V5_RANK16_PROBE_JOB_NAME="${QWEN_V5_PROBE_JOB_NAME%-memory}-rank16-memory"
QWEN_V5_RANK16_LORA_RANK=16
QWEN_V5_RANK16_LORA_ALPHA=64
QWEN_V5_FULL_TRAIN_JOB_NAME=ei-songlinze-qwen35-sft-20261204-2300episodes-v5-full
QWEN_V5_FULL_PROBE_JOB_NAME=ei-songlinze-qwen35-test-20261204-2300episodes-v5-full-memory
QWEN_V5_FULL_3EP_TRAIN_JOB_NAME=ei-songlinze-qwen35-sft-20261207-v5-full-3ep
QWEN_V5_VIDEO_MERGER_TRAIN_JOB_NAME=ei-songlinze-qwen35-sft-20261211-v5-video-r16-merger
QWEN_V5_VIDEO_MERGER_PROBE_JOB_NAME=ei-songlinze-qwen35-test-20261211-v5-video-r16-merger-memory
QWEN_V5_VIDEO_MERGER_PREFLIGHT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/tmp/$QWEN_V5_VIDEO_MERGER_TRAIN_JOB_NAME"
