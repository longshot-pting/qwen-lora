# Window-level labels; optimization and image inputs match v5-rank16.
source "$(dirname "${BASH_SOURCE[0]}")/v5_training_config.sh"
QWEN_V6_DATASET_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/fine_label_v6_window_checks"
QWEN_V6_TRAIN_JOB_NAME=ei-songlinze-qwen35-sft-20261208-v6-window-rank16
QWEN_V6_PROBE_JOB_NAME=ei-songlinze-qwen35-test-20261208-v6-window-rank16-memory
