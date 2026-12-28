# Whole-episode grouped classification + error evidence; count review unchanged.
source "$(dirname "${BASH_SOURCE[0]}")/current_training_dataset.sh"
QWEN_V7_DATASET_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/fine_label_v7_fullvideo_joint_20261209_r2"
QWEN_V7_TRAIN_JOB_NAME=ei-songlinze-qwen35-sft-20261209-v7-full2fps-joint23-r2
QWEN_V7_PROBE_JOB_NAME=ei-songlinze-qwen35-test-20261209-v7-full2fps-j23-r2-memory
QWEN_V7_MAX_LENGTH=131072
