# Six binary checks (12 logits): reviewed full-episode classification + error evidence; count review unchanged.
source "$(dirname "${BASH_SOURCE[0]}")/current_training_dataset.sh"
QWEN_V8_DATASET_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/fine_label_v8_fullvideo_binary_20261211"
QWEN_V8_TRAIN_JOB_NAME=ei-songlinze-qwen35-sft-20261211-v8-full2fps-binary12
QWEN_V8_PROBE_JOB_NAME=ei-songlinze-qwen35-test-20261211-v8-full2fps-b12-memory
QWEN_V8_MAX_LENGTH=131072
