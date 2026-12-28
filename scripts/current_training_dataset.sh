# Current Qwen training dataset. Explicit caller overrides remain supported.
QWEN_CHECKPOINT_ROOT=/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora
QWEN_DEFAULT_DATASET_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/fine_label_train1000_v4_count_observations"
QWEN_DEFAULT_IMAGE_MAX_TOKEN_NUM=512
QWEN_DEFAULT_TRAIN_JOB_NAME=ei-songlinze-qwen35-sft-20261202-1000episodes-v4-count-observations
QWEN_DEFAULT_PROBE_JOB_NAME=ei-songlinze-qwen35-test-20261202-1000episodes-v4-count-observations-memory
