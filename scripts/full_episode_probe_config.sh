# Dedicated memory probe; existing v6 data and source contracts stay frozen.
QWEN_FULL_PROBE_JOB_NAME=ei-songlinze-qwen35-test-20261208-v6-2fps-full-memory
QWEN_FULL_PROBE_DATASET="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/v6_full_episode_2fps_probe_20261208"
QWEN_FULL_PROBE_MAX_LENGTH=131072
