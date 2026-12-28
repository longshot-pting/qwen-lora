"""Explicit final checkpoint and independent evaluation directories."""
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_ROOT = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora')
TRAIN_RUN = CHECKPOINT_ROOT / 'ei-songlinze-qwen35-sft-20261211-v5-video-r16-merger'
CHECKPOINT = TRAIN_RUN / 'v0-20261212-061202/checkpoint-1407'
VALIDATION_JOB = 'ei-songlinze-qwen35-test-20261213-v5-merger-closedloop-retry1'
BENCHMARK_JOB = 'ei-songlinze-qwen35-test-20261213-v5-video-merger-bench40'
VIDEO_DATASET = ROOT / 'data/v5_native_video_rank16'
VALIDATION_BUNDLE = ROOT / 'data/fine_label_v5_eval_20261203'
BENCHMARK_BUNDLE = ROOT / 'data/benchmark_object_sop_visible_l2_40_20261209'
MERGER_MODULE = 'model.visual.merger'
MERGER_SHAPES = {'norm.weight': [1024], 'norm.bias': [1024],
                 'linear_fc1.weight': [4096, 4096], 'linear_fc1.bias': [4096],
                 'linear_fc2.weight': [2560, 4096], 'linear_fc2.bias': [2560]}


def merger_header(adapter):
    """Read safetensors metadata without importing Torch or loading 4B weights."""
    path = Path(adapter) / 'adapter_model.safetensors'
    with path.open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        header = json.loads(stream.read(length))
    prefix = 'base_model.model.model.visual.merger.'
    tensors = {k.removeprefix(prefix): v for k, v in header.items() if k.startswith(prefix)}
    if {k: v['shape'] for k, v in tensors.items()} != MERGER_SHAPES:
        raise ValueError('Checkpoint must contain all six complete merger tensors')
    if any(v['dtype'] != 'F32' for v in tensors.values()):
        raise ValueError('Expected FP32 full merger checkpoint')
    if any('visual' in k and not k.startswith(prefix) for k in header):
        raise ValueError('Unexpected visual adapter tensors')
    return tensors


def validate_checkpoint(adapter=CHECKPOINT):
    from v5_episode_evaluation import checkpoint_metadata
    adapter = Path(adapter)
    args = checkpoint_metadata(adapter, 16, 64, 1407, 1407)
    config = json.loads((adapter / 'adapter_config.json').read_text())
    if (args['freeze_vit'] is not True or args['freeze_aligner'] is not False
            or args['modules_to_save'] != [MERGER_MODULE]
            or config['modules_to_save'] != [MERGER_MODULE]
            or args['aligner_lr'] != 1e-5 or args['learning_rate'] != 1e-4):
        raise ValueError('Checkpoint does not match the full-merger experiment')
    if args['val_dataset'] != [str(VIDEO_DATASET / 'val.jsonl')]:
        raise ValueError('Unexpected native-video validation dataset')
    tensors = merger_header(adapter)
    return dict(checkpoint=str(adapter.resolve()), step=1407, model=args['model'],
                merger_module=MERGER_MODULE, merger_dtype='float32',
                merger_tensors={k: v['shape'] for k, v in tensors.items()},
                teacher_history_used=False)
