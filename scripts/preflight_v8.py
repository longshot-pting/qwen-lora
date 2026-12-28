"""CPU integration checks for v8; never loads the production 4B weights."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('IMAGE_MAX_TOKEN_NUM', '512')
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
os.environ.setdefault('MODELSCOPE_CACHE', str(ROOT / '.cache/modelscope'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/fine_label_v8_fullvideo_binary_20261211')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/ei-songlinze-qwen35-test-20261211-v8-binary12-preflight/cpu_preflight.json')
    args = parser.parse_args()
    import torch
    import fullvideo_binary_plugin  # Register before dataset loading and template construction.
    from swift.dataset import load_dataset
    from qwen_training_length import TrainingTokenCounter
    model_path = '/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B'
    counter = TrainingTokenCounter(model_path, 512)
    sample = json.loads((args.dataset / 'memory_probe_4gpu.jsonl').read_text().splitlines()[0])

    class GridProcessor:
        patch_size = counter.image_processor.patch_size
        merge_size = counter.image_processor.merge_size

        def __call__(self, images, **kwargs):
            return {'image_grid_thw': torch.tensor([counter.grid(p) for p in images])}

    with patch.object(counter.processor, 'image_processor', GridProcessor()), \
         patch('qwen_vl_utils.fetch_image', lambda x, **kwargs: x['image']):
        encoded = counter.template.encode(copy.deepcopy(sample))
        position = encoded['quality_positions']
        counter.template.set_mode('transformers')
        inference = counter.template.encode(copy.deepcopy(sample))
        counter.template.set_mode('train')
    if encoded['input_ids'][:position + 1] != inference['input_ids']:
        raise AssertionError('Training classification prefix differs from inference prefix')
    if 'quality_positions' in inference or 'classification_labels' in inference:
        raise AssertionError('Ordinary LM inference must not receive training-only classifier fields')
    if encoded['classification_labels'] != sample['classification_labels']:
        raise AssertionError('Template dropped classification targets')
    if any(x != -100 for x in encoded['labels'][:position + 1]):
        raise AssertionError('Classification reads supervised answer tokens')
    if len(encoded['input_ids']) > 131072:
        raise AssertionError('Longest sample exceeds token budget')
    # Exercise the real Swift JSON -> dataset preprocessor path, not just direct encode.
    loaded, _ = load_dataset([str(args.dataset / 'memory_probe_4gpu.jsonl')], split_dataset_ratio=0)
    if loaded[0]['classification_labels'] != sample['classification_labels']:
        raise AssertionError('Swift dataset preprocessing dropped classification labels')
    result = dict(production_weights_loaded=False, gpu_used=False,
                  longest_episode_sequence_tokens=len(encoded['input_ids']),
                  classification_prefix_position=position,
                  inference_prefix_tokens=len(inference['input_ids']),
                  classification_targets=encoded['classification_labels'],
                  train_inference_prefix_identical=True, dataset_labels_preserved=True,
                  image_count=len(sample['images']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
