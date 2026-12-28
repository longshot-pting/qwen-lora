"""Verify the native-video dataset snapshot and exercise the actual Swift encoder on CPU."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re

from prepare_v5_native_video import OUTPUT, digest, rows
from qwen35_native_layout import frame_size

MODEL = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B')


def check(dataset, encode=False):
    report = json.loads((dataset / 'native_video.json').read_text())
    for name, expected in report['files'].items():
        if digest(dataset / name) != expected:
            raise ValueError(f'Changed training input {name}')
    width, height = frame_size(report)
    if 'frame_size' in report:
        descriptors = set()
        for name in report['files']:
            for row in rows(dataset / name):
                descriptors.update(row['videos'])
        for path in descriptors:
            path = Path(path)
            content = path.read_bytes()
            if path.name != hashlib.sha256(content).hexdigest() + '.clip.json':
                raise ValueError(f'Video descriptor changed: {path}')
            if frame_size(json.loads(content)) != (width, height):
                raise ValueError(f'Video canvas differs from dataset contract: {path}')
    if not encode:
        return report['counts']
    from swift.model import get_processor
    from swift.template import get_template
    import qwen35_native_template  # registers the same video loader as SFT
    from unittest.mock import patch

    processor = get_processor(os.environ.get('MODEL_ID', str(MODEL)), download_model=False)
    template = get_template(processor, template_type='qwen3_5', enable_thinking=False,
                            add_non_thinking_prefix=True, loss_scale='ignore_empty_think')
    template.set_mode('train')
    selected = {(m['split'], m['line']) for m in report['maxima'].values()} | {('train', 2), ('train', 4)}
    results = []
    for split in ('train', 'val'):
        for line, row in enumerate(rows(dataset / f'{split}.jsonl'), 1):
            if (split, line) not in selected:
                continue
            path = Path(row['videos'][0])
            raw = path.read_bytes()
            assert path.name.startswith(hashlib.sha256(raw).hexdigest())
            clip = json.loads(raw)
            target = clip['times_s']
            metadata = {}
            def record(source):
                frames, meta = loader(source)
                metadata.update(meta)
                return frames, meta
            loader = qwen35_native_template.load_video
            with patch.object(qwen35_native_template, 'load_video', record):
                encoded = template.encode(row)
            ids = encoded['input_ids']
            labels = encoded['labels']
            groups = (len(target) + 1) // 2
            assert encoded['video_grid_thw'].tolist() == [[groups, height // 16, width // 16]]
            assert ids.count(template.video_token_id) == groups * (height // 32) * (width // 32)
            assert len(ids) <= 65536 and not any(label != -100 for label, token in zip(labels, ids)
                                                  if token == template.video_token_id)
            supervised = processor.tokenizer.decode([label for label in labels if label != -100])
            assert row['messages'][-1]['content'] in supervised
            text = processor.tokenizer.decode(ids)
            stamps = [float(t) for t in re.findall(r'<([\d.]+) seconds>', text)]
            times = [t / metadata['fps'] for t in metadata['frames_indices']][:len(target)]
            assert all(abs(a-b) <= 0.1 for a,b in zip(times, target, strict=True))
            expected = [float(f'{(times[i]+times[min(i+1,len(times)-1)])/2:.1f}') for i in range(0,len(times),2)]
            assert stamps == expected, (stamps[:3], expected[:3])
            results.append(dict(split=split,line=line,episode=clip['episode_raw_id'],frames=len(target),
                                groups=groups,sequence=len(ids),first_timestamp=stamps[0],last_timestamp=stamps[-1]))
            print(json.dumps(results[-1]), flush=True)
            del encoded, ids, labels
            gc.collect()
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=OUTPUT)
    parser.add_argument('--encode', action='store_true')
    args = parser.parse_args()
    print(json.dumps(check(args.dataset, args.encode), indent=2))
