"""Derive 512x448 clips from frozen v5 video inputs without changing sampling or answers."""
import argparse
import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from check_v5_native_video import check
from prepare_v5_native_video import OUTPUT, digest, json_line, rows
import hashlib

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / 'data/v5_native_video_512x448_20261214'


def prepare(source, output):
    check(source)
    report = json.loads((source / 'native_video.json').read_text())
    if report.get('frame_size', [512, 512]) != [512, 512]:
        raise ValueError('Expected the original 512x512 source dataset')
    budget_path = Path(report['source']) / 'sequence_budgets.jsonl'
    budgets = {(b['split'], b['line']): b for b in rows(budget_path)}
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    maxima, probes, converted = {}, {}, {}
    with TemporaryDirectory(dir=output.parent, prefix='.native-video-448-') as tmp:
        stage = Path(tmp) / 'dataset'
        stage.mkdir()
        for split in ('train', 'val'):
            folder = stage / 'clips' / split
            folder.mkdir(parents=True)
            with (stage / f'{split}.jsonl').open('w') as target:
                for line, row in enumerate(rows(source / f'{split}.jsonl'), 1):
                    old = Path(row['videos'][0])
                    if old.name != digest(old) + '.clip.json':
                        raise ValueError(f'Source video descriptor changed: {old}')
                    clip = json.loads(old.read_text())
                    clip['frame_size'] = [512, 448]
                    content = json_line(clip).encode()
                    name = hashlib.sha256(content).hexdigest() + '.clip.json'
                    (folder / name).write_bytes(content)
                    updated = copy.deepcopy(row)
                    updated['videos'] = [str(output / 'clips' / split / name)]
                    result = json_line(updated)
                    target.write(result)
                    converted[json_line(row)] = result
                    n = len(clip['times_s'])
                    b = budgets[split, line]
                    if (b['episode_raw_id'], b['kind']) != (clip['episode_raw_id'], clip['kind']):
                        raise ValueError('Source budget does not match clip')
                    budget = b['text_tokens'] + 2048 + math.ceil(n / 2) * (
                        224 + 2 + len(f'<{clip["times_s"][-1]:.1f} seconds>'))
                    if budget > 65536:
                        raise ValueError('Sequence budget exceeds experiment limit')
                    for metric, value in [('frames', n), ('sequence_budget', budget)]:
                        key = f'{clip["kind"]}_{metric}'
                        if value > maxima.get(key, {}).get('value', -1):
                            maxima[key] = dict(value=value, split=split, line=line,
                                               episode=clip['episode_raw_id'])
                            probes[key] = result
        with (stage / 'train_4gpu.jsonl').open('w') as target:
            for row in rows(source / 'train_4gpu.jsonl'):
                result = converted[json_line(row)]
                if json.loads(result)['messages'] != row['messages']:
                    raise ValueError('Padded row differs from canonical messages')
                target.write(result)
        (stage / 'memory_probe_4gpu.jsonl').write_text(
            ''.join(line * 4 for line in dict.fromkeys(probes.values())))
        updated_report = dict(report, frame_size=[512, 448], video_spatial_tokens=224,
            maxima=maxima, source_native_dataset=str(source),
            source_native_report_sha256=digest(source / 'native_video.json'),
            source_sequence_budgets_sha256=digest(budget_path),
            files={p.name: digest(p) for p in stage.glob('*.jsonl')})
        (stage / 'native_video.json').write_text(json.dumps(updated_report, indent=2) + '\n')
        stage.rename(output)
    check(output)
    return updated_report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=OUTPUT)
    parser.add_argument('--output', type=Path, default=DESTINATION)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source.resolve(), args.output.resolve()), indent=2))
