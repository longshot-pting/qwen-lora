"""Build native-video SFT rows from the frozen v5 split and sampling records."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from check_v5_training import check as check_v5

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/fine_label_v5_20261202_count_fps421'
OUTPUT = ROOT / 'data/v5_native_video_rank16'
LAYOUT = ('Each video frame shows the chest camera above, the left wrist at lower left, '
          'and the right wrist at lower right. Video timestamps are absolute seconds from episode start.')
OLD_WINDOW = 'Each sampled time is one column with those three views stacked top to bottom.'
OLD_COUNT = ('Images follow below, grouped by action and ordered by absolute video timestamp. '
             'Each image has up to four time columns; each column shows HEAD, left wrist, right wrist from top to bottom.')
CAPTIONS = re.compile(r'(?:Sample sheet \d+: columns left to right are |C\d+, sheet \d+: )([\d., s]+)')


def rows(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


@lru_cache(maxsize=128)
def read(path):
    return json.loads(Path(path).read_text())


def json_line(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n'


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def convert(item):
    manifest, row, video, source = item
    sampling = read(source / manifest.get('training_sampling', manifest['source_sampling']))
    if manifest['kind'] == 'window':
        times = sampling['sample_times_s']
    else:
        region, = [w for w in sampling['windows'] if w['action_id'] == manifest['source_action_id']]
        times = region['sample_times_s']
    return convert_sample(manifest, row, video, times)


def convert_sample(manifest, row, video, times):
    """Convert a frozen row with explicit, full-precision archived sampling times.

    Evaluation supplies times from the content-addressed training descriptor;
    dataset creation supplies the original sampling record.
    """
    if (not times or any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in times)
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError('Invalid sampling order or timestamps')
    user, answer = row['messages']
    text = user['content']
    window = manifest['kind'] == 'window'
    if window:
        prompt, caps = text.split('First video frames (', 1)
        if prompt.count(OLD_WINDOW) != 1:
            raise ValueError('Unrecognized v5 window layout')
        prompt = prompt.replace(OLD_WINDOW, LAYOUT)
        prompt, n = re.subn(r'Frame layout and sampling interval:\n[^\n]+',
                            'Frame sequence:\nThe video includes the sampled start and end poses.', prompt)
        if n != 1:
            raise ValueError('Missing frame description')
    else:
        start = re.search(r'C\d+, sheet 1:', text).start()
        prompt, caps = text[:start], text[start:]
        if prompt.count(OLD_COUNT) != 1:
            raise ValueError('Unrecognized v5 count layout')
        prompt = prompt.replace(OLD_COUNT, LAYOUT)
    # Match each archived caption to its full-precision sampling record; v5
    # strict windows can use only a subset of the original teacher window.
    lookup = {f'{t:.2f}': t for t in times}
    stamps = [lookup[t] for group in CAPTIONS.findall(caps) for t in re.findall(r'([\d.]+)s', group)]
    if not stamps or len(CAPTIONS.findall(caps)) != len(row['images']) - 2 * window:
        raise ValueError('Incomplete sampling captions')
    if window:
        stamps = sorted(set(stamps + manifest['endpoint_sample_times_s']))
    elif stamps != times:
        raise ValueError('Count sampling differs from v5')
    if any(a >= b for a, b in zip(stamps, stamps[1:])):
        raise ValueError('Invalid sampling order')
    clip = {'cameras': {k: video[k] for k in ('scene', 'left', 'right')}, 'times_s': stamps,
            'kind': manifest['kind'], 'episode_raw_id': manifest['episode_raw_id']}
    return clip, [dict(role='user', content=prompt.rstrip() + '\n<video>'), answer]


def prepare(source, output):
    check_v5(source, 512, 65536)
    summary = read(source / 'summary.json')
    budgets = {(b['split'], b['line']): b for b in rows(source / 'sequence_budgets.jsonl')}
    videos = {r['episode_raw_id']: r for r in rows(source / 'video_manifest.jsonl')}
    manifests = list(rows(source / 'manifest.jsonl'))
    def check_camera(row):
        for k in ('scene', 'left', 'right'):
            if not Path(row[k]).is_file():
                raise FileNotFoundError(row[k])
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(check_camera, videos.values()))
    if output.exists():
        raise FileExistsError(output)
    counts = Counter()
    maxima = {}
    probes = {}
    padding = summary['train_4gpu']['padded_from_train_lines']
    with TemporaryDirectory(dir=output.parent, prefix='.native-video-') as temporary:
        stage = Path(temporary) / 'dataset'
        for split in ('train', 'val'):
            folder = stage / 'clips' / split
            folder.mkdir(parents=True)
            records = [m for m in manifests if m['split'] == split]
            work = ((m, row, videos[m['episode_raw_id']], source) for m, row in
                    zip(records, rows(source / f'{split}.jsonl'), strict=True))
            with ThreadPoolExecutor(12) as pool, (stage / f'{split}.jsonl').open('w') as out:
                for line, (clip, messages) in enumerate(pool.map(convert, work), 1):
                    content = json_line(clip).encode()
                    name = hashlib.sha256(content).hexdigest() + '.clip.json'
                    (folder / name).write_bytes(content)
                    result = json_line(dict(messages=messages, videos=[str(output / 'clips' / split / name)]))
                    out.write(result)
                    kind = clip['kind']
                    b = budgets[split, line]
                    assert (clip['episode_raw_id'], kind) == (b['episode_raw_id'], b['kind'])
                    n = len(clip['times_s'])
                    budget = b['text_tokens'] + 2048 + math.ceil(n / 2) * (256 + 2 + len(f'<{clip["times_s"][-1]:.1f} seconds>'))
                    if budget > 65536:
                        raise ValueError(f'{split}:{line} exceeds budget')
                    counts[split + '_' + kind] += 1
                    for metric, value in [('frames', n), ('sequence_budget', budget)]:
                        key = f'{kind}_{metric}'
                        if value > maxima.get(key, {}).get('value', -1):
                            maxima[key] = dict(value=value, split=split, line=line, episode=clip['episode_raw_id'])
                            probes[key] = result
        train = (stage / 'train.jsonl').read_text().splitlines(keepends=True)
        (stage / 'train_4gpu.jsonl').write_text(''.join(train + [train[i - 1] for i in padding]))
        # Each worst-case row is exercised on every rank in a separate probe step.
        (stage / 'memory_probe_4gpu.jsonl').write_text(''.join(line * 4 for line in dict.fromkeys(probes.values())))
        report = dict(counts=counts, maxima=maxima, source=str(source), padding=padding,
                      files={p.name: digest(p) for p in stage.glob('*.jsonl')})
        (stage / 'native_video.json').write_text(json.dumps(report, indent=2) + '\n')
        stage.rename(output)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source.resolve(), args.output.resolve()), indent=2))
