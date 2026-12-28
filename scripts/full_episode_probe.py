"""Prepare and validate a longest-training-episode, contact-sheet SFT memory probe.

No teacher calls, GPU execution or submission. The target is migrated from frozen
window annotations solely for a resource probe, not newly verified episode labels.
"""
import argparse
import copy
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

from aggregate_window_labels import aggregate_label, CHECKS

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/fine_label_v6_window_checks'
VIDEO_SOURCE = ROOT / 'data/fine_label_v5_20261202_count_fps421/video_manifest.jsonl'
DATASET = ROOT / 'data/v6_full_episode_2fps_probe_20261208'
MODEL = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B')
PROTOCOL = 'v6_full_episode_2fps_memory_probe_v1'
MAX_LENGTH = 131072
CODE = ['scripts/full_episode_probe.py', 'scripts/full_episode_probe_config.sh',
        'scripts/run_full_episode_probe.sh',
        'scripts/qwen35_native_media.py', 'scripts/qwen_training_length.py',
        'scripts/aggregate_window_labels.py', 'scripts/train.sh',
        'scripts/qwen35_chunked_vision.py', 'scripts/gpu_memory_callback.py',
        'scripts/prompts/qwen_window_checks_v1.md']


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def selected_episode():
    spans = {}
    for m in rows(SOURCE / 'manifest.jsonl'):
        if m['split'] == 'train' and m['kind'] == 'window':
            eid = m['episode_raw_id']
            spans[eid] = max(spans.get(eid, 0), m['core_end_s'])
    eid = max(spans, key=spans.get)
    return eid, spans[eid]


def source_windows(eid):
    manifests = [m for m in rows(SOURCE / 'manifest.jsonl') if m['split'] == 'train']
    found = [(m, r) for m, r in zip(manifests, rows(SOURCE / 'train.jsonl'), strict=True)
             if m['episode_raw_id'] == eid and m['kind'] == 'window']
    return sorted(found, key=lambda pair: pair[0]['window_index'])


def merged_target(windows):
    answers = [json.loads(r['messages'][-1]['content']) for _, r in windows]
    checks = {}
    for key in CHECKS:
        label = aggregate_label(a['window_checks'][key]['label'] for a in answers)
        checks[key] = {'label': label}
        if label == 1:
            checks[key]['evidence'] = [copy.deepcopy(e) for a in answers
                                      for e in a['window_checks'][key].get('evidence', [])]
    locations = {}
    for a in answers:
        for item in a['count_locations']:
            locations.setdefault(item['action_id'], set()).update(item['subtask_indexes'])
    final = copy.deepcopy(answers[-1]['final_omission'])
    if final is None or final['unfinished_actions']:
        raise ValueError('This probe requires a final target without historical unfinished-action backfill')
    return dict(window_checks=checks,
                count_locations=[dict(action_id=k, subtask_indexes=sorted(v)) for k, v in locations.items()],
                observed_actions=[copy.deepcopy(a) for answer in answers for a in answer['observed_actions']],
                final_omission=final)


def replace_section(text, start, end, value):
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    return before + start + value + end + after


def make_prompt(windows, duration):
    prompt = windows[0][1]['messages'][0]['content'].split('First video frames (', 1)[0]
    prompt = prompt.replace('Protocol: window_checks_v1', f'Protocol: {PROTOCOL}')
    prompt = replace_section(prompt, 'Window and judging scope:\n', '\n\nAdjacent window context:',
                            f'Call 1 of 1; this is the final and only window. Judge the entire episode '
                            f'[0.00, {duration:.2f})s. All listed subtasks are JUDGE core. No CONTEXT intervals.')
    prompt = replace_section(prompt, 'Adjacent window context:\n',
                            '\n\nActual actions observed in earlier core windows,',
                            'There are no earlier or later windows. All sampled episode frames are included.')
    boundaries = [e for m, _ in windows for e in m['core_l2_mapping']]
    if len({e['index'] for e in boundaries}) != len(boundaries):
        raise ValueError('Duplicate core subtask boundaries')
    prompt = replace_section(prompt, 'Subtask time boundaries (absolute seconds; no action labels):\n',
                            '\n\nFrame layout and sampling interval:',
                            '\n'.join(f"JUDGE Subtask-{e['index']:02d} [{e['start_s']:.2f}, {e['end_s']:.2f})s"
                                      for e in boundaries))
    # First-window source has an empty handoff; no teacher history enters the input.
    history = prompt.split('order (empty in the first window):\n', 1)[1].split('\n\n', 1)[0]
    if history != '[]':
        raise ValueError('Full episode probe must not contain teacher handoff')
    return prompt


def make_images(dataset, videos, times, end_time):
    import av
    from PIL import Image, ImageDraw, ImageFont
    from qwen35_native_media import camera_frames

    folder = dataset / 'images'
    folder.mkdir()
    # Same HEAD / LEFT / RIGHT rows and four time columns as the existing image path.
    def collage(points, stamps, header=True):
        top = 25 if header else 0
        canvas = Image.new('RGB', (320 * len(points), top + 3 * 180), 'black')
        draw = ImageDraw.Draw(canvas)
        for col, (point, stamp) in enumerate(zip(points, stamps, strict=True)):
            if header:
                draw.text((320 * col + 5, 5), f't={stamp:.2f}s', fill='white', font=ImageFont.load_default())
            for row, (tile, label) in enumerate(zip(point, ('HEAD', 'LEFT', 'RIGHT'), strict=True)):
                x, y = 320 * col, top + row * 180
                canvas.paste(tile, (x, y))
                draw.rectangle((x + 3, y + 3, x + 95, y + 19), fill='black')
                draw.text((x + 5, y + 5), label, fill='white', font=ImageFont.load_default())
        return canvas

    paths, actual, group, stamps = [], [], [], []
    with ExitStack() as stack:
        containers = [stack.enter_context(av.open(videos[c])) for c in ('scene', 'left', 'right')]
        streams = [camera_frames(c, times + [end_time], (320, 180)) for c in containers]
        clocks = [float(c.streams.video[0].time_base) for c in containers]
        for n, views in enumerate(zip(*streams, strict=True)):
            point = [item[0] for item in views]
            actual.append([item[1] * clock for item, clock in zip(views, clocks, strict=True)])
            if n == 0:
                collage([point], [times[0]], header=False).save(folder / 'first_views.jpg', quality=95)
            if n == len(times):
                collage([point], [end_time], header=False).save(folder / 'last_views.jpg', quality=95)
                continue
            group.append(point)
            stamps.append(times[n])
            if len(group) == 4 or n == len(times) - 1:
                path = folder / f'sheet_{len(paths) + 1:03d}.jpg'
                collage(group, stamps).save(path, quality=95)
                paths.append(path)
                group, stamps = [], []
            if (n + 1) % 200 == 0:
                print(f'Decoded {n+1}/{len(times)} synchronized time points', flush=True)
    return [folder / 'first_views.jpg', *paths, folder / 'last_views.jpg'], actual


def encode(sample):
    os.environ['IMAGE_MAX_TOKEN_NUM'] = '512'
    from qwen_training_length import TrainingTokenCounter
    counter = TrainingTokenCounter(MODEL, 512)

    class GridProcessor:
        patch_size = counter.processor.image_processor.patch_size
        merge_size = counter.processor.image_processor.merge_size

        def __call__(self, images, **kwargs):
            import torch
            return {'image_grid_thw': torch.tensor([counter.grid(p) for p in images])}

    with patch.object(counter.processor, 'image_processor', GridProcessor()), \
            patch('qwen_vl_utils.fetch_image', lambda item, **kwargs: item['image']):
        encoded = counter.template.encode(copy.deepcopy(sample))
    ids, labels = encoded['input_ids'], encoded['labels']
    grids = encoded['image_grid_thw'].tolist()
    visual_tokens = sum(math.prod(g) // 4 for g in grids)
    image_id = counter.processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
    if ids.count(image_id) != visual_tokens or len(grids) != len(sample['images']):
        raise ValueError('Visual-token expansion differs from actual image grids')
    supervised = [label for label in labels if label != -100]
    if not supervised or len(ids) > MAX_LENGTH:
        raise ValueError('Missing supervised target or full sample exceeds the sequence limit')
    text = counter.processor.tokenizer.decode(supervised)
    if sample['messages'][-1]['content'] not in text:
        raise ValueError('Teacher target was truncated during encoding')
    return dict(sequence_tokens=len(ids), visual_tokens=visual_tokens,
                supervised_tokens=len(supervised), nonvisual_tokens=len(ids)-visual_tokens,
                image_grids=grids, image_max_token_num=512,
                method='Actual Swift template and smart-resize image grids; pixel tensors omitted on CPU',
                truncation=False)


def prepare(dataset):
    if dataset.exists():
        raise FileExistsError('Use check for a completed probe; never overwrite prepared inputs')
    eid, duration = selected_episode()
    windows = source_windows(eid)
    videos = next(v for v in rows(VIDEO_SOURCE) if v['episode_raw_id'] == eid)
    probes = {}
    for cam in ('scene', 'left', 'right'):
        probes[cam] = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-show_entries', 'format=duration:stream=avg_frame_rate',
            '-of', 'json', videos[cam]], text=True))
        if abs(float(probes[cam]['format']['duration']) - duration) > 0.1:
            raise ValueError('Camera durations differ from the complete episode timeline')
    times = [i / 2 for i in range(math.ceil(duration * 2))]
    rate = probes['scene']['streams'][0]['avg_frame_rate']
    num, den = map(int, rate.split('/'))
    end_time = duration - den / num
    if end_time <= times[-1]:
        raise ValueError('Last-frame time must follow the regular sampling grid')
    dataset.mkdir(parents=True)
    images, actual = make_images(dataset, videos, times, end_time)
    prompt = make_prompt(windows, duration)
    prompt += 'First video frames (sample at 0.00s): top to bottom, HEAD, left wrist, right wrist.<image>'
    for n in range(0, len(times), 4):
        prompt += f'Sample sheet {n//4+1}: columns left to right are ' + ', '.join(
            f'{t:.2f}s' for t in times[n:n+4]) + '; each column top to bottom is HEAD, left wrist, right wrist.<image>'
    prompt += f'Last video frames (sample at {end_time:.2f}s): top to bottom, HEAD, left wrist, right wrist.<image>'
    target = merged_target(windows)
    sample = dict(messages=[dict(role='user', content=prompt),
                            dict(role='assistant', content=json.dumps(target, ensure_ascii=False))],
                  images=[str(p.resolve()) for p in images])
    line = json.dumps(sample, ensure_ascii=False) + '\n'
    for name, repeats in [('sample.jsonl', 1), ('train_4gpu.jsonl', 8),
                          ('memory_probe_4gpu.jsonl', 8), ('val.jsonl', 1)]:
        (dataset / name).write_text(line * repeats)
    (dataset / 'prompt.txt').write_text(prompt)
    write(dataset / 'target.json', target)
    write(dataset / 'sampling.json', dict(episode_raw_id=eid, duration_s=duration, cameras=videos,
          source_video_probes=probes, sample_fps=2, columns_per_sheet=4, tile_size=[320, 180],
          sample_times_s=times, endpoint_times_s=[0, end_time], actual_camera_times_s=actual,
          image_count=len(images), source_window_count=len(windows),
          source_subtasks=[e for m, _ in windows for e in m['core_l2_mapping']]))
    return finalize(dataset)


def finalize(dataset):
    """Resume the CPU encoding stage only after validating the decoded input sources."""
    if (dataset / 'summary.json').exists():
        raise FileExistsError('Completed probe inputs are immutable; use check')
    sampling = read(dataset / 'sampling.json')
    eid, duration = selected_episode()
    windows = source_windows(eid)
    sample, = rows(dataset / 'sample.jsonl')
    if (sampling['episode_raw_id'] != eid or sampling['duration_s'] != duration
            or json.loads(sample['messages'][-1]['content']) != merged_target(windows)
            or not sample['messages'][0]['content'].startswith(make_prompt(windows, duration))
            or len(sample['images']) != sampling['image_count']
            or not all(Path(p).is_file() for p in sample['images'])):
        raise ValueError('Cannot resume unrelated or changed inputs')
    print('Images ready; exercising actual Swift text and visual-grid encoding on CPU.', flush=True)
    encoded = encode(sample)
    write(dataset / 'encoding.json', encoded)
    write(dataset / 'source_windows.json', [dict(manifest=m, target=json.loads(r['messages'][-1]['content']))
                                          for m, r in windows])
    write(dataset / 'summary.json', dict(protocol=PROTOCOL, purpose='memory_probe_only',
          episode_raw_id=eid, duration_s=duration, image_count=len(sample['images']), source_dataset=str(SOURCE),
          source_sha256={str(p): sha(p) for p in [SOURCE/'manifest.jsonl', SOURCE/'train.jsonl', VIDEO_SOURCE,
                      MODEL/'config.json', *(Path(sampling['cameras'][c]) for c in ('scene', 'left', 'right'))]},
          max_length=MAX_LENGTH, encoding=encoded, teacher_history_used=False,
          label_status='Migrated source annotations for resource testing; no new teacher judgment.',
          code_sha256={p: sha(ROOT/p) for p in CODE},
          dataset_sha256={str(p.relative_to(dataset)): sha(p) for p in dataset.rglob('*') if p.is_file()}))
    return check(dataset)


def check(dataset):
    summary = read(dataset / 'summary.json')
    if summary['protocol'] != PROTOCOL or summary['max_length'] != MAX_LENGTH:
        raise ValueError('Wrong full-episode probe contract')
    for group, root in [('source_sha256', Path('/')), ('code_sha256', ROOT), ('dataset_sha256', dataset)]:
        for name, digest in summary[group].items():
            if sha(root / name) != digest:
                raise ValueError(f'Changed probe artifact: {name}')
    sample, = rows(dataset / 'sample.jsonl')
    if len(sample['images']) != summary['image_count'] or sample['messages'][0]['content'].count('<image>') != len(sample['images']):
        raise ValueError('Image markers or count changed')
    for name, n in [('train_4gpu.jsonl', 8), ('memory_probe_4gpu.jsonl', 8), ('val.jsonl', 1)]:
        data = rows(dataset / name)
        if len(data) != n or any(r != sample for r in data):
            raise ValueError('Every rank must receive the same full sample for both optimizer steps')
    if not (65536 < summary['encoding']['sequence_tokens'] < MAX_LENGTH):
        raise ValueError('Expected a full sample exceeding the old 64K limit, within the new 128K limit')
    return dict(status='ready', episode_raw_id=summary['episode_raw_id'], duration_s=summary['duration_s'],
                images=summary['image_count'],
                encoding={k: v for k, v in summary['encoding'].items() if k != 'image_grids'}, max_length=MAX_LENGTH,
                gpu_steps=2, submitted=False)


def pin(dataset, output):
    check(dataset)
    output.mkdir(parents=True, exist_ok=True)
    for name in ['summary.json', 'encoding.json', 'sampling.json', 'target.json', 'prompt.txt', 'source_windows.json']:
        destination = output / name
        if destination.exists() and sha(destination) != sha(dataset/name):
            raise ValueError(f'Existing run snapshot differs: {destination}')
        shutil.copy2(dataset/name, destination)
    for name in CODE:
        destination = output / 'source_snapshot' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'finalize', 'check', 'pin'])
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        result = prepare(args.dataset.resolve())
    elif args.action == 'finalize':
        result = finalize(args.dataset.resolve())
    elif args.action == 'check':
        result = check(args.dataset.resolve())
    else:
        if args.output is None:
            parser.error('pin requires --output')
        pin(args.dataset.resolve(), args.output.resolve())
        result = {'pinned': str(args.output)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
