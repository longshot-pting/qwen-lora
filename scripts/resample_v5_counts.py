"""Publish v5 with duration-based count sampling from its archived three-view frames."""

import argparse
import math
import shutil
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

import qwen_prompt_builders as prompts
from count_sampling import count_fps_limit
from export_completed_qwen_batch import REPO, TEACHER_REPO, digest, read, rows, write, write_rows
from subtask_dataset import check


SOURCE = REPO / 'data/fine_label_v5_20261202'
OUTPUT = REPO / 'data/fine_label_v5_20261202_count_fps421'
REGENERATED = {
    'train.jsonl', 'train_4gpu.jsonl', 'val.jsonl', 'manifest.jsonl', 'asset_manifest.jsonl',
    'image_integrity.jsonl', 'sequence_budgets.jsonl', 'token_budget_plan.json',
    'memory_probe.jsonl', 'memory_probe_4gpu.jsonl', 'memory_probe_manifest.jsonl',
    'validation_report.json', 'summary.json',
}


def regroup(images, window, fps, folder, tile_width):
    times = window['sample_times_s']
    target = math.ceil((window['end_s'] - window['start_s']) * fps) + 1
    if not (2 <= target < len(times) and len(images) == math.ceil(len(times) / 4)):
        raise ValueError('Archived count images do not match their sampling timestamps')
    indexes = [round(i * (len(times) - 1) / (target - 1)) for i in range(target)]
    selected = [times[index] for index in indexes]
    assets = []
    folder.mkdir(parents=True)
    for start in range(0, target, 4):
        columns = []
        sources = []
        for index in indexes[start:start + 4]:
            sheet, column = divmod(index, 4)
            with Image.open(images[sheet]) as image:
                expected_width = tile_width * min(4, len(times) - 4 * sheet)
                if image.width != expected_width:
                    raise ValueError(f'Unexpected archived count sheet width: {images[sheet]}')
                left = column * tile_width
                columns.append(image.crop((left, 0, left + tile_width, image.height)).convert('RGB'))
            sources.append({'path': str(images[sheet]), 'column': column})
        collage = Image.new('RGB', (tile_width * len(columns), max(image.height for image in columns)))
        for column, image in enumerate(columns):
            collage.paste(image, (column * tile_width, 0))
        path = folder / f'sheet_{len(assets) + 1:03d}.jpg'
        collage.save(path, quality=95, subsampling=0)
        assets.append((path, sources))
    return {**window, 'sample_times_s': selected, 'fps': fps, 'sheet_count': len(assets)}, assets


def publish(source, output):
    if output.exists():
        raise FileExistsError(output)
    check(source, TEACHER_REPO, source / 'train_4gpu.jsonl')
    summary = read(source / 'summary.json')
    if not summary.get('approved_split') or summary.get('count_review_revision') != prompts.COUNT_REVIEW_REVISION:
        raise ValueError('Expected the approved v5 count observations')
    sops = {episode['episode_raw_id']: episode['sop'] for episode in read(source / 'bench_selected.json')}
    archived_sampling = lru_cache(None)(read)
    manifests = rows(source / 'manifest.jsonl')
    original_integrity = rows(source / 'image_integrity.jsonl')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.v5-count-fps-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'dataset'
        stage.mkdir()
        for path in source.iterdir():
            if path.name in REGENERATED:
                continue
            if path.is_dir():
                (stage / path.name).symlink_to(path, target_is_directory=True)
            else:
                shutil.copy2(path, stage / path.name)
        added_assets = []
        retained_images = set()
        changes = []
        maxima = {}
        rewritten = set()
        for split in ('train', 'val'):
            samples = rows(source / f'{split}.jsonl')
            entries = (m for m in manifests if m['split'] == split)
            maxima[split] = 0
            for line, (manifest, sample) in enumerate(zip(entries, samples, strict=True), 1):
                images = [Path(path) for path in sample['images']]
                relative_images = [path.relative_to(source) for path in images]
                if manifest['kind'] == 'count_review':
                    action = manifest['action_id']
                    sampling = archived_sampling(manifest['source_sampling'])
                    window, = [w for w in sampling['windows'] if w['action_id'] == manifest['source_action_id']]
                    fps = count_fps_limit(window['end_s'] - window['start_s'])
                    if window['fps'] > fps:
                        folder = stage / 'resampled_counts' / str(manifest['episode_raw_id']) / action
                        revised, assets = regroup(images, window, fps, folder, sampling['tile_width_px'])
                        relative_images = [path.relative_to(stage) for path, _ in assets]
                        for (path, sources), relative in zip(assets, relative_images, strict=True):
                            added_assets.append(dict(local_path=str(relative), source_path=manifest['source_sampling'],
                                                     size_bytes=path.stat().st_size, method='resampled_count_columns',
                                                     source_columns=sources))
                        sampling_path = folder / 'sampling.json'
                        write(sampling_path, {'windows': [revised], 'fps': fps, 'tile_width_px': sampling['tile_width_px']})
                        manifest['training_sampling'] = str(sampling_path.relative_to(stage))
                        rewritten.add(manifest['training_sampling'])
                        requirements = [r for r in prompts.count_requirements(sops[manifest['episode_raw_id']])
                                        if r['action_id'] == action]
                        sample['messages'][0]['content'] = prompts.count_observation_content(
                            requirements, [{**revised, 'action_id': action}])
                        changes.append(dict(split=split, line=line, episode_raw_id=manifest['episode_raw_id'],
                                            action_id=action, old_fps=window['fps'], fps=fps,
                                            old_sheets=len(images), sheets=len(assets)))
                    maxima[split] = max(maxima[split], len(relative_images))
                retained_images.update(map(str, relative_images))
                sample['images'] = [str(output / path) for path in relative_images]
            write_rows(stage / f'{split}.jsonl', samples)
            if split == 'train':
                padding = summary['train_4gpu']['padded_from_train_lines']
                write_rows(stage / 'train_4gpu.jsonl', samples + [samples[index - 1] for index in padding])
        write_rows(stage / 'manifest.jsonl', manifests)
        write_rows(stage / 'asset_manifest.jsonl', [*rows(source / 'asset_manifest.jsonl'), *added_assets])
        write_rows(stage / 'image_integrity.jsonl', [r for r in original_integrity if r['path'] in retained_images])
        report = dict(source=str(source), changed=dict(Counter(row['split'] for row in changes)),
                      max_count_sheets=maxima, samples=changes, sampling='nearest archived frame, endpoints retained')
        write(stage / 'count_resampling.json', report)
        summary['count_sampling_policy'] = {'up_to_60': 4, 'up_to_120': 2, 'over_120': 1}
        for name in REGENERATED:
            summary['dataset_sha256'].pop(name, None)
        for name in (name for name in REGENERATED | rewritten | {'count_resampling.json'} if (stage / name).is_file()):
            summary['dataset_sha256'][name] = digest(stage / name)
        write(stage / 'summary.json', summary)
        stage.rename(output)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = publish(args.source.resolve(), args.output.resolve())
    print(f"Updated rows {report['changed']}, maximum count sheets {report['max_count_sheets']}")
