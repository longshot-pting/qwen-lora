"""Export/check SFT data against the Qwen-owned prompt contract.

`export --source-dataset` migrates saved labels without new visual judgments.
Astra requests remain annotation artifacts; Qwen training uses its own templates.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from build_dataset import (DEFAULT_TEACHER_REPO, count_example, read_json, request_example,
                           split_episodes, teacher_answer)
from merge_datasets import write_four_gpu_train
from reexport_short_windows import read_rows, write_jsonl
import qwen_protocol as shared
import qwen_prompt_builders as qwen_prompts

DEFAULT_SOURCE = Path('data/v3_80s_core4_observed_only_600episodes_per_action')
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / 'data/fine_label_train1000_v4_count_observations'
DEFAULT_RUN = DEFAULT_TEACHER_REPO / 'benchmark_object_sop_visible_l2_40/object_sop_visible_l2_run_subtask_checks_v2'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def section(text, before, after):
    if text.count(before) != 1 or text.count(after) != 1:
        raise ValueError(f'Expected one prompt section: {before}')
    return text.split(before, 1)[1].split(after, 1)[0].strip()


def migrate_episode(rows, upstream):
    """Preserve windows/images/split/labels; rebuild all task instructions."""
    pipeline = qwen_prompts
    history, task = [], None
    count_mapping = {}
    windows = [(m, r) for m, r in rows if m['kind'] == 'window']
    for position, (manifest, row) in enumerate(windows, 1):
        content = row['messages'][0]['content']
        task = section(content, 'Task SOP:\n', '\n\nWindow and judging scope:')
        context = section(content, 'Window and judging scope:\n', '\n\nAdjacent window context:')
        timeline = section(content, 'L2 time boundaries (absolute seconds; no action labels):\n',
                           '\n\nSampled frames and timestamps:')
        image_offset = content.index('First video frames (start pose):')
        image_content = content[image_offset:]
        times = [float(t) for group in re.findall(r'Sample sheet \d+: columns left to right are ([^;]+);', image_content)
                 for t in re.findall(r'([\d.]+)s', group)]
        if not times or image_content.count('<image>') != len(row['images']):
            raise ValueError('Invalid source frame timestamps or image placeholders')
        final = position == len(windows)
        answer = copy.deepcopy(json.loads(row['messages'][1]['content']))
        indexes = manifest['core_l2_indexes']
        matches = re.findall(r'(?:JUDGE|CONTEXT) L2-(\d+) \[([\d.]+), ([\d.]+)\)s', timeline)
        intervals = {int(i): (float(a), float(b)) for i, a, b in matches if int(i) in indexes}
        # Prefer full precision from the strict-window mapping when available.
        for unit in manifest.get('core_l2_mapping', []):
            intervals[unit['index']] = unit['start_s'], unit['end_s']
        bounds = re.search(r'shown interval \[([\d.]+), ([\d.]+)\)s', context)
        start = manifest.get('start_s', float(bounds[1]))
        end = manifest.get('end_s', float(bounds[2]))
        wire = shared.to_wire(answer, core_intervals=intervals)
        requirements = pipeline.count_requirements(task)
        if position == 1:
            remaining = requirements.copy()
            for old in pipeline.legacy_count_requirements(task):
                keys = ('sop_clause', 'target_count', 'target_phrase')
                match = next((new for new in remaining if all(new[k] == old[k] for k in keys)), None)
                if match is not None:
                    count_mapping[old['action_id']] = match
                    remaining.remove(match)
        locations = {r['action_id']: [] for r in requirements}
        for location in wire['count_locations']:
            mapped = count_mapping.get(location['action_id'])
            if mapped is not None:
                locations[mapped['action_id']] = location['subtask_indexes']
        wire['count_locations'] = [dict(action_id=aid, subtask_indexes=indexes) for aid, indexes in locations.items()]
        populated = pipeline.template_for(shared.TEMPLATE.read_text(), requirements)
        boundaries = (f'This is window {position}. ' +
            ('There is no previous window. ' if position == 1 else
             "Earlier actual actions are recorded in the cumulative history below. ") +
            ('This is the final video window; there is no later opportunity to perform an SOP step.' if final else
             'A later core window follows; its action is not provided here.'))
        for key, value in {'TASK_SOP': task, 'WINDOW_CONTEXT': shared.terminology(context),
                           'WINDOW_BOUNDARIES': boundaries, 'L2_EVENTS': shared.terminology(timeline),
                           'VIDEO_FRAMES': shared.frame_description(times)}.items():
            populated = populated.replace('{{' + key + '}}', value)
        prompt = shared.bind_handoff(populated, history)
        shared.parse_window(wire, indexes, start, end, final, {r['action_id'] for r in requirements},
                            min(a for a, _ in intervals.values()), max(b for _, b in intervals.values()), intervals)
        history.extend({'window_index': position, **a} for a in wire['observed_actions'])
        yield ({**manifest, 'protocol': shared.PROTOCOL, 'source_protocol': manifest.get('protocol', 'legacy_v3'),
                'prompt_migrated': True, 'labels_rejudged': False},
               {'messages': [{'role': 'user', 'content': prompt + image_content},
                             {'role': 'assistant', 'content': json.dumps(wire, ensure_ascii=False, separators=(',', ':'))}],
                'images': row['images']})
    if task is None:
        raise ValueError('Episode has no main-window samples')
    for manifest, row in rows:
        if manifest['kind'] != 'count_review':
            continue
        source_request = Path(manifest.get('source_request') or manifest['request'])
        sampling = read_json(source_request.with_name('sampling.json'))
        counts = json.loads(row['messages'][1]['content'])
        if len(counts['counts']) != 1:
            raise ValueError('Source count reviews must be per action')
        answer = counts['counts'][0]
        old = answer['action_id']
        if old not in count_mapping:
            continue
        requirement = count_mapping[old]
        action = requirement['action_id']
        sampled = [{**w, 'action_id': action} for w in sampling['windows'] if w['action_id'] == old]
        pipeline.parse_count_review({'counts': [{**answer, 'action_id': action}]}, [requirement])
        content = pipeline.count_observation_content([requirement], sampled)
        target = {'counts': [pipeline.observation_target(answer, action)]}
        yield ({**manifest, 'protocol': shared.PROTOCOL, 'prompt_migrated': True, 'labels_rejudged': False,
                'action_id': action, 'source_action_id': old, 'required_count': requirement['target_count']},
               {**row, 'messages': [{'role': 'user', 'content': content},
                                    {'role': 'assistant', 'content': json.dumps(target, ensure_ascii=False)}]})


def native_records(run, bench, upstream):
    """Read Astra artifacts for annotation review, not direct Qwen training."""
    from bench import subtask_protocol as astra_protocol
    if read_json(run / 'prompt_contract.json') != astra_protocol.contract():
        raise ValueError('Astra run prompt contract differs from the current shared contract')
    latest = {}
    for line in (run / 'results.jsonl').read_text().splitlines():
        row = json.loads(line); latest[int(row['episode_raw_id'])] = row
    completed = {eid: row for eid, row in latest.items() if row.get('status') == 'ok'}
    if not completed or any(row['pipeline_id'] != astra_protocol.PIPELINE_ID for row in completed.values()):
        raise ValueError('Expected completed shared-protocol Astra results')
    bench_rows = {int(row['episode_raw_id']): row for row in read_json(bench)}
    splits = split_episodes(sorted(completed), bench_rows, .2)
    for eid, result in sorted(completed.items()):
        folder = run / 'episodes' / str(eid)
        split = splits[eid]
        for window in result['windows']:
            index = window['window_index']; directory = folder / 'windows' / f'{index:03d}'
            sampling = read_json(directory / 'sampling.json')
            images = [directory / 'first_views.jpg',
                      *(directory / f'sheet_{i:03d}.jpg' for i in range(1, sampling['sheet_count'] + 1)),
                      directory / 'last_views.jpg']
            record = request_example(directory / 'inference_request.json', directory / 'response.json',
                                     images, verify_images=True)
            value = json.loads(record['messages'][1]['content'])
            if 'subtask_checks' not in value or 'error_events' in value:
                raise ValueError('Expected native subtask wire target')
            yield ({'episode_raw_id': eid, 'split': split, 'kind': 'window', 'window_index': index,
                    'core_l2_indexes': window['core_l2_indexes'], 'protocol': astra_protocol.PROTOCOL,
                    'request': str(directory / 'inference_request.json'), 'teacher_model': result['model']}, record)
        for directory in sorted((folder / 'count_review').glob('C*')):
            if (directory / 'response.json').is_file():
                yield ({'episode_raw_id': eid, 'split': split, 'kind': 'count_review',
                        'action_id': directory.name, 'protocol': astra_protocol.PROTOCOL,
                        'request': str(directory / 'request.json'), 'teacher_model': result['model']},
                       count_example(directory, verify_images=True))


def export(args):
    upstream = None
    records = {'train': [], 'val': []}
    source = args.source_run or args.source_dataset
    if args.output_dir.exists():
        raise ValueError(f'Output already exists: {args.output_dir}')
    input_hashes = {}
    if args.source_run:
        raise ValueError("Astra raw requests are annotation artifacts, not Qwen training prompts; "
                         "convert labels to Qwen windows and use --source-dataset")
    else:
        input_hashes = {f: sha256(source / f) for f in ('train.jsonl', 'val.jsonl', 'manifest.jsonl')}
        groups = read_rows(source)
        entries = (entry for _, rows in groups.items() for entry in migrate_episode(rows, upstream))
        old_summary = read_json(source / 'summary.json')
        window_settings = {k: old_summary[k] for k in ('exclusive_window_seconds', 'max_core_l2',
                           'padding_seconds', 'image_max_token_num') if k in old_summary}
    for manifest, row in entries:
        if row['messages'][0]['content'].count('<image>') != len(row['images']):
            raise ValueError('Image placeholder count mismatch')
        if any(not Path(path).is_file() for path in row['images']):
            raise ValueError('A referenced source image is missing')
        records[manifest['split']].append((manifest, row))
    if not all(records.values()):
        raise ValueError('Expected nonempty train and validation splits')
    summary = {'protocol': shared.PROTOCOL, 'source': str(source.resolve()), 'teacher_calls': 0,
               'count_review_revision': qwen_prompts.COUNT_REVIEW_REVISION,
               'annotation_method': 'copied_actual_teacher_requests' if args.source_run else 'prompt_and_schema_migration_only',
               'labels_rejudged': bool(args.source_run), 'source_dataset_sha256': input_hashes,
               **window_settings, 'prompt_contract': shared.contract(), 'counts': {}}
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.subtask-export-', dir=args.output_dir.parent) as temp:
        stage = Path(temp) / 'dataset'; stage.mkdir()
        for split, entries in records.items():
            rows = [r for _, r in entries]
            write_jsonl(stage / f'{split}.jsonl', rows)
            counts = Counter(m['kind'] for m, _ in entries)
            summary['counts'][split] = {'episodes': len({m['episode_raw_id'] for m, _ in entries}),
                'windows': counts['window'], 'count_reviews': counts['count_review'], 'samples': len(rows)}
            if split == 'train':
                summary['train_4gpu'] = write_four_gpu_train(stage, rows)
        write_jsonl(stage / 'manifest.jsonl', (m for entries in records.values() for m, _ in entries))
        probe_manifest = source / 'memory_probe_manifest.jsonl'
        if not args.source_run and probe_manifest.is_file():
            selected = [json.loads(line) for line in probe_manifest.read_text().splitlines() if line.strip()]
            probe_rows = [records[m['split']][m['line'] - 1][1] for m in selected]
            write_jsonl(stage / 'memory_probe.jsonl', probe_rows)
            padded_probe = list(probe_rows)
            while len(padded_probe) % 4:
                padded_probe.append(probe_rows[len(padded_probe) % len(probe_rows)])
            write_jsonl(stage / 'memory_probe_4gpu.jsonl', padded_probe)
            write_jsonl(stage / 'memory_probe_manifest.jsonl',
                        ({k: m[k] for k in ('split', 'line', 'episode_raw_id', 'kind')} for m in selected))
            summary['memory_probe_samples'] = len(probe_rows)
        (stage / 'prompt_contract.json').write_text(json.dumps(shared.contract(), indent=2) + '\n')
        (stage / 'prompt_template.txt').write_bytes(shared.TEMPLATE.read_bytes())
        summary['dataset_sha256'] = {f: sha256(stage / f) for f in
                                    ('train.jsonl', 'val.jsonl', 'train_4gpu.jsonl', 'manifest.jsonl', 'prompt_template.txt')}
        for path in stage.glob('memory_probe*.jsonl'):
            summary['dataset_sha256'][path.name] = sha256(path)
        for path in shared.snapshot(stage / 'qwen_prompt_sources'):
            summary['dataset_sha256'][str(path.relative_to(stage))] = sha256(path)
        (stage / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        if input_hashes != {f: sha256(source / f) for f in input_hashes}:
            raise ValueError('Source data changed during migration')
        stage.rename(args.output_dir)
    return summary


def checked_prompt_sources(dataset, contract):
    paths = shared.source_paths()
    if contract == shared.contract():
        return paths
    summary = read_json(dataset / 'summary.json')
    archives = [dataset / 'qwen_prompt_sources']
    if summary.get('qwen_source_snapshot'):
        archives.append(Path(summary['qwen_source_snapshot']))
    code = Path(shared.__file__).parent
    keys = set(contract['sources'])
    if ((contract.get('owner'), contract.get('protocol')) != (shared.OWNER, shared.PROTOCOL)
            or keys not in (set(paths), set(paths) - {'counting'})):
        raise ValueError('Dataset contains an unsupported prompt contract')
    relative = {key: paths[key].relative_to(code) for key in keys}
    expected = hashlib.sha256(json.dumps(contract['sources'], sort_keys=True).encode()).hexdigest()
    if contract['sha256'] != expected:
        raise ValueError('Archived prompt contract checksum mismatch')
    for archive in archives:
        archived = {key: archive / path for key, path in relative.items()}
        if all(path.is_file() and sha256(path) == contract['sources'][key]
               for key, path in archived.items()):
            return archived
    raise ValueError('Dataset prompt contract differs from the local Qwen prompt and its archive')


def check(dataset, teacher_repo, train_dataset=None):
    contract = read_json(dataset / 'prompt_contract.json')
    checked_prompt_sources(dataset, contract)
    summary = read_json(dataset / 'summary.json')
    if summary['prompt_contract'] != contract:
        raise ValueError('Dataset summary contract mismatch')
    for filename, expected in summary['dataset_sha256'].items():
        if sha256(dataset / filename) != expected:
            raise ValueError(f'Dataset content changed: {filename}')
    allowed = ('train.jsonl', 'train_4gpu.jsonl', 'memory_probe_4gpu.jsonl')
    if train_dataset and train_dataset.resolve() not in {(dataset / f).resolve() for f in allowed
                                                        if f in summary['dataset_sha256']}:
        raise ValueError('Training override is outside the checked dataset')
    return {'prompt_owner': 'qwen', 'protocol': shared.PROTOCOL, 'prompt_sha256': contract['sha256'],
            'counts': summary['counts'], 'status': 'aligned'}


def pin_training(dataset, teacher_repo, output):
    report = check(dataset, teacher_repo)
    saved = output / 'prompt_contract.json'
    if saved.exists() and read_json(saved) != read_json(dataset / 'prompt_contract.json'):
        raise ValueError('Training output already belongs to a different prompt contract')
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dataset / 'prompt_contract.json', saved)
    summary = read_json(dataset / 'summary.json')
    summary['dataset_directory'] = str(dataset.resolve())
    (output / 'training_dataset_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    contract = read_json(saved)
    sources = checked_prompt_sources(dataset, contract)
    root = Path(shared.__file__).parent
    for key, source in sources.items():
        relative = shared.source_paths()[key].relative_to(root)
        target = output / 'qwen_prompt_sources' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha256(target) != contract['sources'][key]:
            raise ValueError('Qwen prompt sources changed while saving a snapshot')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('export', 'check', 'pin-training'))
    parser.add_argument('--teacher-repo', type=Path, default=DEFAULT_TEACHER_REPO)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--source-dataset', type=Path, default=DEFAULT_SOURCE)
    sources.add_argument('--source-run', type=Path)
    parser.add_argument('--bench', type=Path, default=DEFAULT_RUN.parent / 'bench_selected.json')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--train-dataset', type=Path)
    parser.add_argument('--training-output', type=Path)
    args = parser.parse_args()
    if args.command == 'pin-training':
        if args.training_output is None:
            parser.error('--training-output is required for pin-training')
        report = pin_training(args.dataset_dir, args.teacher_repo, args.training_output)
    else:
        report = export(args) if args.command == 'export' else check(args.dataset_dir, args.teacher_repo, args.train_dataset)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
