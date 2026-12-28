"""Freeze the human-reviewed 40-episode benchmark for four Qwen variants.

No annotation API, teacher predictions, or assistant targets are used. History
placeholders must be bound to model-generated actions by the closed-loop runner.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'glove_sop_nonsense_quality_check/benchmark_object_sop_visible_l2_40'
OUTPUT = ROOT / 'data/benchmark_object_sop_visible_l2_40_20261209'
JOB = 'ei-songlinze-qwen35-test-20261209-bench40-v5-v6-closedloop'
CKPT = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora')
MODELS = {
    'v5-rank16': ('ei-songlinze-qwen35-sft-20261203-2300episodes-v5-rank16/v0-20261203-032711/checkpoint-1407', 'images', 'subtask_checks_v2'),
    'v5-video': ('ei-songlinze-qwen35-sft-20261205-v5-video-rank16-retry2/v0-20261205-142100/checkpoint-1407', 'videos', 'subtask_checks_v2'),
    'v5-full': ('ei-songlinze-qwen35-sft-20261207-v5-full-3ep/v0-20261207-144808/checkpoint-938', 'images', 'subtask_checks_v2'),
    'v6': ('ei-songlinze-qwen35-sft-20261208-v6-window-rank16/v0-20261208-083458/checkpoint-1407', 'images', 'window_checks_v1'),
}


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def lines(p, values):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(''.join(json.dumps(v, ensure_ascii=False) + '\n' for v in values))


def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def plan(events):
    from strict_windows import effective_timeline, strict_window_plans
    units, parents = effective_timeline(events)
    base = dict(start_s=0., end_s=events[-1]['end_s'], core_start_s=0.,
                core_end_s=events[-1]['end_s'], core_l2_indexes=[e['index'] for e in events])
    windows = [dict(w, index=i) for i, w in enumerate(strict_window_plans(base, events, units, parents), 1)]
    return units, windows


def prepare(source, output, workers):
    import qwen_protocol as protocol
    import qwen_prompt_builders as prompts
    from aggregate_window_labels import migrate_prompt, prompt_replacements
    from prepare_v5_native_video import convert_sample, json_line
    from window_inputs import teacher_modules, request_content
    upstream = teacher_modules(source.parent)
    l2, _, _, _, _ = upstream
    episodes = read(source / 'bench_selected.json')
    ids = [int(e['episode_raw_id']) for e in episodes]
    if len(ids) != 40 or len(set(ids)) != 40:
        raise ValueError('Expected exactly 40 unique episodes')
    boundaries = l2.load_boundaries(source / 'neutral_l2_annotations.json', episodes)
    videos = {int(v['episode_raw_id']): {k: str((source / v[k]).resolve())
              for k in ('scene', 'left', 'right')} for v in rows(source / 'video_manifest.jsonl')}
    # Preserve original wording for provenance only; no descriptions or truth in inputs.
    overlap = {}
    for dataset in ('fine_label_v5_20261202_count_fps421', 'fine_label_v6_window_checks'):
        for split in ('train', 'val'):
            path = ROOT / 'data' / dataset / f'{split}_episode_ids.json'
            overlap[f'{dataset}/{split}'] = sorted(set(ids) & set(map(int, read(path))))
    if any(overlap.values()):
        raise ValueError(f'Benchmark overlaps training/validation: {overlap}')
    template = protocol.TEMPLATE.read_text()
    replacements = prompt_replacements(template)
    if migrate_prompt(template, replacements) != (ROOT / 'scripts/prompts/qwen_window_checks_v1.md').read_text():
        raise ValueError('v6 template migration differs from its training template')
    # The same v5 prompt builder is used by the existing video and v6 evaluators.
    archive = CKPT / MODELS['v5-rank16'][0]
    archive = archive.parent.parent / 'qwen_prompt_sources'
    for name in ('qwen_protocol.py', 'qwen_prompt_builders.py', 'prompts/qwen_subtask_checks_v2.md'):
        if sha(archive / name) != sha(ROOT / 'scripts' / name):
            raise ValueError(f'v5 training prompt drift: {name}')
    model_specs = []
    for gpu, (variant, (rel, media, output_protocol)) in enumerate(MODELS.items()):
        checkpoint = CKPT / rel
        args = read(checkpoint / 'args.json')
        state = read(checkpoint / 'trainer_state.json')
        step = int(checkpoint.name.split('-')[-1])
        weights = sorted(checkpoint.glob('*.safetensors'))
        if state['global_step'] != step or not weights or any(p.stat().st_size == 0 for p in weights):
            raise ValueError(f'Incomplete checkpoint: {checkpoint}')
        model_specs.append(dict(variant=variant, gpu=gpu, checkpoint=str(checkpoint), step=step,
            model=args['model'], tuner_type=args['tuner_type'], media=media, protocol=output_protocol,
            input_file=str(output / 'inputs' / f'{variant}.jsonl'),
            checkpoint_metadata={p.name: sha(p) for p in (checkpoint/'args.json', checkpoint/'trainer_state.json')},
            weight_files={p.name: dict(size_bytes=p.stat().st_size, sha256=sha(p)) for p in weights},
            output_dir=str(ROOT / 'output' / JOB / variant)))
    if output.exists():
        raise FileExistsError(f'Use check for an existing frozen dataset: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.bench40-', dir=output.parent) as temp:
        stage = Path(temp) / 'dataset'
        stage.mkdir()
        for name in ('bench_selected.json', 'neutral_l2_annotations.json', 'video_manifest.jsonl', 'build_report.json'):
            target = stage / 'source' / name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source / name, target)
        model_episodes, truth, windows_all = [], [], []
        for e in episodes:
            eid = int(e['episode_raw_id'])
            labels = {k: e[k] for k in ('target_object_label', 'sop_label', 'visibility_label')}
            if any(v not in ('pass', 'fail') for v in labels.values()):
                raise ValueError(f'Unexpected human truth: {eid}')
            truth.append(dict(episode_raw_id=eid, **labels,
                end_to_end_label='fail' if 'fail' in labels.values() else 'pass'))
            units, windows = plan(boundaries[e['annotation_collect_id']])
            model_episodes.append(dict(episode_raw_id=eid, sop=e['sop'],
                annotation_collect_id=e['annotation_collect_id'],
                events=boundaries[e['annotation_collect_id']], subtask_mapping=units,
                videos=videos[eid], count_requirements=prompts.count_requirements(e['sop'])))
            windows_all.extend(dict(episode_raw_id=eid, **w) for w in windows)
        lines(stage / 'episodes.jsonl', model_episodes)
        lines(stage / 'ground_truth.jsonl', truth)
        lines(stage / 'windows.jsonl', windows_all)
        lines(stage / 'video_manifest.jsonl', [dict(episode_raw_id=e, **videos[e]) for e in ids])
        write(stage / 'episode_ids.json', ids)
        write(stage / 'source_boundaries.json', {f'episode_raw_{e["episode_raw_id"]}': e['events'] for e in model_episodes})

        def render(e):
            eid = e['episode_raw_id']
            folder = stage / 'media' / str(eid)
            wins = [{k: v for k, v in w.items() if k != 'episode_raw_id'}
                    for w in windows_all if w['episode_raw_id'] == eid]
            # Reuse the benchmark's FFmpeg sampling, camera layout, timestamp
            # overlays, and JPEG renderer. This template carries no labels.
            prepared = l2.prepare_windows(e, Path(e['videos']['scene']), '', e['subtask_mapping'],
                folder, hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest(),
                tile_width=320, max_request_bytes=128*1024**2, max_sheets=40,
                save_request=False, pipeline_id='qwen_bench40_strict80_core4_v1',
                include_descriptions=False, videos={k: Path(v) for k, v in e['videos'].items()},
                windows=wins, sample_fps=2)
            result = {v: [] for v in MODELS}
            for w, (_, sampling) in zip(wins, prepared, strict=True):
                times = sampling['sample_times_s']
                groups = [times[i:i+4] for i in range(0, len(times), 4)]
                directory = folder / 'windows' / f'{w["index"]:03d}'
                images = [directory/'first_views.jpg',
                          *(directory/f'sheet_{i:03d}.jpg' for i in range(1, len(groups)+1)),
                          directory/'last_views.jpg']
                image_paths = [str(output / p.relative_to(stage)) for p in images]
                prompt = prompts.window_prompt(prompts.template_for(template, e['count_requirements']),
                    e['sop'], e['subtask_mapping'], w, times)
                content = request_content(protocol.window_parts(prompt, groups))
                meta = dict(episode_raw_id=eid, kind='window', window_index=w['index'],
                    endpoint_sample_times_s=[w['start_s'], max(w['start_s'], w['end_s']-.04)])
                # convert_sample's assistant passthrough is discarded: benchmark
                # files intentionally contain user messages only.
                clip, messages = convert_sample(meta, dict(messages=[dict(role='user', content=content),
                    dict(role='assistant', content='')], images=image_paths), e['videos'], times)
                clip_data = json_line(clip).encode()
                clip_path = Path('clips') / (hashlib.sha256(clip_data).hexdigest() + '.clip.json')
                (stage/clip_path).parent.mkdir(exist_ok=True)
                (stage/clip_path).write_bytes(clip_data)
                common = dict(episode_raw_id=eid, window=w, sample_times_s=times,
                    endpoint_sample_times_s=meta['endpoint_sample_times_s'],
                    sampling=str(output/directory.relative_to(stage)/'sampling.json'))
                for variant, (_, media, _) in MODELS.items():
                    value = dict(common)
                    if media == 'videos':
                        value.update(messages=messages[:1], videos=[str(output/clip_path)])
                    else:
                        text = migrate_prompt(content, replacements) if variant == 'v6' else content
                        value.update(messages=[dict(role='user', content=text)], images=image_paths)
                    result[variant].append(value)
            print(f'Prepared {eid}: {len(wins)} windows', flush=True)
            return result

        results = {v: [] for v in MODELS}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for rendered in pool.map(render, model_episodes):
                for variant in MODELS:
                    results[variant].extend(rendered[variant])
        for variant, records in results.items():
            lines(stage / 'inputs' / f'{variant}.jsonl', records)
        source_files = [Path(__file__), *(ROOT/'scripts'/n for n in
            ('strict_windows.py', 'plan_strict_windows.py', 'window_inputs.py', 'qwen_protocol.py',
             'qwen_prompt_builders.py', 'qwen_counting.py', 'aggregate_window_labels.py',
             'prepare_v5_native_video.py', 'prompts/qwen_subtask_checks_v2.md', 'prompts/qwen_window_checks_v1.md'))]
        source_files.extend(source.parent/'bench'/n for n in
            ('l2_windows.py', 'head_camera.py', 'benchmark_common.py', 'sop_correctness_benchmark.py'))
        for p in source_files:
            relative = p.relative_to(ROOT) if p.is_relative_to(ROOT) else Path('teacher')/p.relative_to(source.parent)
            target = stage/'conversion_sources'/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
        media_stats = {}
        for cameras in videos.values():
            for path in cameras.values():
                p = Path(path)
                media_stats[path] = dict(size_bytes=p.stat().st_size, sha256=sha(p))
        write(stage/'media_integrity.json', media_stats)
        write(stage/'models.json', dict(job_name=JOB, gpus=4, assignment='one model per GPU',
            submitted=False, max_new_tokens=8192, max_length=65536, image_max_token_num=512,
            vision_chunk_patches=16384, models=model_specs))
        summary = dict(version='bench40_20261209', episode_count=40,
            original_l2_count=sum(len(e['events']) for e in model_episodes),
            effective_subtask_count=sum(len(e['subtask_mapping']) for e in model_episodes),
            window_count=len(windows_all), max_window_seconds=max(w['end_s']-w['start_s'] for w in windows_all),
            label_counts={k: dict(Counter(t[k] for t in truth)) for k in truth[0] if k != 'episode_raw_id'},
            overlap=overlap, source=str(source), annotation_fps=30, sample_fps=2,
            max_core_subtasks=4, exclusive_window_seconds=80, context_seconds=4,
            history_policy='Bind OBSERVED_ACTIONS_HANDOFF using this model previous outputs; never teacher history.',
            count_policy='Model localization/recovery at runtime; 4/2/1 FPS for <=60/<=120/>120 seconds; no frozen count locations.',
            truth_policy='Human episode labels only; no L2/window targets; fail is the error class.',
            status='data_prepared_not_submitted',
            files={str(p.relative_to(stage)): sha(p) for p in sorted(stage.rglob('*')) if p.is_file()})
        write(stage/'dataset.json', summary)
        stage.rename(output)
    return check(output)


def check(output):
    from PIL import Image
    from qwen_protocol import bind_handoff
    summary = read(output/'dataset.json')
    for name, digest in summary['files'].items():
        if sha(output/name) != digest:
            raise ValueError(f'Dataset changed: {name}')
    eps = {e['episode_raw_id']: e for e in rows(output/'episodes.jsonl')}
    truth = rows(output/'ground_truth.jsonl')
    if len(eps) != 40 or {t['episode_raw_id'] for t in truth} != set(eps):
        raise ValueError('Incomplete truth or episode manifest')
    wins = rows(output/'windows.jsonl')
    for eid, e in eps.items():
        units, expected = plan(e['events'])
        actual = [{k: v for k, v in w.items() if k != 'episode_raw_id'} for w in wins if w['episode_raw_id'] == eid]
        if units != e['subtask_mapping'] or actual != expected:
            raise ValueError(f'Window plan drift: {eid}')
        coverage = [i for w in actual for i in w['core_l2_indexes']]
        if coverage != list(range(1, len(units)+1)):
            raise ValueError(f'Core coverage drift: {eid}')
        if any(w['end_s']-w['start_s'] >= 80 or len(w['core_l2_indexes']) > 4 for w in actual):
            raise ValueError(f'Invalid strict window: {eid}')
    checked_images = set()
    for variant, (_, media, protocol) in MODELS.items():
        records = rows(output/'inputs'/f'{variant}.jsonl')
        if len(records) != len(wins):
            raise ValueError(f'Incomplete input rows: {variant}')
        for r, w in zip(records, wins, strict=True):
            if r['episode_raw_id'] != w['episode_raw_id'] or r['window'] != {k: v for k, v in w.items() if k != 'episode_raw_id'}:
                raise ValueError('Input/manifest mismatch')
            if [m['role'] for m in r['messages']] != ['user']:
                raise ValueError('Benchmark input must not contain assistant targets')
            text = r['messages'][0]['content']
            if f'Protocol: {protocol}' not in text or text.count('{{OBSERVED_ACTIONS_HANDOFF}}') != 1:
                raise ValueError('Wrong prompt contract/history')
            if set(re.findall(r'{{([A-Z_]+)}}', text)) != {'OBSERVED_ACTIONS_HANDOFF'}:
                raise ValueError('Unexpected unbound prompt placeholders')
            bind_handoff(text, [])
            marker = '<image>' if media == 'images' else '<video>'
            if text.count(marker) != len(r[media]):
                raise ValueError('Media placeholder mismatch')
            if media == 'images':
                if len(r[media]) != (len(r['sample_times_s'])+3)//4+2:
                    raise ValueError('Sheet count mismatch')
                for name in r[media]:
                    if name not in checked_images:
                        with Image.open(name) as im:
                            im.verify()
                        checked_images.add(name)
            else:
                clip_path = Path(r[media][0])
                clip = read(clip_path)
                if clip_path.name != sha(clip_path)+'.clip.json':
                    raise ValueError('Invalid content-addressed video descriptor')
                expected_times = sorted(set(r['sample_times_s']+r['endpoint_sample_times_s']))
                if clip['times_s'] != expected_times or clip['cameras'] != eps[r['episode_raw_id']]['videos']:
                    raise ValueError('Native-video sampling differs from image sampling/endpoints')
    for name, meta in read(output/'media_integrity.json').items():
        p = Path(name)
        if p.stat().st_size != meta['size_bytes'] or sha(p) != meta['sha256']:
            raise ValueError(f'Source media changed: {p}')
    return dict(status='passed', output=str(output), episodes=len(eps), windows=len(wins),
                image_files=len(checked_images), models=list(MODELS), submitted=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'check'))
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    result = prepare(args.source.resolve(), args.output.resolve(), args.workers) if args.action == 'prepare' else check(args.output.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))
