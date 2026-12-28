"""Evaluate a trained Qwen checkpoint on held-out episodes with model-only history.

Four independent GPU replicas; serial windows inside each episode. Restore the
training-time input hashes and prompt sources, never the later edited dataset.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECKPOINT_ROOT = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora')
TRAIN_RUN = CHECKPOINT_ROOT / 'ei-songlinze-qwen35-sft-20261130-1000episodes-v4'
DEFAULT_ADAPTER = TRAIN_RUN / 'v0-20261130-041308/checkpoint-591'
DEFAULT_DATASET = REPO.parent / 'fine_label_train1000_20261127'
DEFAULT_OUTPUT = REPO / 'output/ei-songlinze-qwen35-test-20261130-1000episodes-v4-closedloop'
MODEL = '/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B'
PROTOCOL = 'qwen_v4_episode_closed_loop_v1'
V5_PROTOCOL = 'qwen_v5_episode_closed_loop_v1'
HISTORY_START = 'Actual actions observed in earlier core windows, in their original time order (empty in the first window):\n'
HISTORY_END = '\n\nSubtask time boundaries (absolute seconds; no action labels):'
SNAPSHOT_FILES = ('val.jsonl', 'manifest.jsonl', 'selection_manifest.jsonl',
                  'bench_selected.json', 'source_boundaries.json', 'video_manifest.jsonl',
                  'image_integrity.jsonl')
V5_SNAPSHOT_FILES = (*SNAPSHOT_FILES, 'val_episode_ids.json', 'val_cross_version_episode_ids.json')
ENGINE_SETTINGS = dict(torch_dtype='bfloat16', max_length=65536,
                       template_type='qwen3_5', add_non_thinking_prefix=True)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def sha(path):
    with Path(path).open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256')
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def restore_inputs(dataset, training_summary, destination, *, files=SNAPSHOT_FILES):
    """Find each exact training file by hash, without modifying source data."""
    destination.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for name in files:
        expected = training_summary['dataset_sha256'][name]
        target = destination / name
        candidates = [target, dataset / name,
                      *sorted(dataset.glob(f'manual_review_backups/*/*/{name}'))]
        source = next((p for p in candidates if p.is_file() and sha(p) == expected), None)
        if source is None:
            raise ValueError(f'Cannot find training-time {name} with sha256={expected}')
        if source != target:
            if target.exists():
                raise ValueError(f'Frozen input changed: {target}')
            shutil.copyfile(source, target)
        if sha(target) != expected:
            raise ValueError(f'Snapshot changed while copying: {name}')
        provenance[name] = {'sha256': expected, 'source': str(source.resolve())}
    return provenance


def initialize_runtime(checkpoint, *, full_model=False):
    """Import archived Qwen modules before any pipeline imports them."""
    run = checkpoint.parent.parent
    archive = run / 'qwen_prompt_sources'
    sys.path.insert(0, str(archive))
    import qwen_protocol as qwen
    if Path(qwen.__file__).resolve().parent != archive.resolve():
        raise ValueError('Qwen modules were imported before the checkpoint prompt snapshot')
    if qwen.contract() != read(run / 'prompt_contract.json'):
        raise ValueError('Checkpoint prompt source snapshot does not match its contract')
    training = read(checkpoint / 'args.json')
    expected = dict(torch_dtype='bfloat16', max_length=65536, template='qwen3_5',
                    enable_thinking=False, add_non_thinking_prefix=True)
    if any(training.get(k) != v for k, v in expected.items()):
        raise ValueError('Checkpoint training settings differ from the inference settings')
    if full_model != (training.get('tuner_type') == 'full'):
        raise ValueError(f'Checkpoint type differs from the requested inference mode: {checkpoint}')
    if not full_model and not (checkpoint / 'adapter_model.safetensors').is_file():
        raise FileNotFoundError(checkpoint / 'adapter_model.safetensors')
    return qwen


def unbind_teacher_history(content):
    if content.count(HISTORY_START) != 1 or content.count(HISTORY_END) != 1:
        raise ValueError('Expected exactly one delimited previous-actions section')
    before, tail = content.split(HISTORY_START, 1)
    history, after = tail.split(HISTORY_END, 1)
    if not isinstance(json.loads(history), list):
        raise ValueError('Invalid reference history section')
    result = before + HISTORY_START + '{{OBSERVED_ACTIONS_HANDOFF}}' + HISTORY_END + after
    if result.count('{{OBSERVED_ACTIONS_HANDOFF}}') != 1:
        raise ValueError('History placeholder is ambiguous')
    return result


def count_reference(answer, metadata):
    """Attach the scoring-only verdict to an observation-only SFT answer."""
    item = answer['counts'][0]
    if 'verdict' in item:
        return answer
    from qwen_prompt_builders import parse_count_review
    target = metadata['required_count']
    requirement = dict(action_id=metadata['action_id'], target_count=target,
                       target_phrase='圈' if target % 1 else '')
    parsed = parse_count_review(answer, [requirement], observations=True)
    return {'counts': list(parsed.values())}


def read_groups(inputs):
    from evaluate import score_window, score_count
    lines = (inputs / 'val.jsonl').read_text(encoding='utf-8').splitlines(keepends=True)
    metadata = rows(inputs / 'manifest.jsonl')
    validation = [m for m in metadata if m['split'] == 'val']
    if len(lines) != len(validation):
        raise ValueError('Validation manifest and samples differ in length')
    groups = {}
    for number, (line, meta) in enumerate(zip(lines, validation), 1):
        sample = json.loads(line)
        if [m['role'] for m in sample['messages']] != ['user', 'assistant']:
            raise ValueError('Expected one user input and one scoring-only reference')
        reference = json.loads(sample['messages'][-1]['content'])
        if meta['kind'] == 'window':
            if [r['subtask_index'] for r in reference['subtask_checks']] != meta['core_l2_indexes']:
                raise ValueError(f'Subtask alignment differs at row {number}')
            unbind_teacher_history(sample['messages'][0]['content'])
            score_window(reference, reference, Counter())
        elif meta['kind'] == 'count_review':
            if [c['action_id'] for c in reference['counts']] != [meta['action_id']]:
                raise ValueError(f'Count alignment differs at row {number}')
            reference = count_reference(reference, meta)
            score_count(reference, reference, Counter())
        else:
            raise ValueError(f'Unknown reference kind: {meta["kind"]}')
        groups.setdefault(meta['episode_raw_id'], []).append(dict(
            row=number, manifest=meta, sample=sample,
            sample_sha256=hashlib.sha256(line.encode()).hexdigest()))
    train_ids = {m['episode_raw_id'] for m in metadata if m['split'] == 'train'}
    selected = {r['episode_raw_id'] for r in rows(inputs / 'selection_manifest.jsonl') if r['split'] == 'val'}
    if train_ids & groups.keys() or selected != groups.keys():
        raise ValueError('Invalid episode split or validation selection')
    return groups


def prepared_windows(records):
    """Use held-out neutral inputs; drop all reference actions before inference."""
    result = []
    windows = sorted((r for r in records if r['manifest']['kind'] == 'window'),
                     key=lambda r: r['manifest']['window_index'])
    for index, record in enumerate(windows, 1):
        meta, sample = record['manifest'], record['sample']
        if meta['window_index'] != index:
            raise ValueError('Window indexes must be consecutive')
        window = {k: copy.deepcopy(meta[k]) for k in (
            'start_s', 'end_s', 'core_start_s', 'core_end_s', 'core_l2_indexes')}
        window['index'] = index
        prompt = unbind_teacher_history(sample['messages'][0]['content'])
        if prompt.count('<image>') != len(sample['images']):
            raise ValueError('Image placeholder count differs')
        result.append((window, [{'text': prompt}], list(sample['images'])))
    return result


def build_catalog(inputs, groups):
    from strict_windows import effective_timeline
    bench = {r['episode_raw_id']: r for r in read(inputs / 'bench_selected.json')}
    boundaries = read(inputs / 'source_boundaries.json')
    videos = {r['episode_raw_id']: {k: Path(r[k]) for k in ('scene', 'left', 'right')}
              for r in rows(inputs / 'video_manifest.jsonl')}
    catalog = {}
    for eid, records in groups.items():
        # Quality labels in bench_selected never enter the production pipeline.
        episode = {k: bench[eid][k] for k in ('episode_raw_id', 'sop', 'annotation_collect_id')}
        events = boundaries[episode['annotation_collect_id']]
        units, _ = effective_timeline(events)
        observed = []
        for window, _, _ in prepared_windows(records):
            indexes = window['core_l2_indexes']
            if not 0 < window['end_s'] - window['start_s'] < 80 or len(indexes) > 4:
                raise ValueError(f'Invalid strict window for {eid}')
            if (abs(window['core_start_s'] - units[indexes[0]-1]['start_s']) > 1e-6
                    or abs(window['core_end_s'] - units[indexes[-1]-1]['end_s']) > 1e-6):
                raise ValueError(f'Window boundaries changed for {eid}')
            observed.extend(indexes)
        if observed != [u['index'] for u in units]:
            raise ValueError(f'Incomplete or repeated subtask coverage for {eid}')
        catalog[eid] = dict(episode=episode, events=events, videos=videos[eid])
    return catalog


def partition(groups):
    shards, loads = [[], [], [], []], [0, 0, 0, 0]
    weights = [(sum(len(r['sample']['images']) * 512 for r in records), eid)
               for eid, records in groups.items()]
    for weight, eid in sorted(weights, reverse=True):
        worker = min(range(4), key=lambda i: loads[i])
        shards[worker].append(eid)
        loads[worker] += weight
    return [sorted(ids) for ids in shards]


def code_fingerprints(adapter, teacher_repo, *, v5=False):
    names = ('evaluate_v4_episodes.py', 'v4_semantic_report.py', 'predict_episode.py',
             'evaluate.py', 'compare_quality.py', 'experiment_protocol.py', 'qwen_recovery.py')
    if v5:
        names += ('v5_episode_evaluation.py', 'count_sampling.py', 'qwen35_eval_vision.py')
    files = [REPO / 'scripts' / name for name in names]
    files.append(REPO / 'scripts/prompts/v4_semantic_review.html')
    files += [teacher_repo / 'bench' / name for name in (
        'head_camera.py', 'l2_windows.py', 'sop_correctness_benchmark.py',
        'object_sop_visible_l2_fine_benchmark.py', 'object_sop_visible_fine_schema.py')]
    files += sorted((adapter.parent.parent / 'qwen_prompt_sources').rglob('*.py'))
    files += sorted((adapter.parent.parent / 'qwen_prompt_sources').rglob('*.md'))
    return {str(p.resolve()): sha(p) for p in files}


def full_model_files(checkpoint):
    """Check the shard index against tensor headers before accepting a full checkpoint."""
    from safetensors import safe_open
    index = 'model.safetensors.index.json'
    weight_map = read(checkpoint / index)['weight_map']
    if not weight_map:
        raise ValueError(f'Empty model weight index: {checkpoint}')
    shards = sorted(set(weight_map.values()))
    for shard in shards:
        if Path(shard).name != shard or not shard.endswith('.safetensors'):
            raise ValueError(f'Invalid model shard name: {shard}')
        with safe_open(checkpoint / shard, framework='np') as weights:
            if set(weights.keys()) != {k for k, v in weight_map.items() if v == shard}:
                raise ValueError(f'Model shard differs from the weight index: {shard}')
    files = [index, *shards, 'config.json', 'generation_config.json', 'processor_config.json',
             'preprocessor_config.json', 'tokenizer_config.json', 'tokenizer.json', 'chat_template.jinja']
    if not all((checkpoint / name).is_file() for name in files):
        raise ValueError(f'Missing model or processor files: {checkpoint}')
    return files


def trained_checkpoint(args):
    return args.adapter or Path(args.model)


def fingerprint(args, qwen):
    bundle = getattr(args, 'input_bundle', None)
    checkpoint = trained_checkpoint(args)
    reference_adapter = getattr(args, 'reference_adapter', checkpoint)
    result = dict(protocol=PROTOCOL, model=args.model,
                training_args_sha256=sha(checkpoint / 'args.json'),
                training_summary_sha256=sha(reference_adapter.parent.parent / 'training_dataset_summary.json'),
                prompt_contract=qwen.contract(), code_sha256=code_fingerprints(reference_adapter, args.teacher_repo, v5=bool(bundle)),
                engine_settings=ENGINE_SETTINGS, max_new_tokens=args.max_new_tokens,
                teacher_repo=str(args.teacher_repo.resolve()), image_max_token_num=512,
                teacher_history_used=False)
    if args.adapter is None:
        result.update(checkpoint_type='full', model_files_sha256={
            name: sha(checkpoint / name) for name in full_model_files(checkpoint)})
    else:
        result.update(adapter=str(checkpoint.resolve()), adapter_sha256=sha(checkpoint / 'adapter_model.safetensors'))
    if bundle:
        result.update(input_bundle=str(bundle), input_bundle_sha256=sha(bundle / 'bundle.json'),
                      shared_media_inventory_sha256=sha(bundle / 'media_stats.json'),
                      vision_chunk_patches=args.vision_chunk_patches,
                      count_fps_policy=read(bundle / 'bundle.json')['count_sampling_policy'])
    if getattr(args, 'native_video_dataset', None):
        result.update(native_video=True, native_video_dataset=str(args.native_video_dataset),
                      native_video_inputs=args.native_video_pin)
        for name in ('v5_native_video_evaluation.py', 'qwen35_native_template.py', 'qwen35_native_media.py',
                     'qwen35_native_chunks.py', 'qwen35_native_layout.py', 'prepare_v5_native_video.py'):
            path = REPO / 'scripts' / name
            result['code_sha256'][str(path)] = sha(path)
        if getattr(args, 'full_merger', False):
            from v5_video_merger_config import validate_checkpoint
            result['full_merger'] = validate_checkpoint(checkpoint)
            for name in ('qwen35_merger_inference.py', 'v5_video_merger_config.py',
                         'run_v5_video_merger_evaluation.sh'):
                path = REPO / 'scripts' / name
                result['code_sha256'][str(path)] = sha(path)
    return result


def asset_fingerprints(groups, catalog):
    images = {p for records in groups.values() for r in records for p in r['sample']['images']}
    paths = images | {str(p) for info in catalog.values() for p in info['videos'].values()}
    result = {}
    for name in sorted(paths):
        path = Path(name)
        stat = path.stat()
        if not path.is_file() or not stat.st_size:
            raise ValueError(f'Missing/empty media: {path}')
        result[name] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    return result


def validate_plan(args, plan, qwen, groups, catalog):
    if plan['fingerprint'] != fingerprint(args, qwen):
        raise ValueError('Model, code or inference settings changed since the run was planned')
    bundle = getattr(args, 'input_bundle', None)
    for name in V5_SNAPSHOT_FILES if bundle else SNAPSHOT_FILES:
        if sha(args.output_dir / 'inputs' / name) != plan['inputs'][name]['sha256']:
            raise ValueError(f'Pinned input changed: {name}')
    if plan['assets'] != asset_fingerprints(groups, catalog):
        raise ValueError('Input images or source videos changed since planning')
    if len(plan['workers']) != 4 or [w['worker'] for w in plan['workers']] != list(range(4)):
        raise ValueError('Expected exactly four indexed episode shards')
    ids = [eid for worker in plan['workers'] for eid in worker['episode_ids']]
    if len(ids) != len(set(ids)) or set(ids) != groups.keys():
        raise ValueError('Episode shards are incomplete or overlap')
    if bundle and plan['cohorts'] != v5_cohorts(args.output_dir / 'inputs', groups):
        raise ValueError('Pinned v5 validation cohorts changed')


def v5_cohorts(inputs, groups):
    all_ids = read(inputs / 'val_episode_ids.json')
    cross = read(inputs / 'val_cross_version_episode_ids.json')
    if len(set(all_ids)) != len(all_ids) or set(all_ids) != groups.keys():
        raise ValueError('Pinned v5 validation episode IDs differ from scoring records')
    if len(set(cross)) != len(cross) or not set(cross) < set(all_ids):
        raise ValueError('Invalid v5 cross-version subset')
    return {'cross_version': sorted(cross), 'additional': sorted(set(all_ids) - set(cross))}


def make_plan(args, qwen):
    if (args.output_dir / 'episode_plan.json').exists():
        raise ValueError('Existing plan: use --resume, --merge-only or a fresh output directory')
    summary = read(getattr(args, 'reference_adapter', trained_checkpoint(args)).parent.parent / 'training_dataset_summary.json')
    bundle = getattr(args, 'input_bundle', None)
    inputs = restore_inputs(bundle / 'inputs' if bundle else args.dataset_dir, summary, args.output_dir / 'inputs',
                            files=V5_SNAPSHOT_FILES if bundle else SNAPSHOT_FILES)
    groups = read_groups(args.output_dir / 'inputs')
    if len(groups) != summary['validation_episodes'] or sum(map(len, groups.values())) != summary['counts']['val']['samples']:
        raise ValueError('Validation episode/sample count differs from training')
    catalog = build_catalog(args.output_dir / 'inputs', groups)
    devices = (args.devices or os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3')).split(',')
    if len(devices) != 4 or len(set(devices)) != 4 or any(not d.strip() for d in devices):
        raise ValueError('Exactly four distinct GPU IDs/UUIDs are required')
    plan = dict(fingerprint=fingerprint(args, qwen), inputs=inputs,
                assets=asset_fingerprints(groups, catalog), episode_count=len(groups),
                reference_rows=sum(map(len, groups.values())), workers=[],
                input_policy='Frozen validation windows/images; replace all reference history with model history. '
                             'Counts use model localization/recovery and newly sampled source video frames.',
                failure_policy='Invalid output stops that episode; keep validated prefix. '
                               'Infrastructure errors stop the job. Resume retries uncommitted episodes.',
                scoring='Teacher agreement including invalid/missing decisions; evidence text is reviewed manually.')
    integrity = {str(args.dataset_dir / r['path']): r for r in rows(args.output_dir / 'inputs/image_integrity.jsonl')}
    images = {p for records in groups.values() for r in records for p in r['sample']['images']}
    if any(p not in integrity or plan['assets'][p]['bytes'] != integrity[p]['size_bytes'] for p in images):
        raise ValueError('Validation image sizes differ from training-time image integrity records')
    plan['asset_validation'] = 'Training-time image sizes; all media size/mtime pinned for worker and resume validation.'
    if bundle:
        if plan['assets'] != read(bundle / 'media_stats.json'):
            raise ValueError('Validation media differs from the shared v5 bundle')
        plan['cohorts'] = v5_cohorts(args.output_dir / 'inputs', groups)
    if getattr(args, 'native_video_dataset', None):
        plan['input_policy'] = ('Same frozen v5 episodes, targets and strict80/core4 windows. '
            'Native three-view video with absolute timestamps and merged/deduplicated main endpoints. '
            'Replace all reference history with model history. Counts use model localization/recovery '
            'and v5 inclusive sampling at 4/2/1 FPS. Recovery reuses the current main-window video.')
    for number, ids in enumerate(partition(groups)):
        plan['workers'].append(dict(worker=number, gpu=devices[number], episode_ids=ids,
                                    reference_rows=sum(len(groups[eid]) for eid in ids)))
    write(args.output_dir / 'episode_plan.json', plan)
    write(args.output_dir / 'validation_episode_ids.json', sorted(groups))
    return plan, groups, catalog


def request_kind(content):
    import re
    if re.search(r'^Review only the execution counts', content, re.M):
        return 'count', re.findall(r'^- (C\d+):', content, re.M)
    if content.startswith('Locate the listed SOP actions'):
        return 'recovery', re.findall(r'^- (C\d+):', content, re.M)
    match = re.search(r'Call (\d+);', content)
    if not match:
        raise ValueError('Unknown inference request')
    return 'window', int(match[1])


def evaluate_episode(args, eid, records, info, engine, upstream, *, prediction_runner=None, wire_protocol=None):
    from swift.infer_engine import InferRequest, RequestConfig
    from evaluate import parse_json_answer, inference_heartbeat
    from predict_episode import predict_episode, validate_prediction, InvalidPrediction
    import qwen_protocol as qwen
    if prediction_runner is not None:
        predict_episode = prediction_runner
    if wire_protocol is not None:
        qwen = wire_protocol
    directory = args.output_dir / 'episodes' / str(eid)
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / 'result.json'
    accepted, calls = {}, []
    by_window = {r['manifest']['window_index']: r for r in records if r['manifest']['kind'] == 'window'}
    by_count = {r['manifest']['action_id']: r for r in records if r['manifest']['kind'] == 'count_review'}
    config = RequestConfig(max_tokens=args.max_new_tokens, temperature=0)
    media = None
    if getattr(args, 'native_video_dataset', None):
        from v5_native_video_evaluation import EpisodeMedia
        media = EpisodeMedia(args, eid, records, info, directory / 'inputs')
    started = time.monotonic()
    with (directory / 'calls.jsonl').open('w', encoding='utf-8') as sink:
        def infer(content, images):
            kind, identity = request_kind(content)
            inputs = (media.request(kind, identity, content, images) if media else
                      dict(messages=[dict(role='user', content=content)], images=images))
            call = dict(episode_raw_id=eid, kind=kind, identity=identity,
                        input_messages=inputs['messages'], input_images=inputs.get('images', []),
                        protocol=PROTOCOL, teacher_history_used=False)
            if media:
                call['input_videos'] = inputs['videos']
            tick = time.monotonic()
            try:
                with inference_heartbeat(f'episode={eid} {kind}={identity}'):
                    choice = engine.infer([InferRequest(**copy.deepcopy(inputs))],
                                          request_config=config)[0].choices[0]
                call.update(raw=choice.message.content, finish_reason=choice.finish_reason)
            except Exception as error:
                call.update(raw='', finish_reason='engine_error', error=str(error))
                raise
            finally:
                call['elapsed_s'] = time.monotonic() - tick
                calls.append(call)
                sink.write(json.dumps(call, ensure_ascii=False) + '\n')
                sink.flush()
            return validate_prediction(parse_json_answer, call['raw'])

        def on_prediction(kind, identity, prediction):
            item = (by_window if kind == 'window' else by_count).get(identity)
            if item is None:
                return  # Still retained in calls/result for SOP count actions without a reference row.
            matches = [c for c in calls if c['kind'] == kind and c['identity'] == (identity if kind == 'window' else [identity])]
            call = matches[-1] if matches else None
            answer = qwen.to_wire(prediction) if kind == 'window' else {'counts': [prediction]}
            accepted[item['row']] = dict(row=item['row'], episode_raw_id=eid,
                sample_sha256=item['sample_sha256'], raw=call['raw'] if call else json.dumps(answer, ensure_ascii=False),
                prediction=answer, valid=True, protocol=PROTOCOL,
                finish_reason=call['finish_reason'] if call else 'pipeline_result',
                source_kind='model_generation' if call else 'pipeline_count_result',
                input_messages=call['input_messages'] if call else [], input_images=call['input_images'] if call else [])
            if media:
                accepted[item['row']]['input_videos'] = call['input_videos'] if call else []

        failure, fatal = None, None
        try:
            predict_episode(directory, info['episode'], info['events'], info['videos'],
                qwen.TEMPLATE.read_text(encoding='utf-8'), result_path, infer, upstream,
                work_dir=directory / 'inputs', on_prediction=on_prediction,
                protocol=qwen.PROTOCOL, window_protocol='strict80', prepared_inputs=prepared_windows(records),
                **({'count_preparer': media.prepare_count} if media else {}))
            if set(accepted) != {r['row'] for r in records}:
                raise RuntimeError(f'Completed episode {eid} does not cover every reference row')
        except InvalidPrediction as error:
            failure = str(error)
        except Exception as error:
            failure, fatal = f'{type(error).__name__}: {error}', error
        if failure and calls:
            call = calls[-1]
            item = (by_window.get(call['identity']) if call['kind'] == 'window' else
                    by_count.get(call['identity'][0]) if call['kind'] == 'count' and len(call['identity']) == 1 else None)
            if item is not None and item['row'] not in accepted:
                accepted[item['row']] = dict(row=item['row'], episode_raw_id=eid,
                    sample_sha256=item['sample_sha256'], raw=call['raw'], finish_reason=call['finish_reason'],
                    valid=False, pipeline_error=failure, protocol=PROTOCOL,
                    input_messages=call['input_messages'], input_images=call['input_images'])
                if media:
                    accepted[item['row']]['input_videos'] = call['input_videos']
        result = read(result_path) if result_path.exists() else {'episode_raw_id': eid, 'windows': []}
        result.update(status='pipeline_error' if fatal else 'invalid_model_output' if failure else 'completed',
                      error=failure, teacher_history_used=False, evaluation_protocol=PROTOCOL,
                      elapsed_s=time.monotonic() - started)
        write(result_path, result)
        predictions = [accepted.get(r['row'], dict(row=r['row'], episode_raw_id=eid,
            sample_sha256=r['sample_sha256'], raw='', valid=False, protocol=PROTOCOL,
            finish_reason='not_run_dependency_failure', pipeline_error=f'Not run after episode failure: {failure}',
            input_messages=[], input_images=[])) for r in sorted(records, key=lambda r: r['row'])]
        if fatal is not None:
            raise fatal  # No commit marker: --resume retries this entire episode.
        write(directory / 'evaluation.json', dict(protocol=PROTOCOL, episode_raw_id=eid,
              status=result['status'], predictions=predictions, generation_calls=len(calls),
              result_sha256=sha(result_path), calls_sha256=sha(directory / 'calls.jsonl')))
        return result['status']


def committed_episode(directory, eid, records):
    path = directory / 'evaluation.json'
    if not path.exists():
        return None
    commit = read(path)
    expected = {r['row']: r['sample_sha256'] for r in records}
    actual = commit.get('predictions', [])
    if (commit.get('protocol') != PROTOCOL or commit.get('episode_raw_id') != eid
            or len(actual) != len(expected)
            or any(type(p.get('row')) is not int for p in actual)
            or {p['row']: p.get('sample_sha256') for p in actual} != expected
            or sha(directory / 'result.json') != commit.get('result_sha256')
            or sha(directory / 'calls.jsonl') != commit.get('calls_sha256')):
        raise ValueError(f'Invalid committed episode: {eid}')
    return commit


def worker(args, groups, catalog, plan, *, episode_evaluator=None):
    from evaluate import load_engine, progress, inference_heartbeat
    from window_inputs import teacher_modules
    ids = plan['workers'][args.worker_index]['episode_ids']
    pending = [eid for eid in ids if committed_episode(args.output_dir / 'episodes' / str(eid), eid, groups[eid]) is None]
    if not pending:
        progress(f'worker{args.worker_index}: all {len(ids)} episodes already committed')
        return
    upstream = teacher_modules(args.teacher_repo)
    options = dict(ENGINE_SETTINGS)
    if getattr(args, 'vision_chunk_patches', None):
        options['vision_chunk_patches'] = args.vision_chunk_patches
    if getattr(args, 'native_video_dataset', None):
        options['native_video'] = True
    with inference_heartbeat(f'worker{args.worker_index}: loading {trained_checkpoint(args).name}'):
        engine = load_engine(args.model, args.adapter, **options)
    for number, eid in enumerate(pending, 1):
        directory = args.output_dir / 'episodes' / str(eid)
        if directory.exists():
            shutil.rmtree(directory)  # Only an uncommitted episode under this pinned run.
        progress(f'worker{args.worker_index}: episode {eid} ({number}/{len(pending)})')
        status = (episode_evaluator or evaluate_episode)(args, eid, groups[eid], catalog[eid], engine, upstream)
        progress(f'worker{args.worker_index}: episode {eid}: {status}')


def merge(args, groups, plan):
    from compare_quality import load_predictions, summarize
    from v4_semantic_report import write_report
    predictions, episode_statuses = {}, {}
    for eid in sorted(groups):
        commit = committed_episode(args.output_dir / 'episodes' / str(eid), eid, groups[eid])
        if commit is None:
            raise ValueError(f'Episode {eid} is incomplete; use --resume')
        episode_statuses[eid] = commit['status']
        for row in commit['predictions']:
            if row['row'] in predictions:
                raise ValueError(f'Duplicate prediction row: {row["row"]}')
            predictions[row['row']] = row
    ordered = sorted((r for records in groups.values() for r in records), key=lambda r: r['row'])
    if set(predictions) != {r['row'] for r in ordered}:
        raise ValueError('Merged predictions do not cover all reference rows')
    target = args.output_dir / 'predictions.jsonl'
    target.write_text(''.join(json.dumps(predictions[i], ensure_ascii=False) + '\n' for i in sorted(predictions)), encoding='utf-8')
    references = []
    for record in ordered:
        reference = json.loads(record['sample']['messages'][-1]['content'])
        if record['manifest']['kind'] == 'count_review':
            reference = count_reference(reference, record['manifest'])
        references.append(reference)
    loaded = load_predictions(target, references, [r['sample_sha256'] for r in ordered])
    report = dict(protocol=PROTOCOL, teacher_history_used=False, episode_count=len(groups),
        episode_status=dict(Counter(episode_statuses.values())), checkpoint=str(trained_checkpoint(args)),
        reference_note='Agreement with frozen teacher labels, not human ground truth. '
                       'Invalid/missing outputs remain in the denominator; explanations require semantic review.',
        generated_quality=summarize(references, loaded),
        truncated_calls=sum(c.get('finish_reason') == 'length' for eid in groups
                            for c in rows(args.output_dir / 'episodes' / str(eid) / 'calls.jsonl')))
    if args.adapter is None:
        report['checkpoint_type'] = 'full'
    if getattr(args, 'native_video_dataset', None):
        report.update(native_video=True, video_spatial_tokens=256, vision_chunk_patches=args.vision_chunk_patches,
                      input_policy=plan['input_policy'])
    if plan.get('cohorts'):
        report['cohorts'] = {}
        for name, episode_ids in plan['cohorts'].items():
            ids = set(episode_ids)
            positions = [i for i, record in enumerate(ordered) if record['manifest']['episode_raw_id'] in ids]
            report['cohorts'][name] = dict(episode_count=len(ids),
                episode_status=dict(Counter(episode_statuses[eid] for eid in ids)),
                generated_quality=summarize([references[i] for i in positions],
                                            {n: loaded[i+1] for n, i in enumerate(positions, 1)}))
    write(args.output_dir / 'metrics.json', report)
    with (args.output_dir / 'metrics.csv').open('w', encoding='utf-8', newline='') as sink:
        writer = csv.writer(sink)
        writer.writerow(['metric', 'n', 'agreement', 'macro_f1', 'positive_n', 'positive_precision', 'positive_recall', 'invalid'])
        for metric, value in report['generated_quality']['metrics'].items():
            positive = value.get('error_positive', {})
            writer.writerow([metric, value['total'], value['accuracy'], value['macro_f1'], positive.get('support'),
                             positive.get('precision'), positive.get('recall'), value['invalid_or_missing']])
    write_report(args.output_dir, ordered, predictions, loaded, report, references)
    print(json.dumps({k: v for k, v in report.items() if k not in ('generated_quality', 'cohorts')},
                     ensure_ascii=False, indent=2))


def worker_env(device):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, IMAGE_MAX_TOKEN_NUM='512',
               PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'NPROC_PER_NODE',
                'NNODES', 'NODE_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(key, None)
    return env


def orchestrate(args, plan):
    import torch
    if torch.cuda.device_count() < 4:
        raise RuntimeError('Four visible GPUs are required')
    # A resumed cloud job may expose different GPU UUIDs from the original job.
    devices = (args.devices or os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3')).split(',')
    if len(devices) != 4 or len(set(devices)) != 4 or any(not d.strip() for d in devices):
        raise ValueError('Exactly four distinct GPU IDs/UUIDs are required')
    children, handles = [], []
    log_prefix = 'v5' if args.input_bundle else 'v4'
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        for item in plan['workers']:
            handle = (args.output_dir / f'{log_prefix}.worker{item["worker"]}.log').open('a', encoding='utf-8')
            handles.append(handle)
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker-index', str(item['worker']),
                       '--dataset-dir', str(args.dataset_dir),
                       '--teacher-repo', str(args.teacher_repo), '--output-dir', str(args.output_dir),
                       '--max-new-tokens', str(args.max_new_tokens)]
            if args.adapter is None:
                command += ['--full-model', args.model]
            else:
                command += ['--model', args.model, '--adapter', str(args.adapter)]
            if args.input_bundle:
                command += ['--input-bundle', str(args.input_bundle),
                            '--vision-chunk-patches', str(args.vision_chunk_patches)]
            if getattr(args, 'native_video_dataset', None):
                command += ['--native-video-dataset', str(args.native_video_dataset)]
            if getattr(args, 'full_merger', False):
                command += ['--full-merger']
            device = devices[item['worker']]
            child = subprocess.Popen(command, env=worker_env(device), stdout=handle, stderr=subprocess.STDOUT)
            children.append((child, item))
            print(f'worker{item["worker"]}: GPU={device}, episodes={len(item["episode_ids"])}', flush=True)
        while children:
            for child, item in list(children):
                code = child.poll()
                if code is None:
                    continue
                if code:
                    log = args.output_dir / f'{log_prefix}.worker{item["worker"]}.log'
                    tail = '\n'.join(log.read_text(encoding='utf-8', errors='replace').splitlines()[-25:])
                    raise RuntimeError(f'worker{item["worker"]} exited {code}; {log}\n{tail}')
                children.remove((child, item))
            if children:
                time.sleep(1)
    finally:
        for child, _ in children:
            if child.poll() is None:
                child.terminate()
        for child, _ in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for handle in handles:
            handle.close()


def main():
    global PROTOCOL
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument('--adapter', type=Path)
    weights.add_argument('--full-model', type=Path, help='Full v5 checkpoint with its model and processor')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--dataset-dir', type=Path)
    parser.add_argument('--input-bundle', type=Path, help='Use the common v5 frozen validation bundle')
    parser.add_argument('--native-video-dataset', type=Path, help='Use native video transport with the v5 closed-loop protocol')
    parser.add_argument('--full-merger', action='store_true')
    parser.add_argument('--vision-chunk-patches', type=int, help='Maximum pre-merge patches per v5 vision batch')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--teacher-repo', type=Path, default=REPO.parent / 'glove_sop_nonsense_quality_check')
    parser.add_argument('--devices')
    parser.add_argument('--max-new-tokens', type=int, default=8192)
    parser.add_argument('--plan-only', action='store_true')
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument('--resume', action='store_true')
    execution.add_argument('--merge-only', action='store_true')
    execution.add_argument('--worker-index', type=int, choices=range(4))
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be positive')
    if args.input_bundle:
        if not args.vision_chunk_patches or args.vision_chunk_patches < 1:
            parser.error('The v5 bundle requires a positive visual patch budget')
        PROTOCOL = V5_PROTOCOL
        args.input_bundle = args.input_bundle.resolve()
    elif args.vision_chunk_patches:
        parser.error('A visual patch budget requires a v5 input bundle')
    if args.full_model:
        if not args.input_bundle or args.native_video_dataset:
            parser.error('--full-model requires the standard v5 image evaluation bundle')
        args.model = str(args.full_model.resolve())
    else:
        args.adapter = (args.adapter or DEFAULT_ADAPTER).resolve()
    args.output_dir = args.output_dir.resolve()
    if args.native_video_dataset and not args.input_bundle:
        parser.error('Native video requires the frozen v5 input bundle')
    if args.full_merger and not args.native_video_dataset:
        parser.error('Full merger requires native video with the frozen v5 bundle')
    if args.dataset_dir is None and args.native_video_dataset:
        args.dataset_dir = Path(read(args.input_bundle / 'bundle.json')['variants']['rank16']['dataset_dir'])
    if args.dataset_dir is None:
        training_summary = read(trained_checkpoint(args).parent.parent / 'training_dataset_summary.json')
        args.dataset_dir = Path(training_summary.get('dataset_directory', DEFAULT_DATASET))
    args.dataset_dir = args.dataset_dir.resolve()
    if args.worker_index is None:
        # Keep two coordinators from writing the same resumed episode concurrently.
        import fcntl
        args.output_dir.mkdir(parents=True, exist_ok=True)
        run_lock = (args.output_dir / 'run.lock').open('a')
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another evaluation coordinator is using this output directory')
    if args.native_video_dataset:
        if not args.input_bundle:
            parser.error('Native video requires the frozen v5 input bundle')
        args.native_video_dataset = args.native_video_dataset.resolve()
        from v5_native_video_evaluation import initialize, PROTOCOL as video_protocol
        qwen = initialize(args)
        PROTOCOL = video_protocol
    else:
        qwen = initialize_runtime(trained_checkpoint(args), full_model=args.full_model is not None)
    os.environ['IMAGE_MAX_TOKEN_NUM'] = '512'
    if args.resume or args.merge_only or args.worker_index is not None:
        plan = read(args.output_dir / 'episode_plan.json')
        groups = read_groups(args.output_dir / 'inputs')
        catalog = build_catalog(args.output_dir / 'inputs', groups)
    else:
        plan, groups, catalog = make_plan(args, qwen)
    validate_plan(args, plan, qwen, groups, catalog)
    print(f'Validated {len(groups)} episodes / {sum(map(len, groups.values()))} reference rows; model-only history.', flush=True)
    if args.plan_only:
        print(f'Plan ready: {args.output_dir / "episode_plan.json"}; no model loaded or cloud job submitted.')
    elif args.worker_index is not None:
        worker(args, groups, catalog, plan)
    else:
        if not args.merge_only:
            orchestrate(args, plan)
        validate_plan(args, plan, qwen, groups, catalog)
        merge(args, groups, plan)


if __name__ == '__main__':
    main()
