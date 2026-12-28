"""Four-GPU generation on exact v5 SFT validation inputs, with Astra history."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import evaluate_v4_episodes as shared
import v5_episode_evaluation as v5

PROTOCOL = 'qwen_v5_teacher_history_fixed_inputs_v1'
DEFAULT_OUTPUT = shared.REPO / 'output/ei-songlinze-qwen35-test-20261204-2300episodes-v5-rank16-teacher'


def request_inputs(record):
    """Never pass the scoring-only assistant answer or replace teacher history."""
    sample = record['sample']
    return dict(messages=copy.deepcopy(sample['messages'][:-1]), images=list(sample['images']))


def reference(record):
    answer = json.loads(record['sample']['messages'][-1]['content'])
    return shared.count_reference(answer, record['manifest']) if record['manifest']['kind'] == 'count_review' else answer


def run_record(record, engine, max_tokens):
    from swift.infer_engine import InferRequest, RequestConfig
    from evaluate import parse_json_answer, score_count, score_window, inference_heartbeat
    inputs = request_inputs(record)
    result = dict(row=record['row'], episode_raw_id=record['manifest']['episode_raw_id'],
        sample_sha256=record['sample_sha256'], protocol=PROTOCOL, teacher_history_used=True,
        input_messages=inputs['messages'], input_images=inputs['images'], source_kind='model_generation')
    with inference_heartbeat(f"teacher row={record['row']}"):
        # Infrastructure failures propagate; invalid model answers do not skip later samples.
        choice = engine.infer([InferRequest(**copy.deepcopy(inputs))],
                              request_config=RequestConfig(max_tokens=max_tokens, temperature=0))[0].choices[0]
    result.update(raw=choice.message.content, finish_reason=choice.finish_reason)
    try:
        prediction = parse_json_answer(result['raw'])
        if record['manifest']['kind'] == 'count_review':
            score_count(json.loads(record['sample']['messages'][-1]['content']), prediction, Counter())
            prediction = shared.count_reference(prediction, record['manifest'])
            score_count(reference(record), prediction, Counter())
        else:
            score_window(reference(record), prediction, Counter())
        result.update(prediction=prediction, valid=True)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        result.update(valid=False, error=str(error))
    return result


def committed(output, eid, records):
    directory = output / 'episodes' / str(eid)
    path = directory / 'evaluation.json'
    if not path.exists():
        return None
    saved = shared.read(path)
    predictions = saved.get('predictions', [])
    expected = {r['row']: r['sample_sha256'] for r in records}
    if (saved.get('protocol') != PROTOCOL or saved.get('episode_raw_id') != eid
            or len(predictions) != len(expected)
            or {p['row']: p['sample_sha256'] for p in predictions} != expected
            or any(p.get('protocol') != PROTOCOL or p.get('teacher_history_used') is not True for p in predictions)
            or saved.get('calls_sha256') != shared.sha(directory / 'calls.jsonl')
            or saved.get('result_sha256') != shared.sha(directory / 'result.json')):
        raise ValueError(f'Invalid teacher-history episode commit: {eid}')
    return saved


def worker(args, groups, plan):
    from evaluate import load_engine, inference_heartbeat, progress
    pending = [eid for eid in plan['workers'][args.worker_index]['episode_ids']
               if committed(args.output_dir, eid, groups[eid]) is None]
    if not pending:
        return
    with inference_heartbeat(f'teacher worker{args.worker_index}: loading model'):
        engine = load_engine(args.model, args.adapter, **shared.ENGINE_SETTINGS,
                             vision_chunk_patches=v5.VISION_CHUNK_PATCHES)
    for eid in pending:
        directory = args.output_dir / 'episodes' / str(eid)
        directory.mkdir(parents=True, exist_ok=True)
        predictions = []
        with (directory / 'calls.jsonl').open('w', encoding='utf-8') as sink:
            for record in groups[eid]:
                result = run_record(record, engine, args.max_new_tokens)
                predictions.append(result)
                sink.write(json.dumps(result, ensure_ascii=False) + '\n')
                sink.flush()
                progress(f"teacher row={record['row']} saved, valid={result['valid']}")
        shared.write(directory / 'result.json', dict(episode_raw_id=eid, protocol=PROTOCOL,
            teacher_history_used=True, predictions=predictions))
        shared.write(directory / 'evaluation.json', dict(episode_raw_id=eid, protocol=PROTOCOL,
            predictions=predictions, calls_sha256=shared.sha(directory / 'calls.jsonl'),
            result_sha256=shared.sha(directory / 'result.json')))


def merge(args, groups, plan):
    from compare_quality import load_predictions, summarize
    from v4_semantic_report import write_report
    ordered = sorted((r for records in groups.values() for r in records), key=lambda r: r['row'])
    predictions = {}
    for eid, records in groups.items():
        saved = committed(args.output_dir, eid, records)
        if saved is None:
            raise ValueError(f'Episode {eid} is incomplete; resume before merging')
        for item in saved['predictions']:
            if item['row'] in predictions:
                raise ValueError('Duplicate prediction row')
            predictions[item['row']] = item
    if set(predictions) != {r['row'] for r in ordered}:
        raise ValueError('Prediction coverage differs from validation rows')
    target = args.output_dir / 'predictions.jsonl'
    target.write_text(''.join(json.dumps(predictions[i], ensure_ascii=False) + '\n' for i in sorted(predictions)))
    refs = [reference(r) for r in ordered]
    loaded = load_predictions(target, refs, [r['sample_sha256'] for r in ordered])
    report = dict(protocol=PROTOCOL, teacher_history_used=True, episode_count=len(groups),
        checkpoint=str(args.adapter), input_policy=plan['input_policy'],
        reference_note='Agreement with frozen Astra labels; not human ground truth. Invalid outputs remain in denominators.',
        generated_quality=summarize(refs, loaded),
        truncated_calls=sum(p['finish_reason'] == 'length' for p in predictions.values()), cohorts={})
    for name, ids in plan['cohorts'].items():
        positions = [i for i, record in enumerate(ordered) if record['manifest']['episode_raw_id'] in set(ids)]
        report['cohorts'][name] = dict(episode_count=len(ids), generated_quality=summarize(
            [refs[i] for i in positions], {n: loaded[i+1] for n, i in enumerate(positions, 1)}))
    shared.write(args.output_dir / 'metrics.json', report)
    with (args.output_dir / 'metrics.csv').open('w', newline='', encoding='utf-8') as sink:
        writer = csv.writer(sink)
        writer.writerow(['metric', 'n', 'agreement', 'macro_f1', 'positive_n', 'positive_precision', 'positive_recall', 'invalid'])
        for metric, value in report['generated_quality']['metrics'].items():
            positive = value.get('error_positive', {})
            writer.writerow([metric, value['total'], value['accuracy'], value['macro_f1'], positive.get('support'),
                positive.get('precision'), positive.get('recall'), value['invalid_or_missing']])
    write_report(args.output_dir, ordered, predictions, loaded, report, refs)
    print(json.dumps(dict(episodes=len(groups), **report['generated_quality']), ensure_ascii=False, indent=2))


def orchestrate(args, plan):
    import torch
    devices = (args.devices or os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3')).split(',')
    if torch.cuda.device_count() < 4 or len(devices) != 4 or len(set(devices)) != 4 or any(not d.strip() for d in devices):
        raise ValueError('Exactly four distinct visible GPU devices are required')
    children, handles = [], []
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        for item in plan['workers']:
            handle = (args.output_dir / f'teacher.worker{item["worker"]}.log').open('a')
            handles.append(handle)
            command = [sys.executable, '-u', str(Path(__file__).resolve()), 'resume',
                '--bundle-dir', str(args.bundle_dir), '--output-dir', str(args.output_dir),
                '--max-new-tokens', str(args.max_new_tokens), '--worker-index', str(item['worker'])]
            child = subprocess.Popen(command, env=shared.worker_env(devices[item['worker']]), stdout=handle, stderr=subprocess.STDOUT)
            children.append(child)
        while children:
            for child in list(children):
                code = child.poll()
                if code is not None:
                    if code:
                        raise RuntimeError(f'Teacher worker exited {code}; inspect teacher.worker*.log and resume')
                    children.remove(child)
            if children:
                time.sleep(1)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for handle in handles:
            handle.close()


def prepare(args):
    manifest, spec = v5.load_bundle(args.bundle_dir, 'rank16')
    args.adapter = Path(spec['checkpoint'])
    args.model = spec['model']
    v5.checkpoint_metadata(args.adapter, 16, 64, spec['final_step'], spec['final_step'])
    shared.initialize_runtime(args.adapter)
    summary = shared.read(Path(spec['training_run']) / 'training_dataset_summary.json')
    inputs = shared.restore_inputs(args.bundle_dir / 'inputs', summary, args.output_dir / 'inputs', files=shared.V5_SNAPSHOT_FILES)
    groups = shared.read_groups(args.output_dir / 'inputs')
    if (len(groups), sum(map(len, groups.values()))) != (manifest['episode_count'], manifest['reference_rows']):
        raise ValueError('Validation coverage differs from training snapshot')
    media = shared.read(args.bundle_dir / 'media_stats.json')
    images = {p for records in groups.values() for r in records for p in r['sample']['images']}
    for path in images:
        stat = Path(path).stat()
        if stat.st_size != media[path]['bytes'] or stat.st_mtime_ns != media[path]['mtime_ns']:
            raise ValueError(f'Validation image changed: {path}')
    plan = dict(protocol=PROTOCOL, teacher_history_used=True, checkpoint=str(args.adapter), model=args.model,
        checkpoint_files={name: shared.sha(args.adapter / name) for name in
            ('args.json', 'trainer_state.json', 'adapter_config.json', 'adapter_model.safetensors')},
        bundle=str(args.bundle_dir), inputs={name: {'sha256': entry['sha256']} for name, entry in inputs.items()},
        max_new_tokens=args.max_new_tokens,
        image_max_token_num=512, max_length=65536, vision_chunk_patches=v5.VISION_CHUNK_PATCHES,
        episode_count=len(groups), reference_rows=sum(map(len, groups.values())),
        counts=dict(Counter(r['manifest']['kind'] for records in groups.values() for r in records)),
        unique_images=len(images), cohorts=shared.v5_cohorts(args.output_dir / 'inputs', groups),
        input_policy='Exact SFT validation messages/images with frozen Astra history. '
            'Use archived teacher count clips; no model history, count localization/recovery, or new frame sampling.',
        failure_policy='Invalid model output affects only that sample; infrastructure failure aborts the job. '
            'Resume retries only uncommitted episodes.',
        workers=[dict(worker=i, episode_ids=ids, reference_rows=sum(len(groups[eid]) for eid in ids))
                 for i, ids in enumerate(shared.partition(groups))])
    path = args.output_dir / 'teacher_plan.json'
    if path.exists():
        if shared.read(path) != plan:
            raise ValueError('Pinned evaluation plan changed; choose a new output directory')
    else:
        if args.action in ('resume', 'merge') or args.worker_index is not None:
            raise ValueError('No teacher-history plan exists to resume')
        if (args.output_dir / 'episodes').exists():
            raise ValueError('Refusing to adopt existing episode outputs without a teacher-history plan')
        shared.write(path, plan)
    return groups, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('preflight', 'run', 'resume', 'merge'))
    parser.add_argument('--bundle-dir', type=Path, default=v5.DEFAULT_BUNDLE)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--max-new-tokens', type=int, default=8192)
    parser.add_argument('--devices')
    parser.add_argument('--worker-index', type=int, choices=range(4))
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be positive')
    args.bundle_dir, args.output_dir = args.bundle_dir.resolve(), args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker_index is None:
        import fcntl
        run_lock = (args.output_dir / 'run.lock').open('a')
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ['IMAGE_MAX_TOKEN_NUM'] = '512'
    groups, plan = prepare(args)
    print(json.dumps(dict(protocol=PROTOCOL, checkpoint=str(args.adapter), teacher_history_used=True,
        episodes=len(groups), samples=plan['reference_rows'], counts=plan['counts'], workers=plan['workers']), ensure_ascii=False))
    if args.action == 'preflight':
        print('CPU preflight complete; no model loaded or cloud job submitted.')
    elif args.worker_index is not None:
        worker(args, groups, plan)
    else:
        if args.action == 'run' and (args.output_dir / 'episodes').exists():
            parser.error('Existing episode outputs: use resume or a fresh output directory')
        if args.action != 'merge':
            orchestrate(args, plan)
        # Recheck input/checkpoint provenance before publishing merged metrics.
        groups, plan = prepare(args)
        merge(args, groups, plan)


if __name__ == '__main__':
    main()
