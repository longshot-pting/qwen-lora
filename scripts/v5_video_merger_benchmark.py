"""Evaluate only the new merger adapter on the unchanged 40 human episodes.

Four replicas of the same adapter, disjoint episode shards. Reuse the original
native-video closed-loop runner and episode-level scoring without rebuilding data.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import benchmark40_evaluation as benchmark
import prepare_benchmark40 as data
from v5_video_merger_config import (CHECKPOINT, BENCHMARK_JOB as JOB,
                                   BENCHMARK_BUNDLE, validate_checkpoint)

ROOT = data.ROOT
VARIANT = 'v5-video-merger'
SOURCES = ('v5_video_merger_benchmark.py', 'v5_video_merger_config.py',
           'qwen35_merger_inference.py', 'run_v5_video_merger_evaluation.sh')


def description(args, *, verify=False):
    checkpoint = validate_checkpoint(args.adapter)
    manifest = data.read(args.bundle / 'dataset.json')
    if Path(manifest['source']) != data.SOURCE:
        raise ValueError('Benchmark is not from the selected human source directory')
    # Confirm the original labels, boundaries and video manifest still match.
    for name in ('bench_selected.json', 'neutral_l2_annotations.json', 'video_manifest.jsonl'):
        if data.sha(data.SOURCE / name) != data.sha(args.bundle / 'source' / name):
            raise ValueError(f'Human benchmark source changed: {name}')
    if verify:
        data.check(args.bundle)
    for name, digest in manifest['files'].items():
        if (name.startswith(('inputs/', 'clips/', 'source/'))
                or name in ('episodes.jsonl', 'ground_truth.jsonl', 'windows.jsonl')):
            if data.sha(args.bundle / name) != digest:
                raise ValueError(f'Frozen benchmark input changed: {name}')
    episodes = data.rows(args.bundle / 'episodes.jsonl')
    truth = data.rows(args.bundle / 'ground_truth.jsonl')
    if len(episodes) != 40 or {e['episode_raw_id'] for e in episodes} != {e['episode_raw_id'] for e in truth}:
        raise ValueError('Expected the same 40 human episodes')
    return dict(variant=VARIANT, protocol=benchmark.PROTOCOL, **checkpoint,
                bundle=str(args.bundle), source=str(data.SOURCE), episodes=40,
                windows=manifest['window_count'], output=str(args.output),
                gpus=4, replicas=4, submitted=False)


def make_plan(args):
    info = description(args)
    scripts = benchmark.sources()
    scripts.update({str(ROOT / 'scripts' / n): data.sha(ROOT / 'scripts' / n) for n in SOURCES})
    weights = args.adapter / 'adapter_model.safetensors'
    spec = dict(variant=VARIANT, model=info['model'], checkpoint=str(args.adapter), step=1407,
                tuner_type='lora', media='videos', protocol='subtask_checks_v2',
                weight_files={weights.name: dict(size_bytes=weights.stat().st_size, sha256=data.sha(weights))})
    episodes = data.rows(args.bundle / 'episodes.jsonl')
    # Preserve whole episodes; balance by frozen main-window duration.
    windows = data.rows(args.bundle / 'windows.jsonl')
    cost = {e['episode_raw_id']: sum(w['end_s'] - w['start_s'] for w in windows
                                   if w['episode_raw_id'] == e['episode_raw_id']) for e in episodes}
    shards, loads = [[] for _ in range(4)], [0.] * 4
    for eid in sorted(cost, key=lambda eid: (-cost[eid], eid)):
        rank = min(range(4), key=lambda i: loads[i])
        shards[rank].append(eid)
        loads[rank] += cost[eid]
    return dict(models=[spec], episode_count=40, windows=info['windows'],
                workers=[dict(worker=i, episode_ids=sorted(ids)) for i, ids in enumerate(shards)],
                fingerprint=dict(protocol=benchmark.PROTOCOL, sources=scripts,
                    dataset=str(args.bundle), dataset_sha256=data.sha(args.bundle / 'dataset.json'),
                    checkpoint={n: data.sha(args.adapter / n) for n in
                                ('args.json', 'adapter_config.json', 'trainer_state.json')},
                    max_new_tokens=args.max_new_tokens, environment=environment(),
                    merger_dtype='float32', compute_dtype='bfloat16', teacher_history_used=False))


def environment():
    from importlib.metadata import version
    return {n: version(n) for n in ('ms-swift', 'torch', 'transformers', 'peft', 'accelerate', 'Pillow', 'av')}


def worker(args, plan):
    import torch
    from evaluate import load_engine, inference_heartbeat
    from evaluate_v4_episodes import ENGINE_SETTINGS
    from window_inputs import teacher_modules
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Each replica must see exactly one GPU')
    spec = plan['models'][0]
    images = data.rows(args.bundle / 'inputs/v5-rank16.jsonl')
    videos = data.rows(args.bundle / 'inputs/v5-video.jsonl')
    ids = set(plan['workers'][args.worker_index]['episode_ids'])
    episodes = [e for e in data.rows(args.bundle / 'episodes.jsonl') if e['episode_raw_id'] in ids]
    directory = args.output / VARIANT / 'episodes'
    pending = [e for e in episodes if benchmark.commit_read(directory / str(e['episode_raw_id'])) is None]
    if not pending:
        return
    with inference_heartbeat(f'merger worker{args.worker_index}: loading checkpoint-1407'):
        engine = load_engine(spec['model'], args.adapter, **ENGINE_SETTINGS,
                             vision_chunk_patches=16384, native_video=True)
    upstream = teacher_modules(ROOT.parent / 'glove_sop_nonsense_quality_check')
    for episode in pending:
        eid = episode['episode_raw_id']
        folder = directory / str(eid)
        folder.mkdir(parents=True, exist_ok=True)
        number = 1
        while (folder / f'attempt-{number:04d}').exists():
            number += 1
        attempt = folder / f'attempt-{number:04d}'
        benchmark.evaluate_episode(args, spec, episode,
            [r for r in images if r['episode_raw_id'] == eid], engine, upstream, attempt,
            [r for r in videos if r['episode_raw_id'] == eid])
        data.write(folder / 'evaluation.json', dict(attempt=attempt.name,
            files={n: data.sha(attempt / n) for n in ('result.json', 'calls.jsonl', 'episode_prediction.json')}))


def merge(args, plan):
    reports = benchmark.merge(args, plan)
    baseline = ROOT / 'output' / data.JOB / 'v5-video/metrics.json'
    if baseline.exists():
        data.write(args.output / 'baseline_comparison.json', dict(
            baseline_file=str(baseline), baseline_sha256=data.sha(baseline),
            baseline=data.read(baseline), merger=reports[VARIANT],
            note='Same human labels and frozen native-video input; baseline predictions are reused.'))
    return reports[VARIANT]['complete']


def orchestrate(args, plan):
    import torch
    from evaluate_v4_episodes import worker_env
    devices = args.devices.split(',')
    if len(devices) != 4 or len(set(devices)) != 4 or torch.cuda.device_count() < 4:
        raise RuntimeError('Four distinct visible GPUs are required')
    processes, handles = [], []
    def stop(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    previous = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        for shard in plan['workers']:
            rank = shard['worker']
            handle = (args.output / f'worker{rank}.log').open('a')
            handles.append(handle)
            command = [sys.executable, '-u', str(Path(__file__).resolve()), 'worker',
                       '--adapter', str(args.adapter), '--bundle', str(args.bundle),
                       '--output', str(args.output), '--worker-index', str(rank),
                       '--max-new-tokens', str(args.max_new_tokens)]
            processes.append(subprocess.Popen(command, env=worker_env(devices[rank]),
                                              stdout=handle, stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in processes):
            failed = [p.returncode for p in processes if p.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f'Benchmark worker failed: {failed}; inspect worker logs')
            time.sleep(2)
        data.write(args.output / 'worker_exit_codes.json', {str(i): p.returncode for i, p in enumerate(processes)})
        complete = merge(args, plan)
        if any(p.returncode for p in processes) or not complete:
            raise RuntimeError('Incomplete benchmark; use resume')
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait()
        for handle in handles:
            handle.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('describe', 'preflight', 'run', 'resume', 'merge', 'worker'))
    parser.add_argument('--adapter', type=Path, default=CHECKPOINT)
    parser.add_argument('--bundle', type=Path, default=BENCHMARK_BUNDLE)
    parser.add_argument('--output', type=Path, default=ROOT / 'output' / JOB)
    parser.add_argument('--worker-index', type=int, choices=range(4))
    parser.add_argument('--devices', default=os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3'))
    parser.add_argument('--max-new-tokens', type=int, default=8192)
    args = parser.parse_args()
    args.adapter, args.bundle, args.output = args.adapter.resolve(), args.bundle.resolve(), args.output.resolve()
    if args.max_new_tokens < 1:
        parser.error('Positive output budget required')
    if args.action == 'worker' and args.worker_index is None:
        parser.error('Worker index required')
    info = description(args, verify=args.action in ('preflight', 'run', 'resume'))
    if args.action == 'describe':
        print(json.dumps(info)); return
    plan = make_plan(args)
    if args.action == 'preflight':
        # Validate the same plan generated by runtime, without loading a model.
        data.write(ROOT / 'tmp' / JOB / 'preflight.json', dict(status='passed', description=info, plan=plan))
        print(json.dumps(dict(status='passed', **info))); return
    if args.action == 'worker':
        if data.read(args.output / 'plan.json') != plan:
            raise ValueError('Worker checkpoint, code or inputs changed since planning')
        with (args.output / f'.worker{args.worker_index}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            worker(args, plan)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'run':
            if any(p.name not in ('eval.log', '.run.lock') for p in args.output.iterdir()):
                raise FileExistsError('Existing output; use resume or an independent directory')
            data.write(args.output / 'plan.json', plan)
            for name in plan['fingerprint']['sources']:
                source = Path(name)
                relative = source.relative_to(ROOT) if source.is_relative_to(ROOT) else Path('teacher') / source.relative_to(data.SOURCE.parent)
                target = args.output / 'evaluation_sources' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read_bytes())
        elif data.read(args.output / 'plan.json') != plan:
            raise ValueError('Run contract changed; use an independent directory')
        if args.action == 'merge':
            merge(args, plan)
        else:
            orchestrate(args, plan)


if __name__ == '__main__':
    main()
