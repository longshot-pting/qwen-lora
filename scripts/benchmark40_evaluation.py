"""One four-GPU job, one independent model per GPU, human episode scoring."""
from __future__ import annotations
import argparse
import copy
import csv
import fcntl
import hashlib
import html
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import prepare_benchmark40 as data
from benchmark40_metrics import aggregate, score, CRITERIA

ROOT, JOB = data.ROOT, data.JOB
OUTPUT = ROOT/'output'/JOB
PREFLIGHT = ROOT/'tmp'/JOB
PROTOCOL = 'qwen_bench40_episode_errors_v1'


def sources():
    names = ('benchmark40_evaluation.py', 'benchmark40_metrics.py', 'run_benchmark40_evaluation.sh',
        'predict_episode.py', 'evaluate.py', 'evaluate_v4_episodes.py', 'window_inputs.py',
        'qwen_protocol.py', 'qwen_prompt_builders.py', 'qwen_fine_schema.py', 'qwen_counting.py',
        'qwen_recovery.py', 'count_sampling.py', 'strict_windows.py', 'plan_strict_windows.py',
        'qwen_window_protocol.py', 'v5_native_video_evaluation.py', 'prepare_v5_native_video.py',
        'qwen35_native_media.py', 'qwen35_native_template.py', 'qwen35_native_chunks.py', 'qwen35_native_layout.py',
        'qwen35_eval_vision.py', 'qwen35_chunked_vision.py', 'aggregate_window_labels.py')
    paths = [ROOT/'scripts'/n for n in (*names, 'experiment_protocol.py', 'build_dataset.py')]
    teacher = ROOT.parent/'glove_sop_nonsense_quality_check'
    paths.extend(sorted((teacher/'bench').glob('*.py')))
    return {str(p): data.sha(p) for p in paths}


def fingerprint(args):
    environment={}
    for name in ('ms-swift','torch','transformers','peft','accelerate','Pillow','av'):
        try: environment[name]=version(name)
        except PackageNotFoundError: environment[name]=None
    checkpoints={}
    for s in data.read(args.bundle/'models.json')['models']:
        p=Path(s['checkpoint'])
        checkpoints[s['variant']]={f.name:data.sha(f) for f in p.glob('*.json')}
    return dict(protocol=PROTOCOL, dataset=str(args.bundle), dataset_sha256=data.sha(args.bundle/'dataset.json'),
                sources=sources(), max_new_tokens=args.max_new_tokens, environment=environment,
                checkpoint_auxiliary=checkpoints)


def describe(args, verify=False):
    if verify:
        data.check(args.bundle)
    registry = data.read(args.bundle/'models.json')
    specs = registry['models']
    if [s['variant'] for s in specs] != list(data.MODELS) or [s['gpu'] for s in specs] != list(range(4)):
        raise ValueError('Expected four pinned models assigned to GPUs 0..3')
    for s in specs:
        s['output_dir']=str(args.output/s['variant'])
        checkpoint = Path(s['checkpoint'])
        if str(data.CKPT/data.MODELS[s['variant']][0]) != str(checkpoint):
            raise ValueError('Checkpoint differs from the selected experiment')
        for name, digest in s['checkpoint_metadata'].items():
            if data.sha(checkpoint/name) != digest:
                raise ValueError(f'Checkpoint metadata changed: {checkpoint/name}')
        for name, meta in s['weight_files'].items():
            p = checkpoint/name
            if p.stat().st_size != meta['size_bytes'] or (verify and data.sha(p) != meta['sha256']):
                raise ValueError(f'Checkpoint weights changed: {p}')
    # Verify prompt builders used during conversion, and the trained v6 template.
    for name in ('qwen_protocol.py', 'qwen_prompt_builders.py', 'qwen_counting.py',
                 'strict_windows.py', 'plan_strict_windows.py', 'window_inputs.py'):
        if data.sha(ROOT/'scripts'/name) != data.sha(args.bundle/'conversion_sources/scripts'/name):
            raise ValueError(f'Dataset/inference source drift: {name}')
    v6 = Path(specs[-1]['checkpoint']).parent.parent/'qwen_prompt_sources/scripts/prompts/qwen_window_checks_v1.md'
    if data.sha(v6) != data.sha(args.bundle/'conversion_sources/scripts/prompts/qwen_window_checks_v1.md'):
        raise ValueError('v6 Prompt differs from trained snapshot')
    episodes = data.rows(args.bundle/'episodes.jsonl')
    windows = data.rows(args.bundle/'windows.jsonl')
    return dict(variant='bench40-four-models', bundle=str(args.bundle), protocol=PROTOCOL,
        episode_count=len(episodes), windows=len(windows), models=specs,
        output=str(args.output), teacher_history_used=False, submitted=False)


def prepared(records):
    for r in records:
        content = r['messages'][0]['content']
        # Match evaluate_v4_episodes.prepared_windows, including its recovery
        # convention: the full frozen prompt is a single text part.
        yield r['window'], [{'text': content}], r['images']


class NativeTransport:
    def __init__(self, eid, image_records, video_records, output):
        self.eid, self.output = eid, output
        self.images, self.videos = image_records, video_records

    def request(self, kind, identity, content, images):
        import qwen_protocol as qwen
        from evaluate_v4_episodes import HISTORY_START, HISTORY_END
        from prepare_v5_native_video import LAYOUT
        if kind == 'window':
            row, = [r for r in self.videos if r['window']['index'] == identity]
            history = json.loads(content.split(HISTORY_START, 1)[1].split(HISTORY_END, 1)[0])
            return dict(messages=[dict(role='user', content=qwen.bind_handoff(row['messages'][0]['content'], history))],
                        videos=row['videos'])
        if kind == 'recovery':
            row, = [r for r in self.images if r['images'] == list(images)]
            video, = [r for r in self.videos if r['window']['index'] == row['window']['index']]
            return dict(messages=[dict(role='user', content=content.rstrip()+'\n'+LAYOUT+'\n<video>')],
                        videos=video['videos'])
        if kind != 'count' or len(images) != 1 or not str(images[0]).endswith('.clip.json'):
            raise ValueError('Expected one native count descriptor')
        return dict(messages=[dict(role='user', content=content)], videos=list(images))

    def prepare_count(self, *args, **kwargs):
        from v5_native_video_evaluation import EpisodeMedia
        return EpisodeMedia.prepare_count(self, *args, **kwargs)


def evaluate_episode(args, spec, episode, records, engine, upstream, directory, video_records=None):
    from swift.infer_engine import InferRequest, RequestConfig
    from evaluate import parse_json_answer, inference_heartbeat
    from predict_episode import predict_episode, InvalidPrediction, validate_prediction
    from evaluate_v4_episodes import request_kind
    import qwen_window_protocol as window
    eid = episode['episode_raw_id']
    directory.mkdir(parents=True, exist_ok=False)
    result_path = directory/'result.json'
    count_results = {}
    media = NativeTransport(eid, records, video_records, directory/'inputs') if video_records else None
    config = RequestConfig(max_tokens=args.max_new_tokens, temperature=0)
    started = time.monotonic()
    failure, fatal, status = None, None, 'completed'
    with (directory/'calls.jsonl').open('w') as sink:
        def infer(content, images):
            kind, identity = request_kind(content)
            inputs = media.request(kind, identity, content, images) if media else dict(
                messages=[dict(role='user', content=content)], images=list(images))
            call = dict(episode_raw_id=eid, kind=kind, identity=identity, inputs=copy.deepcopy(inputs))
            tick = time.monotonic()
            try:
                with inference_heartbeat(f'{spec["variant"]} episode={eid} {kind}={identity}'):
                    choice = engine.infer([InferRequest(**copy.deepcopy(inputs))], request_config=config)[0].choices[0]
                call.update(raw=choice.message.content, finish_reason=choice.finish_reason)
            except Exception as error:
                call.update(raw='', finish_reason='engine_error', error=f'{type(error).__name__}: {error}')
                raise
            finally:
                call['elapsed_s'] = time.monotonic()-tick
                sink.write(json.dumps(call, ensure_ascii=False)+'\n'); sink.flush()
            return validate_prediction(parse_json_answer, call['raw'])

        def on_prediction(kind, identity, prediction):
            if kind == 'count':
                count_results[identity] = prediction
                data.write(directory/'accepted_counts.json', count_results)

        runner = window.predict_episode if spec['variant'] == 'v6' else predict_episode
        try:
            runner(directory, episode, episode['events'], {k: Path(p) for k,p in episode['videos'].items()},
                '', result_path, infer, upstream, work_dir=directory/'inputs',
                on_prediction=on_prediction, protocol=spec['protocol'], window_protocol='strict80',
                prepared_inputs=list(prepared(records)), **({'count_preparer': media.prepare_count} if media else {}))
        except InvalidPrediction as error:
            failure, status = str(error), 'invalid_model_output'
        except Exception as error:
            failure, status, fatal = f'{type(error).__name__}: {error}', 'infrastructure_error', error
    result = data.read(result_path) if result_path.exists() else dict(episode_raw_id=eid, windows=[])
    # Preserve validated count results even when a later call fails or is blocked.
    merged = {c['action_id']: c for c in result.get('count_review', [])}
    merged.update(count_results)
    result.update(count_review=list(merged.values()), status=status, error=failure,
        protocol=spec['protocol'], teacher_history_used=False, elapsed_s=time.monotonic()-started)
    data.write(result_path, result)
    aggregated = aggregate(result, episode, len(records))
    data.write(directory/'episode_prediction.json', aggregated)
    if fatal:
        raise fatal  # Keep attempt artifacts; no successful commit, so resume retries it.
    return aggregated


def commit_read(directory):
    path = directory/'evaluation.json'
    if not path.exists():
        return None
    commit = data.read(path)
    attempt = directory/commit['attempt']
    if attempt.parent != directory or not attempt.name.startswith('attempt-'):
        raise ValueError('Invalid attempt path')
    for name, digest in commit['files'].items():
        if data.sha(attempt/name) != digest:
            raise ValueError(f'Committed episode changed: {attempt/name}')
    return data.read(attempt/'episode_prediction.json')


def worker(args):
    import evaluate_v4_episodes as shared
    from evaluate import load_engine, progress, inference_heartbeat
    from window_inputs import teacher_modules
    plan = data.read(args.output/'plan.json')
    if fingerprint(args) != plan['fingerprint']:
        raise ValueError('Worker contract changed since preflight')
    spec, = [m for m in plan['models'] if m['variant'] == args.variant]
    for name, meta in spec['weight_files'].items():
        if data.sha(Path(spec['checkpoint'])/name) != meta['sha256']:
            raise ValueError('Selected worker weights changed')
    images_variant = 'v5-rank16' if args.variant == 'v5-video' else args.variant
    records = data.rows(args.bundle/'inputs'/f'{images_variant}.jsonl')
    videos = data.rows(args.bundle/'inputs/v5-video.jsonl') if args.variant == 'v5-video' else None
    episodes = data.rows(args.bundle/'episodes.jsonl')
    pending = [e for e in episodes if commit_read(args.output/args.variant/'episodes'/str(e['episode_raw_id'])) is None]
    if not pending:
        return
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Each model worker must see exactly one GPU')
    full = spec['tuner_type'] == 'full'
    with inference_heartbeat(f'{args.variant}: loading model'):
        engine = load_engine(spec['checkpoint'] if full else spec['model'], None if full else Path(spec['checkpoint']),
            **shared.ENGINE_SETTINGS, vision_chunk_patches=16384, native_video=videos is not None)
    upstream = teacher_modules(ROOT.parent/'glove_sop_nonsense_quality_check')
    for e in pending:
        eid = e['episode_raw_id']
        folder = args.output/args.variant/'episodes'/str(eid)
        folder.mkdir(parents=True, exist_ok=True)
        number = 1
        while (folder/f'attempt-{number:04d}').exists(): number += 1
        attempt = folder/f'attempt-{number:04d}'
        progress(f'{args.variant}: episode {eid}')
        evaluate_episode(args, spec, e, [r for r in records if r['episode_raw_id'] == eid], engine, upstream,
            attempt, [r for r in videos if r['episode_raw_id'] == eid] if videos else None)
        data.write(folder/'evaluation.json', dict(attempt=attempt.name,
            files={name:data.sha(attempt/name) for name in ('result.json', 'calls.jsonl', 'episode_prediction.json')}))


def merge(args, plan):
    truth = data.rows(args.bundle/'ground_truth.jsonl')
    reports = {}
    details = []
    for spec in plan['models']:
        predictions = {}
        for t in truth:
            eid = t['episode_raw_id']
            p = commit_read(args.output/spec['variant']/'episodes'/str(eid))
            if p:
                if p['episode_raw_id'] != eid: raise ValueError('Committed episode ID differs')
                predictions[eid] = p
        report = score(truth, predictions)
        report.update(variant=spec['variant'], checkpoint=spec['checkpoint'], protocol=PROTOCOL,
            checkpoint_step=spec['step'], committed_episodes=len(predictions), complete=len(predictions)==len(truth))
        folder = args.output/spec['variant']
        folder.mkdir(exist_ok=True)
        data.lines(folder/'episode_predictions.jsonl', predictions.values())
        data.write(folder/'metrics.json', report)
        reports[spec['variant']] = report
        details.extend(dict(variant=spec['variant'], truth=t, result=predictions.get(t['episode_raw_id'])) for t in truth)
    data.write(args.output/'comparison.json', dict(protocol=PROTOCOL, models=reports,
        complete=all(r['complete'] for r in reports.values()), teacher_history_used=False))
    with (args.output/'comparison.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['model','criterion','n','tp','fp','fn','tn','precision','recall','f1','accuracy','coverage','unresolved'])
        for variant, report in reports.items():
            for criterion, m in report['metrics'].items():
                writer.writerow([variant,criterion,*[m[k] for k in ('total','tp','fp','fn','tn','precision','recall','f1','accuracy','coverage','unresolved')]])
    content = '<meta charset="utf-8"><h1>40 条人工 benchmark：episode 错误检出</h1><p>按三项人工标签分别匹配；不评价 L2 定位或证据文字正确性。原始调用保存在各模型 episode attempt 的 calls.jsonl。</p>'
    content += '<table border="1" cellpadding="6"><tr><th>模型</th><th>维度</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th><th>F1</th><th>Accuracy</th><th>覆盖率</th></tr>'
    for variant, report in reports.items():
        for criterion, m in report['metrics'].items():
            cells=[variant,criterion,m['tp'],m['fp'],m['fn'],*[f'{m[k]:.3f}' for k in ('precision','recall','f1','accuracy','coverage')]]
            content += '<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in cells)+'</tr>'
    content += '</table>'
    for d in details:
        content += '<details><summary>'+html.escape(f'{d["variant"]} / {d["truth"]["episode_raw_id"]}')+'</summary><pre>'+html.escape(json.dumps(d,ensure_ascii=False,indent=2))+'</pre></details>'
    (args.output/'review.html').write_text(content)
    return reports


def orchestrate(args, plan):
    import torch
    from evaluate_v4_episodes import worker_env
    devices = args.devices.split(',')
    if len(devices)!=4 or len(set(devices))!=4 or torch.cuda.device_count()<4:
        raise RuntimeError('Four distinct visible GPUs are required')
    processes, handles = [], []
    def stop(signum, frame): raise KeyboardInterrupt(f'Signal {signum}')
    previous = {s:signal.signal(s,stop) for s in (signal.SIGINT,signal.SIGTERM)}
    try:
        for spec in plan['models']:
            folder=args.output/spec['variant']; folder.mkdir(exist_ok=True)
            handle=(folder/'worker.log').open('a'); handles.append(handle)
            cmd=[sys.executable,'-u',str(Path(__file__)),'worker','--bundle',str(args.bundle),
                 '--output',str(args.output),'--variant',spec['variant'],'--max-new-tokens',str(args.max_new_tokens)]
            processes.append(subprocess.Popen(cmd,env=worker_env(devices[spec['gpu']]),stdout=handle,stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in processes):
            time.sleep(2)
        codes = {m['variant']:p.returncode for m,p in zip(plan['models'],processes)}
        data.write(args.output/'worker_exit_codes.json', codes)
        reports=merge(args,plan)
        if any(codes.values()) or not all(r['complete'] for r in reports.values()):
            raise RuntimeError(f'Incomplete benchmark; resume failed models: {codes}')
    finally:
        for p in processes:
            if p.poll() is None: p.terminate()
        for p in processes:
            try: p.wait(timeout=10)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
        for h in handles: h.close()
        for s, handler in previous.items(): signal.signal(s,handler)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('describe','preflight','run','resume','merge','worker'))
    parser.add_argument('--bundle',type=Path,default=data.OUTPUT)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--variant',choices=tuple(data.MODELS))
    parser.add_argument('--max-new-tokens',type=int,default=8192)
    parser.add_argument('--devices',default=os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3'))
    args=parser.parse_args()
    args.bundle,args.output=args.bundle.resolve(),args.output.resolve()
    if args.max_new_tokens<1: parser.error('max-new-tokens must be positive')
    if args.action=='worker':
        if not args.variant: parser.error('worker requires --variant')
        folder=args.output/args.variant; folder.mkdir(parents=True,exist_ok=True)
        with (folder/'.worker.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            worker(args)
        return
    description=describe(args,verify=args.action in ('preflight','run','resume'))
    plan=dict(fingerprint=fingerprint(args),models=description['models'],
              episode_count=description['episode_count'],windows=description['windows'])
    if args.action in ('describe','preflight'):
        if args.action=='preflight': data.write(PREFLIGHT/'evaluation_preflight.json',dict(status='passed',**description,plan=plan))
        print(json.dumps(description,ensure_ascii=False)); return
    # Baige creates the directory and eval.log before entering this script.
    # Accept that launcher log, but never reuse an existing experiment plan.
    if args.action=='run' and args.output.exists() and any(
            p.name not in ('eval.log','.run.lock') for p in args.output.iterdir()):
        raise FileExistsError('Existing output: use resume or select a new output directory')
    if args.action in ('resume','merge') and not (args.output/'plan.json').is_file():
        raise FileNotFoundError('Missing plan.json for the selected existing run')
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=='run':
            if (args.output/'plan.json').exists():
                raise FileExistsError('Another run created plan.json; use resume')
            data.write(args.output/'plan.json',plan)
            for name in plan['fingerprint']['sources']:
                p=Path(name)
                relative=p.relative_to(ROOT) if p.is_relative_to(ROOT) else Path('teacher')/p.relative_to(ROOT.parent/'glove_sop_nonsense_quality_check')
                target=args.output/'evaluation_sources'/relative
                target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(p.read_bytes())
        elif data.read(args.output/'plan.json') != plan:
            raise ValueError('Run contract changed; use a new output directory')
        if args.action=='merge': merge(args,plan)
        else: orchestrate(args,plan)


if __name__=='__main__': main()
