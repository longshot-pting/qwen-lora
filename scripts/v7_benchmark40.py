"""Full-video v7 inference on the unchanged human benchmark, with dense count review."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
import fcntl
import html
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import benchmark40_evaluation as benchmark
from benchmark40_metrics import score, verdict
import fullvideo_joint_dataset as full
import prepare_benchmark40 as data
import v7_episode_evaluation as v7

ROOT = data.ROOT
JOB = 'ei-songlinze-qwen35-test-20261210-v7-bench40-full2fps'
BUNDLE = ROOT/'data/benchmark40_v7_fullvideo_20261210'
BASELINE = ROOT/'output'/data.JOB
PROTOCOL = 'qwen_v7_human_bench40_fullvideo_v1'


def make_input(episode, rows, images, times, endpoint):
    windows = []
    for row in rows:
        indexes = row['window']['core_l2_indexes']
        meta = dict(core_l2_mapping=[e for e in episode['subtask_mapping'] if e['index'] in indexes])
        windows.append((meta, {'messages': row['messages']}))
    text = full.make_prompt(windows, episode['events'][-1]['end_s']) + full.media_text(times, endpoint)
    sample = v7.prompt_only(dict(messages=[dict(role='user', content=text)], images=images))
    if text.count('<image>') != len(images): raise ValueError('Image placeholder mismatch')
    return dict(episode_raw_id=episode['episode_raw_id'], input=sample)


def prepare(args):
    data.check(data.OUTPUT)
    if not args.bundle_dir.exists():
        args.bundle_dir.mkdir(parents=True)
        for name in ('episodes.jsonl','ground_truth.jsonl','media_integrity.json'):
            shutil.copyfile(data.OUTPUT/name, args.bundle_dir/name)
        neutral = data.rows(data.OUTPUT/'inputs/v5-rank16.jsonl')
        data.lines(args.bundle_dir/'count_inputs.jsonl', neutral)
        inputs, media = [], []
        for episode in data.rows(args.bundle_dir/'episodes.jsonl'):
            eid = episode['episode_raw_id'];duration = episode['events'][-1]['end_s']
            times, endpoint, probes = full.video_schedule(episode['videos'], duration)
            directory = args.bundle_dir/'episodes'/str(eid)/'images'
            images = list(map(str, [directory/'first_views.jpg',
                *(directory/f'sheet_{i+1:03d}.jpg' for i in range(math.ceil(len(times)/4))),directory/'last_views.jpg']))
            inputs.append(make_input(episode, [r for r in neutral if r['episode_raw_id']==eid], images, times, endpoint))
            media.append(dict(episode_raw_id=eid, duration_s=duration, cameras=episode['videos'], camera_probes=probes,
                sample_fps=2, columns_per_sheet=4, tile_size=[320,180], sample_times_s=times,
                endpoint_times_s=[0,endpoint], images=images))
        data.lines(args.bundle_dir/'inputs.jsonl', inputs)
        data.lines(args.bundle_dir/'media_plan.jsonl', media)
        pins={n:data.sha(args.bundle_dir/n) for n in ('episodes.jsonl','ground_truth.jsonl',
            'media_integrity.json','count_inputs.jsonl','inputs.jsonl','media_plan.jsonl')}
        data.write(args.bundle_dir/'bundle.json', dict(protocol=PROTOCOL, source=str(data.OUTPUT),
            source_dataset_sha256=data.sha(data.OUTPUT/'dataset.json'), inputs=pins, episodes=40,
            image_count=sum(len(m['images']) for m in media), sample_fps=2, columns_per_sheet=4,
            image_max_token_num=512, max_length=131072, checkpoint=str(v7.CHECKPOINT),
            truth_policy='Unchanged human episode object/SOP/visibility labels only. No six-check/count-action truth.',
            teacher_history_used=False, observed_actions=False))
    load_bundle(args.bundle_dir, verify_images=False)
    media=data.rows(args.bundle_dir/'media_plan.jsonl')
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(full.render_one, args.bundle_dir, m, None) for m in media]
        for n, future in enumerate(futures,1):
            print(f'Render {n}/40: {future.result()}', flush=True)
    load_bundle(args.bundle_dir, verify_images=True)
    print(json.dumps(dict(status='prepared', bundle=str(args.bundle_dir), episodes=40)))


def load_bundle(bundle, verify_images=True):
    manifest=data.read(bundle/'bundle.json')
    if manifest['protocol']!=PROTOCOL or manifest['checkpoint']!=str(v7.CHECKPOINT):
        raise ValueError('Wrong benchmark/checkpoint contract')
    if data.sha(data.OUTPUT/'dataset.json')!=manifest['source_dataset_sha256']:
        raise ValueError('Human benchmark changed')
    for name,digest in manifest['inputs'].items():
        if data.sha(bundle/name)!=digest: raise ValueError(f'Frozen input changed: {name}')
    episodes={e['episode_raw_id']:e for e in data.rows(bundle/'episodes.jsonl')}
    records={r['episode_raw_id']:r for r in data.rows(bundle/'inputs.jsonl')}
    truth=data.rows(bundle/'ground_truth.jsonl')
    assert len(episodes)==40 and set(episodes)==set(records)=={t['episode_raw_id'] for t in truth}
    assert data.sha(bundle/'ground_truth.jsonl')==data.sha(data.OUTPUT/'ground_truth.jsonl')
    neutral=data.rows(bundle/'count_inputs.jsonl')
    for eid,record in records.items():
        assert v7.prompt_only(record['input'])==record['input']
        for split in ('train','val'):
            if eid in data.read(full.DATASET/f'{split}_episode_ids.json'):
                raise ValueError(f'Benchmark overlaps v7 {split}: {eid}')
    for media in data.rows(bundle/'media_plan.jsonl'):
        expected=make_input(episodes[media['episode_raw_id']],
            [r for r in neutral if r['episode_raw_id']==media['episode_raw_id']],
            media['images'],media['sample_times_s'],media['endpoint_times_s'][-1])
        assert expected==records[media['episode_raw_id']]
        if verify_images: full.verify_rendered_episode(bundle,media)
    return manifest,episodes,records,truth,neutral


def aggregate(result, episode):
    labels={k:v['label'] for k,v in result.get('classifications',{}).items()}
    complete=set(labels)==set(v7.NAMES)
    values=[labels.get(k,'unknown') for k in ('wrong_order','wrong_execution','extra_action','final_omission')]
    main=dict(target_object_label=verdict([labels.get('object_error','unknown')],'object_error' in labels),
              visibility_label=verdict([labels.get('object_visible','unknown')],'object_visible' in labels),
              sop_label=verdict(values,complete))
    counts=result.get('count_review',{})
    for requirement in episode['count_requirements']:
        values.append(counts.get(requirement['action_id'],{}).get('verdict','uncertain'))
    combined={**main,'sop_label':verdict(values,complete)}
    combined['end_to_end_label']=verdict(combined.values())
    return dict(episode_raw_id=episode['episode_raw_id'],prediction=combined,main_prediction=main,
        classification_labels=labels,count_review=counts,status=result.get('status','missing'),
        error=result.get('error'),head_evidence_disagreement=result.get('head_evidence_disagreement',{}),
        evidence=result.get('language'),count_locations=result.get('count_locations',{}),
        count_reviewed_action_ids=result.get('count_reviewed_action_ids',[]))


def source_hashes():
    result=benchmark.sources()
    for name in ('v7_benchmark40.py','run_v7_benchmark40.sh','v7_episode_evaluation.py',
        'fullvideo_joint_model.py','fullvideo_joint_plugin.py','fullvideo_joint_dataset.py',
        'full_episode_probe.py','qwen_training_length.py','analyze_v7_training.py'):
        p=ROOT/'scripts'/name;result[str(p)]=data.sha(p)
    return result


def description(args,manifest):
    v7.checkpoint_contract()
    return dict(variant='v7-bench40-fullvideo',bundle=str(args.bundle_dir),checkpoint=str(v7.CHECKPOINT),
        checkpoint_step=756,episode_count=40,gpus=4,sample_fps=2,time_columns=4,
        image_max_token_num=512,max_length=131072,max_new_tokens=args.max_new_tokens,
        teacher_history_used=False,output=str(args.output_dir),protocol=PROTOCOL,submitted=False,
        image_count=manifest['image_count'],count_policy='Original dense count review; model locations; no action-summary recovery.')


def fingerprint(args):
    files={str(p):data.sha(p) for p in v7.CHECKPOINT.iterdir() if p.suffix in ('.json','.safetensors')}
    media=data.rows(args.bundle_dir/'media_plan.jsonl')
    for m in media:
        p=args.bundle_dir/'episodes'/str(m['episode_raw_id'])/'sampling.json';files[str(p)]=data.sha(p)
        files.update(data.read(p)['image_sha256'])
    files[str(args.bundle_dir/'bundle.json')]=data.sha(args.bundle_dir/'bundle.json')
    return dict(protocol=PROTOCOL,checkpoint=str(v7.CHECKPOINT),files=files,code=source_hashes(),
        max_new_tokens=args.max_new_tokens,max_length=131072,image_max_token_num=512,
        vision_chunk_patches=16384,temperature=0,count_policy='v7 model-only localization, v6 archived count prompt, 4/2/1 FPS',
        video_stats={p:[Path(p).stat().st_size,Path(p).stat().st_mtime_ns]
            for p in data.read(args.bundle_dir/'media_integrity.json')})


def cpu_preflight(args,episodes,records):
    import torch
    from unittest.mock import patch
    import fullvideo_joint_plugin
    from qwen_training_length import TrainingTokenCounter
    counter=TrainingTokenCounter(full.MODEL,512)
    class Grids:
        patch_size=counter.image_processor.patch_size
        merge_size=counter.image_processor.merge_size
        def __call__(self,images,**kwargs):return {'image_grid_thw':torch.tensor([counter.grid(p) for p in images])}
    rows=[]
    with patch.object(counter.processor,'image_processor',Grids()),patch('qwen_vl_utils.fetch_image',lambda x,**kw:x['image']):
        for eid,record in records.items():
            sample=copy.deepcopy(record['input'])
            counter.template.set_mode('transformers');encoded=counter.template.encode(copy.deepcopy(sample))
            sample['messages'].append(dict(role='assistant',content='{"error_evidence":{},"count_locations":[]}'))
            sample['classification_labels']=[0]*6
            counter.template.set_mode('train');training=counter.template.encode(sample)
            assert training['input_ids'][:training['quality_positions']+1]==encoded['input_ids']
            length=len(encoded['input_ids'])
            if length+args.max_new_tokens>131072:raise ValueError(f'Context overflow: {eid}')
            rows.append(dict(episode_raw_id=eid,prefix_tokens=length,image_count=len(record['input']['images'])))
    for name,metadata in data.read(args.bundle_dir/'media_integrity.json').items():
        if data.sha(Path(name))!=metadata['sha256']:raise ValueError(f'Original video changed: {name}')
    return dict(status='passed',episodes=40,training_prefixes_identical=True,images_verified=True,
        max_prefix_tokens=max(r['prefix_tokens'] for r in rows),max_new_tokens=args.max_new_tokens,
        count_actions=sum(len(e['count_requirements']) for e in episodes.values()),gpu_used=False,per_episode=rows)


def make_plan(args,records):
    fp=fingerprint(args);path=args.output_dir/'plan.json'
    if path.exists():
        plan=data.read(path)
        if plan['fingerprint']!=fp:raise ValueError('Frozen run changed; use an independent experiment')
        if args.action=='run':raise FileExistsError('Existing plan; use resume')
        return plan
    if args.action in ('worker','resume','merge'):raise FileNotFoundError(path)
    shards=[[] for _ in range(4)];weights=[0]*4
    for eid in sorted(records,key=lambda e:len(records[e]['input']['images']),reverse=True):
        target=min(range(4),key=lambda i:weights[i]);shards[target].append(eid)
        weights[target]+=len(records[eid]['input']['images'])
    plan=dict(fingerprint=fp,episode_count=40,workers=[dict(worker=i,episode_ids=s) for i,s in enumerate(shards)])
    data.write(path,plan)
    for number,path in enumerate(map(Path,fp['code'])):
        target=args.output_dir/'evaluation_sources'/f'{number:03d}_{path.name}'
        target.parent.mkdir(exist_ok=True);shutil.copyfile(path,target)
    for name in ('ground_truth.jsonl','inputs.jsonl','episodes.jsonl','bundle.json'):
        shutil.copyfile(args.bundle_dir/name,args.output_dir/('reference_'+name))
    return plan


def worker(args,plan,episodes,records,neutral):
    # Load archived count modules before importing the inference stack.
    v7.initialize()
    import fullvideo_joint_plugin
    from evaluate import load_engine,inference_heartbeat,progress
    from window_inputs import teacher_modules
    ids=plan['workers'][args.worker_index]['episode_ids']
    pending=[eid for eid in ids if benchmark.commit_read(args.output_dir/'episodes'/str(eid)) is None]
    if not pending:return
    import torch
    if torch.cuda.device_count()!=1:raise RuntimeError('Each worker must see one GPU')
    with inference_heartbeat('Loading v7 checkpoint-756 with classification head'):
        engine=load_engine(v7.shared.MODEL,v7.CHECKPOINT,torch_dtype='bfloat16',
            max_length=131072,template_type='qwen3_5',vision_chunk_patches=16384)
    engine.model.eval();upstream=teacher_modules(ROOT.parent/'glove_sop_nonsense_quality_check')
    for eid in pending:
        folder=args.output_dir/'episodes'/str(eid);folder.mkdir(parents=True,exist_ok=True)
        number=1
        while (folder/f'attempt-{number:04d}').exists():number+=1
        attempt=folder/f'attempt-{number:04d}';attempt.mkdir()
        episode=episodes[eid]
        info=dict(episode=episode,events=episode['events'],videos={k:Path(p) for k,p in episode['videos'].items()})
        result=v7.evaluate_one(SimpleNamespace(output_dir=attempt,max_new_tokens=args.max_new_tokens),records[eid],info,
            list(benchmark.prepared([r for r in neutral if r['episode_raw_id']==eid])),engine,upstream)
        prediction=aggregate(result,episode);data.write(attempt/'episode_prediction.json',prediction)
        names=['episode_prediction.json',*(f'episodes/{eid}/{n}' for n in ('result.json','calls.jsonl','evaluation.json'))]
        data.write(folder/'evaluation.json',dict(attempt=attempt.name,files={n:data.sha(attempt/n) for n in names}))
        progress(f'v7 benchmark {eid}: {result["status"]}')


def merge(args,truth,episodes):
    predictions={eid:p for eid in episodes if (p:=benchmark.commit_read(args.output_dir/'episodes'/str(eid))) is not None}
    report=score(truth,predictions)
    report.update(checkpoint=str(v7.CHECKPOINT),checkpoint_step=756,committed_episodes=len(predictions),
        complete=len(predictions)==40,protocol=PROTOCOL)
    data.write(args.output_dir/'metrics.json',report)
    data.lines(args.output_dir/'episode_predictions.jsonl',predictions.values())
    reports={'v7':report}
    old=data.read(BASELINE/'comparison.json') if (BASELINE/'comparison.json').exists() else None
    baseline_sources={}
    if old:
        for variant in old['models']:
            previous={eid:p for eid in episodes if (p:=benchmark.commit_read(BASELINE/variant/'episodes'/str(eid))) is not None}
            checked=score(truth,previous)
            assert checked['metrics']==old['models'][variant]['metrics']
            reports[variant]=old['models'][variant]
        baseline_sources[str(BASELINE/'comparison.json')]=data.sha(BASELINE/'comparison.json')
    comparison=dict(protocol=PROTOCOL,models=reports,baseline_sources=baseline_sources,complete=report['complete'],
        note='Same human truth and scoring. SOP includes all main SOP classifications, final omission and dense count verdicts. No fine-grained human labels.')
    data.write(args.output_dir/'comparison.json',comparison)
    with (args.output_dir/'comparison.csv').open('w') as sink:
        fields=['model','criterion','total','error_support','tp','fp','fn','precision','recall','f1','accuracy','coverage']
        writer=csv.DictWriter(sink,fieldnames=fields);writer.writeheader()
        for name,r in reports.items():
            for key,m in r['metrics'].items():
                writer.writerow(dict(model=name,criterion=key,**{k:m[k] for k in fields[2:]}))
    content='<meta charset="utf-8"><h1>v7 人工 benchmark</h1><pre>'+html.escape(json.dumps(comparison,ensure_ascii=False,indent=2))+'</pre>'
    for t in truth:
        eid=t['episode_raw_id']
        content+=f'<details><summary>Episode {eid}</summary><pre>'+html.escape(json.dumps(dict(truth=t,v7=predictions.get(eid)),ensure_ascii=False,indent=2))+'</pre></details>'
    (args.output_dir/'review.html').write_text(content)
    print(json.dumps(dict(complete=report['complete'],statuses=report['episode_status'],metrics=report['metrics']),ensure_ascii=False))
    return report['complete']


def orchestrate(args,plan):
    from evaluate_v4_episodes import worker_env
    import torch
    devices=args.devices.split(',')
    if len(devices)!=4 or len(set(devices))!=4 or torch.cuda.device_count()<4:
        raise RuntimeError('Four GPUs required')
    children=[];handles=[]
    def stop(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM,stop)
    try:
        for w in plan['workers']:
            handle=(args.output_dir/f'worker{w["worker"]}.log').open('a');handles.append(handle)
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'worker','--worker-index',str(w['worker']),
                '--bundle-dir',str(args.bundle_dir),'--output-dir',str(args.output_dir),'--max-new-tokens',str(args.max_new_tokens)]
            children.append(subprocess.Popen(command,env=worker_env(devices[w['worker']]),stdout=handle,stderr=subprocess.STDOUT))
        while children:
            for child in children[:]:
                code=child.poll()
                if code is None:continue
                if code:raise RuntimeError(f'Worker failed with {code}; see worker logs')
                children.remove(child)
            if children:time.sleep(1)
    finally:
        for child in children:
            if child.poll() is None:child.terminate()
        for child in children:
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        for handle in handles:handle.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','describe','preflight','run','resume','merge','worker'))
    parser.add_argument('--bundle-dir',type=Path,default=BUNDLE)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--max-new-tokens',type=int,default=8192)
    parser.add_argument('--worker-index',type=int,choices=range(4))
    parser.add_argument('--devices',default=os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3'))
    args=parser.parse_args();args.bundle_dir=args.bundle_dir.resolve()
    if args.max_new_tokens<1:parser.error('Positive output budget required')
    if args.action=='prepare':prepare(args);return
    if args.action=='worker' and args.worker_index is None:parser.error('Worker index required')
    args.output_dir=(args.output_dir or ROOT/('tmp' if args.action=='preflight' else 'output')/JOB/('preflight' if args.action=='preflight' else '')).resolve()
    manifest,episodes,records,truth,neutral=load_bundle(args.bundle_dir)
    info=description(args,manifest)
    if args.action=='describe':print(json.dumps(info));return
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.action!='worker':
        lock=(args.output_dir/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.action=='run' and any(p.name not in ('eval.log','run.lock') for p in args.output_dir.iterdir()):
        raise FileExistsError('Existing output; use resume or a new experiment directory')
    plan=make_plan(args,records)
    if args.action=='preflight':
        audit=cpu_preflight(args,episodes,records)
        data.write(args.output_dir/'cpu_input_audit.json',audit)
        print(json.dumps(dict(**audit,description=info)));return
    if args.action=='worker':worker(args,plan,episodes,records,neutral);return
    if args.action!='merge':orchestrate(args,plan)
    if not merge(args,truth,episodes):raise RuntimeError('Incomplete benchmark; use resume')


if __name__=='__main__':main()
