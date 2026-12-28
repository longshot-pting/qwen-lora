"""Pinned v6 window-level closed-loop evaluation on the exact frozen v5 cohort."""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from collections import Counter

import evaluate_v4_episodes as shared
import v5_episode_evaluation as v5

REPO = shared.REPO
PROTOCOL = 'qwen_v6_window_episode_closed_loop_v1'
JOB = 'ei-songlinze-qwen35-test-20261209-v6-window-rank16-closedloop'
TRAIN_RUN = shared.CHECKPOINT_ROOT / 'ei-songlinze-qwen35-sft-20261208-v6-window-rank16'
CHECKPOINT = TRAIN_RUN / 'v0-20261208-083458/checkpoint-1407'
DATASET = REPO / 'data/fine_label_v6_window_checks'
BUNDLE = REPO / 'data/fine_label_v6_eval_20261209'
SOURCES = ('v6_episode_evaluation.py', 'qwen_window_protocol.py', 'run_v6_episode_evaluation.sh')


def checkpoint():
    args = v5.checkpoint_metadata(CHECKPOINT, 16, 64, 1407, 1407, verify_weights=True)
    expected = dict(model=shared.MODEL, val_dataset=[str(DATASET/'val.jsonl')], tuner_type='lora',
        max_length=65536, torch_dtype='bfloat16', template='qwen3_5', enable_thinking=False,
        add_non_thinking_prefix=True, freeze_vit=True, freeze_aligner=True, num_train_epochs=3)
    if any(args.get(k) != value for k, value in expected.items()):
        raise ValueError('v6 checkpoint differs from its pinned inference contract')
    summary = shared.read(TRAIN_RUN / 'training_dataset_summary.json')
    contract = shared.read(TRAIN_RUN / 'prompt_contract.json')
    if summary['prompt_contract'] != contract or contract['protocol'] != 'window_checks_v1':
        raise ValueError('Invalid v6 training prompt contract')
    for name, digest in contract['sources'].items():
        if shared.sha(TRAIN_RUN/'qwen_prompt_sources'/name) != digest:
            raise ValueError(f'Archived v6 training source changed: {name}')
    return summary, contract


def initialize():
    """Use frozen v5 counting/schema modules; use v6's archived output prompt."""
    summary, contract = checkpoint()
    manifest, baseline = v5.load_bundle(v5.DEFAULT_BUNDLE, 'rank16')
    if summary['source_sha256']['val.jsonl'] != manifest['inputs']['val.jsonl']['sha256']:
        raise ValueError('v6 was not converted from this frozen v5 validation set')
    qwen = shared.initialize_runtime(Path(baseline['checkpoint']))
    import qwen_window_protocol as window
    window.TEMPLATE = TRAIN_RUN/'qwen_prompt_sources/scripts/prompts/qwen_window_checks_v1.md'
    shared.PROTOCOL = PROTOCOL
    return summary, contract, manifest, baseline, qwen, window


def prepare(bundle):
    summary, contract, original, baseline, qwen, window = initialize()
    from aggregate_window_labels import convert_sample, prompt_replacements
    if shared.sha(REPO/'scripts/aggregate_window_labels.py') != contract['sources']['scripts/aggregate_window_labels.py']:
        raise ValueError('Dataset conversion code differs from training')
    if bundle.exists():
        raise FileExistsError(bundle)
    if shared.sha(DATASET/'val.jsonl') != summary['dataset_sha256']['val.jsonl']:
        raise ValueError('v6 validation data changed since training')
    groups = shared.read_groups(v5.DEFAULT_BUNDLE/'inputs')
    ordered = sorted((r for rows in groups.values() for r in rows), key=lambda r:r['row'])
    converted = shared.rows(DATASET/'val.jsonl')
    replacements = prompt_replacements(qwen.TEMPLATE.read_text())
    for record, sample in zip(ordered, converted, strict=True):
        if convert_sample(record['sample'], replacements, record['manifest']) != sample:
            raise ValueError(f"v6 differs from exact v5 conversion at row {record['row']}")
    for name in ('val_episode_ids.json', 'val_cross_version_episode_ids.json'):
        if shared.sha(DATASET/name) != original['inputs'][name]['sha256']:
            raise ValueError(f'Validation split changed: {name}')
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.v6_eval_', dir=bundle.parent) as scratch:
        stage = Path(scratch)/'bundle'
        inputs = stage/'inputs'
        inputs.mkdir(parents=True)
        pins = {}
        for name in shared.V5_SNAPSHOT_FILES:
            source = DATASET/name if name == 'val.jsonl' else v5.DEFAULT_BUNDLE/'inputs'/name
            shutil.copyfile(source, inputs/name)
            pins[name] = dict(source=str(source), sha256=shared.sha(inputs/name))
        shutil.copyfile(v5.DEFAULT_BUNDLE/'media_stats.json', stage/'media_stats.json')
        manifest = dict(protocol=PROTOCOL, checkpoint=str(CHECKPOINT), checkpoint_step=1407,
            checkpoint_sha256=shared.sha(CHECKPOINT/'adapter_model.safetensors'),
            training_summary_sha256=shared.sha(TRAIN_RUN/'training_dataset_summary.json'),
            v5_bundle=str(v5.DEFAULT_BUNDLE), v5_bundle_sha256=shared.sha(v5.DEFAULT_BUNDLE/'bundle.json'),
            prompt_contract=contract, shared_prompt_contract=qwen.contract(), inputs=pins,
            count_sampling_policy=v5.COUNT_POLICY, vision_chunk_patches=16384,
            episode_count=256, reference_rows=888, counts={'window':664,'count_review':224},
            media=original['media'], cohorts=original['cohorts'], teacher_history_used=False,
            aggregation_priority=[1,'unknown',0,'not_applicable'],
            scoring='Five checks per window; separate final omission and count metrics. No per-L2 label broadcast.')
        shared.write(stage/'bundle.json', manifest)
        stage.rename(bundle)
    print(json.dumps(dict(bundle=str(bundle), episodes=len(groups), reference_rows=len(converted))))


def load_bundle(bundle):
    manifest = shared.read(bundle/'bundle.json')
    summary, contract = checkpoint()
    if (manifest['protocol'] != PROTOCOL or manifest['checkpoint'] != str(CHECKPOINT)
        or manifest['checkpoint_step'] != 1407 or manifest['prompt_contract'] != contract
        or manifest['training_summary_sha256'] != shared.sha(TRAIN_RUN/'training_dataset_summary.json')
        or manifest['checkpoint_sha256'] != shared.sha(CHECKPOINT/'adapter_model.safetensors')
        or manifest['v5_bundle_sha256'] != shared.sha(v5.DEFAULT_BUNDLE/'bundle.json')
        or set(manifest['inputs']) != set(shared.V5_SNAPSHOT_FILES)):
        raise ValueError('Frozen v6 evaluation contract changed')
    for name, pin in manifest['inputs'].items():
        if shared.sha(bundle/'inputs'/name) != pin['sha256']:
            raise ValueError(f'Frozen v6 input changed: {name}')
    if shared.sha(bundle/'media_stats.json') != manifest['media']['sha256']:
        raise ValueError('Frozen media inventory changed')
    if manifest['inputs']['val.jsonl']['sha256'] != summary['dataset_sha256']['val.jsonl']:
        raise ValueError('Validation targets differ from training')
    return manifest


def read_groups(inputs):
    # The original v5 manifest holds neutral window/timing metadata, not new labels.
    groups = shared.read_groups(v5.DEFAULT_BUNDLE/'inputs')
    lines = (inputs/'val.jsonl').read_text().splitlines(keepends=True)
    ordered = sorted((r for rows in groups.values() for r in rows), key=lambda r:r['row'])
    for record, line in zip(ordered, lines, strict=True):
        sample = json.loads(line)
        if sample['images'] != record['sample']['images']:
            raise ValueError('v6 media differs from v5')
        record.update(sample=sample, sample_sha256=hashlib.sha256(line.encode()).hexdigest())
    return groups


def validate_references(groups, catalog, window):
    import qwen_prompt_builders as prompts
    from strict_windows import effective_timeline
    for eid, records in groups.items():
        units, _ = effective_timeline(catalog[eid]['events'])
        ids = {r['action_id'] for r in prompts.count_requirements(catalog[eid]['episode']['sop'])}
        total = sum(r['manifest']['kind']=='window' for r in records)
        for record in records:
            m = record['manifest']; answer = json.loads(record['sample']['messages'][-1]['content'])
            if m['kind'] == 'window':
                core = m['core_l2_indexes']
                window.parse_window(answer, core, m['start_s'],m['end_s'],m['window_index']==total,ids,
                    m['core_start_s'],m['core_end_s'],{i:(units[i-1]['start_s'],units[i-1]['end_s']) for i in core})
            else:
                shared.count_reference(answer, m)


def fingerprint(args, baseline, qwen):
    hashes = shared.code_fingerprints(Path(baseline['checkpoint']), args.teacher_repo, v5=True)
    for name in SOURCES:
        p = REPO/'scripts'/name; hashes[str(p)] = shared.sha(p)
    for p in (TRAIN_RUN/'qwen_prompt_sources').rglob('*'):
        if p.is_file(): hashes[str(p)] = shared.sha(p)
    return dict(protocol=PROTOCOL, checkpoint=str(CHECKPOINT), checkpoint_step=1407,
        adapter_sha256=shared.sha(CHECKPOINT/'adapter_model.safetensors'),
        training_args_sha256=shared.sha(CHECKPOINT/'args.json'),
        bundle_sha256=shared.sha(args.bundle_dir/'bundle.json'),
        shared_prompt_contract=qwen.contract(), code_sha256=hashes,
        engine_settings=shared.ENGINE_SETTINGS, max_new_tokens=args.max_new_tokens,
        image_max_token_num=512, vision_chunk_patches=16384, teacher_history_used=False,
        count_fps_policy=v5.COUNT_POLICY)


def plan_run(args, manifest, baseline, qwen, window):
    out = args.output_dir
    existing = (out/'episode_plan.json').exists()
    if existing and args.action == 'run':
        raise ValueError('Existing plan: use resume or a new output directory')
    if not existing and args.action in ('resume','merge','worker'):
        raise ValueError('No pinned plan to resume/merge')
    out.mkdir(parents=True, exist_ok=True)
    if not existing:
        (out/'inputs').mkdir(exist_ok=True)
        for name in shared.V5_SNAPSHOT_FILES:
            shutil.copyfile(args.bundle_dir/'inputs'/name, out/'inputs'/name)
    for name, pin in manifest['inputs'].items():
        if shared.sha(out/'inputs'/name) != pin['sha256']:
            raise ValueError(f'Pinned run input changed: {name}')
    groups = read_groups(out/'inputs')
    catalog = shared.build_catalog(out/'inputs',groups)
    validate_references(groups,catalog,window)
    assets = shared.asset_fingerprints(groups,catalog)
    if assets != shared.read(args.bundle_dir/'media_stats.json'):
        raise ValueError('Validation media changed from the original v5 bundle')
    cohorts = shared.v5_cohorts(out/'inputs',groups)
    fp = fingerprint(args,baseline,qwen)
    if existing:
        plan = shared.read(out/'episode_plan.json')
        if (plan['fingerprint'] != fp or plan['assets'] != assets or plan['cohorts'] != cohorts
                or plan['inputs'] != manifest['inputs']):
            raise ValueError('Run contract changed; use a new output directory')
    else:
        devices = args.devices.split(',')
        if len(devices)!=4 or len(set(devices))!=4 or any(not d.strip() for d in devices):
            raise ValueError('Exactly four GPU IDs are required')
        workers=[dict(worker=i,gpu=devices[i],episode_ids=ids,
                      reference_rows=sum(len(groups[e]) for e in ids)) for i,ids in enumerate(shared.partition(groups))]
        plan=dict(fingerprint=fp,inputs=manifest['inputs'],assets=assets,cohorts=cohorts,workers=workers,
            episode_count=len(groups),reference_rows=sum(map(len,groups.values())),
            input_policy='Same v5 windows/images/episodes. Model-only cumulative actions. Model count localization/recovery.',
            failure_policy='Invalid model output retains validated prefix and missing rows in denominator; infrastructure errors abort.')
        shared.write(out/'episode_plan.json',plan)
        shared.write(out/'validation_episode_ids.json',sorted(groups))
        snapshot=out/'evaluation_sources'
        for name in SOURCES:
            snapshot.mkdir(exist_ok=True); shutil.copyfile(REPO/'scripts'/name,snapshot/name)
    ids=[eid for w in plan['workers'] for eid in w['episode_ids']]
    if len(plan['workers'])!=4 or len(ids)!=len(set(ids)) or set(ids)!=set(groups):
        raise ValueError('Incomplete or overlapping worker shards')
    return plan,groups,catalog


def decisions(answer):
    if 'window_checks' not in answer:
        from compare_quality import decisions as count_decisions
        return count_decisions(answer)
    result={(f'window.{k}','window'):v['label'] for k,v in answer['window_checks'].items()}
    if answer['final_omission'] is not None:
        result[('final_omission','final')]=answer['final_omission']['label']
    return result


def merge(args,groups,plan):
    from compare_quality import summarize
    predictions={}; statuses={}
    for eid,records in groups.items():
        commit=shared.committed_episode(args.output_dir/'episodes'/str(eid),eid,records)
        if commit is None: raise ValueError(f'Incomplete episode {eid}; resume first')
        statuses[eid]=commit['status']
        for p in commit['predictions']: predictions[p['row']]=p
    ordered=sorted((r for rows in groups.values() for r in rows),key=lambda r:r['row'])
    references=[]; loaded={}
    for record in ordered:
        row=record['row']; prediction=predictions[row]
        answer=json.loads(record['sample']['messages'][-1]['content'])
        if record['manifest']['kind']=='count_review': answer=shared.count_reference(answer,record['manifest'])
        references.append(answer)
        value={k:prediction[k] for k in ('finish_reason','source_kind') if k in prediction}
        if prediction.get('valid'):
            value.update(answer=prediction['prediction'],decisions=decisions(prediction['prediction']))
        else: value.update(error=prediction.get('pipeline_error','invalid'),decisions={})
        loaded[row]=value
    report=dict(protocol=PROTOCOL,checkpoint=str(CHECKPOINT),episode_count=len(groups),
        episode_status=dict(Counter(statuses.values())),teacher_history_used=False,
        reference_note='Agreement with frozen teacher labels, not human ground truth. Invalid/missing predictions remain in denominator. Evidence is not scored by string match.',
        generated_quality=summarize(references,loaded,decision_fn=decisions),cohorts={},
        truncated_calls=sum(c.get('finish_reason')=='length' for eid in groups
            for c in shared.rows(args.output_dir/'episodes'/str(eid)/'calls.jsonl')))
    for name,ids in plan['cohorts'].items():
        positions=[i for i,r in enumerate(ordered) if r['manifest']['episode_raw_id'] in ids]
        report['cohorts'][name]=dict(episode_count=len(ids),generated_quality=summarize(
            [references[i] for i in positions],{n:loaded[i+1] for n,i in enumerate(positions,1)},decision_fn=decisions))
    (args.output_dir/'predictions.jsonl').write_text(''.join(json.dumps(predictions[i],ensure_ascii=False)+'\n' for i in sorted(predictions)))
    shared.write(args.output_dir/'metrics.json',report)
    with (args.output_dir/'metrics.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['metric','n','agreement','macro_f1','positive_n','precision','recall','f1','invalid'])
        for name,m in report['generated_quality']['metrics'].items():
            p=m.get('error_positive',{})
            writer.writerow([name,m['total'],m['accuracy'],m['macro_f1'],p.get('support'),p.get('precision'),p.get('recall'),p.get('f1'),m['invalid_or_missing']])
    # Reviewable original reasons plus locations, without a misleading per-L2 table.
    import html
    entries=[]
    for r in ordered:
        p=predictions[r['row']]
        entries.append(f'<details><summary>Episode {r["manifest"]["episode_raw_id"]} / row {r["row"]} / {r["manifest"]["kind"]}</summary><pre>'+html.escape(json.dumps(dict(reference=references[r['row']-1],prediction=p),ensure_ascii=False,indent=2))+'</pre></details>')
    (args.output_dir/'semantic_review.html').write_text('<meta charset="utf-8"><h1>v6 window review</h1>'+''.join(entries))
    print(json.dumps(dict(episodes=len(groups),statuses=report['episode_status'],metrics=str(args.output_dir/'metrics.json'))))


def orchestrate(args,plan):
    import torch
    if torch.cuda.device_count()<4: raise RuntimeError('Four visible GPUs required')
    devices=args.devices.split(',')
    if len(devices)!=4 or len(set(devices))!=4: raise ValueError('Four GPU IDs required')
    children=[];handles=[]
    def stop(signum,frame): raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM,stop)
    try:
        for w in plan['workers']:
            handle=(args.output_dir/f'v6.worker{w["worker"]}.log').open('a');handles.append(handle)
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'worker','--worker-index',str(w['worker']),
                '--bundle-dir',str(args.bundle_dir),'--output-dir',str(args.output_dir),
                '--teacher-repo',str(args.teacher_repo),'--max-new-tokens',str(args.max_new_tokens)]
            children.append(subprocess.Popen(command,env=shared.worker_env(devices[w['worker']]),stdout=handle,stderr=subprocess.STDOUT))
        while children:
            for child in children[:]:
                code=child.poll()
                if code is None: continue
                if code: raise RuntimeError(f'v6 worker exited {code}; inspect worker logs')
                children.remove(child)
            if children: time.sleep(1)
    finally:
        for child in children:
            if child.poll() is None: child.terminate()
        for child in children:
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired: child.kill();child.wait()
        for handle in handles: handle.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','describe','preflight','run','resume','merge','worker'))
    parser.add_argument('--bundle-dir',type=Path,default=BUNDLE)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--teacher-repo',type=Path,default=REPO.parent/'glove_sop_nonsense_quality_check')
    parser.add_argument('--devices',default=os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3'))
    parser.add_argument('--max-new-tokens',type=int,default=8192)
    parser.add_argument('--worker-index',type=int,choices=range(4))
    args=parser.parse_args()
    args.bundle_dir=args.bundle_dir.resolve()
    if args.max_new_tokens<1: parser.error('Positive token budget required')
    if args.action=='prepare': prepare(args.bundle_dir);return
    summary,contract,original,baseline,qwen,window=initialize()
    manifest=load_bundle(args.bundle_dir)
    if args.action=='describe':
        print(json.dumps(dict(checkpoint=str(CHECKPOINT),checkpoint_ready=True,bundle=str(args.bundle_dir),
            episodes=256,reference_rows=888,variant='v6-window-rank16',cohorts=manifest['cohorts'])));return
    default_output = REPO/'tmp'/JOB/'preflight' if args.action=='preflight' else REPO/'output'/JOB
    args.output_dir=(args.output_dir or default_output).resolve()
    args.adapter=CHECKPOINT;args.model=shared.MODEL;args.vision_chunk_patches=16384
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.action!='worker':
        import fcntl
        lock=(args.output_dir/'run.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    elif args.worker_index is None: parser.error('worker requires --worker-index')
    plan,groups,catalog=plan_run(args,manifest,baseline,qwen,window)
    os.environ['IMAGE_MAX_TOKEN_NUM']='512'
    if args.action=='preflight':
        print(json.dumps(dict(status='CPU preflight passed',episodes=len(groups),reference_rows=888,
            checkpoint=str(CHECKPOINT),shards=[len(w['episode_ids']) for w in plan['workers']],
            plan=str(args.output_dir/'episode_plan.json'),gpu_inference_run=False)));return
    if args.action=='worker':
        def evaluate(*params):
            return shared.evaluate_episode(*params,prediction_runner=window.predict_episode,wire_protocol=window)
        shared.worker(args,groups,catalog,plan,episode_evaluator=evaluate);return
    if args.action!='merge': orchestrate(args,plan)
    merge(args,groups,plan)


if __name__=='__main__': main()
