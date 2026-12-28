"""Pinned full-video v7 evaluation on v6's exact 256-episode validation cohort."""
from __future__ import annotations
import argparse
import copy
import html
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter

import evaluate_v4_episodes as shared
import v6_episode_evaluation as v6
from analyze_v7_training import CHECKPOINT, TRAIN_RUN, DATASET, NAMES

REPO = shared.REPO
PROTOCOL = 'qwen_v7_fullvideo_joint23_eval_v1'
JOB = 'ei-songlinze-qwen35-test-20261210-v7-joint23-final-closedloop'
BUNDLE = REPO/'data/fine_label_v7_eval_20261210'
V6_OUTPUT = REPO/'output/ei-songlinze-qwen35-test-20261209-v6-window-rank16-closedloop'
SOURCES = ('v7_episode_evaluation.py','run_v7_episode_evaluation.sh','analyze_v7_training.py',
           'fullvideo_joint_plugin.py','fullvideo_joint_model.py','fullvideo_joint_dataset.py')
STATES = (0,1,'unknown','not_applicable')


def prompt_only(sample):
    messages = [copy.deepcopy(m) for m in sample['messages'] if m['role'] != 'assistant']
    if len(messages) != 1 or messages[0]['role'] != 'user':
        raise ValueError('Expected one prompt, without answer/history')
    if 'observed_actions' in messages[0]['content'] or shared.HISTORY_START in messages[0]['content']:
        raise ValueError('Full-video prompt contains old action-history contract')
    return dict(messages=messages, images=list(sample['images']))


def parse_language(value, indexes, action_ids):
    if not isinstance(value,dict) or set(value) != {'error_evidence','count_locations'}:
        raise ValueError('Expected error_evidence/count_locations only')
    evidence=value['error_evidence']
    if not isinstance(evidence,dict) or not set(evidence)<=set(NAMES):
        raise ValueError('Unknown error evidence check')
    for name, items in evidence.items():
        if not isinstance(items,list) or not items: raise ValueError('Nonempty evidence required')
        for e in items:
            if not isinstance(e,dict) or set(e)!={'subtask_index','expected','observed'}:
                raise ValueError('Malformed error evidence')
            i=e['subtask_index']
            if (i is not None if name=='final_omission' else type(i) is not int or i not in indexes):
                raise ValueError('Evidence subtask index outside episode')
            if any(not isinstance(e[k],str) or not e[k].strip() for k in ('expected','observed')):
                raise ValueError('Empty expected/observed evidence')
    locations=value['count_locations']
    if not isinstance(locations,list): raise ValueError('Locations must be a list')
    seen=set()
    for loc in locations:
        if not isinstance(loc,dict) or set(loc)!={'action_id','subtask_indexes'}:
            raise ValueError('Malformed count location')
        aid=loc['action_id']; ids=loc['subtask_indexes']
        if not isinstance(aid,str) or aid not in action_ids or aid in seen:
            raise ValueError('Unknown or duplicate count action')
        if not isinstance(ids,list) or any(type(i) is not int or i not in indexes for i in ids) or len(ids)!=len(set(ids)):
            raise ValueError('Count indexes outside episode or duplicated')
        seen.add(aid)
    if seen != set(action_ids): raise ValueError('Count locations must cover every required action')
    return copy.deepcopy(value)


def count_first_pass(labels, language, indexes):
    # Unknown per-L2 placeholders are used only by the original count screening.
    # Never spread an episode classification over all its subtasks.
    evidence=language['error_evidence']
    wrong = evidence.get('object_error',[]) if labels['object_error']==1 else []
    wrong_indexes={e['subtask_index'] for e in wrong}
    objects=[dict(l2_index=i,object={'object_error':1 if i in wrong_indexes else 'unknown'}) for i in indexes]
    events=[dict(error_type='object_error',anchor=f"L2-{e['subtask_index']:02d}",
                 sop_step=e['expected'],expected=e['expected']) for e in wrong]
    missing=evidence.get('final_omission',[]) if labels['final_omission']==1 else []
    omission=dict(label=labels['final_omission'],missing_steps=[dict(sop_step=e['expected'],reason=e['observed']) for e in missing])
    # There is deliberately no fabricated observed_actions. Without an observed
    # action candidate, original recovery cannot trigger; unresolved => uncertain.
    return objects,events,omission,[]


def aggregate_v6(result):
    from aggregate_window_labels import aggregate_label
    if result['status']!='completed': return {}
    labels={k:aggregate_label(w['prediction']['window_checks'][k]['label'] for w in result['windows']) for k in NAMES[:-1]}
    labels['final_omission']=result['final_omission']['label']
    if result['final_omission'].get('unfinished_actions'):labels['wrong_execution']=1
    return labels


def checkpoint_contract():
    import v5_episode_evaluation as v5
    args=v5.checkpoint_metadata(CHECKPOINT,16,64,756,756,verify_weights=True)
    expected=dict(max_length=131072,modules_to_save=['quality_head'],model=shared.MODEL,
        torch_dtype='bfloat16',template='qwen3_5',enable_thinking=False,add_non_thinking_prefix=True,
        val_dataset=[str(DATASET/'val.jsonl')])
    if any(args.get(k)!=v for k,v in expected.items()):raise ValueError('v7 checkpoint contract changed')
    head=shared.read(CHECKPOINT/'joint_head_config.json')
    if head['names']!=list(NAMES) or head['sizes']!=[4,4,4,4,4,3]:raise ValueError('Wrong classifier schema')
    from safetensors import safe_open
    with safe_open(CHECKPOINT/'adapter_model.safetensors',framework='pt',device='cpu') as f:
        heads={k:f.get_slice(k).get_shape() for k in f.keys() if 'quality_head' in k}
    if sorted(heads.values()) != [[23],[23,2560]]: raise ValueError(f'Missing saved classifier: {heads}')
    for name in ('fullvideo_joint_plugin.py','fullvideo_joint_model.py'):
        if shared.sha(REPO/'scripts'/name)!=shared.sha(TRAIN_RUN/'source_snapshot/scripts'/name):
            raise ValueError(f'Inference plugin differs from successful training: {name}')
    return head


def initialize():
    # Match v6's archived count prompts/parser before importing any Qwen module.
    _,_,_,baseline,qwen,_=v6.initialize()
    manifest=v6.load_bundle(v6.BUNDLE)
    checkpoint_contract()
    return manifest,baseline,qwen


def prepare(bundle):
    manifest,baseline,qwen=initialize()
    from fullvideo_joint_dataset import check, aggregate_episode
    check(DATASET)
    for name in ('summary.json','validation_report.json','classification_schema.json'):
        if shared.sha(DATASET/name)!=shared.sha(TRAIN_RUN/name):raise ValueError('Data differs from training snapshot')
    groups=shared.read_groups(v6.v5.DEFAULT_BUNDLE/'inputs')
    meta=[m for m in shared.rows(DATASET/'manifest.jsonl') if m['split']=='val']
    samples=shared.rows(DATASET/'episode_val.jsonl')
    full={m['episode_raw_id']:(m,s) for m,s in zip(meta,samples,strict=True)}
    if set(full)!=set(groups) or len(full)!=256:raise ValueError('v6/v7 cohort mismatch')
    v6groups=v6.read_groups(v6.BUNDLE/'inputs')
    records=[]
    for eid in sorted(groups):
        m,s=full[eid]
        windows=[r for r in groups[eid] if r['manifest']['kind']=='window']
        aggregate=aggregate_episode([(r['manifest'],r['sample']) for r in windows])
        if s['classification_labels']!=aggregate['classification_labels'] or json.loads(s['messages'][-1]['content'])!=aggregate['text_target']:
            raise ValueError(f'Wrong frozen episode target: {eid}')
        record=dict(episode_raw_id=eid, metadata=m, input=prompt_only(s),
            labels=aggregate['episode_labels'],text_reference=aggregate['text_target'],count_references={})
        for r in v6groups[eid]:
            if r['manifest']['kind']=='count_review':
                record['count_references'][r['manifest']['action_id']]=shared.count_reference(json.loads(r['sample']['messages'][-1]['content']),r['manifest'])['counts'][0]
        records.append(record)
    # Frozen count rows must match v6 byte-for-byte after removing v7's mask.
    counts=shared.rows(DATASET/'count_val.jsonl')
    expected=[r['sample'] for r in sorted((r for rs in v6groups.values() for r in rs if r['manifest']['kind']=='count_review'),key=lambda r:r['row'])]
    if [{k:v for k,v in s.items() if k!='classification_labels'} for s in counts]!=expected:
        raise ValueError('Count references differ from v6')
    budgets=[r for r in shared.rows(DATASET/'sequence_budgets.jsonl') if r.get('split')=='val']
    if bundle.exists():raise FileExistsError(bundle)
    bundle.mkdir(parents=True)
    (bundle/'episodes.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    inputs=bundle/'v6_inputs';shutil.copytree(v6.BUNDLE/'inputs',inputs)
    # Preserve v5 main prompts for neutral count recovery boundaries and catalog.
    shutil.copyfile(v6.v5.DEFAULT_BUNDLE/'inputs/val.jsonl',inputs/'val.jsonl')
    pins={str(p.relative_to(bundle)):shared.sha(p) for p in inputs.iterdir() if p.is_file()}
    pins['episodes.jsonl']=shared.sha(bundle/'episodes.jsonl')
    shared.write(bundle/'bundle.json',dict(protocol=PROTOCOL,checkpoint=str(CHECKPOINT),checkpoint_step=756,
        adapter_sha256=shared.sha(CHECKPOINT/'adapter_model.safetensors'),inputs=pins,
        v6_bundle_sha256=shared.sha(v6.BUNDLE/'bundle.json'),dataset_sha256=shared.sha(DATASET/'val.jsonl'),
        episode_count=256,count_reference_count=224,cohorts=manifest['cohorts'],
        head=checkpoint_contract(),image_max_token_num=512,max_length=131072,
        count_policy='Original v6 4/2/1 FPS counting, parsing and first-pass screening. No observed_actions: absent locations have no action-supported recovery candidate and remain uncertain.',
        target_policy='Same frozen labels, episode aggregation 1 > unknown > 0 > NA; historical unfinished_actions -> wrong_execution for both models.',
        v6_output=str(V6_OUTPUT),budgets=budgets))
    print(json.dumps(dict(bundle=str(bundle),episodes=256,count_references=224)))


def load_bundle(bundle):
    m=shared.read(bundle/'bundle.json')
    if m['protocol']!=PROTOCOL or m['checkpoint']!=str(CHECKPOINT) or m['adapter_sha256']!=shared.sha(CHECKPOINT/'adapter_model.safetensors'):
        raise ValueError('Frozen v7 checkpoint changed')
    if m['v6_bundle_sha256']!=shared.sha(v6.BUNDLE/'bundle.json'):raise ValueError('v6 bundle drift')
    for name,digest in m['inputs'].items():
        if shared.sha(bundle/name)!=digest:raise ValueError(f'Evaluation input drift: {name}')
    records={r['episode_raw_id']:r for r in shared.rows(bundle/'episodes.jsonl')}
    groups=shared.read_groups(bundle/'v6_inputs')
    catalog=shared.build_catalog(bundle/'v6_inputs',groups)
    return m,records,groups,catalog


def make_plan(args,m,records,groups,catalog,baseline):
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    code=shared.code_fingerprints(Path(baseline['checkpoint']),args.teacher_repo,v5=True)
    for name in (*SOURCES,'v6_episode_evaluation.py'):
        code[str(REPO/'scripts'/name)]=shared.sha(REPO/'scripts'/name)
    assets=shared.asset_fingerprints(groups,catalog)
    image_stats={p:[Path(p).stat().st_size,Path(p).stat().st_mtime_ns] for r in records.values() for p in r['input']['images']}
    if max(r['sequence_tokens'] for r in m['budgets'])+args.max_new_tokens>131072:
        raise ValueError('Validation input plus output budget exceeds context limit')
    baseline_hashes={str(V6_OUTPUT/'episodes'/str(eid)/name):shared.sha(V6_OUTPUT/'episodes'/str(eid)/name)
                     for eid in records for name in ('result.json','evaluation.json')}
    fp=dict(protocol=PROTOCOL,checkpoint=str(CHECKPOINT),adapter_sha256=m['adapter_sha256'],
        args_sha256=shared.sha(CHECKPOINT/'args.json'),bundle_sha256=shared.sha(args.bundle_dir/'bundle.json'),
        code_sha256=code,assets=assets,fullvideo_images=image_stats,max_new_tokens=args.max_new_tokens,
        max_length=131072,image_max_token_num=512,vision_chunk_patches=16384,temperature=0,
        teacher_history_used=False,count_policy=m['count_policy'],v6_results_sha256=baseline_hashes)
    path=out/'episode_plan.json'
    if path.exists():
        if args.action=='run':raise ValueError('Existing plan; use resume or an independent output directory')
        plan=shared.read(path)
        if plan['fingerprint']!=fp:raise ValueError('Frozen evaluation plan changed')
    else:
        if args.action in ('resume','merge','worker'):raise ValueError('No existing plan')
        devices=args.devices.split(',')
        if len(devices)!=4 or len(set(devices))!=4:raise ValueError('Exactly four GPUs required')
        weights={eid:[{'sample':r['input']}] for eid,r in records.items()}
        shards=shared.partition(weights)
        cohorts={'all':sorted(records),**shared.v5_cohorts(args.bundle_dir/'v6_inputs',groups)}
        plan=dict(fingerprint=fp,episode_count=len(records),count_references=224,cohorts=cohorts,
            workers=[dict(worker=i,gpu=devices[i],episode_ids=ids) for i,ids in enumerate(shards)])
        shared.write(path,plan)
        (out/'evaluation_sources').mkdir(exist_ok=True)
        for i,p in enumerate(code):shutil.copyfile(p,out/'evaluation_sources'/f'{i:03d}_{Path(p).name}')
        shutil.copyfile(args.bundle_dir/'episodes.jsonl',out/'reference_episodes.jsonl')
    ids=[eid for w in plan['workers'] for eid in w['episode_ids']]
    if len(plan['workers'])!=4 or len(ids)!=len(set(ids)) or set(ids)!=set(records):
        raise ValueError('Invalid or overlapping episode shards')
    return plan


def committed(directory):
    path=directory/'evaluation.json'
    if not path.exists():return None
    commit=shared.read(path)
    if commit['protocol']!=PROTOCOL or any(shared.sha(directory/name)!=digest for name,digest in commit['sha256'].items()):
        raise ValueError(f'Committed episode altered: {directory}')
    return shared.read(directory/'result.json')


def classify_hook(model, destination):
    from fullvideo_joint_model import classify_prefix
    def hook(kwargs):
        destination.update(classify_prefix(model,kwargs['inputs'])[0])
        return kwargs
    return hook


def evaluate_one(args,record,info,windows,engine,upstream):
    from swift.infer_engine import InferRequest,RequestConfig
    from evaluate import parse_json_answer,inference_heartbeat
    from predict_episode import review_counts,validate_prediction,InvalidPrediction
    import qwen_prompt_builders as prompts
    import qwen_protocol as qwen
    from strict_windows import effective_timeline
    eid=record['episode_raw_id'];directory=args.output_dir/'episodes'/str(eid);directory.mkdir(parents=True,exist_ok=True)
    result=dict(episode_raw_id=eid,protocol=PROTOCOL,classifications={},language=None,count_review={},
        status='running',teacher_history_used=False)
    started=time.monotonic()
    with (directory/'calls.jsonl').open('w') as sink:
        def infer(content,images,kind='count_or_recovery',hook=None):
            inputs=dict(messages=[dict(role='user',content=content)],images=images)
            call=dict(kind=kind,input=inputs,raw='',finish_reason='engine_error');tick=time.monotonic()
            try:
                with inference_heartbeat(f'episode={eid} {kind}'):
                    request=[InferRequest(**copy.deepcopy(inputs))]
                    config=RequestConfig(max_tokens=args.max_new_tokens,temperature=0)
                    # Swift 4.1.3 exposes pre_infer_hook on _infer, not infer.
                    responses=(engine._infer(request,config,pre_infer_hook=hook) if hook
                               else engine.infer(request,request_config=config))
                    choice=responses[0].choices[0]
                call.update(raw=choice.message.content,finish_reason=choice.finish_reason)
            finally:
                call['elapsed_s']=time.monotonic()-tick;sink.write(json.dumps(call,ensure_ascii=False)+'\n');sink.flush()
                shared.write(directory/'result.json',result)
            if call['finish_reason']=='length':raise InvalidPrediction('Generation hit output token limit')
            return validate_prediction(parse_json_answer,call['raw'])
        try:
            requirements=prompts.count_requirements(info['episode']['sop'])
            units,_=effective_timeline(info['events']);indexes=[u['index'] for u in units]
            inp=record['input']
            raw=infer(inp['messages'][0]['content'],inp['images'],'full_episode',classify_hook(engine.model,result['classifications']))
            language=validate_prediction(parse_language,raw,indexes,{r['action_id'] for r in requirements})
            result['language']=language
            labels={k:v['label'] for k,v in result['classifications'].items()}
            result['head_evidence_disagreement']={k:dict(classifier_positive=labels[k]==1,evidence_present=k in language['error_evidence'])
                for k in NAMES if (labels[k]==1)!=(k in language['error_evidence'])}
            locations={r['action_id']:list(r['subtask_indexes']) for r in language['count_locations']}
            def accepted(kind,identity,prediction):
                if kind=='count':result['count_review'][identity]=prediction
                shared.write(directory/'result.json',result)
            reviewed=set()
            if requirements:
                counts=review_counts(requirements,locations,units,windows,info['episode']['sop'],info['videos'],
                    directory/'inputs',infer,upstream,accepted,reviewed=reviewed,protocol=qwen.PROTOCOL,
                    first_pass=count_first_pass(labels,language,indexes))
                result['count_review'].update(counts)
            result.update(status='completed',count_reviewed_action_ids=sorted(reviewed),count_locations=locations)
        except InvalidPrediction as error:
            result.update(status='invalid_model_output',error=str(error))
        except Exception as error:
            result.update(status='infrastructure_error',error=f'{type(error).__name__}: {error}')
            shared.write(directory/'result.json',result)
            raise
    result['elapsed_s']=time.monotonic()-started
    shared.write(directory/'result.json',result)
    shared.write(directory/'evaluation.json',dict(protocol=PROTOCOL,episode_raw_id=eid,
        sha256={name:shared.sha(directory/name) for name in ('result.json','calls.jsonl')}))
    return result


def worker(args,plan,records,groups,catalog):
    import fullvideo_joint_plugin
    from evaluate import load_engine,inference_heartbeat,progress
    from window_inputs import teacher_modules
    ids=plan['workers'][args.worker_index]['episode_ids']
    pending=[eid for eid in ids if committed(args.output_dir/'episodes'/str(eid)) is None]
    if not pending:return
    with inference_heartbeat('Loading v7 final checkpoint with saved classifier'):
        engine=load_engine(shared.MODEL,CHECKPOINT,torch_dtype='bfloat16',max_length=131072,
            template_type='qwen3_5',vision_chunk_patches=16384)
    engine.model.eval()
    upstream=teacher_modules(args.teacher_repo)
    for i,eid in enumerate(pending,1):
        progress(f'worker={args.worker_index} episode={eid} {i}/{len(pending)}')
        result=evaluate_one(args,records[eid],catalog[eid],shared.prepared_windows(groups[eid]),engine,upstream)
        progress(f'episode={eid} status={result["status"]}')


def orchestrate(args,plan):
    import torch
    if torch.cuda.device_count()<4:raise RuntimeError('Four visible GPUs required')
    devices=args.devices.split(',')
    if len(devices)!=4 or len(set(devices))!=4:raise ValueError('Four distinct devices required')
    children=[];handles=[]
    def stop(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM,stop)
    try:
        for w in plan['workers']:
            handle=(args.output_dir/f'v7.worker{w["worker"]}.log').open('a');handles.append(handle)
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'worker','--worker-index',str(w['worker']),
                '--bundle-dir',str(args.bundle_dir),'--output-dir',str(args.output_dir),
                '--teacher-repo',str(args.teacher_repo),'--max-new-tokens',str(args.max_new_tokens)]
            children.append(subprocess.Popen(command,env=shared.worker_env(devices[w['worker']]),stdout=handle,stderr=subprocess.STDOUT))
        while children:
            for child in children[:]:
                code=child.poll()
                if code is None:continue
                if code:raise RuntimeError(f'v7 worker exited {code}; inspect worker logs')
                children.remove(child)
            if children:time.sleep(1)
    finally:
        for child in children:
            if child.poll() is None:child.terminate()
        for child in children:
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        for handle in handles:handle.close()


def metric_report(records,results,ids):
    from compare_quality import summarize
    def decisions(answer):return {(k,'episode'):v for k,v in answer.items()}
    refs=[records[eid]['labels'] for eid in ids]
    preds={i:(dict(answer=results[eid],decisions=decisions(results[eid])) if results[eid]
              else dict(decisions={},finish_reason='not_run_dependency_failure')) for i,eid in enumerate(ids,1)}
    report=summarize(refs,preds,decision_fn=decisions)
    for group,names in [('five_checks',NAMES[:-1]),('six_checks',NAMES)]:
        tp=fp=fn=0
        for name in names:
            for cell in report['metrics'][name]['confusion']:
                truth,pred,n=cell['teacher'],cell['prediction'],cell['count']
                tp+=n*(truth=='1' and pred=='1')
                fp+=n*(truth!='1' and pred=='1')
                fn+=n*(truth=='1' and pred!='1')
        report[group+'_error_micro']=dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 0,
            recall=tp/(tp+fn) if tp+fn else 0,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    return report


def merge(args,plan,records):
    from compare_quality import summarize,decisions
    ids=sorted(records);results={eid:committed(args.output_dir/'episodes'/str(eid)) for eid in ids}
    if any(r is None for r in results.values()):raise ValueError('Incomplete episodes; resume before merge')
    labels={eid:{k:v['label'] for k,v in r['classifications'].items()} for eid,r in results.items()}
    v6results={eid:shared.read(V6_OUTPUT/'episodes'/str(eid)/'result.json') for eid in ids}
    v6labels={eid:aggregate_v6(r) for eid,r in v6results.items()}
    report=dict(protocol=PROTOCOL,checkpoint=str(CHECKPOINT),episode_status=dict(Counter(r['status'] for r in results.values())),
        cohorts={},classification_scoring='Classification remains scoreable if later language/count output fails.',
        disagreement_episodes=sum(bool(r.get('head_evidence_disagreement')) for r in results.values()),
        v6_reference_sources=plan['fingerprint']['v6_results_sha256'])
    for cohort,subset in plan['cohorts'].items():
        report['cohorts'][cohort]=dict(v7=metric_report(records,labels,subset),v6=metric_report(records,v6labels,subset))
    refs=[];preds={};old={}
    for eid in ids:
        # Include original pipeline-produced uncertain results, which need not
        # appear in result.count_review but are committed in evaluation.json.
        old_commit=shared.read(V6_OUTPUT/'episodes'/str(eid)/'evaluation.json')
        v6counts={c['action_id']:c for p in old_commit['predictions'] if p.get('valid')
                  for c in p.get('prediction',{}).get('counts',[])}
        for aid,reference in records[eid]['count_references'].items():
            refs.append({'counts':[reference]});n=len(refs)
            for target,source in [(preds,results[eid]['count_review']),(old,v6counts)]:
                if aid in source:
                    answer={'counts':[source[aid]]};target[n]=dict(answer=answer,decisions=decisions(answer))
    report['count']=dict(reference_count=len(refs),v7=summarize(refs,preds),v6=summarize(refs,old))
    report['count']['v7_reference_actions_reviewed']=sum(aid in results[eid].get('count_reviewed_action_ids',[])
        for eid in ids for aid in records[eid]['count_references'])
    report['count']['v7_reference_actions_without_location']=sum(not results[eid].get('count_locations',{}).get(aid)
        for eid in ids for aid in records[eid]['count_references'])
    report['prediction_distribution']={k:dict(Counter(str(labels[eid].get(k,'INVALID')) for eid in ids)) for k in NAMES}
    shared.write(args.output_dir/'metrics.json',report)
    (args.output_dir/'predictions.jsonl').write_text(''.join(json.dumps(results[eid],ensure_ascii=False)+'\n' for eid in ids))
    entries=[f'<details><summary>Episode {eid}</summary><pre>'+html.escape(json.dumps(dict(reference=records[eid],v7=results[eid],v6_labels=v6labels[eid]),ensure_ascii=False,indent=2))+'</pre></details>' for eid in ids]
    (args.output_dir/'semantic_review.html').write_text('<meta charset="utf-8"><h1>v7 full episode vs v6</h1>'+''.join(entries))
    print(json.dumps(dict(metrics=str(args.output_dir/'metrics.json'),statuses=report['episode_status'])))


def verify_cpu_inputs(args,records):
    """Verify rendered JPEG hashes and actual prompt token prefixes without weights."""
    import torch
    import fullvideo_joint_plugin
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch
    from fullvideo_joint_dataset import verify_rendered_episode
    from qwen_training_length import TrainingTokenCounter
    plans=[m for m in shared.rows(DATASET/'media_plan.jsonl') if m['episode_raw_id'] in records]
    with ThreadPoolExecutor(max_workers=4) as pool:
        image_sizes=list(pool.map(lambda m:verify_rendered_episode(DATASET,m),plans))
    counter=TrainingTokenCounter(shared.MODEL,512)
    class Grids:
        patch_size=counter.image_processor.patch_size
        merge_size=counter.image_processor.merge_size
        def __call__(self,images,**kwargs):return {'image_grid_thw':torch.tensor([counter.grid(p) for p in images])}
    lengths=[]
    with patch.object(counter.processor,'image_processor',Grids()),patch('qwen_vl_utils.fetch_image',lambda x,**kw:x['image']):
        for eid,r in records.items():
            sample=copy.deepcopy(r['input'])
            sample['messages'].append(dict(role='assistant',content=json.dumps(r['text_reference'],ensure_ascii=False,separators=(',',':'))))
            sample['classification_labels']=r['metadata']['classification_labels']
            counter.template.set_mode('train');training=counter.template.encode(sample)
            pos=training['quality_positions']
            counter.template.set_mode('transformers');inference=counter.template.encode(copy.deepcopy(r['input']))
            if training['input_ids'][:pos+1]!=inference['input_ids']:
                raise ValueError(f'Train/inference prefix differs: {eid}')
            if len(inference['input_ids'])+args.max_new_tokens>131072:raise ValueError('Context budget exceeded')
            lengths.append(dict(episode_raw_id=eid,prefix_tokens=len(inference['input_ids']),image_count=len(r['input']['images'])))
    audit=dict(episodes=len(records),images=sum(sum(c.values()) for c in image_sizes),
        jpeg_hashes_verified=True,all_training_prefixes_equal=True,production_weights_loaded=False,gpu_used=False,
        max_prefix_tokens=max(r['prefix_tokens'] for r in lengths),max_new_tokens=args.max_new_tokens,per_episode=lengths)
    shared.write(args.output_dir/'cpu_input_audit.json',audit)
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','describe','preflight','run','resume','worker','merge'))
    parser.add_argument('--bundle-dir',type=Path,default=BUNDLE)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--teacher-repo',type=Path,default=REPO.parent/'glove_sop_nonsense_quality_check')
    parser.add_argument('--devices',default=os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3'))
    parser.add_argument('--max-new-tokens',type=int,default=8192)
    parser.add_argument('--worker-index',type=int,choices=range(4))
    args=parser.parse_args();args.bundle_dir=args.bundle_dir.resolve()
    if args.max_new_tokens<1:parser.error('Positive output token budget required')
    if args.action=='prepare':prepare(args.bundle_dir);return
    _,baseline,_=initialize()
    m,records,groups,catalog=load_bundle(args.bundle_dir)
    if args.action=='describe':
        print(json.dumps(dict(checkpoint=str(CHECKPOINT),checkpoint_ready=True,bundle=str(args.bundle_dir),
            episodes=len(records),reference_rows=480,variant='v7-fullvideo-joint23-final',cohorts=m['cohorts'],max_length=131072)));return
    args.output_dir=(args.output_dir or REPO/('tmp' if args.action=='preflight' else 'output')/JOB/('preflight' if args.action=='preflight' else '')).resolve()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.action!='worker':
        import fcntl
        lock=(args.output_dir/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    elif args.worker_index is None:parser.error('worker index is required')
    plan=make_plan(args,m,records,groups,catalog,baseline)
    if args.action=='preflight':
        audit=verify_cpu_inputs(args,records)
        print(json.dumps(dict(status='CPU preflight passed',episodes=len(records),count_references=224,
            checkpoint=str(CHECKPOINT),shards=[len(w['episode_ids']) for w in plan['workers']],
            max_prefix_tokens=audit['max_prefix_tokens'],images_verified=audit['images'],gpu_inference_run=False)));return
    if args.action=='worker':worker(args,plan,records,groups,catalog);return
    if args.action!='merge':orchestrate(args,plan)
    merge(args,plan,records)

if __name__=='__main__':main()
