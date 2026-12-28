"""Four GPU replicas evaluating the same held-out episodes as previous runs.

Both v3 and baseline use serial episodes and their own model history,
count localization and recovery. Historical references are scoring-only data.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

DEFAULT_DATASET = Path('data/subtask_checks_v2_80s_core4_600episodes_per_action/val.jsonl')
if __name__ == '__main__':
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    selected, _ = bootstrap.parse_known_args()
    archive = selected.dataset.resolve().parent / 'qwen_prompt_sources'
    if archive.is_dir():
        sys.path.insert(0, str(archive))

from build_dataset import DEFAULT_TEACHER_REPO, read_json
from compare_quality import decisions, load_predictions, summarize
from evaluate import inference_heartbeat, load_engine, parse_json_answer, progress
from evaluate_episode_comparison import read_inputs as legacy_inputs, build_catalog, source_paths
from predict_episode import InvalidPrediction, predict_episode, validate_prediction, write_result
from subtask_dataset import check as check_dataset
from strict_windows import effective_timeline, strict_window_plans, merge_parent_labels
from window_inputs import teacher_modules
import qwen_protocol as qwen
import qwen_prompt_builders as prompts
import qwen_recovery

PROTOCOL = 'qwen_v3_episode_closed_loop_v1'
DEFAULT_REFERENCE = Path('data/v3_120s_motion_proxy_600episodes_per_action/val.jsonl')
DEFAULT_PREVIOUS_PLAN = Path('output/ei-songlinze-qwen35-test-20261120-600episodes-closedloop-retry1/episode_plan.json')
DEFAULT_ADAPTER = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261123-600episodes-v3/v0-20261123-125959/checkpoint-351')
DEFAULT_MODEL = '/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B'
DEFAULT_OUTPUT = Path('output/ei-songlinze-qwen35-test-20261124-600episodes-v3-closedloop-retry1')
DEFAULT_BASELINE_OUTPUT = Path('output/ei-songlinze-qwen35-test-20261124-600episodes-v3-baseline-retry1')
ENGINE_SETTINGS = {'torch_dtype':'bfloat16','max_length':65536,'template_type':'qwen3_5',
                   'add_non_thinking_prefix':True}
TRAINING_SETTINGS = {'torch_dtype':'bfloat16','max_length':65536,'template':'qwen3_5',
                     'enable_thinking':False,'add_non_thinking_prefix':True}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_role(args):
    return 'baseline' if getattr(args,'baseline',False) else 'v3'


def configure_model(args):
    if args.baseline and args.adapter is not None:
        raise ValueError('--baseline cannot be combined with --adapter; baseline must load only the base model')
    if not args.baseline and args.adapter is None:
        args.adapter=DEFAULT_ADAPTER
    if args.output_dir is None:
        args.output_dir=DEFAULT_BASELINE_OUTPUT if args.baseline else DEFAULT_OUTPUT
    if args.adapter is not None:
        validate_adapter(args.adapter)


def read_inputs(dataset, manifest):
    lines = dataset.read_text(encoding='utf-8').splitlines(keepends=True)
    entries = [json.loads(s) for s in manifest.read_text(encoding='utf-8').splitlines()]
    records = [m for m in entries if m['split'] == 'val']
    if len(records) != len(lines):
        raise ValueError('Validation manifest/sample lengths differ')
    groups = {}
    for row, (line, meta) in enumerate(zip(lines, records), 1):
        sample = json.loads(line)
        value = json.loads(sample['messages'][-1]['content'])
        if meta['kind'] == 'window':
            if [r['subtask_index'] for r in value['subtask_checks']] != meta['core_l2_indexes']:
                raise ValueError(f'V3 subtask IDs differ at row {row}')
        elif meta['kind'] != 'count_review' or [r['action_id'] for r in value['counts']] != [meta['action_id']]:
            raise ValueError(f'V3 count ID differs at row {row}')
        groups.setdefault(int(meta['episode_raw_id']), []).append({'row': row, 'manifest': meta,
            'sample': sample, 'sample_sha256': hashlib.sha256(line.encode()).hexdigest()})
    train_ids = {int(m['episode_raw_id']) for m in entries if m['split'] == 'train'}
    if train_ids & groups.keys():
        raise ValueError('Train/validation episode overlap')
    return groups


def count_answers(records):
    return {c['action_id']: c for r in records if r['manifest']['kind'] == 'count_review'
            for c in json.loads(r['sample']['messages'][-1]['content'])['counts']}


def validate_alignment(groups, old_groups, catalog, previous):
    ids = set(groups)
    historical = {int(eid) for eid in previous['source_episodes']}
    if ids != set(old_groups) or ids != historical or len(ids) != 108:
        raise ValueError('V3 must use exactly the same 108 held-out episodes as previous evaluations')
    differences = []
    for eid in sorted(ids):
        info = catalog[eid]
        if source_paths(groups[eid]) != source_paths(old_groups[eid]):
            raise ValueError(f'V3/historical source paths differ for {eid}')
        if Path(previous['source_episodes'][str(eid)]['episode_dir']).resolve() != info['episode_dir'].resolve():
            raise ValueError(f'Previous-run source episode differs for {eid}')
        if count_answers(groups[eid]) != count_answers(old_groups[eid]):
            raise ValueError(f'Count reference answers changed for {eid}')
        units, parents = effective_timeline(info['events'])
        windows = []
        for path in sorted((info['episode_dir']/'windows').glob('[0-9][0-9][0-9]/sampling.json')):
            windows.extend(strict_window_plans(read_json(path), info['events'], units, parents))
        rows = sorted((r for r in groups[eid] if r['manifest']['kind'] == 'window'),
                      key=lambda r:r['manifest']['window_index'])
        if len(windows) != len(rows):
            raise ValueError(f'V3 production window count differs from references for {eid}')
        for i, (window, row) in enumerate(zip(windows, rows), 1):
            meta = row['manifest']
            if (meta['window_index'] != i or meta['core_l2_indexes'] != window['core_l2_indexes']
                or any(abs(meta[k] - window[k]) > 1e-6 for k in ('start_s', 'end_s'))
                or meta['core_l2_mapping'] != [units[j-1] for j in window['core_l2_indexes']]):
                raise ValueError(f'V3 production window geometry differs for {eid}/{i}')
            task = row['sample']['messages'][0]['content'].split('Task SOP:\n',1)[1].split('\n\nWindow and judging scope:',1)[0]
            if task != info['episode']['sop']:
                raise ValueError(f'V3 SOP changed for {eid}')
        original = {r['l2_index']: r for item in old_groups[eid] if item['manifest']['kind'] == 'window'
                    for r in json.loads(item['sample']['messages'][-1]['content'])['l2_labels']}
        local_rows = []
        for item in rows:
            value = json.loads(item['sample']['messages'][-1]['content'])
            for row in value['subtask_checks']:
                local_rows.append({'l2_index': row['subtask_index'],
                    'object': {k:row[k]['label'] for k in qwen.CHECKS if qwen.CHECKS[k]=='object'},
                    'sop': {k:row[k]['label'] for k in qwen.CHECKS if qwen.CHECKS[k]=='sop'},
                    'reasons': {'object':{k:None for k in qwen.CHECKS if qwen.CHECKS[k]=='object'},
                                'sop':{k:None for k in qwen.CHECKS if qwen.CHECKS[k]=='sop'}}})
        # Merge labels directly: evidence text is not used for reference alignment.
        priority = {'not_applicable':0, 0:1, 'unknown':2, 1:3}
        for parent in original:
            children = [r for r in local_rows if units[r['l2_index']-1]['original_l2_index'] == parent]
            for kind, dim in qwen.CHECKS.items():
                merged = max((r[dim][kind] for r in children), key=priority.get)
                if merged != original[parent][dim][kind]:
                    differences.append({'episode_raw_id':eid,'original_l2_index':parent,'metric':f'{dim}.{kind}',
                                        'historical_teacher':original[parent][dim][kind],'v3_reference':merged})
        info['units'] = units
    return differences


def validate_adapter(adapter):
    if not (adapter/'adapter_model.safetensors').is_file():
        raise FileNotFoundError(f'Missing LoRA weights: {adapter}')
    contract = next((p/'prompt_contract.json' for p in (adapter,*adapter.parents)
                     if (p/'prompt_contract.json').is_file()), None)
    if contract is None or read_json(contract) != qwen.contract():
        raise ValueError('Checkpoint prompt contract does not match the local Qwen protocol')
    training=read_json(adapter/'args.json')
    mismatch={key:(training.get(key),value) for key,value in TRAINING_SETTINGS.items() if training.get(key)!=value}
    if mismatch:raise ValueError(f'Checkpoint training/runtime settings differ: {mismatch}')


def partition(groups, workers=4):
    loads, shards = [0]*workers, [[] for _ in range(workers)]
    weights = [(sum(len(r['sample']['images'])*512 + len(r['sample']['messages'][-1]['content']) for r in rows),eid)
               for eid,rows in groups.items()]
    for weight,eid in sorted(weights,reverse=True):
        worker = min(range(workers),key=lambda i:loads[i])
        shards[worker].append(eid);loads[worker]+=weight
    return [sorted(ids) for ids in shards]


def request_kind(content):
    if re.search(r'^Review only the execution counts',content,re.M):
        return 'count',re.findall(r'^- (C\d+):',content,re.M)
    if content.startswith('Locate the listed SOP actions'):
        return 'recovery',re.findall(r'^- (C\d+):',content,re.M)
    match=re.search(r'Call (\d+);',content)
    if not match:raise ValueError('Unknown v3 inference request')
    return 'window',int(match[1])


def worker_environment(device):
    # Native inference libraries can change LC_CTYPE after startup. UTF-8 mode
    # keeps third-party/default text I/O independent of that process-wide locale.
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device),PYTHONUNBUFFERED='1',
             PYTHONUTF8='1',PYTHONIOENCODING='utf-8',IMAGE_MAX_TOKEN_NUM='512')
    for key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','NPROC_PER_NODE','NNODES','NODE_RANK','MASTER_ADDR','MASTER_PORT'):
        env.pop(key,None)
    return env


def validate_pinned_plan(args,plan):
    expected={'dataset_sha256':sha(args.dataset),
        'manifest_sha256':sha(args.dataset.with_name('manifest.jsonl')),
        'historical_reference_sha256':sha(args.reference_dataset),
        'historical_reference_manifest_sha256':sha(args.reference_dataset.with_name('manifest.jsonl')),
        'previous_plan_sha256':sha(args.previous_plan),
        'previous_episode_metrics_sha256':sha(args.previous_plan.with_name('episode_metrics.json')),
        'model_role':model_role(args),
        'adapter_sha256':sha(args.adapter/'adapter_model.safetensors') if args.adapter is not None else None,
        'runner_sha256':sha(Path(__file__)),'prompt_contract':qwen.contract(),
        'inference_loader_sha256':sha(Path(__file__).with_name('evaluate.py')),
        'engine_settings':ENGINE_SETTINGS,
        'recovery_contract':qwen_recovery.contract(),
        'max_new_tokens':args.max_new_tokens,'model':args.model}
    mismatches=[key for key,value in expected.items() if plan.get(key)!=value]
    if mismatches:raise ValueError(f'Evaluation inputs changed after planning: {mismatches}')


def evaluate_worker(args,groups,catalog,upstream,ids=None):
    from swift.infer_engine import InferRequest,RequestConfig
    ids = ids if ids is not None else read_json(args.output_dir/f'worker{args.worker_index}.episodes.json')
    if len(set(ids))!=len(ids) or any(type(eid) is not int or eid not in groups for eid in ids):
        raise ValueError('Invalid episode shard')
    if model_role(args)=='baseline' and args.adapter is not None:
        raise ValueError('Baseline worker must not load an adapter')
    prefix=f'{model_role(args)}.worker{args.worker_index}'
    with inference_heartbeat(f'{prefix}: loading checkpoint'):
        engine=load_engine(args.model,args.adapter,**ENGINE_SETTINGS)
    config=RequestConfig(max_tokens=args.max_new_tokens,temperature=0)
    totals=Counter()
    with (args.output_dir/f'{prefix}.jsonl').open('x',encoding='utf-8') as sink, (args.output_dir/f'{prefix}.calls.jsonl').open('x',encoding='utf-8') as calls_sink:
        for ordinal,eid in enumerate(ids,1):
            records,info=groups[eid],catalog[eid]
            episode_out=args.output_dir/'episodes'/str(eid)
            episode_out.mkdir(parents=True,exist_ok=True)
            result_path=episode_out/'result.json'
            by_window={r['manifest']['window_index']:r for r in records if r['manifest']['kind']=='window'}
            by_count={r['manifest']['action_id']:r for r in records if r['manifest']['kind']=='count_review'}
            accepted,calls={},[]
            started=time.monotonic()
            progress(f'{prefix}: episode {eid} ({ordinal}/{len(ids)})')

            def infer(content,images):
                kind,identity=request_kind(content)
                messages=[{'role':'user','content':content}]
                call={'episode_raw_id':eid,'kind':kind,'identity':identity,'input_messages':messages,
                      'input_images':images,'protocol':PROTOCOL,'teacher_history_used':False}
                tick=time.monotonic()
                try:
                    with inference_heartbeat(f'{prefix}: episode={eid} {kind}={identity}'):
                        choice=engine.infer([InferRequest(messages=messages,images=images)],request_config=config)[0].choices[0]
                except Exception as error:
                    call.update(raw='',finish_reason='engine_error',elapsed_s=time.monotonic()-tick,error=str(error))
                    calls.append(call)
                    calls_sink.write(json.dumps(call,ensure_ascii=False)+'\n');calls_sink.flush()
                    raise
                call.update(raw=choice.message.content,finish_reason=choice.finish_reason,elapsed_s=time.monotonic()-tick)
                calls.append(call)
                calls_sink.write(json.dumps(call,ensure_ascii=False)+'\n');calls_sink.flush()
                return validate_prediction(parse_json_answer,call['raw'])

            def on_prediction(kind,identity,prediction):
                item=(by_window if kind=='window' else by_count).get(identity)
                if item is None:return
                matches=[c for c in calls if c['kind']==kind and c['identity']==(identity if kind=='window' else [identity])]
                call=matches[-1] if matches else None
                answer=qwen.to_wire(prediction) if kind=='window' else {'counts':[prediction]}
                accepted[item['row']]={'row':item['row'],'episode_raw_id':eid,'sample_sha256':item['sample_sha256'],
                    'raw':call['raw'] if call else json.dumps(answer,ensure_ascii=False),
                    'prediction':answer,'valid':True,'protocol':PROTOCOL,
                    'finish_reason':call['finish_reason'] if call else 'pipeline_result',
                    'source_kind':'model_generation' if call else 'pipeline_count_result',
                    'input_messages':call['input_messages'] if call else [],'input_images':call['input_images'] if call else []}

            failure=None;fatal=None
            try:
                predict_episode(info['episode_dir'],info['episode'],info['events'],info['videos'],
                    qwen.TEMPLATE.read_text(encoding='utf-8'),result_path,infer,upstream,work_dir=episode_out/'inputs',
                    on_prediction=on_prediction,protocol=qwen.PROTOCOL,window_protocol='strict80',legacy_counts=True)
                if set(accepted)!={r['row'] for r in records}:
                    raise RuntimeError(f'Completed episode {eid} did not cover every reference row')
            except InvalidPrediction as error:
                failure=str(error)
            except Exception as error:
                failure=f'{type(error).__name__}: {error}';fatal=error
            if failure and calls:
                call=calls[-1]
                item=(by_window.get(call['identity']) if call['kind']=='window' else
                      by_count.get(call['identity'][0]) if call['kind']=='count' and len(call['identity'])==1 else None)
                if item is not None and item['row'] not in accepted:
                    accepted[item['row']]={'row':item['row'],'episode_raw_id':eid,'sample_sha256':item['sample_sha256'],
                        'raw':call['raw'],'finish_reason':call['finish_reason'],'valid':False,'pipeline_error':failure,
                        'protocol':PROTOCOL,'input_messages':call['input_messages'],'input_images':call['input_images']}
            result=read_json(result_path) if result_path.exists() else {'episode_raw_id':eid,'windows':[]}
            result.update(status='pipeline_error' if fatal else 'invalid_model_output' if failure else 'completed',
                error=failure,evaluation_protocol=PROTOCOL,teacher_history_used=False,
                validation_rows=[r['row'] for r in records],elapsed_s=time.monotonic()-started)
            write_result(result_path,result)
            for item in sorted(records,key=lambda r:r['row']):
                row=accepted.get(item['row'],{'row':item['row'],'episode_raw_id':eid,'sample_sha256':item['sample_sha256'],
                    'raw':'','finish_reason':'not_run_dependency_failure','valid':False,
                    'pipeline_error':f'Not run after episode failure: {failure}','protocol':PROTOCOL,
                    'input_messages':[],'input_images':[]})
                sink.write(json.dumps(row,ensure_ascii=False)+'\n')
                totals['reference_rows']+=1;totals['pipeline_valid_rows']+=row['valid']
            sink.flush()
            totals['episodes']+=1;totals['completed_episodes']+=failure is None;totals['generation_calls']+=len(calls)
            progress(f'{prefix}: episode {eid} status={result["status"]}, calls={len(calls)}')
            if fatal is not None:raise fatal
    write_result(args.output_dir/f'{prefix}.summary.json',{'protocol':PROTOCOL,'model_role':model_role(args),
        'adapter':str(args.adapter) if args.adapter is not None else None,**totals})


def original_reference(answer):
    value=copy.deepcopy(answer)
    if 'l2_labels' in value:
        for row in value['l2_labels']:
            row['sop'].pop('wrong_count',None)
            row['reasons']['sop'].pop('wrong_count',None)
    return value


def aligned_episode_decisions(result,records,units):
    """Use validated stage-one outputs; incomplete original L2s stay invalid.

    Do not use postprocessed/backfilled labels for stage-one comparisons, and do
    not treat a partially predicted split L2 as a fully evaluated original L2.
    """
    labels=[r for w in result.get('windows',[]) for r in w['prediction']['l2_labels']]
    produced={r['l2_index'] for r in labels}
    by_parent={}
    for unit in units:by_parent.setdefault(unit['original_l2_index'],set()).add(unit['index'])
    complete={parent for parent,children in by_parent.items() if children <= produced}
    selected=[r for r in labels if units[r['l2_index']-1]['original_l2_index'] in complete]
    merged=merge_parent_labels(selected,units) if selected else []
    actual=decisions({'l2_labels':merged,'final_omission':None})
    actual={key:value for key,value in actual.items() if key[0]!='sop.wrong_count'}
    final=next((w['prediction']['final_omission'] for w in reversed(result.get('windows',[]))
                if w['prediction']['final_omission'] is not None),None)
    if final is not None:actual['final_omission','final']=final['label']
    for row in records:
        if row.get('valid') and row.get('prediction') and 'counts' in row['prediction']:
            actual.update(decisions(row['prediction']))
    return actual


def episode_report(results,previous_metrics,role='v3'):
    matrices={};cases=[]
    for reference in previous_metrics['cases']:
        eid=int(reference['episode_raw_id']);result=results[eid]
        completed=result['status']=='completed'
        actual={k:result['prediction'][k]['overall'] if completed else 'INVALID' for k in reference['teacher']}
        cases.append({'episode_raw_id':eid,'teacher':reference['teacher'],role:actual,
                      'status':result['status'],'error':result.get('error')})
        for criterion,truth in reference['teacher'].items():
            matrices.setdefault(criterion,Counter())[truth,actual[criterion]]+=1
    metrics={}
    for criterion,matrix in matrices.items():
        n=sum(matrix.values());tp=matrix['fail','fail']
        positive=sum(v for (t,p),v in matrix.items() if t=='fail')
        predicted=sum(v for (t,p),v in matrix.items() if p=='fail')
        metrics[criterion]={'total':n,'accuracy':sum(v for (t,p),v in matrix.items() if t==p)/n,
            'invalid':sum(v for (t,p),v in matrix.items() if p=='INVALID'),
            'positive_support':positive,'positive_precision':tp/predicted if predicted else None,
            'positive_recall':tp/positive if positive else None,
            'confusion':[{'teacher':t,'prediction':p,'count':v} for (t,p),v in sorted(matrix.items())]}
    return {'reference':'Frozen teacher episode verdicts from the previous closed-loop run; not human ground truth',
            'metrics':metrics,'cases':cases}


def merge_results(args,groups,old_groups,catalog):
    expected={r['row']:r['sample_sha256'] for records in groups.values() for r in records}
    rows={}
    for worker in range(4):
        path=args.output_dir/f'{model_role(args)}.worker{worker}.jsonl'
        for line in path.read_text(encoding='utf-8').splitlines():
            row=json.loads(line);number=row['row']
            if number in rows or expected.get(number)!=row['sample_sha256'] or row.get('protocol')!=PROTOCOL:
                raise ValueError(f'Duplicate/mismatched worker row: {number}')
            rows[number]=row
    if rows.keys()!=expected.keys():raise ValueError('Worker output does not cover all 403 validation rows')
    target=args.output_dir/'predictions.jsonl'
    target.write_text(''.join(json.dumps(rows[i],ensure_ascii=False)+'\n' for i in sorted(rows)),encoding='utf-8')
    # Dataset rows are scored in their original global order, regardless of GPU order.
    ordered=sorted((r for records in groups.values() for r in records),key=lambda r:r['row'])
    native_refs=[json.loads(r['sample']['messages'][-1]['content']) for r in ordered]
    loaded=load_predictions(target,native_refs,[r['sample_sha256'] for r in ordered])
    native=summarize(native_refs,loaded)
    results={eid:read_json(args.output_dir/'episodes'/str(eid)/'result.json') for eid in groups}
    aligned_refs=[];aligned_predictions={};details=[]
    actual_by_episode={eid:aligned_episode_decisions(results[eid],[rows[r['row']] for r in groups[eid]],catalog[eid]['units'])
                       for eid in groups}
    for item in sorted((r for records in old_groups.values() for r in records),key=lambda r:r['row']):
        eid=int(item['manifest']['episode_raw_id'])
        reference=original_reference(json.loads(item['sample']['messages'][-1]['content']))
        expected_decisions=decisions(reference)
        actual={key:actual_by_episode[eid][key] for key in expected_decisions if key in actual_by_episode[eid]}
        number=len(aligned_refs)+1;aligned_refs.append(reference)
        aligned_predictions[number]={'decisions':actual,'finish_reason':'aligned_decisions',
                                     **({'answer':True} if actual.keys()==expected_decisions.keys() else {})}
        details.append({'historical_row':item['row'],'episode_raw_id':eid,
            'historical_sample_sha256':item['sample_sha256'],
            'decisions':[{'metric':key[0],'anchor':key[1],'teacher':truth,
                          'prediction':actual.get(key,'INVALID')} for key,truth in expected_decisions.items()]})
    aligned=summarize(aligned_refs,aligned_predictions)
    previous_metrics=read_json(args.previous_plan.with_name('episode_metrics.json'))
    episodes=episode_report(results,previous_metrics,model_role(args))
    health=Counter(r['status'] for r in results.values())
    report={'protocol':PROTOCOL,'model_role':model_role(args),
        'adapter':str(args.adapter) if args.adapter is not None else None,'prompt_contract':qwen.contract(),
        'teacher_history_used':False,'episodes':len(groups),'episode_status':dict(health),
        'reference_note':'Teacher agreement, not human ground-truth accuracy. All reference decisions remain in denominator.',
        'v3_reference_requests':native,
        'historical_aligned_reference':{'original_l2_count':sum(len(v['events']) for v in catalog.values()),
            'omission_decisions':len(groups),'count_actions':sum(len(count_answers(r)) for r in old_groups.values()),
            'metrics':aligned['metrics'],
            'scope':'Five stage-one checks merged to complete original L2s; final omission and per-action counts. '
                    'Legacy stage-one wrong_count placeholders excluded; no window-exact-rate comparison across window plans.'},
        'episode_reference':episodes}
    write_result(args.output_dir/'metrics.json',report)
    write_result(args.output_dir/'episode_metrics.json',episodes)
    with (args.output_dir/'aligned_decisions.jsonl').open('w',encoding='utf-8') as stream:
        for row in details:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    with (args.output_dir/'metrics.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['reference_scope','metric','n','accuracy','positive_precision','positive_recall','invalid'])
        for scope,metrics in [('v3',native['metrics']),('historical_original_l2',aligned['metrics'])]:
            for metric,value in metrics.items():
                p=value['error_positive'] if 'error_positive' in value else {}
                writer.writerow([scope,metric,value['total'],value['accuracy'],p.get('precision'),p.get('recall'),value['invalid_or_missing']])
        for metric,value in episodes['metrics'].items():
            writer.writerow(['historical_episode',metric,value['total'],value['accuracy'],value['positive_precision'],value['positive_recall'],value['invalid']])
    progress(f'Merged {len(rows)} reference rows for {len(groups)} episodes: {dict(health)}')
    return report


def make_plan(args,groups,old_groups,catalog,differences):
    devices=args.devices.split(',') if args.devices else os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3').split(',')
    if len(devices)!=4 or len(set(devices))!=4 or any(not x.strip() for x in devices):
        raise ValueError('Exactly four distinct GPU devices are required')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if list(args.output_dir.glob('*.worker*.*')) or (args.output_dir/'predictions.jsonl').exists():
        raise ValueError('Existing evaluation outputs found; use --merge-only or a new --output-dir')
    shards=partition(groups)
    plan={'protocol':PROTOCOL,'model':args.model,'model_role':model_role(args),
        'adapter':str(args.adapter.resolve()) if args.adapter is not None else None,
        'adapter_sha256':sha(args.adapter/'adapter_model.safetensors') if args.adapter is not None else None,
        'prompt_contract':qwen.contract(),
        'dataset':str(args.dataset.resolve()),'dataset_sha256':sha(args.dataset),
        'manifest_sha256':sha(args.dataset.with_name('manifest.jsonl')),
        'historical_reference_dataset':str(args.reference_dataset.resolve()),'historical_reference_sha256':sha(args.reference_dataset),
        'historical_reference_manifest_sha256':sha(args.reference_dataset.with_name('manifest.jsonl')),
        'previous_plan':str(args.previous_plan.resolve()),'previous_plan_sha256':sha(args.previous_plan),
        'previous_episode_metrics_sha256':sha(args.previous_plan.with_name('episode_metrics.json')),
        'runner_sha256':sha(Path(__file__)),'episodes':sorted(groups),'episode_count':len(groups),
        'inference_loader_sha256':sha(Path(__file__).with_name('evaluate.py')),
        'engine_settings':ENGINE_SETTINGS,'enable_thinking':False,
        'recovery_contract':qwen_recovery.contract(),
        'v3_reference_rows':sum(map(len,groups.values())),'historical_reference_rows':sum(map(len,old_groups.values())),
        'original_l2_count':sum(len(x['events']) for x in catalog.values()),
        'image_max_token_num':512,'max_new_tokens':args.max_new_tokens,'windows':'core4, shown duration <80s, context 4s each side',
        'teacher_history_used':False,'counts':'One action per request, using model localization/recovery',
        'episode_execution':'serial within each episode; four independent single-GPU replicas across episodes',
        'failure_policy':'Keep validated prefix; abort invalid episode; never substitute teacher history; infrastructure failure stops the run',
        'reference_differences_after_fragment_review':differences,
        'source_episodes':{str(eid):{'episode_dir':str(info['episode_dir']),'data_dir':str(info['data_dir']),
            'sop_sha256':hashlib.sha256(info['episode']['sop'].encode()).hexdigest(),
            'source_metadata_sha256':{name:sha(info['data_dir']/name) for name in ('bench_selected.json','neutral_l2_annotations.json','video_manifest.jsonl')},
            'videos':{k:{'path':str(p),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for k,p in info['videos'].items()}}
            for eid,info in catalog.items()},'workers':[]}
    for worker,ids in enumerate(shards):
        path=args.output_dir/f'worker{worker}.episodes.json'
        write_result(path,ids)
        plan['workers'].append({'worker':worker,'gpu':devices[worker],'episodes':len(ids),'episode_ids':ids,'episode_ids_file':str(path),
                               'reference_rows':sum(len(groups[eid]) for eid in ids)})
    write_result(args.output_dir/'episode_plan.json',plan)
    write_result(args.output_dir/'prompt_contract.json',qwen.contract())
    qwen.snapshot(args.output_dir/'qwen_prompt_sources')
    return plan


def orchestrate(args,groups,old_groups,catalog,differences):
    plan=make_plan(args,groups,old_groups,catalog,differences)
    if args.plan_only:
        progress(f'Plan ready: {args.output_dir / "episode_plan.json"}; no model loaded or job submitted')
        return
    import torch
    if torch.cuda.device_count()<4:raise RuntimeError('Four visible GPUs are required')
    children=[];handles=[]
    def interrupted(signum,frame):raise KeyboardInterrupt(f'Received signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        for worker in plan['workers']:
            handle=(args.output_dir/f'{model_role(args)}.worker{worker["worker"]}.log').open('x',encoding='utf-8');handles.append(handle)
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker-index',str(worker['worker']),
                '--model',args.model,'--dataset',str(args.dataset.resolve()),
                '--reference-dataset',str(args.reference_dataset.resolve()),'--previous-plan',str(args.previous_plan.resolve()),
                '--teacher-repo',str(args.teacher_repo.resolve()),'--output-dir',str(args.output_dir.resolve()),
                '--max-new-tokens',str(args.max_new_tokens)]
            if model_role(args)=='baseline':command.append('--baseline')
            else:command.extend(['--adapter',str(args.adapter.resolve())])
            child=subprocess.Popen(command,env=worker_environment(worker['gpu']),stdout=handle,stderr=subprocess.STDOUT)
            children.append((child,worker));progress(f'Worker {worker["worker"]}: GPU={worker["gpu"]}, {worker["episodes"]} episodes')
        while children:
            for child,worker in list(children):
                code=child.poll()
                if code is None:continue
                if code:
                    log=args.output_dir/f'{model_role(args)}.worker{worker["worker"]}.log'
                    tail='\n'.join(log.read_text(encoding='utf-8',errors='replace').splitlines()[-25:])
                    raise RuntimeError(f'Worker {worker["worker"]} exited {code}; log: {log}\n{tail}')
                children.remove((child,worker))
            if children:time.sleep(1)
    finally:
        for child,_ in children:
            if child.poll() is None:child.terminate()
        for child,_ in children:
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        for handle in handles:handle.close()
    validate_pinned_plan(args,plan)
    merge_results(args,groups,old_groups,catalog)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',default=DEFAULT_MODEL)
    parser.add_argument('--adapter',type=Path,help='LoRA checkpoint; defaults to v3 checkpoint-351 unless --baseline')
    parser.add_argument('--baseline',action='store_true',help='Evaluate the base model without any LoRA adapter, using the same v3 protocol')
    parser.add_argument('--dataset',type=Path,default=DEFAULT_DATASET)
    parser.add_argument('--reference-dataset',type=Path,default=DEFAULT_REFERENCE)
    parser.add_argument('--previous-plan',type=Path,default=DEFAULT_PREVIOUS_PLAN)
    parser.add_argument('--teacher-repo',type=Path,default=DEFAULT_TEACHER_REPO)
    parser.add_argument('--output-dir',type=Path,help='Separate default directories for v3 and baseline')
    parser.add_argument('--max-new-tokens',type=int,default=8192)
    parser.add_argument('--devices',help='Four GPU IDs/UUIDs; defaults to CUDA_VISIBLE_DEVICES or 0,1,2,3')
    execution=parser.add_mutually_exclusive_group()
    execution.add_argument('--plan-only',action='store_true')
    execution.add_argument('--merge-only',action='store_true')
    execution.add_argument('--worker-index',type=int,choices=range(4))
    args=parser.parse_args()
    if args.max_new_tokens<1:parser.error('--max-new-tokens must be positive')
    configure_model(args)
    os.environ['IMAGE_MAX_TOKEN_NUM']='512'
    check_dataset(args.dataset.parent,args.teacher_repo)
    previous=read_json(args.previous_plan)
    if sha(args.reference_dataset)!=previous['dataset_sha256'] or sha(args.reference_dataset.with_name('manifest.jsonl'))!=previous['manifest_sha256']:
        raise ValueError('Historical dataset/manifest hashes differ from the previous evaluation')
    groups=read_inputs(args.dataset,args.dataset.with_name('manifest.jsonl'))
    old_groups=legacy_inputs(args.reference_dataset,args.reference_dataset.with_name('manifest.jsonl'))
    upstream=teacher_modules(args.teacher_repo)
    catalog=build_catalog(old_groups,upstream)
    differences=validate_alignment(groups,old_groups,catalog,previous)
    if set(groups)!={int(r['episode_raw_id']) for r in read_json(args.previous_plan.with_name('episode_metrics.json'))['cases']}:
        raise ValueError('Frozen episode reference IDs differ')
    progress(f'Validated the same {len(groups)} episodes: v3 rows={sum(map(len,groups.values()))}; original L2s={sum(len(x["events"]) for x in catalog.values())}')
    if args.worker_index is not None:
        plan=read_json(args.output_dir/'episode_plan.json')
        validate_pinned_plan(args,plan)
        if read_json(args.output_dir/f'worker{args.worker_index}.episodes.json')!=plan['workers'][args.worker_index]['episode_ids']:
            raise ValueError('Worker episode assignment differs from the pinned plan')
        evaluate_worker(args,groups,catalog,upstream)
    elif args.merge_only:
        validate_pinned_plan(args,read_json(args.output_dir/'episode_plan.json'))
        merge_results(args,groups,old_groups,catalog)
    else:orchestrate(args,groups,old_groups,catalog,differences)


if __name__=='__main__':main()
