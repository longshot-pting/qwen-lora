"""Re-score frozen v5-rank16 and v6 generations at the same window granularity."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics

from aggregate_window_labels import aggregate_answer, CHECKS
from compare_quality import load_predictions, summarize
from evaluate import parse_json_answer
import evaluate_v4_episodes as common
from v6_episode_evaluation import decisions

ROOT=Path(__file__).resolve().parents[1]
V5=ROOT/'output/ei-songlinze-qwen35-test-20261203-2300episodes-v5-rank16-closedloop'
V6=ROOT/'output/ei-songlinze-qwen35-test-20261209-v6-window-rank16-closedloop'
OUT=ROOT/'output/v6_vs_v5_rank16_20261209'


def read_run(root):
    plan=common.read(root/'episode_plan.json')
    for name,pin in plan['inputs'].items():
        if common.sha(root/'inputs'/name)!=pin['sha256']:
            raise ValueError(f'Frozen input changed: {root}/{name}')
    lines=(root/'inputs/val.jsonl').read_text().splitlines(keepends=True)
    samples=[json.loads(line) for line in lines]
    hashes=[hashlib.sha256(line.encode()).hexdigest() for line in lines]
    metas=[m for m in common.rows(root/'inputs/manifest.jsonl') if m['split']=='val']
    if len(samples)!=len(metas): raise ValueError('Manifest length differs')
    refs=[]
    for sample,meta in zip(samples,metas,strict=True):
        value=json.loads(sample['messages'][-1]['content'])
        refs.append(common.count_reference(value,meta) if meta['kind']=='count_review' else value)
    predictions=common.rows(root/'predictions.jsonl')
    byrow={p['row']:p for p in predictions}
    if set(byrow)!=set(range(1,len(samples)+1)) or len(byrow)!=len(predictions):
        raise ValueError('Incomplete or duplicate prediction coverage')
    ids={m['episode_raw_id'] for m in metas};calls=[];statuses=Counter();failures=[]
    commits={}
    for eid in sorted(ids):
        ep=root/'episodes'/str(eid);commit=common.read(ep/'evaluation.json');result=common.read(ep/'result.json')
        if commit['result_sha256']!=common.sha(ep/'result.json') or commit['calls_sha256']!=common.sha(ep/'calls.jsonl'):
            raise ValueError(f'Episode {eid} transaction changed')
        statuses[commit['status']]+=1
        if result.get('error'):failures.append(dict(episode_raw_id=eid,error=result['error']))
        for p in commit['predictions']:
            if p['row'] in commits or byrow[p['row']]!=p:raise ValueError('Committed/merged records differ')
            commits[p['row']]=p
        calls.extend(common.rows(ep/'calls.jsonl'))
    if commits!=byrow:raise ValueError('Uncommitted merged records')
    for i,p in byrow.items():
        if p['sample_sha256']!=hashes[i-1] or p['episode_raw_id']!=metas[i-1]['episode_raw_id']:
            raise ValueError('Prediction/reference alignment differs')
    windows=[c for c in calls if c['kind']=='window']
    return dict(root=root,plan=plan,samples=samples,metas=metas,refs=refs,predictions=byrow,hashes=hashes,
        official=common.read(root/'metrics.json'),runtime=dict(episodes=len(ids),episode_status=dict(statuses),
            failures=failures,calls=dict(Counter(c['kind'] for c in calls)),
            truncated_calls=sum(c.get('finish_reason')=='length' for c in calls),
            window_output_characters_mean=statistics.mean(len(c['raw']) for c in windows),
            window_elapsed_seconds_mean=statistics.mean(c['elapsed_s'] for c in windows)))


def micro(report):
    tp=fp=fn=0;fs=[]
    for kind in CHECKS:
        m=report['metrics']['window.'+kind];fs.append(m['error_positive']['f1'])
        for r in m['confusion']:
            t,p,n=r['teacher'],r['prediction'],r['count']
            if t=='1' and p=='1':tp+=n
            elif p=='1':fp+=n
            elif t=='1':fn+=n
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp),recall=tp/(tp+fn),
                f1=2*tp/(2*tp+fp+fn),mean_positive_f1=statistics.mean(fs))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args();runs={'v5_rank16':read_run(V5),'v6':read_run(V6)}
    old,new=runs.values()
    for name in common.V5_SNAPSHOT_FILES:
        if name!='val.jsonl' and common.sha(V5/'inputs'/name)!=common.sha(V6/'inputs'/name):
            raise ValueError(f'Neutral metadata differs: {name}')
    if old['metas']!=new['metas']:raise ValueError('Window order or boundaries differ')
    for name in ('engine_settings','max_new_tokens','image_max_token_num','vision_chunk_patches','teacher_history_used','count_fps_policy'):
        if old['plan']['fingerprint'][name]!=new['plan']['fingerprint'][name]:raise ValueError(f'Inference policy differs: {name}')
    refs=[]
    for a,b,sa,sb in zip(old['refs'],new['refs'],old['samples'],new['samples'],strict=True):
        aggregated=aggregate_answer(a) if 'subtask_checks' in a else a
        if aggregated!=b or sa['images']!=sb['images']:raise ValueError('Aggregated truth or images differ')
        refs.append(aggregated)
    old_loaded=load_predictions(V5/'predictions.jsonl',old['refs'],old['hashes'])
    if summarize(old['refs'],old_loaded)!=old['official']['generated_quality']:
        raise ValueError('Cannot reproduce the original v5 metrics')
    loaded={};reports={}
    for name,run in runs.items():
        records={}
        for i,p in run['predictions'].items():
            item={k:p[k] for k in ('finish_reason','source_kind') if k in p}
            if p.get('valid') and not p.get('pipeline_error'):
                if name=='v5_rank16':
                    value=old_loaded[i]['answer']
                    if 'subtask_checks' in value:value=aggregate_answer(value)
                else:
                    value=p['prediction']
                    if 'window_checks' in value and parse_json_answer(p['raw'])!=value:
                        raise ValueError('v6 raw and accepted window output differ')
                item.update(answer=value,decisions=decisions(value))
            else:item.update(error=p.get('pipeline_error','invalid'),decisions={})
            records[i]=item
        loaded[name]=records;reports[name]=summarize(refs,records,decision_fn=decisions)
    if reports['v6']!=new['official']['generated_quality']:raise ValueError('Cannot reproduce v6 metrics')
    keys=['window.'+k for k in CHECKS]+['final_omission','count.verdict','count.observed_count']
    comparisons=[]
    for key in keys:
        item=dict(metric=key,support=reports['v6']['metrics'][key]['total'])
        for name in runs:
            metric=reports[name]['metrics'][key]
            item[name]=dict(accuracy=metric['accuracy'],positive=metric.get('error_positive'))
        if item['v6']['positive']:
            item['delta_pp']={k:100*(item['v6']['positive'][k]-item['v5_rank16']['positive'][k]) for k in ('precision','recall','f1')}
        comparisons.append(item)
    cohorts={}
    for cohort,ids in old['plan']['cohorts'].items():
        if ids!=new['plan']['cohorts'][cohort]:raise ValueError('Cohort differs')
        positions=[i for i,m in enumerate(old['metas']) if m['episode_raw_id'] in ids]
        cohorts[cohort]={}
        for name in runs:
            report=summarize([refs[i] for i in positions],{n:loaded[name][i+1] for n,i in enumerate(positions,1)},decision_fn=decisions)
            cohorts[cohort][name]=dict(episodes=len(ids),quality=report,five_checks_micro=micro(report))
    paired={};examples=[];changes=[]
    for kind in CHECKS:
        key=('window.'+kind,'window');tally=Counter()
        for i,(ref,meta) in enumerate(zip(refs,old['metas'],strict=True),1):
            if 'window_checks' not in ref:continue
            truth=decisions(ref)[key];a=loaded['v5_rank16'][i]['decisions'].get(key);b=loaded['v6'][i]['decisions'].get(key)
            if truth==1:
                tag='both_hit' if a==b==1 else 'v6_only_hit' if b==1 else 'v5_only_hit' if a==1 else 'both_missed'
                tally[tag]+=1
                if tag in ('v6_only_hit','v5_only_hit') and sum(e['check']==kind and e['change']==tag for e in examples)<2:
                    examples.append(dict(episode_raw_id=meta['episode_raw_id'],window_index=meta['window_index'],
                        core_l2_indexes=meta['core_l2_indexes'],row=i,check=kind,change=tag,reference=ref['window_checks'][kind],
                        v5_rank16=loaded['v5_rank16'][i]['answer']['window_checks'][kind],v6=loaded['v6'][i]['answer']['window_checks'][kind]))
            if a!=b:changes.append(dict(row=i,episode_raw_id=meta['episode_raw_id'],window_index=meta['window_index'],
                                        check=kind,teacher=truth,v5_rank16=a,v6=b))
        paired[kind]=dict(tally)
    summary=dict(protocol='same_frozen_windows_v6_vs_v5_rank16_v1',episodes=256,windows=664,count_references=224,
        checkpoints={name:run['official']['checkpoint'] for name,run in runs.items()},
        note='Five checks scored per window after aggregating v5 labels with 1 > unknown > 0 > not_applicable. Teacher agreement, not human ground truth. Missing/invalid outputs retained.',
        source_sha256={str(run['root']/file):common.sha(run['root']/file) for run in runs.values()
                       for file in ('episode_plan.json','predictions.jsonl','metrics.json','inputs/val.jsonl')},
        runtime={name:run['runtime'] for name,run in runs.items()},comparison=comparisons,
        quality=reports,five_checks_micro={name:micro(report) for name,report in reports.items()},
        cohorts=cohorts,paired_positive_windows=paired,examples=examples)
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True);common.write(out/'summary.json',summary)
    with (out/'comparison.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['metric','n','positive_n','v5_precision','v6_precision','v5_recall','v6_recall','v5_f1','v6_f1','v5_accuracy','v6_accuracy'])
        for r in comparisons:
            a,b=r['v5_rank16'],r['v6'];pa,pb=a['positive'] or {},b['positive'] or {}
            writer.writerow([r['metric'],r['support'],pb.get('support'),pa.get('precision'),pb.get('precision'),pa.get('recall'),pb.get('recall'),pa.get('f1'),pb.get('f1'),a['accuracy'],b['accuracy']])
    (out/'changed_windows.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in changes))
    print(json.dumps(dict(comparison=comparisons,five_checks_micro=summary['five_checks_micro'],paired=paired,
        cohorts={k:{n:v['five_checks_micro'] for n,v in c.items()} for k,c in cohorts.items()},
        exact_rates={n:r['all_decisions_exact_rate'] for n,r in reports.items()}),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
