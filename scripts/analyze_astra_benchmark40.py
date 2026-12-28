"""Re-score archived Astra subtask-v2 predictions against the Qwen human benchmark."""
from collections import Counter
import argparse
import csv
import json
from pathlib import Path

from benchmark40_metrics import score, verdict, CRITERIA
import prepare_benchmark40 as data

ROOT=data.ROOT
VARIANTS={
    'original':('gpt-6-astra','object_sop_visible_l2_run_subtask_checks_v2',
                'benchmark40_astra_reference_20261210','astra-subtask-v2'),
    'count-revised':('gpt-6.2-astra','object_sop_visible_l2_run_subtask_checks_v2_62astra_count_revised',
                     'benchmark40_astra_count_revised_reference_20261210','astra-subtask-v2-count-revised'),
}
KEYS=dict(target_object_label='target_object_correctness',sop_label='sop_execution_correctness',
          visibility_label='target_visible',end_to_end_label='end_to_end')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=VARIANTS,default='count-revised')
    args=parser.parse_args()
    model,run,output,key=VARIANTS[args.variant]
    SOURCE=data.SOURCE/run
    OUT=ROOT/'output'/output
    truth=data.rows(data.OUTPUT/'ground_truth.jsonl');gold={t['episode_raw_id']:t for t in truth}
    rows=data.rows(SOURCE/'results.jsonl');latest={int(r['episode_raw_id']):r for r in rows}
    assert len(gold)==40 and set(latest)==set(gold)
    archived=data.read(SOURCE/'metrics.json')
    assert archived['model']==model and archived['uncertain_policy']=='exclude'
    predictions={}
    for eid,row in latest.items():
        assert row['status']=='ok' and row['model']==model
        assert row['protocol']=='subtask_checks_v2' and row['pipeline_id']==archived['pipeline_id']
        labels={key:row['prediction'][field]['overall'] for key,field in KEYS.items()}
        assert labels['end_to_end_label']==verdict(labels[k] for k in CRITERIA[:3])
        predictions[eid]=dict(episode_raw_id=eid,status='completed',prediction=labels,
                             model=row['model'],protocol=row['protocol'])
    # Verify the archived exclude-uncertain report before applying the common
    # all-40 scoring policy. Keep uncertain predictions as uncertain throughout.
    for key,field in KEYS.items():
        old=archived['criteria'][field]
        decisions={r['episode_raw_id']:r for r in old['decisions']}
        assert set(decisions)==set(gold)
        counts=Counter()
        for eid,pred in predictions.items():
            target=gold[eid][key];value=pred['prediction'][key]
            assert decisions[eid]['truth']==target and decisions[eid]['prediction']==value
            if value=='uncertain':counts['uncertain']+=1;continue
            counts['tp' if target==value=='fail' else 'fn' if target=='fail' else 'fp' if value=='fail' else 'tn']+=1
        for name in ('tp','fp','fn','tn','uncertain'):assert counts[name]==old['metrics'][name],(key,name)
    report=score(truth,predictions)
    report.update(model=model,protocol='subtask_checks_v2',variant=args.variant,complete=True,committed_episodes=40,
                  checkpoint='API model; no local checkpoint')
    qwen=data.read(ROOT/'output/ei-songlinze-qwen35-test-20261210-v7-bench40-full2fps/comparison.json')['models']
    models={VARIANTS[args.variant][3]:report,**qwen}
    sourcefiles=[SOURCE/'results.jsonl',SOURCE/'metrics.json',SOURCE/'prompt_contract.json',
                 data.OUTPUT/'ground_truth.jsonl',data.OUTPUT/'episodes.jsonl',Path(__file__).resolve()]
    if args.variant=='count-revised':sourcefiles.append(SOURCE/'preparation_report.json')
    summary=dict(reference=f'{model} archived subtask_checks_v2 ({args.variant}), unchanged human 40 episodes',
        variant=args.variant,count_experiment=data.read(SOURCE/'prompt_contract.json').get('experiment'),
        source_dir=str(SOURCE),source_record_count=len(rows),latest_episode_count=len(latest),
        latest_record_selection='Last result per episode, matching original load_latest_results.',
        historical_uncertain_policy='exclude',comparison_uncertain_policy='All 40 retained; uncertain human positives are FN; uncertain negatives are not TN.',
        historical_report_reproduced=True,report=report,model_comparison=models,
        input_differences=dict(astra_main_windows=sum(len(r['windows']) for r in latest.values()),
            astra_max_core_l2=max(len(w['core_l2_indexes']) for r in latest.values() for w in r['windows']),
            astra_max_window_seconds=max(w['end_s']-w['start_s'] for r in latest.values() for w in r['windows']),
            qwen_v5_v6_main_windows=95,qwen_v5_v6_max_core_l2=4,v7_fullvideo_main_requests=40,
            note='Historical system reference: sampling, window planning and count policies are not held identical to Qwen.'),
        teacher_source_models=data.read(ROOT/'data/fine_label_v5_20261202_count_fps421/summary.json')['source_models'],
        source_sha256={str(p):data.sha(p) for p in sourcefiles})
    OUT.mkdir(parents=True,exist_ok=True)
    data.write(OUT/'summary.json',summary);data.write(OUT/'metrics.json',report)
    data.lines(OUT/'episode_predictions.jsonl',[predictions[eid] for eid in sorted(predictions)])
    with (OUT/'comparison.csv').open('w') as sink:
        fields=['model','criterion','error_support','tp','fp','fn','unresolved','precision','recall','f1']
        writer=csv.DictWriter(sink,fieldnames=fields);writer.writeheader()
        for name,result in models.items():
            for key,m in result['metrics'].items():writer.writerow(dict(model=name,criterion=key,**{f:m[f] for f in fields[2:]}))
    print(json.dumps(dict(metrics=report['metrics'],all_three=report['all_three_correct'],input_differences=summary['input_differences']),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
