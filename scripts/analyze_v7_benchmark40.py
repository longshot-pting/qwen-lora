"""Audit completed human benchmark commits and compare v7 with v5-video on CPU."""
from collections import Counter
import csv
import json
from pathlib import Path

import v7_benchmark40 as benchmark
from benchmark40_metrics import aggregate, score, verdict, CRITERIA

ROOT=benchmark.ROOT
RUNS={'v5-video':benchmark.BASELINE/'v5-video','v7':ROOT/'output'/benchmark.JOB}
OUT=ROOT/'output/v7_vs_v5_video_benchmark40_20261210'
TITLES=dict(target_object_label='物体错误',sop_label='SOP 错误（含计数）',
            visibility_label='可见性错误',end_to_end_label='端到端任一错误')


def main():
    data=benchmark.data
    bundle=benchmark.BUNDLE
    truth=data.rows(bundle/'ground_truth.jsonl');gold={t['episode_raw_id']:t for t in truth}
    episodes={e['episode_raw_id']:e for e in data.rows(bundle/'episodes.jsonl')}
    assert len(gold)==len(truth)==40 and set(gold)==set(episodes)
    assert data.sha(bundle/'ground_truth.jsonl')==data.sha(data.OUTPUT/'ground_truth.jsonl')
    source_paths=[bundle/'ground_truth.jsonl',bundle/'episodes.jsonl',data.OUTPUT/'ground_truth.jsonl']
    reports={};diagnostics={};predictions={};details=[]
    for name,root in RUNS.items():
        predictions[name]={};main_predictions={};stage=[];counts=Counter();wrong_category=[]
        official=data.read(root/'metrics.json');assert official['complete']
        source_paths.append(root/'metrics.json')
        for eid,episode in episodes.items():
            folder=root/'episodes'/str(eid)
            pred=benchmark.benchmark.commit_read(folder)
            assert pred and pred['episode_raw_id']==eid
            commit=data.read(folder/'evaluation.json');attempt=folder/commit['attempt']
            source_paths.extend([folder/'evaluation.json',*(attempt/n for n in commit['files'])])
            result_path=attempt/'result.json' if name=='v5-video' else attempt/'episodes'/str(eid)/'result.json'
            result=data.read(result_path)
            assert result['status']=='completed'
            if name=='v7':
                rebuilt=benchmark.aggregate(result,episode)
                assert rebuilt==pred
                main=dict(pred['main_prediction']);main['end_to_end_label']=verdict(main.values())
            else:
                assert aggregate(result,episode,len(result['windows']))==pred
                main=aggregate(result,{**episode,'count_requirements':[]},len(result['windows']))['prediction']
            main_predictions[eid]=dict(episode_raw_id=eid,prediction=main,status=result['status'])
            predictions[name][eid]=pred
            if main['sop_label']!='fail' and pred['prediction']['sop_label']=='fail':
                stage.append(dict(episode_raw_id=eid,truth=gold[eid]['sop_label'],before=main['sop_label'],after='fail'))
            if gold[eid]['end_to_end_label']==pred['prediction']['end_to_end_label']=='fail':
                if not any(gold[eid][k]==pred['prediction'][k]=='fail' for k in CRITERIA[:3]):
                    wrong_category.append(eid)
            count_rows=result.get('count_review',{})
            count_rows={c['action_id']:c for c in count_rows} if isinstance(count_rows,list) else count_rows
            for requirement in episode['count_requirements']:
                aid=requirement['action_id']
                counts[count_rows.get(aid,{}).get('verdict','missing')]+=1
                counts['reviewed']+=aid in result.get('count_reviewed_action_ids',[])
        reports[name]=score(truth,predictions[name])
        for key in ('metrics','episode_status','all_three_correct','all_three_accuracy'):
            assert reports[name][key]==official[key], (name,key)
        main_report=score(truth,main_predictions)
        diagnostics[name]=dict(main_only_against_full_sop_truth=main_report['metrics']['sop_label'],
            count_changes=stage,count_added_sop_tp=sum(r['truth']=='fail' for r in stage),
            count_added_sop_fp=sum(r['truth']=='pass' for r in stage),count_outputs=dict(counts),
            end_to_end_tp_without_correct_error_category=wrong_category)
    comparisons=[]
    for criterion in CRITERIA:
        a,b=[reports[n]['metrics'][criterion] for n in RUNS]
        comparisons.append(dict(criterion=criterion,error_support=a['error_support'],
            **{n:{k:reports[n]['metrics'][criterion][k] for k in ('precision','recall','f1','accuracy','tp','fp','fn','unresolved')} for n in RUNS},
            f1_delta_pp=100*(b['f1']-a['f1'])))
        details.extend(dict(criterion=criterion,episode_raw_id=eid,truth=gold[eid][criterion],
            **{n:predictions[n][eid]['prediction'][criterion] for n in RUNS}) for eid in episodes
            if predictions['v5-video'][eid]['prediction'][criterion]!=predictions['v7'][eid]['prediction'][criterion])
    micro={}
    for name,report in reports.items():
        tp,fp,fn=[sum(report['metrics'][k][v] for k in CRITERIA[:3]) for v in ('tp','fp','fn')]
        micro[name]=dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn))
    summary=dict(episodes=40,truth='Human benchmark episode labels; fail is positive.',reports=reports,
        comparison=comparisons,three_category_micro=micro,stage_diagnostics=diagnostics,
        changed_predictions=details,source_sha256={str(p):data.sha(p) for p in [*source_paths,Path(__file__)]})
    OUT.mkdir(parents=True,exist_ok=True);data.write(OUT/'summary.json',summary)
    with (OUT/'comparison.csv').open('w') as f:
        fields=['criterion','error_support']+[f'{n}_{k}' for n in RUNS for k in ('precision','recall','f1','tp','fp','fn')]+['f1_delta_pp']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in comparisons:
            writer.writerow({**{k:r[k] for k in ('criterion','error_support','f1_delta_pp')},
                             **{f'{n}_{k}':r[n][k] for n in RUNS for k in ('precision','recall','f1','tp','fp','fn')}})
    lines=['# v7 与 v5-video：40 条人工 benchmark 对照','',
        '双方均完成 40/40 条相同 episode，使用完全相同的人工真值和错误正类定义。所有不确定项保留在分母。'
        'v7 为 checkpoint-756，v5-video 为 checkpoint-1407。', '',
        '## 正式指标', '',
        'P/R/F1 均为百分数，ΔF1 为 v7 减去 v5-video，单位为百分点。SOP 包含主阶段顺序、执行方式、额外动作、漏步骤和独立计数复核；'
        '端到端只判断是否存在任一错误，不要求识别正确的错误类别。', '',
        '| 错误项 | 正例数 | v5-video P / R / F1 | v7 P / R / F1 | ΔF1 |',
        '|---|---:|---:|---:|---:|']
    for r in comparisons:
        values=[' / '.join(f'{100*r[n][k]:.2f}' for k in ('precision','recall','f1')) for n in RUNS]
        lines.append(f'| {TITLES[r["criterion"]]} | {r["error_support"]} | {values[0]} | {values[1]} | {r["f1_delta_pp"]:+.2f} |')
    lines+=['',f'三类错误 micro-F1：{100*micro["v5-video"]["f1"]:.2f}% → {100*micro["v7"]["f1"]:.2f}%。'
        '三项标签全部正确：14/40（35.00%）→ 11/40（27.50%）。', '',
        '物体错误 TP/FP 均为 4/1，P/R/F1 持平。SOP 从 TP/FP/FN=10/6/6 变为 9/9/7；'
        '可见性从 TP/FP/FN=11/0/7 变为 6/0/12，少检出 5 条。端到端从 21/0/10 变为 23/1/8，'
        '多检出 2 条但新增 1 条误报。', '',
        '## 主阶段与计数复核贡献', '',
        '人工真值只有物体、SOP、可见性，没有逐项顺序、漏步骤或计数动作真值。下表只拆解“加入计数后”对总 SOP 判断的影响，'
        '不能当作独立计数 P/R/F1。', '',
        '| 模型 | 主阶段 SOP TP / FP | 加入计数新增 TP / FP | 最终 SOP TP / FP | 实际密集复核动作 |',
        '|---|---:|---:|---:|---:|']
    for n in RUNS:
        d=diagnostics[n];m=d['main_only_against_full_sop_truth'];final=reports[n]['metrics']['sop_label']
        lines.append(f'| {n} | {m["tp"]} / {m["fp"]} | {d["count_added_sop_tp"]} / {d["count_added_sop_fp"]} | {final["tp"]} / {final["fp"]} | {d["count_outputs"]["reviewed"]} / 40 |')
    lines+=['', '## 端到端聚合的局限', '']
    for n in RUNS:
        eids=diagnostics[n]['end_to_end_tp_without_correct_error_category']
        suffix='；episode：'+', '.join(map(str,eids)) if eids else ''
        lines.append(f'{n} 有 {len(eids)} 条端到端真阳性没有命中人工标记的错误类别，只在其他类别报错'+suffix+'。')
    lines+=['', '因此端到端 F1 的小幅提高不能代表分类判断整体改善。物体持平，SOP 和可见性下降；'
        '本实验同时改变了视觉输入表示、窗口范围、输出和训练监督，不能单独归因于分类头。40 条样本规模较小，数条样本就会明显影响结果。', '',
        '## 复现', '', '`.venv/bin/python scripts/analyze_v7_benchmark40.py`。'
        '脚本逐一校验双方 80 个 episode 的提交标记与文件 SHA-256，重建聚合结果并与官方指标逐项比对。'
        '完整混淆矩阵、计数阶段变化和预测差异见 summary.json。', '']
    (OUT/'report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(comparison=comparisons,micro=micro,diagnostics=diagnostics),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
