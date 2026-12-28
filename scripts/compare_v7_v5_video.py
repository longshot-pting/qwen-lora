"""Compare committed v7/v5-video predictions on frozen validation references (CPU)."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import evaluate_v4_episodes as common
from compare_quality import decisions, summarize
from evaluate import parse_json_answer
from fullvideo_joint_dataset import aggregate_episode
from v7_episode_evaluation import metric_report, NAMES

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    'v5_video': ROOT/'output/ei-songlinze-qwen35-test-20261207-v5-video-rank16-closedloop-retry1',
    'v7': ROOT/'output/ei-songlinze-qwen35-test-20261210-v7-joint23-final-closedloop',
}
BUNDLE = ROOT/'data/fine_label_v7_eval_20261210'
DEST = ROOT/'output/v7_vs_v5_video_20261210'
TITLES = dict(object_error='物体错误', object_visible='物体不可见', wrong_order='步骤顺序错误',
              wrong_execution='执行方式错误（含已开始但未完成）', extra_action='额外动作',
              final_omission='漏步骤', count_action='次数错误（动作级）', count_episode='次数错误（episode 级）')


def verify_commit(root, eid, model, hashes):
    directory = root/'episodes'/str(eid)
    commit = common.read(directory/'evaluation.json')
    expected = (commit['sha256'] if model == 'v7' else
                {'result.json': commit['result_sha256'], 'calls.jsonl': commit['calls_sha256']})
    for name, digest in expected.items():
        path = directory/name
        if common.sha(path) != digest:
            raise ValueError(f'Committed result changed: {path}')
        hashes[str(path)] = digest
    hashes[str(directory/'evaluation.json')] = common.sha(directory/'evaluation.json')
    return common.read(directory/'result.json'), commit


def aggregate_count(values):
    """Keep known failures; missing decisions otherwise remain invalid."""
    return next((v for v in ('fail', None, 'uncertain', 'pass') if v in values), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEST)
    args = parser.parse_args()
    records = {r['episode_raw_id']: r for r in common.rows(BUNDLE/'episodes.jsonl')}
    ids = sorted(records)
    assert len(ids) == 256
    official = {name: common.read(root/'metrics.json') for name, root in RUNS.items()}
    hashes = {}
    for name, root in RUNS.items():
        for file in ('metrics.json', 'episode_plan.json'):
            hashes[str(root/file)] = common.sha(root/file)
    hashes[str(BUNDLE/'episodes.jsonl')] = common.sha(BUNDLE/'episodes.jsonl')
    plan = common.read(RUNS['v5_video']/'episode_plan.json')
    for name, pin in plan['inputs'].items():
        path = RUNS['v5_video']/'inputs'/name
        assert common.sha(path) == pin['sha256'], path
        hashes[str(path)] = pin['sha256']
    for name in ('val.jsonl', 'manifest.jsonl'):
        assert common.sha(RUNS['v5_video']/'inputs'/name) == common.sha(BUNDLE/'v6_inputs'/name)
    groups = common.read_groups(RUNS['v5_video']/'inputs')
    assert set(groups) == set(records)
    labels = {name: {} for name in RUNS}
    counts = {name: {} for name in RUNS}
    statuses = {name: Counter() for name in RUNS}
    failures = []
    partial_main = []
    episode_rows = []
    main_windows = 0
    for eid in ids:
        windows = [r for r in groups[eid] if r['manifest']['kind'] == 'window']
        assert aggregate_episode([(r['manifest'], r['sample']) for r in windows])['episode_labels'] == records[eid]['labels']
        for r in groups[eid]:
            if r['manifest']['kind'] == 'count_review':
                ref = common.count_reference(json.loads(r['sample']['messages'][-1]['content']), r['manifest'])['counts'][0]
                assert ref == records[eid]['count_references'][r['manifest']['action_id']]
        for name, root in RUNS.items():
            result, commit = verify_commit(root, eid, name, hashes)
            statuses[name][result['status']] += 1
            if result['status'] != 'completed':
                failures.append(dict(model=name, episode_raw_id=eid, status=result['status'], error=result.get('error')))
            if name == 'v7':
                labels[name][eid] = {k: v['label'] for k, v in result['classifications'].items()}
                counts[name][eid] = result['count_review']
            else:
                predictions = {p['row']: p for p in commit['predictions']}
                assert set(predictions) == {r['row'] for r in groups[eid]}
                for r in groups[eid]:
                    assert predictions[r['row']]['sample_sha256'] == r['sample_sha256']
                main = [predictions[r['row']] for r in windows]
                # Main-stage labels remain usable when a later count/recovery call fails.
                if all(p.get('valid') and not p.get('pipeline_error') for p in main):
                    for p in main:
                        assert parse_json_answer(p['raw']) == p['prediction']
                    samples = [(r['manifest'], {'messages': [dict(role='assistant', content=json.dumps(p['prediction']))]})
                               for r, p in zip(windows, main, strict=True)]
                    labels[name][eid] = aggregate_episode(samples)['episode_labels']
                    main_windows += len(main)
                    if result['status'] != 'completed': partial_main.append(eid)
                else:
                    labels[name][eid] = {}
                counts[name][eid] = {c['action_id']: c for p in predictions.values() if p.get('valid')
                                     for c in p.get('prediction', {}).get('counts', [])}
        episode_rows.append(dict(episode_raw_id=eid, reference=records[eid]['labels'],
                                 **{name: labels[name][eid] for name in RUNS}))
    cohorts = {'all': ids, **plan['cohorts']}
    assert {k: sorted(v) for k, v in cohorts.items()} == {
        k: sorted(v) for k, v in common.read(RUNS['v7']/'episode_plan.json')['cohorts'].items()}
    reports = {cohort: {name: metric_report(records, labels[name], subset) for name in RUNS}
               for cohort, subset in cohorts.items()}
    for cohort in cohorts:
        assert reports[cohort]['v7'] == official['v7']['cohorts'][cohort]['v7']
    references = []
    predictions = {name: {} for name in RUNS}
    count_rows = []
    ep_count_refs = []
    ep_count_preds = {name: {} for name in RUNS}
    for eid in ids:
        refs = records[eid]['count_references']
        if not refs: continue
        ep_truth = aggregate_count([c['verdict'] for c in refs.values()])
        ep_count_refs.append({'counts': [dict(action_id='episode', observed_count=None, verdict=ep_truth)]})
        for name in RUNS:
            verdict = aggregate_count([counts[name][eid].get(aid, {}).get('verdict') for aid in refs])
            if verdict is not None:
                answer = {'counts': [dict(action_id='episode', observed_count=None, verdict=verdict)]}
                ep_count_preds[name][len(ep_count_refs)] = dict(answer=answer, decisions=decisions(answer))
        for aid, ref in refs.items():
            references.append({'counts': [ref]})
            row = dict(episode_raw_id=eid, action_id=aid, reference=ref)
            for name in RUNS:
                pred = counts[name][eid].get(aid)
                row[name] = pred
                if pred is not None:
                    answer = {'counts': [pred]}
                    predictions[name][len(references)] = dict(answer=answer, decisions=decisions(answer))
            count_rows.append(row)
    assert len(references) == 224
    count_reports = {name: summarize(references, predictions[name]) for name in RUNS}
    episode_count_reports = {name: summarize(ep_count_refs, ep_count_preds[name]) for name in RUNS}
    count_attribution = {}
    for name in RUNS:
        matched, other = [], []
        for eid in ids:
            refs = records[eid]['count_references']
            if not any(r['verdict'] == 'fail' for r in refs.values()): continue
            predicted_fail = {aid for aid in refs if counts[name][eid].get(aid, {}).get('verdict') == 'fail'}
            if not predicted_fail: continue
            destination = matched if any(refs[aid]['verdict'] == 'fail' for aid in predicted_fail) else other
            destination.append(eid)
        count_attribution[name] = dict(episode_tp_with_matching_failed_action=matched,
                                      episode_tp_only_from_other_actions=other)
    assert count_reports['v7'] == official['v7']['count']['v7']
    for key, value in count_reports['v5_video']['metrics'].items():
        assert value == official['v5_video']['generated_quality']['metrics'][key]
    comparisons = []
    for stage, key, group in [('main', k, {n: reports['all'][n]['metrics'][k] for n in RUNS}) for k in NAMES] + [
        ('count', 'count_action', {n: count_reports[n]['metrics']['count.verdict'] for n in RUNS}),
        ('count', 'count_episode', {n: episode_count_reports[n]['metrics']['count.verdict'] for n in RUNS})]:
        row = dict(stage=stage, check=key, n=group['v7']['total'], positive_n=group['v7']['error_positive']['support'])
        assert row['positive_n'] == group['v5_video']['error_positive']['support']
        for name, metric in group.items():
            row[name] = metric['error_positive']
            positive = json.dumps('fail') if stage == 'count' else '1'
            row[name] = {**row[name], **{
                'tp': sum(c['count'] for c in metric['confusion'] if c['teacher'] == positive and c['prediction'] == positive),
                'fp': sum(c['count'] for c in metric['confusion'] if c['teacher'] != positive and c['prediction'] == positive),
                'fn': sum(c['count'] for c in metric['confusion'] if c['teacher'] == positive and c['prediction'] != positive)}}
        row['f1_delta_pp'] = 100*(row['v7']['f1']-row['v5_video']['f1'])
        comparisons.append(row)
    summary = dict(protocol='v7_vs_v5_video_episode_stage_separated_v1', episodes=256, main_windows=main_windows,
        checkpoints={n: m['checkpoint'] for n, m in official.items()}, statuses={n: dict(s) for n, s in statuses.items()},
        failures=failures, main_labels_retained_after_count_failure=partial_main, comparison=comparisons,
        main_reports=reports, count_action_reports=count_reports, count_episode_reports=episode_count_reports,
        count_episode_attribution=count_attribution,
        v7_prediction_distribution=official['v7']['prediction_distribution'],
        v7_head_evidence_disagreement_episodes=official['v7']['disagreement_episodes'],
        v7_count_coverage={k: v for k, v in official['v7']['count'].items() if not isinstance(v, dict)},
        policy='Same frozen teacher targets. Main checks aggregate raw pre-count L2 outputs with 1 > unknown > 0 > NA. Both sides map final unfinished_actions to wrong_execution. Count fail is positive; missing and unknown remain in denominators. Count-only failure does not invalidate successful main-stage predictions.',
        source_sha256=hashes)
    hashes[str(Path(__file__).resolve())] = common.sha(Path(__file__))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    common.write(args.output_dir/'summary.json', summary)
    for file, rows in [('episode_labels.jsonl', episode_rows), ('count_predictions.jsonl', count_rows)]:
        (args.output_dir/file).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
    with (args.output_dir/'comparison.csv').open('w') as sink:
        fields = ['stage', 'check', 'n', 'positive_n'] + [f'{n}_{k}' for n in RUNS for k in ('precision','recall','f1','tp','fp','fn')] + ['f1_delta_pp']
        writer = csv.DictWriter(sink, fieldnames=fields);writer.writeheader()
        for r in comparisons:
            writer.writerow({**{k: r[k] for k in ('stage','check','n','positive_n','f1_delta_pp')},
                             **{f'{n}_{k}': r[n][k] for n in RUNS for k in ('precision','recall','f1','tp','fp','fn')}})
    lines = ['# v7 与 v5-video 验证集评测对照（2026-12-10）', '',
        '相同 256 条冻结验证 episode；参考为 Astra 教师标签，非人工真值。v7 完成 256/256，v5-video 完成 255/256。', '',
        '主阶段按 episode 计分。v5-video 将原始主窗口中的逐 L2 标签按 `1 > unknown > 0 > not_applicable` 聚合；'
        '双方均把 final_omission.unfinished_actions 纳入 wrong_execution。主阶段不读取计数复核后的回填标签。'
        '错误正类为 1；物体可见性一项的 1 表示不可见错误。unknown、NA 和缺失预测均保留在分母。', '',
        'v5-video 的 episode 2172863 在后续计数定位恢复时失败，但两个主窗口均有效，因此保留其主阶段判断；'
        '未执行的计数动作仍计入分母。没有删除失败 episode。', '',
        '以下 P/R/F1 均为百分数，P 为错误检出精确率，R 为召回率；ΔF1 单位为百分点。', '',
        '## 主阶段', '',
        '| 错误项 | 正例数 | v5-video P | R | F1 | v7 P | R | F1 | ΔF1 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def format_row(title, support, a, b):
        return f'| {title} | {support} | '+ ' | '.join(f'{100*x[k]:.2f}' for x in (a,b) for k in ('precision','recall','f1')) + f' | {100*(b["f1"]-a["f1"]):+.2f} |'
    for row in comparisons:
        if row['stage'] == 'main':
            lines.append(format_row(TITLES[row['check']], row['positive_n'], row['v5_video'], row['v7']))
    for group, title in [('five_checks','前五项 micro'),('six_checks','六项 micro（含漏步骤）')]:
        a, b = [reports['all'][n][group+'_error_micro'] for n in RUNS]
        lines.append(format_row(title,a['tp']+a['fn'],a,b))
    lines += ['', '六项真阳性由 58 降至 31，误报由 37 增至 42。顺序错误 F1 下降 33.51 个百分点，'
              '漏步骤下降 25.93，可见性下降 22.41；执行方式错误虽有改善，v7 仍只检出 25 个正例中的 2 个。', '',
              '## 独立计数复核阶段', '',
              '动作级为原评测口径：同一 action_id 的 verdict=fail 才算检出次数错误。224 个参考动作中 50 个次数错误。'
              '另给出聚合到 episode 的补充结果：仅在有计数参考的 137 条 episode 上统计，任一参考动作 fail 即为错误，41 条为正例。'
              '不将没有计数参考的 119 条 episode 当作正常样本补入。', '',
              '| 粒度 | 样本数 | 正例数 | v5-video P | R | F1 | v7 P | R | F1 | ΔF1 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in comparisons:
        if row['stage'] == 'count':
            lines.append(format_row(TITLES[row['check']], row['positive_n'], row['v5_video'],row['v7']).replace(
                f'| {TITLES[row["check"]]} |', f'| {TITLES[row["check"]]} | {row["n"]} |', 1))
    lines += ['', '动作级 v5-video 为 TP/FP/FN=23/35/27，v7 为 22/53/28：v7 的主要变化是误报增多。'
              'v7 的 224 个参考动作有 223 个实际执行了密集复核，仅 1 个未定位；本次总体退步不能主要归因于缺少定位。', '',
              'episode 聚合较宽松：v7 的 28 个 episode 真阳性中，有 8 个只是将同 episode 内另一个参考动作误判 fail，'
              '没有命中真正出错的 action_id；v5-video 为 21 个中的 3 个。因此 episode 级 F1 上升不能替代动作级计数能力的改善。', '',
              '## 输出与复现', '',
              'v7 有 71/256 条 episode（27.73%）存在分类头正类与语言证据有无不一致。主阶段指标使用分类头，'
              '不会用语言证据改写分类。这是联合输出的一致性问题，不能仅凭该统计推断判错原因。', '',
              '本对照同时涉及视频输入表示、全视频与窗口、分类监督等多项变化，不能将指标变化单独归因于分类头。', '',
              '固定 checkpoint：', '', *[f'- {n}: `{m["checkpoint"]}`' for n,m in official.items()], '',
              '复现：`.venv/bin/python scripts/compare_v7_v5_video.py`。'
              '脚本核对冻结输入、全部 episode 提交哈希、主窗口原始输出与接受结果、256 条聚合参考、224 条计数参考，'
              '并逐项复现 v7 官方分类指标及双方官方计数指标。', '',
              '完整混淆矩阵、两个子集和源文件 SHA-256 位于 `summary.json`；表格位于 `comparison.csv`；'
              '逐条聚合标签和计数结果位于 `episode_labels.jsonl`、`count_predictions.jsonl`。', '']
    (args.output_dir/'report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(comparison=comparisons, micro={n: reports['all'][n]['six_checks_error_micro'] for n in RUNS},
                         statuses=summary['statuses'], retained_main=partial_main), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
