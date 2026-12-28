"""Episode error detection against human truth, with no teacher/L2 gold labels."""
from collections import Counter

CRITERIA = ('target_object_label', 'sop_label', 'visibility_label', 'end_to_end_label')
CHECKS = ('object_error', 'object_visible', 'wrong_order', 'wrong_execution', 'extra_action')


def verdict(values, complete=True):
    values = list(values)
    if 1 in values or 'fail' in values:
        return 'fail'
    if not complete or not values or 'unknown' in values or 'uncertain' in values:
        return 'uncertain'
    return 'pass'


def aggregate(result, episode, expected_windows):
    """Retain validated positive prefixes; never turn an incomplete run into pass.

    v5 windows contain normalized L2 labels; v6 windows contain window_checks.
    v6 labels are never broadcast to artificial per-L2 labels for scoring.
    """
    windows = result.get('windows', [])
    complete = result.get('status') == 'completed' and len(windows) == expected_windows
    values = {k: [] for k in CHECKS}
    evidence = []
    for w in windows:
        answer = w['prediction']
        if 'window_checks' in answer:
            for k in CHECKS:
                values[k].append(answer['window_checks'][k]['label'])
                if answer['window_checks'][k]['label'] == 1:
                    evidence.append(dict(window_index=w['window_index'], kind=k,
                                         evidence=answer['window_checks'][k]['evidence']))
        else:
            for row in answer['l2_labels']:
                for k in CHECKS:
                    dim = 'object' if k.startswith('object_') else 'sop'
                    label = row[dim][k]
                    values[k].append(label)
                    if label == 1:
                        evidence.append(dict(window_index=w['window_index'], subtask_index=row['l2_index'],
                            kind=k, evidence=row['reasons'][dim][k]))
    omission = next((w['prediction']['final_omission'] for w in reversed(windows)
                     if w['prediction'].get('final_omission') is not None), None)
    sop = [v for k in ('wrong_order', 'wrong_execution', 'extra_action') for v in values[k]]
    sop.append(omission['label'] if omission else 'unknown')
    if omission:
        evidence.append(dict(kind='final_omission', evidence=omission))
        if omission.get('unfinished_actions'):
            sop.append(1)
    counts = {c['action_id']: c for c in result.get('count_review', [])}
    for requirement in episode['count_requirements']:
        c = counts.get(requirement['action_id'])
        sop.append(c['verdict'] if c else 'uncertain')
        if c:
            evidence.append(dict(kind='count', evidence=c))
    prediction = dict(target_object_label=verdict(values['object_error'], complete),
        sop_label=verdict(sop, complete), visibility_label=verdict(values['object_visible'], complete))
    prediction['end_to_end_label'] = verdict(prediction.values(), complete)
    return dict(episode_raw_id=episode['episode_raw_id'], prediction=prediction,
                status=result.get('status', 'missing'), completed_windows=len(windows),
                expected_windows=expected_windows, evidence=evidence, error=result.get('error'))


def score(truth, predictions):
    ids = [t['episode_raw_id'] for t in truth]
    if len(set(ids)) != len(ids) or set(predictions) - set(ids):
        raise ValueError('Duplicate truth IDs or predictions outside the benchmark')
    metrics = {}
    for criterion in CRITERIA:
        matrix = {v: {p: 0 for p in ('fail', 'pass', 'uncertain', 'missing')} for v in ('fail', 'pass')}
        episode_ids = {k: [] for k in ('tp', 'fp', 'fn', 'tn', 'unresolved')}
        for row in truth:
            eid, actual = row['episode_raw_id'], row[criterion]
            predicted = predictions.get(eid, {}).get('prediction', {}).get(criterion, 'missing')
            if actual not in matrix or predicted not in matrix[actual]:
                raise ValueError(f'Invalid truth/prediction at {eid}/{criterion}')
            matrix[actual][predicted] += 1
            if actual == 'fail':
                episode_ids['tp' if predicted == 'fail' else 'fn'].append(eid)
            elif predicted == 'fail':
                episode_ids['fp'].append(eid)
            elif predicted == 'pass':
                episode_ids['tn'].append(eid)
            if predicted in ('uncertain', 'missing'):
                episode_ids['unresolved'].append(eid)
        tp, fp, fn, tn = (len(episode_ids[k]) for k in ('tp', 'fp', 'fn', 'tn'))
        precision = tp/(tp+fp) if tp+fp else 0.
        recall = tp/(tp+fn) if tp+fn else 0.
        metrics[criterion] = dict(total=len(ids), error_support=tp+fn, tp=tp, fp=fp, fn=fn, tn=tn,
            unresolved=len(episode_ids['unresolved']), precision=precision, recall=recall,
            f1=2*precision*recall/(precision+recall) if precision+recall else 0.,
            accuracy=(tp+tn)/len(ids) if ids else 0.,
            coverage=1-len(episode_ids['unresolved'])/len(ids) if ids else 0.,
            confusion_matrix=matrix, episode_ids=episode_ids)
    all_correct = sum(all(predictions.get(t['episode_raw_id'], {}).get('prediction', {}).get(k) == t[k]
                         for k in CRITERIA[:3]) for t in truth)
    return dict(episode_count=len(ids), positive_class='fail',
        scoring_note='Each category is scored independently after episode aggregation. Unknown/missing positives count as misses; all episodes remain in accuracy/recall denominators. No localization or evidence-text correctness is claimed.',
        all_three_correct=all_correct, all_three_accuracy=all_correct/len(ids) if ids else 0.,
        episode_status=dict(Counter(predictions.get(e, {}).get('status', 'missing') for e in ids)),
        metrics=metrics)
