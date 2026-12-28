"""v6 window outputs; per-L2 evidence is used only to screen count locations."""
from __future__ import annotations
import copy
from pathlib import Path

PROTOCOL = 'window_checks_v1'
TEMPLATE = Path(__file__).parent / 'prompts/qwen_window_checks_v1.md'
CHECKS = ('object_error', 'object_visible', 'wrong_order', 'wrong_execution', 'extra_action')


def count_context(value, core, *validation_args):
    """Validate shared metadata through v5. Never broadcast a window label to L2s.

    Unknown placeholders are internal to the count API; only positive evidence
    anchors identify wrong-object L2s. These placeholders are never scored/exported.
    """
    import qwen_protocol as shared
    if not isinstance(value, dict) or set(value) != {'window_checks', 'count_locations', 'observed_actions', 'final_omission'}:
        raise ValueError('Expected window_checks/count_locations/observed_actions/final_omission only')
    checks = value['window_checks']
    if not isinstance(checks, dict) or set(checks) != set(CHECKS):
        raise ValueError('Expected exactly five window checks')
    by_index = {i: {'subtask_index': i, **{k: {'label': 'unknown'} for k in CHECKS}} for i in core}
    for kind, check in checks.items():
        if not isinstance(check, dict):
            raise ValueError('Window checks must be objects')
        label = check.get('label')
        if not ((type(label) is int and label in (0, 1)) or
                (isinstance(label, str) and label in ('unknown', 'not_applicable'))):
            raise ValueError('Invalid window label')
        if set(check) != ({'label', 'evidence'} if label == 1 else {'label'}):
            raise ValueError('Only positive window checks contain evidence')
        if label != 1:
            continue
        evidence = check['evidence']
        if not isinstance(evidence, list) or not 1 <= len(evidence) <= 16 * len(core):
            raise ValueError('Positive windows require nonempty evidence')
        seen = set()
        for item in evidence:
            if not isinstance(item, dict) or set(item) != {'subtask_index', 'expected', 'observed'}:
                raise ValueError('Evidence requires subtask_index/expected/observed')
            index = item['subtask_index']
            if type(index) is not int or index not in by_index:
                raise ValueError('Evidence must refer to a JUDGE core subtask')
            if any(not isinstance(item[k], str) or not item[k].strip() or len(item[k]) > 2000
                   for k in ('expected', 'observed')):
                raise ValueError('Invalid evidence text')
            signature = (index, item['expected'], item['observed'])
            if signature in seen:
                raise ValueError('Duplicate evidence at the same subtask')
            seen.add(signature)
            target = by_index[index][kind]
            target['label'] = 1
            target.setdefault('evidence', []).append({k: item[k] for k in ('expected', 'observed')})
    wire = {k: copy.deepcopy(value[k]) for k in ('count_locations', 'observed_actions', 'final_omission')}
    wire['subtask_checks'] = list(by_index.values())
    return shared.parse_window(wire, core, *validation_args)


def parse_window(value, core, *args):
    count_context(value, core, *args)
    return copy.deepcopy(value)


def to_wire(value):
    return copy.deepcopy(value)


def predict_episode(episode_dir, episode, events, videos, template, output, infer, upstream,
                    *, work_dir=None, on_prediction=None, protocol=None, window_protocol='strict80',
                    prepared_inputs=None):
    import evaluate_v4_episodes as evaluation
    import qwen_protocol as shared
    import qwen_prompt_builders as prompts
    from strict_windows import effective_timeline
    from predict_episode import review_counts, validate_prediction
    if protocol != PROTOCOL or window_protocol != 'strict80' or prepared_inputs is None:
        raise ValueError('v6 evaluation requires frozen strict80 inputs')
    units, _ = effective_timeline(events)
    requirements = prompts.count_requirements(episode['sop'])
    count_ids = {r['action_id'] for r in requirements}
    inputs = list(prepared_inputs)
    result = dict(episode_raw_id=int(episode['episode_raw_id']), protocol=PROTOCOL, windows=[])
    history, contexts = [], []
    for window, parts, images in inputs:
        index, core = window['index'], window['core_l2_indexes']
        prompt = shared.bind_handoff(parts[0]['text'], history)
        parameters = (window['start_s'], window['end_s'], index == len(inputs), count_ids,
                      window['core_start_s'], window['core_end_s'],
                      {i: (units[i-1]['start_s'], units[i-1]['end_s']) for i in core})
        wire = validate_prediction(parse_window, infer(prompt, images), core, *parameters)
        internal = count_context(wire, core, *parameters)
        history.extend({'window_index': index, **a} for a in internal['observed_actions'])
        contexts.append(dict(window_index=index, prediction=internal))
        result['windows'].append(dict(window_index=index, core_l2_indexes=core,
            start_s=window['start_s'], end_s=window['end_s'], prediction=wire))
        evaluation.write(output, result)
        if on_prediction:
            on_prediction('window', index, wire)
    labels, errors, locations = prompts.aggregate_windows(contexts, requirements)
    omission = contexts[-1]['prediction']['final_omission']
    reviewed = set()
    counts = review_counts(requirements, locations, units, inputs, episode['sop'], videos,
        Path(work_dir), infer, upstream, on_prediction, reviewed=reviewed, protocol=shared.PROTOCOL,
        first_pass=(labels, errors, omission, history)) if requirements else {}
    from aggregate_window_labels import aggregate_label
    result.update(aggregated_window_labels={k: aggregate_label(w['prediction']['window_checks'][k]['label']
                                                 for w in result['windows']) for k in CHECKS},
        count_locations=shared.rename([dict(action_id=k, l2_indexes=v) for k, v in locations.items()]),
        observed_actions=shared.action_handoff(history), count_review=list(counts.values()),
        count_reviewed_action_ids=sorted(reviewed), final_omission=shared.rename(omission),
        count_review_revision=prompts.COUNT_REVIEW_REVISION)
    evaluation.write(output, result)
