"""Export window-level SFT targets without rewriting teacher evidence or history.

This is a dataset migration, not a change to the legacy training/evaluation protocol.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

CHECKS = ('object_error', 'object_visible', 'wrong_order', 'wrong_execution', 'extra_action')
PROTOCOL = 'window_checks_v1'
ROOT = Path(__file__).resolve().parents[1]


def aggregate_label(labels):
    labels = list(labels)
    if not labels or any(not ((type(v) is int and v in (0, 1)) or
                             (isinstance(v, str) and v in ('unknown', 'not_applicable'))) for v in labels):
        raise ValueError('Empty or invalid label sequence')
    return next(v for v in (1, 'unknown', 0, 'not_applicable') if v in labels)


def aggregate_answer(answer, core=None):
    if set(answer) != {'subtask_checks', 'count_locations', 'observed_actions', 'final_omission'}:
        raise ValueError('Unexpected source window target')
    rows = answer['subtask_checks']
    indexes = [row['subtask_index'] for row in rows]
    if (not indexes or any(type(i) is not int or i < 1 for i in indexes)
            or len(set(indexes)) != len(indexes) or (core is not None and indexes != core)):
        raise ValueError('Source subtasks differ from core or contain duplicate/invalid indexes')
    checks = {}
    for row in rows:
        if set(row) != {'subtask_index', *CHECKS}:
            raise ValueError('Unexpected source subtask fields')
    for kind in CHECKS:
        label = aggregate_label(row[kind]['label'] for row in rows)
        check = {'label': label}
        evidence = []
        for row in rows:
            original = row[kind]
            positive = original['label'] == 1
            if set(original) != ({'label', 'evidence'} if positive else {'label'}):
                raise ValueError('Only positive source checks may contain evidence')
            if positive:
                if not isinstance(original['evidence'], list) or not original['evidence']:
                    raise ValueError('Positive check without evidence')
                for entry in original['evidence']:
                    if set(entry) != {'expected', 'observed'} or any(
                            not isinstance(v, str) or not v.strip() for v in entry.values()):
                        raise ValueError('Invalid source evidence')
                    evidence.append({'subtask_index': row['subtask_index'], **copy.deepcopy(entry)})
        if label == 1:
            check['evidence'] = evidence
        checks[kind] = check
    return {'window_checks': checks, **{k: copy.deepcopy(answer[k]) for k in
            ('count_locations', 'observed_actions', 'final_omission')}}


def prompt_replacements(template):
    """Replace exact instruction blocks; fail on prompt drift rather than append conflicting rules."""
    paragraphs = template.split('\n\n')
    def block(prefix):
        matches = [p for p in paragraphs if p.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one template paragraph: {prefix}')
        return matches[0]
    replacements = [
        ('Protocol: subtask_checks_v2', f'Protocol: {PROTOCOL}'),
        ('Judge each `JUDGE` subtask once.',
         'Return one set of five checks for the union of the `JUDGE` core subtasks in this window. '
         'Use subtask indexes to locate positive evidence; do not output a check row for every subtask.'),
        (block('For `wrong_order`,'),
         'For `wrong_order`, compare actual actions with the SOP and earlier action history. '
         'Set the window label to 1 if any core action participates in an inverted SOP pair. '
         'Attach evidence to each affected core subtask using subtask_index. If the SOP requires A before B, '
         'evidence at B explains that B starts before A has been observed; evidence at a later A explains '
         'that B has already occurred. Ground each entry in progress observed up to its subtask; '
         'do not justify an earlier judgment using future observations. State the required order in expected '
         'and the observed progress in observed. An action spanning several core subtasks can have evidence '
         'at each of them. A prior order error alone does not make an unrelated current window positive.'),
        (block('For every judged subtask return'),
         'Return window_checks with exactly five independent checks: object_error, object_visible, '
         'wrong_order, wrong_execution, and extra_action. Each check contains label: JSON number 0 or 1, '
         'or string unknown or not_applicable. Consider only JUDGE core subtasks. Use 1 if any core subtask '
         'has a supported failure; otherwise unknown if any potentially applicable core judgment remains '
         'uncertain; otherwise 0 if at least one core subtask is applicable and all applicable judgments '
         'are normal; otherwise not_applicable if all core subtasks lack an applicable opportunity. '
         'Priority is 1 > unknown > 0 > not_applicable. For object_visible, 1 also means failure. '
         'Do not turn missing observations into normal labels.'),
        (block('Only a check with `label=1`'),
         'Only a window check with label=1 includes evidence, a nonempty list of objects with exactly '
         'subtask_index, expected, and observed. subtask_index must identify the JUDGE core subtask '
         'supporting that evidence. expected states the applicable requirement; observed describes the '
         'actual mismatch. Preserve distinct failures and their locations as separate entries, including '
         'entries at different subtasks. Earlier history and adjacent context may clarify evidence but '
         'cannot anchor a new current-window failure. Non-positive checks contain only label. '
         'Do not output per-subtask check rows, additional error events, or evidence-time fields.'),
        ('The program backfills `wrong_execution=1`, and its evidence on that earlier subtask. '
         'For unfinished actions in the current final core, set `wrong_execution=1` directly on the subtask row instead.',
         'These entries identify execution failures belonging to earlier windows for episode-level aggregation; '
         'do not assign them to the current core. For unfinished actions in the current final core, '
         'set window_checks.wrong_execution.label=1 and attach evidence with its core subtask_index.'),
        (block('Return only JSON with exactly these keys.'),
         'Return only JSON with exactly window_checks, count_locations, observed_actions, and final_omission. '
         'window_checks is one object with all five checks for the current core. '
         'Use actual JUDGE subtask indexes for evidence, count locations, and observed actions.'),
        ('"subtask_checks": [{"subtask_index": 1,', '"window_checks": {'),
        ('"wrong_order": {"label": 1, "evidence": [{"expected":',
         '"wrong_order": {"label": 1, "evidence": [{"subtask_index": 1, "expected":'),
        ('"extra_action": {"label": "not_applicable"}}],',
         '"extra_action": {"label": "not_applicable"}},'),
    ]
    return replacements


def migrate_prompt(prompt, replacements):
    for old, new in replacements:
        if prompt.count(old) != 1:
            raise ValueError(f'Prompt drift: expected one occurrence of {old[:90]!r}')
        prompt = prompt.replace(old, new)
    if 'subtask_checks' in prompt:
        raise ValueError('Old output schema remains in prompt')
    return prompt


def convert_sample(sample, replacements, meta=None):
    if [m['role'] for m in sample['messages']] != ['user', 'assistant']:
        raise ValueError('Expected a user/assistant SFT pair')
    answer = json.loads(sample['messages'][-1]['content'])
    if 'counts' in answer:
        if meta is not None and meta['kind'] != 'count_review':
            raise ValueError('Count target/manifest mismatch')
        return copy.deepcopy(sample)
    if meta is not None and meta['kind'] != 'window':
        raise ValueError('Window target/manifest mismatch')
    result = copy.deepcopy(sample)
    result['messages'][0]['content'] = migrate_prompt(sample['messages'][0]['content'], replacements)
    result['messages'][-1]['content'] = json.dumps(aggregate_answer(answer,
        meta['core_l2_indexes'] if meta else None), ensure_ascii=False, separators=(',', ':'))
    return result


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def export(source, output):
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    template = (source / 'prompt_template.txt').read_text()
    replacements = prompt_replacements(template)
    new_template = migrate_prompt(template, replacements)
    manifest = [json.loads(s) for s in (source / 'manifest.jsonl').open()]
    groups = {split: [r for r in manifest if r['split'] == split] for split in ('train', 'val')}
    ids = {split: {r['episode_raw_id'] for r in rows} for split, rows in groups.items()}
    if ids['train'] & ids['val']:
        raise ValueError('Episode split leakage')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.window_labels_', dir=output.parent) as scratch:
        stage = Path(scratch) / 'dataset'
        stage.mkdir()
        counts, distribution, preserved = {}, {}, Counter()
        before, after = 0, 0
        for filename in ('train.jsonl', 'val.jsonl', 'train_4gpu.jsonl'):
            split = filename.split('.')[0]
            metadata = groups.get(split)
            n = 0
            with (source / filename).open() as src, (stage / filename).open('w') as dst:
                for n, line in enumerate(src, 1):
                    sample = json.loads(line)
                    meta = metadata[n-1] if metadata is not None else None
                    converted = convert_sample(sample, replacements, meta)
                    # Counts remain byte-for-byte identical, including the serialized training row.
                    is_window = 'subtask_checks' in json.loads(sample['messages'][-1]['content'])
                    dst.write(json.dumps(converted, ensure_ascii=False, separators=(',', ':')) + '\n'
                              if is_window else line)
                    if metadata is not None:
                        if converted.get('images') != sample.get('images'):
                            raise AssertionError('Media changed')
                        if is_window:
                            old = json.loads(sample['messages'][-1]['content'])
                            new = json.loads(converted['messages'][-1]['content'])
                            before += len(sample['messages'][-1]['content'])
                            after += len(converted['messages'][-1]['content'])
                            for key in ('observed_actions', 'count_locations', 'final_omission'):
                                assert old[key] == new[key], key
                            for key in CHECKS:
                                expected = [(r['subtask_index'], e['expected'], e['observed'])
                                    for r in old['subtask_checks'] for e in r[key].get('evidence', [])]
                                actual = [(e['subtask_index'], e['expected'], e['observed'])
                                    for e in new['window_checks'][key].get('evidence', [])]
                                assert actual == expected, 'Evidence changed'
                                preserved[split] += len(actual)
                                distribution.setdefault(split, {}).setdefault(key, Counter())[str(new['window_checks'][key]['label'])] += 1
            if metadata is not None and n != len(metadata):
                raise ValueError('Manifest/sample count mismatch')
            counts[split] = n
        for split, filename in [('train', 'train_episode_ids.json'), ('val', 'val_episode_ids.json')]:
            if set(json.loads((source / filename).read_text())) != ids[split]:
                raise ValueError('Episode ID file differs from manifest')
        for name in ('train_episode_ids.json', 'val_episode_ids.json', 'val_cross_version_episode_ids.json'):
            (stage / name).write_bytes((source / name).read_bytes())
        with (stage / 'manifest.jsonl').open('w') as dst:
            for meta in manifest:
                row = {**meta, 'source_protocol': meta['protocol'],
                       'protocol': PROTOCOL if meta['kind'] == 'window' else meta['protocol'],
                       'window_labels_aggregated': meta['kind'] == 'window', 'evidence_rewritten': False}
                dst.write(json.dumps(row, ensure_ascii=False) + '\n')
        (stage / 'prompt_template.txt').write_text(new_template)
        source_files = ('train.jsonl', 'val.jsonl', 'train_4gpu.jsonl', 'manifest.jsonl', 'prompt_template.txt')
        summary = dict(protocol=PROTOCOL, source_dataset=str(source),
            source_sha256={name: sha(source / name) for name in source_files},
            exporter_sha256=sha(Path(__file__)), training_episodes=len(ids['train']), validation_episodes=len(ids['val']),
            counts=counts, window_label_distribution=distribution, evidence_entries_preserved=dict(preserved),
            window_target_characters=dict(before=before, after=after),
            labels_rejudged=False, evidence_rewritten=False, teacher_calls=0,
            aggregation_priority=[1, 'unknown', 0, 'not_applicable'],
            dataset_sha256={name: sha(stage / name) for name in source_files},
            notes=['Count-review rows, media paths, teacher history, observed_actions, count_locations and final_omission are preserved.',
                   'Evidence text and entry order are preserved; each entry gains its source subtask_index.',
                   'This dataset requires window_checks_v1 training/evaluation integration; legacy subtask protocol validators are incompatible.',
                   'Historical unfinished_actions require episode-level execution-error reconciliation; they are not relabeled into the final core.'])
        (stage / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        stage.rename(output)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'data/fine_label_v5_20261202_count_fps421')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/fine_label_v5_window_checks_v1')
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output), ensure_ascii=False, indent=2))
