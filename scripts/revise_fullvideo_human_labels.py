"""Replace only resolvable episode-level unknown targets with frozen human QC.

Human SOP pass resolves unknown SOP subchecks to zero. SOP fail alone cannot
identify an error subtype, so those targets remain unknown with an audit record.
No L2 targets, known episode labels, language targets, media or count rows change.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter, defaultdict
from pathlib import Path
import shutil

from fullvideo_joint_dataset import check, read, rows, sha, write, write_rows

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'data/fine_label_v7_fullvideo_joint_20261210_na0'
DATASET = ROOT / 'data/fine_label_v7_fullvideo_joint_20261210_na0_human'
HUMAN_LABELS = ROOT / 'data/fine_label_v5_20261202_count_fps421/bench_selected.json'
SOP_CHECKS = ('wrong_order', 'wrong_execution', 'extra_action', 'final_omission')
HUMAN_FIELDS = dict(object_error='target_object_label', object_visible='visibility_label',
                    **{name: 'sop_label' for name in SOP_CHECKS})
SAMPLE_FILES = {'episode_train.jsonl', 'episode_val.jsonl', 'train.jsonl', 'val.jsonl',
                'train_4gpu.jsonl', 'memory_probe_4gpu.jsonl'}
METADATA_FILES = {'manifest.jsonl', 'training_manifest.jsonl', 'target_provenance.jsonl'}


def resolve(labels, human):
    """Return revised labels, explicit overrides and unresolved subtype records."""
    revised, overrides, unresolved = dict(labels), [], []
    for name, label in labels.items():
        if label != 'unknown':
            continue
        field = HUMAN_FIELDS[name]
        value = human[field]
        if value not in ('pass', 'fail'):
            raise ValueError(f'Invalid human label {field}: {value!r}')
        record = dict(check=name, old_label=label, human_field=field, human_value=value)
        if name in SOP_CHECKS and value == 'fail':
            unresolved.append(dict(record, reason='Human SOP fail does not identify this error subtype'))
        else:
            revised[name] = int(value == 'fail')
            overrides.append(dict(record, new_label=revised[name]))
    return revised, overrides, unresolved


def revise(parent=PARENT, dataset=DATASET, human_labels=HUMAN_LABELS):
    parent, dataset, human_labels = map(lambda p: Path(p).resolve(), (parent, dataset, human_labels))
    parent_report = check(parent)
    summary = read(parent / 'summary.json')
    if dataset.exists():
        raise FileExistsError('Use an independent dataset directory; never overwrite frozen data')
    if summary.get('human_label_revision'):
        raise ValueError('Parent already contains a human-label revision; choose a reviewed new policy')
    humans = {}
    for human in read(human_labels):
        eid = human['episode_raw_id']
        if eid in humans:
            raise ValueError(f'Duplicate human episode: {eid}')
        if any(human[field] not in ('pass', 'fail') for field in set(HUMAN_FIELDS.values())):
            raise ValueError(f'Incomplete/nonbinary human QC: {eid}')
        humans[eid] = human
    metas = rows(parent / 'manifest.jsonl')
    groups = summary['classification_schema']['groups']
    revised_by_id, overrides, unresolved = {}, [], []
    distributions, missing_evidence = defaultdict(Counter), []
    provenance = {r['episode_raw_id']: r for r in rows(parent / 'target_provenance.jsonl')}
    for meta in metas:
        eid = meta['episode_raw_id']
        if eid not in humans:
            raise ValueError(f'Missing human episode {eid}')
        labels, changes, pending = resolve(meta['episode_labels'], humans[eid])
        codes = [g['states'].index(labels[g['name']]) for g in groups]
        revised_by_id[eid] = dict(episode_labels=labels, classification_labels=codes)
        base = dict(episode_raw_id=eid, split=meta['split'])
        overrides.extend(dict(base, **r) for r in changes)
        unresolved.extend(dict(base, **r) for r in pending)
        for change in changes:
            if change['new_label'] == 1 and not provenance[eid]['text_target']['error_evidence'].get(change['check']):
                missing_evidence.append(dict(base, check=change['check'],
                    reason='Human episode anomaly label has no local expected/observed annotation'))
        for name, value in labels.items():
            distributions[meta['split'] + '.' + name][str(value)] += 1
    # Resolve every target before writing any revision artifacts.
    dataset.mkdir(parents=True)
    file_changes = {}
    for name in summary['plan_sha256']:
        if name not in SAMPLE_FILES | METADATA_FILES:
            shutil.copy2(parent / name, dataset / name)
            continue
        values = rows(parent / name)
        changed_rows = changed_values = 0
        if name in METADATA_FILES:
            for value in values:
                if value.get('kind') == 'count_review' or all(v == -100 for v in value['classification_labels']):
                    continue
                new = revised_by_id[value['episode_raw_id']]
                before = value['classification_labels']
                n = sum(a != b for a, b in zip(before, new['classification_labels'], strict=True))
                value['classification_labels'] = new['classification_labels']
                value['episode_labels'] = new['episode_labels']
                changed_rows += bool(n)
                changed_values += n
        else:
            split = 'val' if name in ('episode_val.jsonl', 'val.jsonl') else 'train'
            full = [m for m in metas if m['split'] == split]
            targets = [revised_by_id[m['episode_raw_id']]['classification_labels'] for m in full]
            old_targets = [m['classification_labels'] for m in full]
            if name == 'memory_probe_4gpu.jsonl':
                eid = summary['longest_training_episode']
                targets = [revised_by_id[eid]['classification_labels']] * len(values)
                old_targets = [next(m['classification_labels'] for m in full if m['episode_raw_id'] == eid)] * len(values)
            elif name == 'train_4gpu.jsonl':
                # Canonical full-episode rows precede original count-review rows.
                tail = [[-100] * len(groups)] * summary['count_rows']['train']
                targets = targets + tail
                old_targets = old_targets + tail
                targets += targets[:(-len(targets)) % 4]
                old_targets += old_targets[:(-len(old_targets)) % 4]
            elif not name.startswith('episode_'):
                tail = [[-100] * len(groups)] * summary['count_rows'][split]
                targets += tail
                old_targets += tail
            for value, old, target in zip(values, old_targets, targets, strict=True):
                if value['classification_labels'] != old:
                    raise ValueError(f'Unexpected parent row order/target in {name}')
                n = sum(a != b for a, b in zip(old, target, strict=True))
                value['classification_labels'] = target
                changed_rows += bool(n)
                changed_values += n
        write_rows(dataset / name, values)
        file_changes[name] = dict(changed_rows=changed_rows, changed_label_values=changed_values)
    (dataset / 'episodes').symlink_to(parent / 'episodes', target_is_directory=True)
    shutil.copy2(human_labels, dataset / 'human_episode_labels.json')
    write_rows(dataset / 'human_unknown_overrides.jsonl', overrides)
    write_rows(dataset / 'human_unknown_unresolved.jsonl', unresolved)
    revision = dict(parent_dataset=str(parent), parent_summary_sha256=sha(parent / 'summary.json'),
        human_source=str(human_labels), human_source_sha256=sha(human_labels),
        scope='unknown_episode_targets_only',
        policy='Object/visibility pass->0 fail->1; SOP pass->0; SOP fail subtype remains unknown',
        overrides=len(overrides), unresolved=len(unresolved),
        overrides_by_split=dict(Counter(r['split'] for r in overrides)),
        overrides_by_check=dict(Counter(r['check'] for r in overrides)),
        overrides_to_label=dict(Counter(str(r['new_label']) for r in overrides)),
        unresolved_by_check=dict(Counter(r['check'] for r in unresolved)),
        changed_episodes=len({r['episode_raw_id'] for r in overrides}),
        positive_labels_without_language_evidence=missing_evidence,
        known_labels_unchanged=True, l2_source_unchanged=True, count_rows_unchanged=True,
        messages_images_and_language_targets_unchanged=True, classification_schema_unchanged=True,
        file_changes=file_changes)
    write(dataset / 'human_label_revision.json', revision)
    # Token counting explicitly excludes classification_labels. Messages, media
    # and assistant targets are identical, so inherit verified budgets exactly.
    shutil.copy2(parent / 'sequence_budgets.jsonl', dataset / 'sequence_budgets.jsonl')
    report = copy.deepcopy(parent_report)
    if 'elapsed_s' in report:
        report['parent_validation_elapsed_s'] = report.pop('elapsed_s')
    report.update(human_label_override_verified=True, parent_validation_report_sha256=sha(parent / 'validation_report.json'),
        validation_method='Inherit verified media/token budgets for identical messages/images; verify changed classification targets',
        token_encoding_reused=True, positive_labels_without_language_evidence=missing_evidence)
    write(dataset / 'validation_report.json', report)
    extra_files = ('human_episode_labels.json', 'human_unknown_overrides.jsonl',
                   'human_unknown_unresolved.jsonl', 'human_label_revision.json')
    summary.update(status='ready', label_distribution=distributions, human_label_revision=revision,
        plan_sha256={name: sha(dataset / name) for name in [*summary['plan_sha256'], *extra_files]})
    write(dataset / 'summary.json', summary)
    check(dataset)
    return revision


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--human-labels', type=Path, default=HUMAN_LABELS)
    args = parser.parse_args()
    print(json.dumps(revise(args.parent, args.dataset, args.human_labels), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
