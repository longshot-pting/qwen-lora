"""Apply reviewed relaxed unknown decisions to full-episode targets only."""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
import shutil

from fullvideo_joint_dataset import check, read, rows, sha, write, write_rows
from revise_fullvideo_human_labels import SAMPLE_FILES, METADATA_FILES

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT/'data/fine_label_v7_fullvideo_joint_20261210_na0_human'
BASELINE = ROOT/'data/fine_label_v7_fullvideo_joint_20261210_na0'
DATASET = ROOT/'data/fine_label_v7_fullvideo_joint_20261210_human_relaxed'


def load_records(path):
    path = Path(path)
    return rows(path) if path.suffix == '.jsonl' else read(path)


def apply_decisions(labels, original_labels, decisions):
    """Only reviewed unknowns and originally-unknown object/visibility cases change."""
    revised, changes = dict(labels), []
    for decision in decisions:
        name = decision['check']
        if labels[name] != 'unknown':
            raise ValueError('Reviewed unknown decision targets a known label')
        if decision['decision'] not in ('pass', 'keep_unknown') or not decision.get('basis') or not decision.get('category'):
            raise ValueError('Decision requires a valid outcome, category and specific basis')
        if decision['decision'] == 'pass':
            revised[name] = 0
            changes.append(dict(check=name, old_label='unknown', new_label=0,
                                rule='reviewed_relaxed_unknown', category=decision['category'], basis=decision['basis']))
    # The user explicitly limited this rule to originally-unknown object targets.
    if original_labels['object_error'] == 'unknown' and revised['object_visible'] == 1 and revised['object_error'] != 0:
        before = revised['object_error']
        revised['object_error'] = 0
        changes.append(dict(check='object_error', old_label=before, new_label=0,
            original_label='unknown', rule='original_unknown_object_with_visibility_failure',
            basis='User policy: originally unknown object target passes when episode visibility is a failure'))
    return revised, changes


def revise(parent, baseline, dataset, decision_paths, context_path):
    parent, baseline, dataset = (Path(p).resolve() for p in (parent, baseline, dataset))
    parent_report = check(parent)
    check(baseline)
    if dataset.exists():
        raise FileExistsError('Use a new immutable revision directory')
    summary = read(parent/'summary.json')
    if summary.get('relaxed_unknown_revision'):
        raise ValueError('This parent already has relaxed unknown decisions')
    metas = rows(parent/'manifest.jsonl')
    old_by_id = {m['episode_raw_id']:m for m in metas}
    original = {m['episode_raw_id']:m for m in rows(baseline/'manifest.jsonl')}
    if set(original) != set(old_by_id):
        raise ValueError('Baseline and parent episode cohorts differ')
    expected = {(m['episode_raw_id'], name) for m in metas for name,value in m['episode_labels'].items() if value=='unknown'}
    decisions, by_episode = {}, defaultdict(list)
    for path in decision_paths:
        for decision in load_records(path):
            key = decision['episode_raw_id'], decision['check']
            if key in decisions:
                raise ValueError(f'Duplicate reviewed target: {key}')
            decisions[key] = decision
            by_episode[key[0]].append(decision)
    contexts = load_records(context_path)
    if set(decisions) != expected or {(c['episode_raw_id'],c['check']) for c in contexts} != expected:
        raise ValueError('Review decisions/context must cover every remaining unknown exactly')
    groups = summary['classification_schema']['groups']
    revised_by_id, overrides, pending = {}, [], []
    distributions = defaultdict(Counter)
    provenance = {r['episode_raw_id']:r for r in rows(parent/'target_provenance.jsonl')}
    missing_evidence = []
    for meta in metas:
        eid = meta['episode_raw_id']
        labels, changes = apply_decisions(meta['episode_labels'], original[eid]['episode_labels'], by_episode[eid])
        codes = [g['states'].index(labels[g['name']]) for g in groups]
        revised_by_id[eid] = dict(episode_labels=labels, classification_labels=codes)
        for change in changes:
            overrides.append(dict(episode_raw_id=eid,split=meta['split'],**change))
        for name,label in labels.items():
            distributions[meta['split']+'.'+name][str(label)] += 1
            if label == 'unknown':
                pending.append(dict(split=meta['split'], **decisions[eid,name]))
            if label == 1 and not provenance[eid]['text_target']['error_evidence'].get(name):
                missing_evidence.append(dict(episode_raw_id=eid,split=meta['split'],check=name,
                    reason='Classification has a human anomaly label but no local expected/observed annotation'))
        # No positive with an actual error explanation is silently erased.
        for name,label in meta['episode_labels'].items():
            if label == 1 and labels[name] == 0 and provenance[eid]['text_target']['error_evidence'].get(name):
                raise ValueError(f'Policy would erase an evidenced positive: {eid}/{name}')
    dataset.mkdir(parents=True)
    file_changes = {}
    for name in summary['plan_sha256']:
        if name not in SAMPLE_FILES | METADATA_FILES:
            shutil.copy2(parent/name,dataset/name)
            continue
        values = rows(parent/name)
        changed_rows = changed_labels = 0
        for value in values:
            if value['classification_labels'] == [-100]*len(groups):
                continue
            eid = (value['episode_raw_id'] if name in METADATA_FILES else
                   int(Path(value['images'][0]).parent.parent.name))
            if value['classification_labels'] != old_by_id[eid]['classification_labels']:
                raise ValueError(f'Unexpected parent target/episode: {name}/{eid}')
            target = revised_by_id[eid]
            n = sum(a!=b for a,b in zip(value['classification_labels'],target['classification_labels'],strict=True))
            value['classification_labels'] = target['classification_labels']
            if 'episode_labels' in value:
                value['episode_labels'] = target['episode_labels']
            changed_rows += bool(n)
            changed_labels += n
        write_rows(dataset/name,values)
        file_changes[name] = dict(changed_rows=changed_rows,changed_labels=changed_labels)
    (dataset/'episodes').symlink_to(parent/'episodes',target_is_directory=True)
    write_rows(dataset/'relaxed_unknown_decisions.jsonl',list(decisions.values()))
    write_rows(dataset/'unknown_review_context.jsonl',contexts)
    write_rows(dataset/'relaxed_label_overrides.jsonl',overrides)
    write_rows(dataset/'remaining_unknown.jsonl',pending)
    revision = dict(parent_dataset=str(parent),parent_summary_sha256=sha(parent/'summary.json'),
        original_unknown_baseline=str(baseline),baseline_manifest_sha256=sha(baseline/'manifest.jsonl'),
        policy='Reviewed minor-detail/sparse-sampling/unclear-extra-operation unknowns -> 0; originally-unknown object + visibility=1 -> 0',
        review_basis='Saved teacher action descriptions and direct final omission reasons; no video re-adjudication',
        decision_sources={str(Path(p).resolve()):sha(Path(p)) for p in decision_paths},
        context_sha256=sha(Path(context_path)),
        overrides=len(overrides),overrides_by_check=dict(Counter(r['check'] for r in overrides)),
        overrides_by_rule=dict(Counter(r['rule'] for r in overrides)),
        overrides_by_split=dict(Counter(r['split'] for r in overrides)),
        remaining_unknown=len(pending),remaining_by_check=dict(Counter(r['check'] for r in pending)),
        remaining_by_split=dict(Counter(r['split'] for r in pending)),
        remaining_episodes=len({r['episode_raw_id'] for r in pending}),
        positive_labels_without_language_evidence=missing_evidence,
        l2_source_unchanged=True,count_rows_unchanged=True,messages_images_and_language_targets_unchanged=True,
        evidenced_positive_targets_unchanged=True,classification_schema_unchanged=True,file_changes=file_changes)
    write(dataset/'relaxed_unknown_revision.json',revision)
    shutil.copy2(parent/'sequence_budgets.jsonl',dataset/'sequence_budgets.jsonl')
    report = copy.deepcopy(parent_report)
    report.update(parent_validation_report_sha256=sha(parent/'validation_report.json'),
        validation_method='Inherit media/token validation for identical messages/images; verify all classification revisions',
        relaxed_unknown_targets_verified=True,token_encoding_reused=True,
        positive_labels_without_language_evidence=missing_evidence,evidence_supervision_complete=not missing_evidence)
    write(dataset/'validation_report.json',report)
    extra = ('relaxed_unknown_decisions.jsonl','unknown_review_context.jsonl','relaxed_label_overrides.jsonl',
             'remaining_unknown.jsonl','relaxed_unknown_revision.json')
    summary.update(status='ready',label_distribution=distributions,relaxed_unknown_revision=revision,
        evidence_supervision_complete=not missing_evidence,
        plan_sha256={name:sha(dataset/name) for name in [*summary['plan_sha256'],*extra]})
    write(dataset/'summary.json',summary)
    check(dataset)
    return revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,default=PARENT)
    parser.add_argument('--baseline',type=Path,default=BASELINE)
    parser.add_argument('--dataset',type=Path,default=DATASET)
    parser.add_argument('--decisions',type=Path,nargs='+',required=True)
    parser.add_argument('--review-context',type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(revise(args.parent,args.baseline,args.dataset,args.decisions,args.review_context),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
