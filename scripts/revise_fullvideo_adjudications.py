"""Apply explicit human video adjudications to a new full-episode data revision."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
import os
from pathlib import Path
import shutil

from fullvideo_joint_dataset import check, rows, read, sha, write, write_rows, count_sample_tokens
from revise_fullvideo_video_reviews import revised_target, validate_review
from revise_fullvideo_human_labels import SAMPLE_FILES, METADATA_FILES
from training_exclusions import REGISTRY, INDEX, episode_id

ROOT = Path(__file__).resolve().parents[1]


def revise(parent, dataset, adjudications):
    parent, dataset, adjudications = map(lambda p:Path(p).resolve(), (parent,dataset,adjudications))
    parent_report = check(parent)
    if dataset.exists():
        raise FileExistsError('Use a new independent data revision')
    summary = read(parent/'summary.json')
    metas = {m['episode_raw_id']:m for m in rows(parent/'manifest.jsonl')}
    provenance = {m['episode_raw_id']:m for m in rows(parent/'target_provenance.jsonl')}
    decisions = read(adjudications)
    if len({r['episode_raw_id'] for r in decisions}) != len(decisions):
        raise ValueError('Duplicate adjudicated episode')
    targets, changes = {}, []
    for review in decisions:
        eid = review['episode_raw_id']
        if review.get('decision_source') != 'user_video_adjudication':
            raise ValueError('This revision requires explicit user video adjudication')
        validate_review(review, metas[eid], {d['check'] for d in review['decisions']})
        targets[eid] = revised_target(metas[eid], provenance[eid]['text_target'],
                                     review['decisions'], summary['classification_schema']['groups'])
        for decision in review['decisions']:
            if metas[eid]['episode_labels'][decision['check']] != decision['label']:
                changes.append(dict(episode_raw_id=eid, check=decision['check'],
                    old_label=metas[eid]['episode_labels'][decision['check']],
                    new_label=decision['label'], reason=decision['reason']))
    dataset.mkdir(parents=True)
    for path in parent.iterdir():
        if path.is_file():
            shutil.copy2(path,dataset/path.name)
    (dataset/'episodes').symlink_to(parent/'episodes',target_is_directory=True)
    if (parent/'video_review_media').exists():
        (dataset/'video_review_media').symlink_to(parent/'video_review_media',target_is_directory=True)
    for name in SAMPLE_FILES | METADATA_FILES:
        if not (parent/name).exists():
            continue
        values = rows(parent/name)
        for value in values:
            if value.get('classification_labels') == [-100]*6:
                continue
            eid = value['episode_raw_id'] if name in METADATA_FILES else int(Path(value['images'][0]).parent.parent.name)
            if eid not in targets:
                continue
            target = targets[eid]
            value['classification_labels'] = target['classification_labels']
            if 'episode_labels' in value:
                value['episode_labels'] = target['episode_labels']
            if name == 'target_provenance.jsonl':
                value['text_target'] = target['text_target']
            if name in SAMPLE_FILES:
                value['messages'][-1]['content'] = json.dumps(target['text_target'],ensure_ascii=False,separators=(',',':'))
        write_rows(dataset/name,values)
    os.environ['IMAGE_MAX_TOKEN_NUM'] = str(parent_report['image_max_tokens'])
    budgets, encoded, offset = rows(parent/'sequence_budgets.jsonl'), [], 0
    training = rows(parent/'training_manifest.jsonl')
    for split in ('train','val'):
        ms = [m for m in training if m['split']==split]
        for meta,before,after in zip(ms,rows(parent/f'{split}.jsonl'),rows(dataset/f'{split}.jsonl'),strict=True):
            budget = budgets[offset]
            assert (budget['episode_raw_id'],budget['split'],budget['kind']) == (meta['episode_raw_id'],split,meta['kind'])
            assert before['images']==after['images'] and before['messages'][:-1]==after['messages'][:-1]
            if before['messages'][-1] != after['messages'][-1]:
                n = count_sample_tokens(after)
                if n > parent_report['max_length']:
                    raise ValueError('Revised answer exceeds token budget')
                budgets[offset] = dict(budget,sequence_tokens=n)
                encoded.append(dict(episode_raw_id=meta['episode_raw_id'],sequence_tokens=n))
                print(f'CPU encoded adjudication {meta["episode_raw_id"]}: {n}',flush=True)
            offset += 1
    write_rows(dataset/'sequence_budgets.jsonl',budgets)
    # This new revision physically omits excluded training episodes. Historical
    # versions use the same registry through the launcher's filtered inputs.
    exclusion_rules, exclusion_index = read(REGISTRY), read(INDEX)
    excluded = {r['episode_raw_id'] for r in exclusion_rules['episodes']}
    if any(e in metas and metas[e]['split']!='train' for e in excluded):
        raise ValueError('Training exclusion must not change validation')
    removed_files = {}
    metadata_files = METADATA_FILES | {'sequence_budgets.jsonl','media_plan.jsonl','count_manifest.jsonl'}
    sample_files = SAMPLE_FILES | {'count_train.jsonl'}
    for name in metadata_files | sample_files:
        path = dataset/name
        if not path.exists():
            continue
        values = rows(path)
        def is_excluded(value):
            if name in metadata_files:
                return value.get('episode_raw_id') in excluded and value.get('split','train')=='train'
            return name not in {'val.jsonl','episode_val.jsonl','count_val.jsonl'} and episode_id(value,exclusion_index) in excluded
        keep = [v for v in values if not is_excluded(v)]
        removed_files[name] = len(values)-len(keep)
        if name=='train_4gpu.jsonl':
            # Rebuild padding from the filtered canonical training order.
            keep=rows(dataset/'train.jsonl') if (dataset/'train.jsonl').exists() else keep
            keep=[v for v in keep if episode_id(v,exclusion_index) not in excluded]
            keep += keep[:(-len(keep))%4]
        write_rows(path,keep)
    write(dataset/'train_episode_ids.json',[i for i in read(parent/'train_episode_ids.json') if i not in excluded])
    budgets=rows(dataset/'sequence_budgets.jsonl')
    distribution, pending = defaultdict(Counter), []
    for meta in rows(dataset/'manifest.jsonl'):
        for name,label in meta['episode_labels'].items():
            distribution[meta['split']+'.'+name][str(label)] += 1
            if label=='unknown':
                pending.append(dict(episode_raw_id=meta['episode_raw_id'],split=meta['split'],check=name))
    active_provenance = rows(dataset/'target_provenance.jsonl')
    for item in active_provenance:
        assert set(item['text_target']['error_evidence']) == {k for k,v in item['episode_labels'].items() if v==1}
    write(dataset/'user_video_adjudications.json',decisions)
    write_rows(dataset/'user_video_overrides.jsonl',changes)
    write_rows(dataset/'remaining_unknown.jsonl',pending)
    shutil.copy2(parent/'video_review_remaining_unknown.jsonl',dataset/'pre_user_video_remaining_unknown.jsonl')
    write_rows(dataset/'video_review_remaining_unknown.jsonl',pending)
    revision = dict(parent_dataset=str(parent),parent_summary_sha256=sha(parent/'summary.json'),
        decision_source='user_video_adjudication',adjudications_sha256=sha(adjudications),
        reviewed_episodes=len(decisions),label_changes=len(changes),
        transitions=dict(Counter(f'{c["old_label"]}->{c["new_label"]}' for c in changes)),
        remaining_unknown=len(pending),
        remaining_unknown_before_training_exclusions=len(pending)+sum(
            v=='unknown' for eid in excluded if eid in metas for v in metas[eid]['episode_labels'].values()),
        reencoded_samples=encoded,
        excluded_training_episode_ids=sorted(excluded),exclusion_registry_sha256=sha(REGISTRY),
        excluded_rows_by_file=removed_files,
        original_l2_source_unchanged=True,count_samples_unchanged=True,
        visual_inputs_and_prompts_unchanged=True,evidence_supervision_complete=True)
    write(dataset/'user_video_revision.json',revision)
    report = copy.deepcopy(parent_report)
    report.update(validation_method='Explicit user video adjudication; CPU encode every changed answer',
                  parent_validation_report_sha256=sha(parent/'validation_report.json'),
                  sequence_budgets_sha256=sha(dataset/'sequence_budgets.jsonl'),
                  max_sequence_tokens=max(b['sequence_tokens'] for b in budgets),
                  token_encoding_reused=not encoded,reencoded_sample_count=len(encoded))
    write(dataset/'validation_report.json',report)
    extra = ('user_video_adjudications.json','user_video_overrides.jsonl','user_video_revision.json',
             'remaining_unknown.jsonl','pre_user_video_remaining_unknown.jsonl')
    summary.update(user_video_revision=revision,label_distribution=distribution,
        plan_sha256={name:sha(dataset/name) for name in set(summary['plan_sha256']) | set(extra)})
    for key, files in (('counts',{'train':'train.jsonl','val':'val.jsonl'}),
                       ('episode_rows',{'train':'episode_train.jsonl','val':'episode_val.jsonl'}),
                       ('count_rows',{'train':'count_train.jsonl','val':'count_val.jsonl'})):
        summary[key]={split:len(rows(dataset/name)) for split,name in files.items()}
    plans=rows(dataset/'media_plan.jsonl')
    summary['image_count']=sum(len(p['images']) for p in plans)
    summary['duration_s']=sum(p['duration_s'] for p in plans)
    sizes=Counter(parent_report['full_episode_image_size_counts'])
    from PIL import Image
    for plan in rows(parent/'media_plan.jsonl'):
        if plan['episode_raw_id'] in excluded:
            for path in plan['images']:
                with Image.open(path) as image:
                    sizes[f'{image.width}x{image.height}']-=1
    report.update(samples=len(budgets),episodes=len(metas)-len(excluded),
                  full_episode_image_count=summary['image_count'],
                  full_episode_image_size_counts=dict(+sizes))
    write(dataset/'validation_report.json',report)
    write(dataset/'summary.json',summary)
    check(dataset)
    return revision


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--adjudications',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(revise(args.parent,args.dataset,args.adjudications),ensure_ascii=False,indent=2))
