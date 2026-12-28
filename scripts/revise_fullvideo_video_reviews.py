"""Apply native-video reviews to frozen full-episode labels and error evidence."""
from __future__ import annotations

import argparse
import copy
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import shutil

from fullvideo_joint_dataset import check, read, rows, sha, write, write_rows
from revise_fullvideo_human_labels import SAMPLE_FILES, METADATA_FILES
from revise_fullvideo_relaxed_unknowns import load_records

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT/'data/fine_label_v7_fullvideo_joint_20261210_human_relaxed'
DATASET = ROOT/'data/fine_label_v7_fullvideo_joint_20261210_video_review'
CAMERAS = {'scene', 'left', 'right'}


def validate_review(review, meta, expected):
    eid = meta['episode_raw_id']
    if review.get('video_reviewed') is not True or not review.get('viewed_images'):
        raise ValueError(f'Native video inspection is required: {eid}')
    for path in review['viewed_images']:
        if not Path(path).is_file():
            raise ValueError(f'Missing inspected frame: {path}')
    camera_coverage = set()
    for interval in review.get('reviewed_ranges', []):
        if not 0 <= interval['start_s'] <= interval['end_s'] <= meta['duration_s'] + .1:
            raise ValueError(f'Invalid inspected video interval: {eid}')
        camera_coverage.update(interval['cameras'])
    if camera_coverage != CAMERAS:
        raise ValueError(f'All three views must be inspected: {eid}')
    decisions = review.get('decisions', [])
    names = [d['check'] for d in decisions]
    if len(names) != len(set(names)) or set(names) != expected:
        raise ValueError(f'Review target coverage differs: {eid}')
    indexes = {r['index'] for r in meta['core_l2_mapping']}
    for decision in decisions:
        label = decision['label']
        if not ((type(label) is int and label in (0, 1)) or label == 'unknown'):
            raise ValueError(f'Invalid reviewed label: {eid}')
        if not isinstance(decision.get('reason'), str) or not decision['reason'].strip():
            raise ValueError(f'Reviewed targets need a documented decision basis: {eid}')
        evidence = decision.get('evidence', [])
        if label == 1 and not evidence:
            raise ValueError(f'Positive labels require error evidence: {eid}')
        if label == 1 and decision.get('confidence') == 'low':
            raise ValueError(f'Low-confidence speculation is not positive evidence: {eid}')
        for item in evidence:
            anchor = item['subtask_index']
            if decision['check'] == 'final_omission' and label == 1:
                if anchor is not None:
                    raise ValueError('An omitted action has no occurrence subtask')
            elif anchor is None and label != 1:
                pass  # A supporting observation may concern the whole episode.
            elif type(anchor) is not int or anchor not in indexes:
                raise ValueError(f'Evidence outside episode subtask mapping: {eid}')
            if any(not isinstance(item.get(k), str) or not item[k].strip() for k in ('expected', 'observed')):
                raise ValueError(f'Expected/observed must be substantive: {eid}')
            if not 0 <= item['start_s'] <= item['end_s'] <= meta['duration_s'] + .1:
                raise ValueError(f'Error evidence outside source video: {eid}')


def revised_target(meta, text_target, decisions, groups):
    labels, text = dict(meta['episode_labels']), copy.deepcopy(text_target)
    for decision in decisions:
        name, label = decision['check'], decision['label']
        labels[name] = label
        if label == 1:
            text['error_evidence'][name] = [{k:e[k] for k in ('subtask_index', 'expected', 'observed')}
                                            for e in decision['evidence']]
        else:
            text['error_evidence'].pop(name, None)
    if set(text['error_evidence']) != {name for name,label in labels.items() if label == 1}:
        raise ValueError('Every positive and only a positive target must have language evidence')
    return dict(episode_labels=labels,
                classification_labels=[g['states'].index(labels[g['name']]) for g in groups],
                text_target=text)


def revise(parent, dataset, review_paths, source_video_fingerprints=None):
    parent, dataset = Path(parent).resolve(), Path(dataset).resolve()
    parent_report = check(parent)
    summary = read(parent/'summary.json')
    if dataset.exists():
        raise FileExistsError('Use a new immutable dataset revision')
    if summary.get('video_review_revision'):
        raise ValueError('Parent already has a native-video review revision')
    metas = rows(parent/'manifest.jsonl')
    by_id = {m['episode_raw_id']:m for m in metas}
    provenance = {r['episode_raw_id']:r for r in rows(parent/'target_provenance.jsonl')}
    groups = summary['classification_schema']['groups']
    expected = defaultdict(set)
    for meta in metas:
        for name,label in meta['episode_labels'].items():
            if label == 'unknown':
                expected[meta['episode_raw_id']].add(name)
    for item in parent_report.get('positive_labels_without_language_evidence', []):
        expected[item['episode_raw_id']].add(item['check'])
    reviews = {}
    for path in review_paths:
        for review in load_records(path):
            eid = review['episode_raw_id']
            if eid in reviews or eid not in expected:
                raise ValueError(f'Duplicate or out-of-scope reviewed episode: {eid}')
            validate_review(review, by_id[eid], expected[eid])
            reviews[eid] = review
    if set(reviews) != set(expected):
        raise ValueError('Every pending episode and incomplete human positive must be reviewed')
    fingerprints = []
    if source_video_fingerprints is not None:
        fingerprints = load_records(source_video_fingerprints)
        wanted = {(eid, camera) for eid in reviews for camera in CAMERAS}
        if {(r['episode_raw_id'],r['camera']) for r in fingerprints} != wanted or len(fingerprints) != len(wanted):
            raise ValueError('Source video fingerprints must cover exactly the inspected three-view episodes')
        media = {r['episode_raw_id']:r for r in rows(parent/'media_plan.jsonl')}
        for item in fingerprints:
            source = Path(item['path'])
            if (str(source) != media[item['episode_raw_id']]['cameras'][item['camera']] or
                    source.stat().st_size != item['size_bytes'] or sha(source) != item['sha256']):
                raise ValueError('Inspected source video differs from its recorded fingerprint')
    targets, changes, pending, evidence_records = {}, [], [], []
    distributions = defaultdict(Counter)
    for meta in metas:
        eid = meta['episode_raw_id']
        target = dict(episode_labels=meta['episode_labels'],classification_labels=meta['classification_labels'],
                      text_target=provenance[eid]['text_target'])
        if eid in reviews:
            target = revised_target(meta,target['text_target'],reviews[eid]['decisions'],groups)
            for d in reviews[eid]['decisions']:
                base = dict(episode_raw_id=eid,split=meta['split'],check=d['check'],
                            old_label=meta['episode_labels'][d['check']],new_label=d['label'],reason=d['reason'])
                if base['old_label'] != base['new_label']:
                    changes.append(base)
                if d['label'] == 'unknown':
                    pending.append(dict(base,review_basis='Native-video inspection remains inconclusive'))
                for item in d.get('evidence', []):
                    evidence_records.append(dict(episode_raw_id=eid,check=d['check'],label=d['label'],
                        evidence_role='error' if d['label']==1 else 'supporting_observation',**item))
        # This also verifies the previously weak human positive has been resolved.
        if set(target['text_target']['error_evidence']) != {k for k,v in target['episode_labels'].items() if v==1}:
            raise ValueError(f'Classification/evidence supervision incomplete: {eid}')
        targets[eid] = target
        for name,label in target['episode_labels'].items():
            distributions[meta['split']+'.'+name][str(label)] += 1
    dataset.mkdir(parents=True)
    proof_media = []
    for eid,review in reviews.items():
        sources = list(dict.fromkeys(review['viewed_images']))
        frozen_images = []
        for i,source in enumerate(sources,1):
            relative = Path('video_review_media')/str(eid)/f'{i:04d}_{Path(source).name}'
            destination = dataset/relative
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,destination)
            proof_media.append(dict(episode_raw_id=eid,source_path=source,
                                    relative_path=str(relative),sha256=sha(destination)))
            frozen_images.append(str(destination))
        review['source_viewed_images'] = sources
        review['viewed_images'] = frozen_images
    file_changes = {}
    for name in summary['plan_sha256']:
        if name not in SAMPLE_FILES | METADATA_FILES:
            shutil.copy2(parent/name,dataset/name)
            continue
        values = rows(parent/name)
        label_rows = label_values = answer_rows = 0
        for value in values:
            if value['classification_labels'] == [-100]*len(groups):
                continue
            eid = value['episode_raw_id'] if name in METADATA_FILES else int(Path(value['images'][0]).parent.parent.name)
            old = value['classification_labels']
            if old != by_id[eid]['classification_labels']:
                raise ValueError(f'Parent export ordering/targets differ: {name}/{eid}')
            target = targets[eid]
            n = sum(a!=b for a,b in zip(old,target['classification_labels'],strict=True))
            value['classification_labels'] = target['classification_labels']
            if 'episode_labels' in value:
                value['episode_labels'] = target['episode_labels']
            if name == 'target_provenance.jsonl':
                value['text_target'] = target['text_target']
            if name in SAMPLE_FILES and target['text_target'] != provenance[eid]['text_target']:
                value['messages'][-1]['content'] = json.dumps(target['text_target'],ensure_ascii=False,separators=(',',':'))
                answer_rows += 1
            label_rows += bool(n); label_values += n
        write_rows(dataset/name,values)
        file_changes[name] = dict(label_rows=label_rows,label_values=label_values,answer_rows=answer_rows)
    (dataset/'episodes').symlink_to(parent/'episodes',target_is_directory=True)
    write_rows(dataset/'video_reviews.jsonl',list(reviews.values()))
    write_rows(dataset/'video_review_overrides.jsonl',changes)
    write_rows(dataset/'video_review_evidence.jsonl',evidence_records)
    write(dataset/'video_review_media_manifest.json',proof_media)
    write_rows(dataset/'video_review_source_videos.jsonl',fingerprints)
    write_rows(dataset/'video_review_remaining_unknown.jsonl',pending)
    if (parent/'remaining_unknown.jsonl').exists():
        shutil.copy2(parent/'remaining_unknown.jsonl',dataset/'pre_video_review_remaining_unknown.jsonl')
    write_rows(dataset/'remaining_unknown.jsonl',pending)
    # Re-encode precisely the changed assistant answers; reuse all unchanged rows.
    os.environ['IMAGE_MAX_TOKEN_NUM'] = str(parent_report.get('image_max_tokens',512))
    budgets = rows(parent/'sequence_budgets.jsonl')
    manifests = rows(parent/'training_manifest.jsonl')
    flat = []
    for split in ('train','val'):
        flat.extend(zip([m for m in manifests if m['split']==split],rows(parent/f'{split}.jsonl'),
                        rows(dataset/f'{split}.jsonl'),strict=True))
    encoded = []
    for index,((meta,before,after),budget) in enumerate(zip(flat,budgets,strict=True)):
        if (budget['episode_raw_id'],budget['split'],budget['kind']) != (meta['episode_raw_id'],meta['split'],meta['kind']):
            raise ValueError('Parent token budget order drift')
        if before['images'] != after['images'] or before['messages'][:-1] != after['messages'][:-1]:
            raise ValueError('Video review must not alter visual inputs or prompts')
        if before['messages'][-1] != after['messages'][-1]:
            from fullvideo_joint_dataset import count_sample_tokens
            n = count_sample_tokens(after)
            if n > parent_report['max_length']:
                raise ValueError(f'Reviewed answer exceeds sequence contract: {meta["episode_raw_id"]}')
            budgets[index] = dict(budget,sequence_tokens=n)
            encoded.append(dict(episode_raw_id=meta['episode_raw_id'],split=meta['split'],sequence_tokens=n))
            print(f'CPU encoded revised evidence {len(encoded)}: {meta["episode_raw_id"]} ({n} tokens)',flush=True)
    write_rows(dataset/'sequence_budgets.jsonl',budgets)
    revision = dict(parent_dataset=str(parent),parent_summary_sha256=sha(parent/'summary.json'),
        review_sources={str(Path(p).resolve()):sha(Path(p)) for p in review_paths},
        episodes_reviewed=len(reviews),targets_reviewed=sum(len(r['decisions']) for r in reviews.values()),
        label_changes=len(changes),transition_counts=dict(Counter(f'{r["old_label"]}->{r["new_label"]}' for r in changes)),
        remaining_unknown=len(pending),remaining_episodes=len({r['episode_raw_id'] for r in pending}),
        remaining_by_check=dict(Counter(r['check'] for r in pending)),
        positive_reviewed_targets=sum(d['label']==1 for r in reviews.values() for d in r['decisions']),
        source_video_inspected=True,error_evidence_added=sum(r['label']==1 for r in evidence_records),
        review_support_evidence_records=len(evidence_records),
        frozen_review_images=len(proof_media),source_videos_fingerprinted=len(fingerprints),
        l2_source_unchanged=True,count_rows_unchanged=True,visual_inputs_and_prompts_unchanged=True,
        evidence_supervision_complete=True,reencoded_samples=encoded,file_changes=file_changes)
    write(dataset/'video_review_revision.json',revision)
    report = copy.deepcopy(parent_report)
    report.update(parent_validation_report_sha256=sha(parent/'validation_report.json'),
        validation_method='Native-video label/evidence review; CPU encode changed answers, inherit verified identical inputs',
        video_review_targets_verified=True,positive_labels_without_language_evidence=[],evidence_supervision_complete=True,
        token_encoding_reused=not encoded,reencoded_sample_count=len(encoded),
        sequence_budgets_sha256=sha(dataset/'sequence_budgets.jsonl'),
        max_sequence_tokens=max(r['sequence_tokens'] for r in budgets))
    write(dataset/'validation_report.json',report)
    extra = ('video_reviews.jsonl','video_review_overrides.jsonl','video_review_evidence.jsonl',
             'video_review_remaining_unknown.jsonl','video_review_revision.json',
             'pre_video_review_remaining_unknown.jsonl','video_review_media_manifest.json',
             'video_review_source_videos.jsonl')
    extra = tuple(name for name in extra if (dataset/name).exists())
    summary.update(status='ready',label_distribution=distributions,video_review_revision=revision,
        evidence_supervision_complete=True,plan_sha256={name:sha(dataset/name) for name in [*summary['plan_sha256'],*extra]})
    write(dataset/'summary.json',summary)
    check(dataset)
    return revision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,default=PARENT)
    p.add_argument('--dataset',type=Path,default=DATASET)
    p.add_argument('--reviews',type=Path,nargs='+',required=True)
    p.add_argument('--source-videos',type=Path)
    args = p.parse_args()
    print(json.dumps(revise(args.parent,args.dataset,args.reviews,args.source_videos),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
