"""Full-episode visual classification plus evidence/localization targets.

``plan`` migrates frozen v5 annotations without decoding video. ``render`` resumes
the immutable media plan; ``validate`` encodes the real Swift token stream on CPU.
No teacher calls, generated histories, GPU work, or label rejudgment are involved.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

from aggregate_window_labels import CHECKS, aggregate_answer, aggregate_label

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/fine_label_v5_20261202_count_fps421'
DATASET = ROOT / 'data/fine_label_v7_fullvideo_joint_20261209_r2'
LEGACY_ASSESSMENT = 'Return independent object correctness, operated-object visibility, and SOP labels.'
CURRENT_ASSESSMENT = 'Assess object correctness, operated-object visibility, and SOP compliance independently.'
PROTOCOL = 'fullvideo_joint_v7_v1'
MODEL = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B')
STATES = (0, 1, 'unknown', 'not_applicable')
EPISODE_LABEL_RULES = (
    'For all checks except final_omission, labels are 0 (applicable and normal), 1 (failure), '
    'unknown (insufficient evidence), or not_applicable (no applicable opportunity). '
    'Episode aggregation priority is 1 > unknown > 0 > not_applicable across the actual subtasks. '
    'final_omission has only 0, 1, unknown. object_visible=1 means a visibility failure.')
EPISODE_LABEL_RULES_NA0 = (
    'For every check, episode labels are 0 (no failure), 1 (failure), or unknown (insufficient evidence). '
    'Aggregate source subtask judgments with priority 1 > unknown > 0 > not_applicable, then map '
    'an aggregate not_applicable to 0. not_applicable is never an episode-level target. '
    'Absence of an applicable operation does not itself establish an error; assess omission independently. '
    'object_visible=1 means a visibility failure.')


def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def write_rows(path, values):
    with Path(path).open('w') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def schema(include_extra_action=True):
    names = [k for k in CHECKS if include_extra_action or k != 'extra_action']
    offset, groups = 0, []
    for name in [*names, 'final_omission']:
        states = list(STATES[:3] if name == 'final_omission' else STATES)
        groups.append(dict(name=name, states=states, offset=offset, size=len(states)))
        offset += len(states)
    return dict(groups=groups, output_dim=offset, ignore_index=-100,
                labels_field='classification_labels', aggregation_priority=[1, 'unknown', 0, 'not_applicable'])


def load_source(source):
    metadata = rows(source / 'manifest.jsonl')
    groups, count_rows = {}, defaultdict(list)
    for split in ('train', 'val'):
        metas = [m for m in metadata if m['split'] == split]
        for meta, sample in zip(metas, rows(source / f'{split}.jsonl'), strict=True):
            key = split, meta['episode_raw_id']
            if meta['kind'] == 'window':
                groups.setdefault(key, []).append((meta, sample))
            elif meta['kind'] == 'count_review':
                count_rows[split].append((meta, sample))
            else:
                raise ValueError(f"Unknown source kind {meta['kind']}")
    for windows in groups.values():
        windows.sort(key=lambda pair: pair[0]['window_index'])
    if {eid for split, eid in groups if split == 'train'} & {eid for split, eid in groups if split == 'val'}:
        raise ValueError('Episode split leakage')
    return groups, count_rows


def aggregate_episode(windows, include_extra_action=True, not_applicable_to_zero=False):
    """Preserve all positive evidence verbatim; reconcile historical unfinished work."""
    metadata = [m for m, _ in windows]
    answers = [json.loads(s['messages'][-1]['content']) for _, s in windows]
    indexes = [i for m in metadata for i in m['core_l2_indexes']]
    if len(indexes) != len(set(indexes)) or indexes != sorted(indexes):
        raise ValueError('Duplicate or unordered episode core indexes')
    if sum(bool(m['final_window']) for m in metadata) != 1 or not metadata[-1]['final_window']:
        raise ValueError('Exactly one final source window is required')
    if any(a['final_omission'] is not None for a in answers[:-1]):
        raise ValueError('Nonfinal source window has an omission judgment')
    # This also validates all original label/evidence shapes and index mappings.
    aggregated = [aggregate_answer(a, m['core_l2_indexes']) for m, a in zip(metadata, answers, strict=True)]
    final = copy.deepcopy(answers[-1]['final_omission'])
    if not isinstance(final, dict) or not any(type(final['label']) is type(v) and final['label'] == v for v in STATES[:3]):
        raise ValueError('Invalid final omission target')
    if bool(final.get('missing_steps')) != (final['label'] == 1):
        raise ValueError('Omission label and missing-step evidence disagree')
    active = [g['name'] for g in schema(include_extra_action)['groups'] if g['name'] != 'final_omission']
    labels, evidence = {}, {}
    for kind in active:
        labels[kind] = aggregate_label(a['window_checks'][kind]['label'] for a in aggregated)
        entries = [copy.deepcopy(e) for a in aggregated for e in a['window_checks'][kind].get('evidence', [])]
        if entries:
            evidence[kind] = entries
    backfill = []
    for entry in final.get('unfinished_actions', []):
        if entry['subtask_index'] not in indexes or entry['subtask_index'] in metadata[-1]['core_l2_indexes']:
            raise ValueError('Historical unfinished action must anchor an earlier core')
        e = dict(subtask_index=entry['subtask_index'], expected=entry['sop_step'], observed=entry['reason'])
        if not e['expected'].strip() or not e['observed'].strip():
            raise ValueError('Empty unfinished-action evidence')
        evidence.setdefault('wrong_execution', []).append(e)
        backfill.append(copy.deepcopy(entry))
        labels['wrong_execution'] = 1
    labels['final_omission'] = final['label']
    if final['label'] == 1:
        evidence['final_omission'] = [dict(subtask_index=None, expected=e['sop_step'], observed=e['reason'])
                                      for e in final['missing_steps']]
        if any(not e['expected'].strip() or not e['observed'].strip() for e in evidence['final_omission']):
            raise ValueError('Empty omission evidence')
    if set(evidence) != {k for k, v in labels.items() if v == 1}:
        raise ValueError('Exactly positive classifications must have text evidence')
    locations = {}
    for meta, answer in zip(metadata, answers, strict=True):
        for entry in answer['count_locations']:
            if not set(entry['subtask_indexes']) <= set(meta['core_l2_indexes']):
                raise ValueError('Count localization outside its source core')
            locations.setdefault(entry['action_id'], set()).update(entry['subtask_indexes'])
    target = dict(error_evidence=evidence,
                  count_locations=[dict(action_id=k, subtask_indexes=sorted(v)) for k, v in locations.items()])
    if not_applicable_to_zero:
        labels = {name: 0 if value == 'not_applicable' else value for name, value in labels.items()}
    classes = [g['states'].index(labels[g['name']]) for g in schema(include_extra_action)['groups']]
    return dict(classification_labels=classes, episode_labels=labels, text_target=target,
                final_omission_source=final, unfinished_actions_backfilled=backfill)


def section(text, start, end):
    return text.split(start, 1)[1].split(end, 1)[0]


def make_prompt(windows, duration, include_extra_action=True, not_applicable_to_zero=False):
    source = windows[0][1]['messages'][0]['content']
    sop = section(source, 'Task SOP:\n', '\n\nWindow and judging scope:')
    count_spec = section(source, 'Actions requiring a separate repetition-count review:\n', '\n\nFor each listed action,')
    for _, sample in windows[1:]:
        text = sample['messages'][0]['content']
        if (section(text, 'Task SOP:\n', '\n\nWindow and judging scope:') != sop or section(text,
                'Actions requiring a separate repetition-count review:\n', '\n\nFor each listed action,') != count_spec):
            raise ValueError('SOP/count action specifications changed between source windows')
    # Preserve detailed object/visibility rules; replace temporal-window wording.
    rules = section(source, 'Return independent object correctness,', '\n\nSOP categories in this call:')
    rules = ('Return independent object correctness,' + rules).replace(LEGACY_ASSESSMENT, CURRENT_ASSESSMENT, 1)
    rules = rules.replace('in the core', 'in the episode').replace('Adjacent context', 'Other frames in the episode')
    rules = rules.replace('but cannot itself anchor a new failure', 'and can support a failure in its own time interval')
    boundaries = [e for m, _ in windows for e in m['core_l2_mapping']]
    active = ', '.join(g['name'] for g in schema(include_extra_action)['groups'])
    label_rules = EPISODE_LABEL_RULES_NA0 if not_applicable_to_zero else EPISODE_LABEL_RULES
    extra = (' Extra action requires a purposeful operation outside requested or allowed work, '
             'not preparation or incidental contact.' if include_extra_action else '')
    return f'''# Full-Episode Object, SOP, and Visibility Checks

Protocol: {PROTOCOL}

Judge the complete synchronized HEAD, left-wrist, and right-wrist episode. Each sampled time is one column with these views stacked top to bottom. All frames are presented in time order. Ground judgments in visible evidence; do not infer unseen actions. Write explanations in English; exact SOP quotations may remain in Chinese.

Task SOP:
{sop}

Judging scope:
The complete episode [0.00, {duration:.2f})s is provided in this one request. L2 subtask boundaries below are temporal references, not action labels or a one-to-one SOP alignment.

Subtask time boundaries (absolute seconds; no action labels):
''' + '\n'.join(f"Subtask-{e['index']:02d} [{e['start_s']:.2f}, {e['end_s']:.2f})s" for e in boundaries) + f'''

Frame layout and sampling interval:
Sample at 2 FPS; four times per contact sheet, left to right. Three camera views are stacked top to bottom in each column. Separate first and last images show episode endpoints. Exact requested times appear with each image.

{rules}

For wrong_order, compare the visible action sequence with the SOP. Any action involved in an inverted SOP pair establishes an episode error. Evidence names the required order in expected and the actual sequence in observed, anchored to the involved subtask. Preparation alone does not establish execution of a required operation. Do not infer an action occurred merely because the SOP requires it.

For wrong_execution, judge wrong direction, method, final stable placement/layout, or an action visibly started but unfinished when its completion opportunity irreversibly closes or the episode ends. A subtask boundary alone does not establish noncompletion. Anchor unfinished-action evidence to the last visible execution subtask. Temporary positions that are subsequently corrected are not final-placement errors.{extra}

For final_omission, judge required operations that never visibly started by the actual episode end. An action that started but did not finish belongs to wrong_execution. Use unknown when it could have happened unseen. An omitted action has no occurrence subtask: use null for its evidence subtask_index.

The classifier predicts {active}. {label_rules}

Actions requiring a separate repetition-count review:
{count_spec}

Locate every listed count action's visible execution in count_locations, covering the complete action group through its final stroke or return motion. Use actual subtask indexes, excluding mere preparation or incidental contact. Include one object per listed action_id, with an empty subtask_indexes list if not observed. If none are listed, output []. Exact repetition counts are judged separately using denser frames; do not claim an exact count here or turn an unreviewed count into an execution-error target.

The language output contains only error_evidence and count_locations. error_evidence maps each failed check to a nonempty list of objects with exactly subtask_index, expected, observed. expected states the requirement; observed states the visible mismatch. Preserve distinct failures and their locations. For final_omission, expected is the missing SOP clause and observed explains its absence; subtask_index is null. Checks without a failure have no entry. If there are no failures, error_evidence is {{}}. Do not output numeric classification labels, action summaries, or additional keys.

Return JSON of the form {{"error_evidence":{{}},"count_locations":[]}}, populated with the video-supported errors and count localizations.
'''


def media_text(times, endpoint):
    text = 'First video frames (sample at 0.00s): HEAD, left wrist, right wrist.<image>'
    for n in range(0, len(times), 4):
        text += f'Sample sheet {n // 4 + 1}: columns left to right are ' + ', '.join(
            f'{t:.2f}s' for t in times[n:n+4]) + '; each column is HEAD, left wrist, right wrist.<image>'
    return text + f'Last video frames (sample at {endpoint:.2f}s): HEAD, left wrist, right wrist.<image>'


def video_schedule(videos, duration):
    import av
    probes = {}
    for camera in ('scene', 'left', 'right'):
        with av.open(videos[camera]) as container:
            stream = container.streams.video[0]
            rate = float(stream.average_rate)
            end = float(stream.duration * stream.time_base) if stream.duration is not None else container.duration / 1e6
            if abs(end - duration) > .1 or rate <= 0:
                raise ValueError(f'Camera duration/rate mismatch: {camera}: {end} vs {duration}')
            probes[camera] = dict(duration_s=end, fps=rate)
    # A near-end grid sample may follow the last frame timestamp. Clamp it rather
    # than reject otherwise valid episodes or ask a decoder for an absent frame.
    endpoint = min(p['duration_s'] - 1 / p['fps'] for p in probes.values())
    times = [i / 2 for i in range(math.floor(endpoint * 2 + 1e-7) + 1)]
    if not times or endpoint < 0:
        raise ValueError('Invalid episode duration')
    return times, endpoint, probes


def plan(dataset=DATASET, source=SOURCE, include_extra_action=True, not_applicable_to_zero=False):
    dataset, source = Path(dataset).resolve(), Path(source).resolve()
    if dataset.exists():
        raise FileExistsError('Plans are immutable. Use render/validate or choose a new dataset directory.')
    groups, counts = load_source(source)
    videos = {r['episode_raw_id']: r for r in rows(source / 'video_manifest.jsonl')}
    dataset.mkdir(parents=True)
    config = schema(include_extra_action)
    write(dataset / 'classification_schema.json', config)
    samples, metas, plans, provenance = defaultdict(list), [], [], []
    distributions, backfills = defaultdict(Counter), 0
    for number, ((split, eid), windows) in enumerate(sorted(groups.items()), 1):
        duration = windows[-1][0]['core_end_s']
        target = aggregate_episode(windows, include_extra_action, not_applicable_to_zero)
        times, endpoint, probes = video_schedule(videos[eid], duration)
        directory = dataset / 'episodes' / str(eid)
        images = [directory / 'images/first_views.jpg',
                  *(directory / f'images/sheet_{i+1:03d}.jpg' for i in range(math.ceil(len(times)/4))),
                  directory / 'images/last_views.jpg']
        prompt = make_prompt(windows, duration, include_extra_action, not_applicable_to_zero) + media_text(times, endpoint)
        sample = dict(messages=[dict(role='user', content=prompt), dict(role='assistant', content=json.dumps(
            target['text_target'], ensure_ascii=False, separators=(',', ':')))], images=list(map(str, images)),
            classification_labels=target['classification_labels'])
        samples[split].append(sample)
        meta = dict(episode_raw_id=eid, split=split, kind='full_episode', protocol=PROTOCOL,
                    duration_s=duration, source_window_count=len(windows),
                    core_l2_mapping=[e for m, _ in windows for e in m['core_l2_mapping']],
                    episode_labels=target['episode_labels'], classification_labels=target['classification_labels'])
        metas.append(meta)
        plans.append(dict(episode_raw_id=eid, split=split, duration_s=duration, cameras=videos[eid],
                          camera_probes=probes, sample_fps=2, columns_per_sheet=4, tile_size=[320, 180],
                          sample_times_s=times, endpoint_times_s=[0, endpoint], images=list(map(str, images))))
        provenance.append(dict(episode_raw_id=eid, split=split, **target))
        backfills += len(target['unfinished_actions_backfilled'])
        for name, label in target['episode_labels'].items():
            distributions[split + '.' + name][str(label)] += 1
        if number % 100 == 0:
            print(f'Planned {number}/{len(groups)} episodes', flush=True)
    mixed, training_metas = {}, []
    for split in ('train', 'val'):
        write_rows(dataset / f'episode_{split}.jsonl', samples[split])
        write(dataset / f'{split}_episode_ids.json', sorted(eid for s, eid in groups if s == split))
        count_samples = []
        for _, sample in counts[split]:
            migrated = copy.deepcopy(sample)
            migrated['classification_labels'] = [-100] * len(config['groups'])
            count_samples.append(migrated)
        write_rows(dataset / f'count_{split}.jsonl', count_samples)
        mixed[split] = samples[split] + count_samples
        write_rows(dataset / f'{split}.jsonl', mixed[split])
        training_metas.extend([m for m in metas if m['split'] == split])
        training_metas.extend([dict(m, classification_labels=[-100]*len(config['groups'])) for m,_ in counts[split]])
    padded = mixed['train'] + mixed['train'][:(-len(mixed['train'])) % 4]
    write_rows(dataset / 'train_4gpu.jsonl', padded)
    longest = max((m for m in metas if m['split'] == 'train'), key=lambda m: m['duration_s'])
    longest_index = [m['episode_raw_id'] for m in metas if m['split'] == 'train'].index(longest['episode_raw_id'])
    write_rows(dataset / 'memory_probe_4gpu.jsonl', [samples['train'][longest_index]] * 8)
    write_rows(dataset / 'manifest.jsonl', metas)
    write_rows(dataset / 'training_manifest.jsonl', training_metas)
    write_rows(dataset / 'media_plan.jsonl', plans)
    write_rows(dataset / 'target_provenance.jsonl', provenance)
    write_rows(dataset / 'count_manifest.jsonl', [m for split in ('train', 'val') for m, _ in counts[split]])
    files = sorted(p.name for p in dataset.iterdir() if p.is_file())
    summary = dict(version='v7', protocol=PROTOCOL, status='planned_not_rendered_not_trainable',
                   source_dataset=str(source), include_extra_action=include_extra_action, classification_schema=config,
                   source_sha256={name:sha(source/name) for name in ('manifest.jsonl', 'train.jsonl', 'val.jsonl', 'video_manifest.jsonl')},
                   plan_sha256={name:sha(dataset/name) for name in files},
                   counts={s:len(mixed[s]) for s in ('train','val')}, episode_rows={s:len(samples[s]) for s in ('train','val')},
                   count_rows={s:len(counts[s]) for s in ('train','val')},
                   label_distribution=distributions, unfinished_actions_backfilled=backfills,
                   image_count=sum(len(p['images']) for p in plans), duration_s=sum(p['duration_s'] for p in plans),
                   longest_training_episode=longest['episode_raw_id'], teacher_calls=0,
                   evidence_rewritten=False, labels_rejudged=False, teacher_history_used=False,
                   episode_not_applicable_to_zero=not_applicable_to_zero,
                   omission_evidence_mapping='missing_steps.sop_step -> expected; missing_steps.reason -> observed; subtask_index=null',
                   unfinished_evidence_mapping='unfinished_actions.sop_step -> expected; reason -> observed; original subtask_index retained',
                   count_policy='train/val mix full-episode and unchanged count-review language targets; count rows mask every classification label. No count verdict folded into first-stage labels.')
    write(dataset / 'summary.json', summary)
    return summary


def verify_plan(dataset):
    summary = read(dataset / 'summary.json')
    if summary['protocol'] != PROTOCOL:
        raise ValueError('Wrong dataset protocol')
    for name, digest in summary['plan_sha256'].items():
        if sha(dataset / name) != digest:
            raise ValueError(f'Changed dataset plan: {name}')
    for name, digest in summary['source_sha256'].items():
        if sha(Path(summary['source_dataset']) / name) != digest:
            raise ValueError(f'Changed dataset source: {name}')
    return summary


def revise_prompt(parent, dataset):
    """Create an immutable wording revision; share the parent's frozen media."""
    parent, dataset = Path(parent).resolve(), Path(dataset).resolve()
    check(parent)
    if dataset.exists():
        raise FileExistsError('Use a new revision directory; never overwrite a frozen dataset')
    summary = read(parent / 'summary.json')
    dataset.mkdir(parents=True)
    changed = {}
    sample_files = {'train.jsonl', 'val.jsonl', 'train_4gpu.jsonl', 'memory_probe_4gpu.jsonl',
                    'episode_train.jsonl', 'episode_val.jsonl'}
    for name in summary['plan_sha256']:
        if name not in sample_files:
            shutil.copy2(parent / name, dataset / name)
            continue
        samples = rows(parent / name)
        changed[name] = 0
        for sample in samples:
            if all(v == -100 for v in sample['classification_labels']):
                continue  # Original count-review inputs and supervision are untouched.
            prompt = sample['messages'][0]['content']
            if prompt.count(LEGACY_ASSESSMENT) != 1:
                raise ValueError(f'Expected exactly one legacy assessment sentence in {name}')
            sample['messages'][0]['content'] = prompt.replace(LEGACY_ASSESSMENT, CURRENT_ASSESSMENT, 1)
            changed[name] += 1
        write_rows(dataset / name, samples)
    # Both samples and media plans keep the original absolute image paths.
    # The link also makes the existing per-episode render manifests available.
    (dataset / 'episodes').symlink_to(parent / 'episodes', target_is_directory=True)
    revision = dict(revision='r2', parent_dataset=str(parent), parent_summary_sha256=sha(parent/'summary.json'),
                    old_sentence=LEGACY_ASSESSMENT, new_sentence=CURRENT_ASSESSMENT,
                    changed_rows=changed, media_root=str(parent/'episodes'),
                    labels_targets_and_count_samples_unchanged=True)
    write(dataset / 'prompt_revision.json', revision)
    summary.update(status='rendered_not_token_validated', prompt_revision=revision,
                   plan_sha256={name:sha(dataset/name) for name in [*summary['plan_sha256'], 'prompt_revision.json']})
    write(dataset / 'summary.json', summary)
    return revision


def revise_episode_labels(parent, dataset):
    """Map full-episode NA to zero in a new revision; preserve frozen L2 sources."""
    parent, dataset = Path(parent).resolve(), Path(dataset).resolve()
    check(parent)
    if dataset.exists():
        raise FileExistsError('Use a new revision directory; never overwrite a frozen dataset')
    summary = read(parent / 'summary.json')
    if summary.get('episode_not_applicable_to_zero'):
        raise ValueError('Parent already uses episode-level not_applicable -> 0')
    config = summary['classification_schema']
    groups = config['groups']
    samples = {'train.jsonl', 'val.jsonl', 'train_4gpu.jsonl', 'memory_probe_4gpu.jsonl',
               'episode_train.jsonl', 'episode_val.jsonl'}
    metadata = {'manifest.jsonl', 'training_manifest.jsonl', 'target_provenance.jsonl'}
    dataset.mkdir(parents=True)
    changed = {}
    for name in summary['plan_sha256']:
        if name not in samples | metadata:
            shutil.copy2(parent / name, dataset / name)
            continue
        values = rows(parent / name)
        changed[name] = dict(label_values=0, label_rows=0, prompt_rows=0)
        for value in values:
            labels = value.get('classification_labels')
            if labels is None or all(v == -100 for v in labels):
                continue
            if len(labels) != len(groups):
                raise ValueError('Classification target shape changed')
            replacements = 0
            for i, group in enumerate(groups):
                if group['states'][labels[i]] == 'not_applicable':
                    labels[i] = group['states'].index(0)
                    replacements += 1
            if 'episode_labels' in value:
                value['episode_labels'] = {k: 0 if v == 'not_applicable' else v
                                           for k, v in value['episode_labels'].items()}
                if labels != [g['states'].index(value['episode_labels'][g['name']]) for g in groups]:
                    raise ValueError('Named labels and classification targets disagree')
            changed[name]['label_values'] += replacements
            changed[name]['label_rows'] += bool(replacements)
            if name in samples:
                prompt = value['messages'][0]['content']
                if prompt.count(EPISODE_LABEL_RULES) != 1:
                    raise ValueError(f'Expected one old episode label definition in {name}')
                value['messages'][0]['content'] = prompt.replace(EPISODE_LABEL_RULES, EPISODE_LABEL_RULES_NA0, 1)
                changed[name]['prompt_rows'] += 1
        write_rows(dataset / name, values)
    (dataset / 'episodes').symlink_to(parent / 'episodes', target_is_directory=True)
    distributions = defaultdict(Counter)
    for meta in rows(dataset / 'manifest.jsonl'):
        for name, label in meta['episode_labels'].items():
            distributions[meta['split'] + '.' + name][str(label)] += 1
    revision = dict(parent_dataset=str(parent), parent_summary_sha256=sha(parent / 'summary.json'),
                    mapping={'not_applicable': 0}, scope='full_episode_only', changed=changed,
                    unknown_unchanged=True, l2_source_unchanged=True, count_samples_unchanged=True,
                    language_targets_unchanged=True, classification_schema_unchanged=True,
                    media_root=str(parent / 'episodes'),
                    old_prompt_rules=EPISODE_LABEL_RULES, new_prompt_rules=EPISODE_LABEL_RULES_NA0)
    write(dataset / 'episode_label_revision.json', revision)
    summary.update(status='rendered_not_token_validated', episode_not_applicable_to_zero=True,
                   episode_label_revision=revision, label_distribution=distributions,
                   plan_sha256={name: sha(dataset / name) for name in
                                [*summary['plan_sha256'], 'episode_label_revision.json']})
    write(dataset / 'summary.json', summary)
    return revision


def render_one(dataset, media, reuse_probe):
    from full_episode_probe import make_images
    directory = dataset / 'episodes' / str(media['episode_raw_id'])
    marker = directory / 'sampling.json'
    if marker.exists():
        done = read(marker)
        if done['media_plan'] != media:
            raise ValueError('Rendered episode differs from its frozen media plan')
        if any(sha(path) != done['image_sha256'][path] for path in media['images']):
            raise ValueError('Rendered episode media changed')
        return 'already_rendered'
    if directory.exists():
        raise FileExistsError(f'Uncommitted rendering at {directory}; inspect it before retrying')
    directory.parent.mkdir(parents=True, exist_ok=True)
    # Commit one complete episode atomically. An interruption never leaves a
    # partially populated final media directory that would block normal resume.
    scratch = ROOT/'tmp'/'v7-fullvideo-data-render'
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f"{media['episode_raw_id']}-", dir=scratch) as tmp:
        stage = Path(tmp)
        reused = False
        if reuse_probe and (reuse_probe / 'summary.json').exists():
            s = read(reuse_probe / 'sampling.json')
            if (s['episode_raw_id'] == media['episode_raw_id'] and s['sample_fps'] == 2
                    and s['columns_per_sheet'] == 4 and s['tile_size'] == [320, 180]
                    and s['sample_times_s'] == media['sample_times_s']
                    and all(abs(a-b) < 1e-6 for a,b in zip(s['endpoint_times_s'], media['endpoint_times_s'], strict=True))
                    and s['cameras'] == media['cameras']):
                contract = read(reuse_probe / 'summary.json')
                for rel, digest in contract['dataset_sha256'].items():
                    if rel.startswith('images/') and sha(reuse_probe/rel) != digest:
                        raise ValueError('Reusable probe media changed')
                shutil.copytree(reuse_probe/'images', stage/'images')
                actual, reused = s['actual_camera_times_s'], True
        if not reused:
            images, actual = make_images(stage, media['cameras'], media['sample_times_s'], media['endpoint_times_s'][-1])
            if [p.name for p in images] != [Path(p).name for p in media['images']]:
                raise ValueError('Renderer paths differ from frozen plan')
        write(stage/'sampling.json', dict(media_plan=media, actual_camera_times_s=actual, reused_probe=reused,
              image_sha256={path:sha(stage/'images'/Path(path).name) for path in media['images']}))
        stage.rename(directory)
    return 'reused_probe' if reused else 'rendered'


def render(dataset, workers=4, episode_ids=None, reuse_probe=ROOT/'data/v6_full_episode_2fps_probe_20261208'):
    started = time.monotonic()
    summary = verify_plan(dataset)
    media = rows(dataset/'media_plan.jsonl')
    selected = [m for m in media if not episode_ids or m['episode_raw_id'] in episode_ids]
    if episode_ids and set(episode_ids) != {m['episode_raw_id'] for m in selected}:
        raise ValueError('Unknown selected episode')
    results = Counter()
    # Video decode plus PIL composition crosses Python frequently; separate
    # processes avoid serializing those sections on one interpreter's GIL.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = {pool.submit(render_one, dataset, m, reuse_probe):m['episode_raw_id'] for m in selected}
        for number, future in enumerate(as_completed(pending), 1):
            try:
                results[future.result()] += 1
            except BaseException:
                for queued in pending:
                    queued.cancel()
                raise
            print(f'Rendered {number}/{len(selected)}: episode {pending[future]}', flush=True)
    report = dict(status='rendered_not_token_validated', selected_episodes=len(selected), results=results,
                  elapsed_s=time.monotonic()-started, workers=workers,
                  total_episodes=len(media), completed_episodes=sum((dataset/'episodes'/str(m['episode_raw_id'])/'sampling.json').exists() for m in media))
    write(dataset/'render_report.json', report)
    summary['status'] = ('rendered_not_token_validated' if report['completed_episodes'] == len(media)
                         else 'partially_rendered_not_trainable')
    write(dataset/'summary.json', summary)
    return report


def verify_rendered_episode(dataset, media):
    from PIL import Image
    eid = media['episode_raw_id']
    marker = dataset/'episodes'/str(eid)/'sampling.json'
    if not marker.exists() or read(marker)['media_plan'] != media:
        raise ValueError(f'Episode {eid} has not been fully rendered')
    saved = read(marker)
    image_sizes = Counter()
    for path in media['images']:
        if sha(path) != saved['image_sha256'][path]:
            raise ValueError(f'Episode {eid} media differs from its render contract')
        with Image.open(path) as image:
            width, height = image.size
            image_sizes[f'{width}x{height}'] += 1
            if ((Path(path).name in ('first_views.jpg','last_views.jpg') and (width,height)!=(320,540))
                    or (Path(path).name.startswith('sheet_') and (width not in (320,640,960,1280) or height != 565))):
                raise ValueError(f'Unexpected rendered image dimensions: {path}: {image.size}')
    return image_sizes


_TOKEN_COUNTER = None


def count_sample_tokens(sample):
    global _TOKEN_COUNTER
    if _TOKEN_COUNTER is None:
        from qwen_training_length import TrainingTokenCounter
        _TOKEN_COUNTER = TrainingTokenCounter(MODEL, 512)
    return _TOKEN_COUNTER.count({k:v for k,v in sample.items() if k != 'classification_labels'})


def validate(dataset, max_length=131072, image_max_tokens=512, encoding_workers=4):
    started = time.monotonic()
    summary = verify_plan(dataset)
    if image_max_tokens != 512:
        raise ValueError('This dataset contract requires image_max_tokens=512')
    media = {m['episode_raw_id']:m for m in rows(dataset/'media_plan.jsonl')}
    image_sizes = Counter()
    print(f'Checking SHA256 and dimensions of {summary["image_count"]} rendered images with 16 readers', flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        for sizes in pool.map(lambda m:verify_rendered_episode(dataset,m), media.values()):
            image_sizes.update(sizes)
    os.environ['IMAGE_MAX_TOKEN_NUM'] = str(image_max_tokens)
    budgets = []
    manifests = rows(dataset/'training_manifest.jsonl')
    # Count supervision is the original v5 sample verbatim at the object/string
    # level, with only a classification mask added. Keep this invariant checked.
    _, source_counts = load_source(Path(summary['source_dataset']))
    for split in ('train', 'val'):
        for (_, original), migrated in zip(source_counts[split], rows(dataset/f'count_{split}.jsonl'), strict=True):
            if migrated.pop('classification_labels') != [-100] * len(summary['classification_schema']['groups']) or migrated != original:
                raise ValueError('Count-review inputs or language supervision changed')
    inputs, input_metadata = [], []
    for split in ('train', 'val'):
        for sample, meta in zip(rows(dataset/f'{split}.jsonl'), [m for m in manifests if m['split']==split], strict=True):
            if sample['messages'][0]['content'].count('<image>') != len(sample['images']):
                raise ValueError('Image placeholder count mismatch')
            if meta['kind'] == 'full_episode' and ('observed_actions' in sample['messages'][0]['content'] or 'observed_actions' in sample['messages'][-1]['content']):
                raise ValueError('Unexpected action-history supervision')
            if meta['kind'] == 'full_episode' and (LEGACY_ASSESSMENT in sample['messages'][0]['content']
                    or CURRENT_ASSESSMENT not in sample['messages'][0]['content']):
                raise ValueError('Full-episode prompt must assess checks without requesting language labels')
            if meta['kind'] == 'full_episode' and summary.get('episode_not_applicable_to_zero'):
                if (EPISODE_LABEL_RULES_NA0 not in sample['messages'][0]['content'] or
                        sample['classification_labels'] != meta['classification_labels'] or
                        'not_applicable' in meta['episode_labels'].values() or
                        any(g['states'][label] == 'not_applicable' for g, label in
                            zip(summary['classification_schema']['groups'], sample['classification_labels'], strict=True))):
                    raise ValueError('Episode labels/prompt violate not_applicable -> 0 contract')
            inputs.append(sample)
            input_metadata.append(meta)
    print(f'Encoding {len(inputs)} samples with {encoding_workers} independent CPU processors', flush=True)
    with ProcessPoolExecutor(max_workers=encoding_workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for meta, n in zip(input_metadata, pool.map(count_sample_tokens, inputs, chunksize=4), strict=True):
            if n > max_length:
                raise ValueError(f"Episode {meta['episode_raw_id']} exceeds max_length: {n}")
            budgets.append(dict(episode_raw_id=meta['episode_raw_id'], split=meta['split'], kind=meta['kind'], sequence_tokens=n))
            if len(budgets) % 100 == 0:
                print(f'CPU encoded {len(budgets)} samples; max tokens {max(b["sequence_tokens"] for b in budgets)}', flush=True)
    write_rows(dataset/'sequence_budgets.jsonl', budgets)
    report = dict(status='ready', protocol=PROTOCOL, samples=len(budgets), episodes=len(media), max_length=max_length,
                  image_max_tokens=image_max_tokens, max_sequence_tokens=max(b['sequence_tokens'] for b in budgets),
                  classification_schema=summary['classification_schema'], teacher_history_used=False,
                  sequence_budgets_sha256=sha(dataset/'sequence_budgets.jsonl'),
                  image_content_verified=True, count_source_samples_verified_unchanged=True,
                  full_episode_image_count=sum(image_sizes.values()), full_episode_image_size_counts=image_sizes,
                  elapsed_s=time.monotonic()-started, encoding_workers=encoding_workers)
    write(dataset/'validation_report.json', report)
    summary['status'] = 'ready'
    write(dataset/'summary.json', summary)
    return report


def check(dataset, train_dataset=None, image_tokens=512, max_length=131072):
    dataset = Path(dataset).resolve()
    summary = verify_plan(dataset)
    if summary['classification_schema'] != schema(True):
        raise ValueError('The v7 experiment requires the fixed six-item, 23-dimensional classification schema')
    path = dataset/'validation_report.json'
    if not path.exists() or read(path)['status'] != 'ready':
        raise ValueError('Dataset is only planned/rendered; full CPU token validation is required before training')
    report = read(path)
    if (report['max_length'] != max_length or report['image_max_tokens'] != image_tokens
            or report['max_sequence_tokens'] > max_length
            or report['classification_schema'] != summary['classification_schema']
            or report['sequence_budgets_sha256'] != sha(dataset/'sequence_budgets.jsonl')):
        raise ValueError('Dataset token/label contract differs from requested training settings')
    if train_dataset is not None and Path(train_dataset).resolve() not in {
            dataset/'train_4gpu.jsonl', dataset/'memory_probe_4gpu.jsonl'}:
        raise ValueError('Unpinned training file')
    if (dataset/'video_review_media_manifest.json').exists():
        for item in read(dataset/'video_review_media_manifest.json'):
            if sha(dataset/item['relative_path']) != item['sha256']:
                raise ValueError(f'Frozen video review image changed: {item["relative_path"]}')
    return report


def pin(dataset, output):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    check(dataset)
    output.mkdir(parents=True, exist_ok=True)
    for name in ('summary.json','classification_schema.json','validation_report.json','sequence_budgets.jsonl'):
        target = output/name
        if target.exists() and sha(target) != sha(dataset/name):
            raise ValueError(f'Existing output snapshot differs: {target}')
        shutil.copy2(dataset/name, target)
    for name in ('episode_label_revision.json', 'human_episode_labels.json', 'human_label_revision.json',
                 'human_unknown_overrides.jsonl', 'human_unknown_unresolved.jsonl',
                 'relaxed_unknown_revision.json', 'relaxed_unknown_decisions.jsonl',
                 'unknown_review_context.jsonl', 'relaxed_label_overrides.jsonl', 'remaining_unknown.jsonl',
                 'video_reviews.jsonl', 'video_review_overrides.jsonl', 'video_review_evidence.jsonl',
                 'video_review_remaining_unknown.jsonl', 'video_review_revision.json',
                 'pre_video_review_remaining_unknown.jsonl', 'video_review_media_manifest.json',
                 'video_review_source_videos.jsonl', 'user_video_adjudications.json',
                 'user_video_overrides.jsonl', 'user_video_revision.json',
                 'pre_user_video_remaining_unknown.jsonl'):
        if not (dataset/name).exists():
            continue
        target = output/name
        if target.exists() and sha(target) != sha(dataset/name):
            raise ValueError(f'Existing output snapshot differs: {target}')
        shutil.copy2(dataset/name, target)
    for name in ('fullvideo_joint_dataset.py','aggregate_window_labels.py','full_episode_probe.py','qwen_training_length.py',
                 'qwen35_native_media.py','fullvideo_joint_model.py','fullvideo_joint_plugin.py','preflight_v7.py',
                 'run_v7_experiment.sh','v7_training_config.sh','qwen35_chunked_vision.py','gpu_memory_callback.py',
                 'submit_baige_train.sh','train.sh','train_v7.sh'):
        target = output/'source_snapshot'/'scripts'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha(target) != sha(ROOT/'scripts'/name):
            raise ValueError(f'Existing source snapshot differs: {target}')
        shutil.copy2(ROOT/'scripts'/name, target)
    if (dataset/'human_label_revision.json').exists():
        name = 'revise_fullvideo_human_labels.py'
        target = output/'source_snapshot'/'scripts'/name
        if target.exists() and sha(target) != sha(ROOT/'scripts'/name):
            raise ValueError(f'Existing source snapshot differs: {target}')
        shutil.copy2(ROOT/'scripts'/name, target)
    if (dataset/'relaxed_unknown_revision.json').exists():
        name = 'revise_fullvideo_relaxed_unknowns.py'
        target = output/'source_snapshot'/'scripts'/name
        if target.exists() and sha(target) != sha(ROOT/'scripts'/name):
            raise ValueError(f'Existing source snapshot differs: {target}')
        shutil.copy2(ROOT/'scripts'/name, target)
    if (dataset/'video_review_revision.json').exists():
        name = 'revise_fullvideo_video_reviews.py'
        target = output/'source_snapshot'/'scripts'/name
        if target.exists() and sha(target) != sha(ROOT/'scripts'/name):
            raise ValueError(f'Existing source snapshot differs: {target}')
        shutil.copy2(ROOT/'scripts'/name, target)
    if (dataset/'user_video_revision.json').exists():
        for name in ('revise_fullvideo_adjudications.py','training_exclusions.py'):
            target=output/'source_snapshot'/'scripts'/name
            if target.exists() and sha(target)!=sha(ROOT/'scripts'/name):
                raise ValueError(f'Existing source snapshot differs: {target}')
            shutil.copy2(ROOT/'scripts'/name,target)
    return {'pinned':str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan','revise-prompt','revise-episode-labels','render','validate','check','pin-training'])
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--without-extra-action', action='store_true')
    parser.add_argument('--episode-na-zero', action='store_true',
                        help='For new plans, map episode-level not_applicable to 0; keep source L2 labels')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--encoding-workers', type=int, default=4)
    parser.add_argument('--episode-ids', type=int, nargs='+')
    parser.add_argument('--max-length', type=int, default=131072)
    parser.add_argument('--train-dataset', type=Path)
    parser.add_argument('--image-max-tokens', type=int, default=512)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'plan':
        result = plan(args.dataset, args.source, not args.without_extra_action, args.episode_na_zero)
    elif args.action == 'revise-prompt':
        if args.parent is None:
            parser.error('--parent is required for revise-prompt')
        result = revise_prompt(args.parent, args.dataset)
    elif args.action == 'revise-episode-labels':
        if args.parent is None:
            parser.error('--parent is required for revise-episode-labels')
        result = revise_episode_labels(args.parent, args.dataset)
    elif args.action == 'render':
        result = render(args.dataset.resolve(), args.workers, args.episode_ids)
    elif args.action == 'validate':
        result = validate(args.dataset.resolve(), args.max_length, args.image_max_tokens, args.encoding_workers)
    elif args.action == 'pin-training':
        if args.output is None:
            parser.error('--output is required for pin-training')
        result = pin(args.dataset, args.output)
    else:
        result = check(args.dataset, args.train_dataset, args.image_max_tokens, args.max_length)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
