"""v8: freeze the reviewed v7 targets with six binary classification groups.

Only the classification contract and its prompt wording change. Images, split,
all six reviewed labels, evidence answers and count rows are inherited exactly.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import time

import fullvideo_joint_dataset as v7

ROOT = v7.ROOT
PARENT = ROOT / 'data/fine_label_v7_fullvideo_joint_20261210_user_review'
DATASET = ROOT / 'data/fine_label_v8_fullvideo_binary_20261211'
PROTOCOL = 'fullvideo_binary_v8_v1'
CHECK_NAMES = ('object_error', 'object_visible', 'wrong_order', 'wrong_execution',
               'extra_action', 'final_omission')
BINARY_RULES = (
    'For every check, episode labels are 0 (pass: no failure) or 1 (fail: failure). '
    'Each check is an independent two-class decision. '
    'Absence of an applicable operation does not itself establish an error; assess omission independently. '
    'object_visible=1 means a visibility failure.')
SAMPLE_FILES = ('train.jsonl', 'val.jsonl', 'train_4gpu.jsonl', 'episode_train.jsonl',
                'episode_val.jsonl', 'memory_probe_4gpu.jsonl', 'count_train.jsonl', 'count_val.jsonl')
SOURCE_FILES = (
    'fullvideo_binary_dataset.py', 'fullvideo_binary_model.py', 'fullvideo_binary_plugin.py',
    'fullvideo_joint_dataset.py', 'aggregate_window_labels.py', 'full_episode_probe.py',
    'qwen_training_length.py', 'qwen35_native_media.py', 'qwen35_chunked_vision.py',
    'preflight_v8.py', 'run_v8_experiment.sh', 'train_v8.sh', 'v8_training_config.sh',
    'current_training_dataset.sh', 'gpu_memory_callback.py', 'training_exclusions.py',
    'submit_baige_train.sh')


def schema():
    return dict(groups=[dict(name=n, states=[0, 1], state_names=['pass', 'fail'],
                             offset=2*i, size=2) for i, n in enumerate(CHECK_NAMES)],
                output_dim=12, ignore_index=-100, labels_field='classification_labels')


def validate_targets(targets, *, count=False):
    if (not isinstance(targets, list) or len(targets) != 6 or
            any(type(v) is not int for v in targets) or
            (targets != [-100]*6 if count else any(v not in (0, 1) for v in targets))):
        raise ValueError('Expected six binary targets, or six -100 values for count rows')


def revise_sample(sample):
    result = copy.deepcopy(sample)
    count = result.get('classification_labels') == [-100]*6
    validate_targets(result.get('classification_labels'), count=count)
    if count:
        return result
    prompt = result['messages'][0]['content']
    old = 'Use unknown when it could have happened unseen. '
    if prompt.count(v7.EPISODE_LABEL_RULES_NA0) != 1 or prompt.count(old) != 1:
        raise ValueError('Unexpected parent prompt; binary migration requires the frozen reviewed v7 contract')
    prompt = prompt.replace(f'Protocol: {v7.PROTOCOL}', f'Protocol: {PROTOCOL}', 1)
    prompt = prompt.replace(v7.EPISODE_LABEL_RULES_NA0, BINARY_RULES).replace(old, '')
    result['messages'][0]['content'] = prompt
    answer = v7.json.loads(result['messages'][-1]['content'])
    expected = {n for n, label in zip(CHECK_NAMES, result['classification_labels']) if label == 1}
    if set(answer['error_evidence']) != expected:
        raise ValueError('Each positive label must have its own expected/observed evidence')
    for evidence in answer['error_evidence'].values():
        if not evidence or any(not e.get('expected') or not e.get('observed') for e in evidence):
            raise ValueError('Empty evidence for a failed check')
    return result


def migrate(parent=PARENT, dataset=DATASET):
    parent, dataset = Path(parent).resolve(), Path(dataset).resolve()
    v7.check(parent)
    if dataset.exists():
        raise FileExistsError(dataset)
    # Validate everything before creating an independent immutable export.
    for name in SAMPLE_FILES:
        for sample in v7.rows(parent/name):
            revise_sample(sample)
    dataset.mkdir(parents=True)
    for source in parent.iterdir():
        if source.is_file():
            shutil.copy2(source, dataset/source.name)
    for name in ('episodes', 'video_review_media'):
        (dataset/name).symlink_to((parent/name).resolve(), target_is_directory=True)
    for name in SAMPLE_FILES:
        v7.write_rows(dataset/name, [revise_sample(s) for s in v7.rows(parent/name)])
    # Count JSONL is byte-for-byte frozen, including serialization.
    for name in ('count_train.jsonl', 'count_val.jsonl'):
        shutil.copy2(parent/name, dataset/name)
    for name in ('manifest.jsonl', 'training_manifest.jsonl', 'target_provenance.jsonl'):
        for meta in v7.rows(parent/name):
            if meta.get('kind') != 'count_review':
                validate_targets(meta['classification_labels'])
    summary = v7.read(parent/'summary.json')
    revision = dict(parent_dataset=str(parent), parent_summary_sha256=v7.sha(parent/'summary.json'),
                    parent_files_sha256={name: v7.sha(parent/name) for name in SAMPLE_FILES},
                    parent_schema=v7.read(parent/'classification_schema.json'),
                    labels_unchanged=True, splits_unchanged=True, images_unchanged=True,
                    evidence_answers_unchanged=True, count_rows_unchanged=True,
                    prompt_changes=['protocol name', 'six binary states', 'remove unknown omission instruction'],
                    pretrained_base=str(v7.MODEL), continued_from_v7_checkpoint=False)
    v7.write(dataset/'binary_revision.json', revision)
    v7.write(dataset/'classification_schema.json', schema())
    summary.update(version='v8', protocol=PROTOCOL, classification_schema=schema(),
                   status='needs_cpu_validation', binary_revision=revision)
    summary['plan_sha256'] = {n: v7.sha(dataset/n) for n in [*summary['plan_sha256'], 'binary_revision.json']}
    v7.write(dataset/'summary.json', summary)
    # A copied v7 report cannot certify a changed prompt.
    v7.write(dataset/'validation_report.json', dict(status='needs_cpu_validation', protocol=PROTOCOL))
    return dict(dataset=str(dataset), status=summary['status'], output_dim=12)


def verify_plan(dataset):
    dataset = Path(dataset).resolve()
    summary = v7.read(dataset/'summary.json')
    if summary['protocol'] != PROTOCOL or summary['classification_schema'] != schema():
        raise ValueError('Expected v8 six-group binary12 contract')
    for name, digest in summary['plan_sha256'].items():
        if v7.sha(dataset/name) != digest:
            raise ValueError(f'Changed dataset plan: {name}')
    for name, digest in summary['source_sha256'].items():
        if v7.sha(Path(summary['source_dataset'])/name) != digest:
            raise ValueError(f'Changed original L2 source: {name}')
    return summary


def verify_inheritance(dataset):
    """Compare every exported row against the exact reviewed parent migration."""
    dataset = Path(dataset).resolve()
    revision = v7.read(dataset/'binary_revision.json')
    parent = Path(revision['parent_dataset'])
    if v7.sha(parent/'summary.json') != revision['parent_summary_sha256']:
        raise ValueError('Reviewed parent summary changed')
    v7.check(parent)
    for name, digest in revision['parent_files_sha256'].items():
        if v7.sha(parent/name) != digest:
            raise ValueError(f'Reviewed parent changed: {name}')
        for original, migrated in zip(v7.rows(parent/name), v7.rows(dataset/name), strict=True):
            if revise_sample(original) != migrated:
                raise ValueError(f'v8 changed a reviewed target, image or answer: {name}')
    for name in ('manifest.jsonl', 'training_manifest.jsonl', 'target_provenance.jsonl',
                 'media_plan.jsonl', 'count_manifest.jsonl', 'train_episode_ids.json', 'val_episode_ids.json',
                 'count_train.jsonl', 'count_val.jsonl'):
        if v7.sha(parent/name) != v7.sha(dataset/name):
            raise ValueError(f'v8 must preserve parent {name}')
    from training_exclusions import REGISTRY
    blocked = {e['episode_raw_id'] for e in v7.read(REGISTRY)['episodes']}
    train, val = (set(v7.read(dataset/f'{s}_episode_ids.json')) for s in ('train', 'val'))
    if train & val or train & blocked:
        raise ValueError('Split leakage or globally excluded training episode')
    return revision


def validate(dataset=DATASET, workers=4):
    started = time.monotonic()
    dataset = Path(dataset).resolve()
    summary = verify_plan(dataset)
    verify_inheritance(dataset)
    metas = v7.rows(dataset/'training_manifest.jsonl')
    samples = [s for split in ('train', 'val') for s in v7.rows(dataset/f'{split}.jsonl')]
    if len(samples) != len(metas):
        raise ValueError('Training manifest alignment differs')
    os.environ['IMAGE_MAX_TOKEN_NUM'] = '512'
    budgets = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for meta, n in zip(metas, pool.map(v7.count_sample_tokens, samples, chunksize=4), strict=True):
            if n > 131072:
                raise ValueError(f'Episode {meta["episode_raw_id"]} exceeds max_length: {n}')
            budgets.append(dict(episode_raw_id=meta['episode_raw_id'], split=meta['split'],
                                kind=meta['kind'], sequence_tokens=n))
            if len(budgets) % 250 == 0:
                print(f'CPU encoded {len(budgets)}/{len(samples)}; max {max(b["sequence_tokens"] for b in budgets)}', flush=True)
    v7.write_rows(dataset/'sequence_budgets.jsonl', budgets)
    parent_report = v7.read(Path(summary['binary_revision']['parent_dataset'])/'validation_report.json')
    report = dict(status='ready', protocol=PROTOCOL, samples=len(budgets), episodes=sum(summary['episode_rows'].values()),
                  max_length=131072, image_max_tokens=512, max_sequence_tokens=max(b['sequence_tokens'] for b in budgets),
                  classification_schema=schema(), sequence_budgets_sha256=v7.sha(dataset/'sequence_budgets.jsonl'),
                  teacher_history_used=False, count_source_samples_verified_unchanged=True,
                  evidence_supervision_complete=True, unknown_targets=0, parent_rows_verified=True,
                  image_verification='Unchanged image paths, media plan and frozen parent content validation',
                  parent_validation_report_sha256=v7.sha(Path(summary['binary_revision']['parent_dataset'])/'validation_report.json'),
                  parent_image_content_verified=parent_report['image_content_verified'],
                  cpu_reencoded_samples=len(budgets), elapsed_s=time.monotonic()-started)
    v7.write(dataset/'validation_report.json', report)
    summary['status'] = 'ready'
    v7.write(dataset/'summary.json', summary)
    return report


def check(dataset=DATASET, train_dataset=None, image_tokens=512, max_length=131072):
    dataset = Path(dataset).resolve()
    summary = verify_plan(dataset)
    report = v7.read(dataset/'validation_report.json')
    if (summary['status'] != 'ready' or report['status'] != 'ready' or report['protocol'] != PROTOCOL or
            report['classification_schema'] != schema() or image_tokens != 512 or max_length != 131072 or
            report['max_sequence_tokens'] > max_length or report['max_length'] != max_length or
            report['image_max_tokens'] != image_tokens or
            report['sequence_budgets_sha256'] != v7.sha(dataset/'sequence_budgets.jsonl')):
        raise ValueError('v8 requires full CPU validation of the binary prompt and frozen token budgets')
    if train_dataset is not None and Path(train_dataset).resolve() not in {
            dataset/'train_4gpu.jsonl', dataset/'memory_probe_4gpu.jsonl'}:
        raise ValueError('Unpinned training file')
    verify_inheritance(dataset)
    return report


def pin(dataset, output):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    check(dataset)
    def frozen_copy(source, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and v7.sha(target) != v7.sha(source):
            raise ValueError(f'Existing snapshot differs: {target}')
        shutil.copy2(source, target)
    # Include review provenance as well as split, targets and exact training inputs.
    for source in dataset.iterdir():
        if source.is_file():
            frozen_copy(source, output/'dataset_snapshot'/source.name)
    for name in ('summary.json', 'classification_schema.json', 'validation_report.json', 'sequence_budgets.jsonl'):
        frozen_copy(dataset/name, output/name)
    for name in SOURCE_FILES:
        frozen_copy(ROOT/'scripts'/name, output/'source_snapshot/scripts'/name)
    return dict(pinned=str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['migrate', 'validate', 'check', 'pin-training'])
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--train-dataset', type=Path)
    parser.add_argument('--image-max-tokens', type=int, default=512)
    parser.add_argument('--max-length', type=int, default=131072)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'migrate':
        result = migrate(args.parent, args.dataset)
    elif args.action == 'validate':
        result = validate(args.dataset, args.workers)
    elif args.action == 'check':
        result = check(args.dataset, args.train_dataset, args.image_max_tokens, args.max_length)
    else:
        if args.output is None:
            parser.error('--output is required')
        result = pin(args.dataset, args.output)
    print(v7.json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
