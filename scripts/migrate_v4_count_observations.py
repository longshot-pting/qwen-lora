"""Publish the v4 dataset with target-blind count supervision and pinned media."""

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import qwen_prompt_builders as prompts
import qwen_protocol as protocol
from export_completed_qwen_batch import (
    artifact_roots, count_samples, digest, read, rows, source_count_locations,
    source_count_map, write, write_rows,
)
from merge_datasets import write_four_gpu_train

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO.parent / 'fine_label_train1000_20261127'
OUTPUT = REPO / 'data/fine_label_train1000_v4_count_observations'
REVISION = prompts.COUNT_REVIEW_REVISION
TRAIN_NAME = 'ei-songlinze-qwen35-sft-20261202-1000episodes-v4-count-observations'
PROBE_NAME = 'ei-songlinze-qwen35-test-20261202-1000episodes-v4-count-observations-memory'
COUNT_SECTION = re.compile(
    r'(?<=Actions requiring a separate repetition-count review:\n).*?(?=\n\nFor each listed action)', re.S)
COUNT_EXAMPLE = re.compile(r'(?<=^  "count_locations": )\[.*\](?=,$)', re.M)


def set_answer(sample, answer):
    sample['messages'][1]['content'] = json.dumps(answer, ensure_ascii=False, separators=(',', ':'))


def update_window(sample, manifest, requirements, locations, reverse_ids, fragment_reviews):
    prompt = sample['messages'][0]['content']
    _, action_lines, example = prompts.template_for(
        protocol.MARKER + '\0{{COUNT_ACTIONS}}\0{{COUNT_EXAMPLE}}', requirements).split('\0')
    prompt, replaced_section = COUNT_SECTION.subn(lambda _: action_lines, prompt)
    prompt, replaced_example = COUNT_EXAMPLE.subn(lambda _: example, prompt)
    if replaced_section != 1 or replaced_example != 1:
        raise ValueError('Expected exactly one main-window count section and example')
    answer = json.loads(sample['messages'][1]['content'])
    existing = {item['action_id']: item['subtask_indexes'] for item in answer['count_locations']}
    projected = []
    for requirement in requirements:
        action = requirement['action_id']
        old = reverse_ids.get(action)
        indexes = []
        for unit in manifest['core_l2_mapping']:
            parent = unit['original_l2_index']
            if parent not in locations[action]:
                continue
            index = unit['index']
            if unit['part_count'] == 1:
                indexes.append(index)
            elif old in existing:
                if index in existing[old]:
                    indexes.append(index)
            else:
                parts = fragment_reviews[manifest['episode_raw_id'], parent]['parts']
                if old in parts[unit['part_index'] - 1]['count_action_ids']:
                    indexes.append(index)
        projected.append(dict(action_id=action, subtask_indexes=indexes))
    answer['count_locations'] = projected
    sample['messages'][0]['content'] = prompt
    set_answer(sample, answer)


class ReusedImages:
    """Link newly admitted count sheets without changing the original assets."""
    def __init__(self, stage, output):
        self.stage = stage
        self.output = output
        self.integrity = {}
        self.inventory = {}

    def add(self, source):
        source = Path(source).resolve(strict=True)
        relative = Path('restored_count_images') / (digest(source) + source.suffix)
        link = self.stage / relative
        if relative not in self.integrity:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(source)
            self.integrity[relative] = dict(path=str(relative), sha256=relative.stem,
                                            size_bytes=source.stat().st_size)
            self.inventory[relative] = dict(source_path=str(source), local_path=str(relative),
                                           size_bytes=source.stat().st_size, method='symlink')
        return str(self.output / relative)


def migrate(source, output):
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    summary = read(source / 'summary.json')
    if not summary.get('strict_windows') or summary.get('dataset_revision') != 'english_sop_quotes_targets_v1':
        raise ValueError('Expected the pinned strict-window v4-en dataset')
    pins = {p['episode_raw_id']: p for p in rows(source / 'selection_manifest.jsonl')}
    sources = {r['episode_raw_id']: r for r in rows(source / 'source_results.jsonl')}
    episodes = {r['episode_raw_id']: r for r in read(source / 'bench_selected.json')}
    old_manifests = rows(source / 'manifest.jsonl')
    fragment_reviews = {(m['episode_raw_id'], m['original_l2_index']): read(source / m['path'])
                        for m in rows(source / 'fragment_review_manifest.jsonl')}
    old_integrity = {m['path']: m for m in rows(source / 'image_integrity.jsonl')}
    analysis = {}
    for eid, result in sources.items():
        sop = episodes[eid]['sop']
        requirements = prompts.count_requirements(sop)
        source_map = source_count_map(result, sop, prompts)
        reverse_ids = {r['action_id']: old for old, r in source_map.items()}
        locations, blocked = source_count_locations(result, requirements, source_map, prompts)
        analysis[eid] = requirements, source_map, reverse_ids, locations, blocked
    rewritten = {'train': [], 'val': []}
    consumed = {eid: set() for eid in sources}
    omitted, changes = [], Counter()
    sample_groups = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.qwen-count-observations-', dir=output.parent) as temp:
        stage = Path(temp) / 'data'
        stage.mkdir()
        extra_assets = ReusedImages(stage, output)
        for split, entries in rewritten.items():
            metadata = [m for m in old_manifests if m['split'] == split]
            examples = rows(source / f'{split}.jsonl')
            if len(metadata) != len(examples):
                raise ValueError('Manifest and samples differ')
            for m, sample in zip(metadata, examples):
                eid = m['episode_raw_id']
                requirements, source_map, reverse_ids, locations, blocked = analysis[eid]
                original = sample['messages'][0]['content']
                if m['kind'] == 'window':
                    update_window(sample, m, requirements, locations, reverse_ids, fragment_reviews)
                    changes['window_prompt_updates'] += original != sample['messages'][0]['content']
                else:
                    old = m['action_id']
                    req = source_map.get(old)
                    if req is None or req['action_id'] in blocked:
                        # Let the same archive check report why this count is unusable.
                        continue
                    if m['required_count'] != req['target_count']:
                        raise ValueError(f'Archived count target changed for {eid}/{old}')
                    action = req['action_id']
                    target = json.loads(sample['messages'][1]['content'])['counts'][0]
                    prompts.parse_count_review({'counts': [{**target, 'action_id': action}]}, [req])
                    windows = [{**w, 'action_id': action} for w in read(m['source_sampling'])['windows']
                               if w['action_id'] == old]
                    sample['messages'][0]['content'] = prompts.count_observation_content([req], windows)
                    set_answer(sample, {'counts': [prompts.observation_target(target, action)]})
                    m = {**m, 'action_id': action, 'source_action_id': old}
                    consumed[eid].add(old)
                    changes['rewritten_count_rows'] += 1
                    changes['renumbered_count_rows'] += old != action
                sample['images'] = [str(output / Path(p).relative_to(source)) for p in sample['images']]
                entries.append((m, sample))
            for eid, pin in pins.items():
                if pin['split'] != split:
                    continue
                result = sources[eid]
                _, source_map, _, _, blocked = analysis[eid]
                if all(item['action_id'] in consumed[eid] for item in result['count_review']):
                    continue
                records, exclusions = count_samples(
                    result, artifact_roots(result, pin['source_result_path']), source_map, extra_assets, prompts,
                    blocked=blocked, skip=consumed[eid])
                for metadata, sample in records:
                    entries.append((dict(episode_raw_id=eid, split=split, protocol=protocol.PROTOCOL,
                                         **metadata), sample))
                    changes['restored_count_rows'] += 1
                    changes['restored_fractional_targets'] += metadata['required_count'] % 1 != 0
                omitted.extend(dict(episode_raw_id=eid, **item) for item in exclusions)

        for name in ('images', 'rendered', 'rendered_strict'):
            (stage / name).symlink_to(source / name, target_is_directory=True)
        regenerated = {
            'train.jsonl', 'val.jsonl', 'train_4gpu.jsonl', 'manifest.jsonl', 'prompt_contract.json',
            'omitted_count_examples.jsonl', 'image_integrity.jsonl', 'memory_probe.jsonl',
            'memory_probe_4gpu.jsonl', 'memory_probe_manifest.jsonl', 'sequence_budgets.jsonl',
            'token_budget_plan.json', 'validation_report.json', 'training_v4_config.json', 'README.txt',
            'asset_manifest.jsonl',
        }
        for name, expected in summary['dataset_sha256'].items():
            if name in regenerated:
                continue
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
            if digest(target) != expected:
                raise ValueError(f'Source snapshot changed: {name}')
        integrity = {**old_integrity, **{str(k): v for k, v in extra_assets.integrity.items()}}
        used = set()
        for split, entries in rewritten.items():
            examples = [sample for _, sample in entries]
            counts = Counter(m['kind'] for m, _ in entries)
            for m, sample in entries:
                if sample['messages'][0]['content'].count('<image>') != len(sample['images']):
                    raise ValueError('Count image captions differ from the archived media')
                used.update(str(Path(p).relative_to(output)) for p in sample['images'])
                sample_groups.append(m)
            write_rows(stage / f'{split}.jsonl', examples)
            summary['counts'][split].update(samples=len(examples), windows=counts['window'],
                                           count_reviews=counts['count_review'])
            if split == 'train':
                summary['train_4gpu'] = write_four_gpu_train(stage, examples)
        write_rows(stage / 'manifest.jsonl', sample_groups)
        write_rows(stage / 'asset_manifest.jsonl',
                   [*rows(source / 'asset_manifest.jsonl'), *extra_assets.inventory.values()])
        write_rows(stage / 'image_integrity.jsonl', [integrity[p] for p in sorted(used)])
        write_rows(stage / 'omitted_count_examples.jsonl', omitted)
        contract = protocol.contract()
        write(stage / 'prompt_contract.json', contract)
        protocol.snapshot(stage / 'qwen_prompt_sources')
        config = read(source / 'training_v4_config.json')
        config.update(prompt_contract_sha256=contract['sha256'], dataset_directory=str(output),
                      prompt_revision=REVISION, dataset_revision=REVISION, train_job_name=TRAIN_NAME,
                      memory_probe_job_name=PROBE_NAME, training_samples=summary['counts']['train']['samples'],
                      training_samples_4gpu=summary['train_4gpu']['samples'],
                      validation_samples=summary['counts']['val']['samples'], training_submitted=False)
        steps = -(-config['training_samples_4gpu'] // config['effective_batch_size'])
        config.update(expected_optimizer_steps_per_epoch=steps, expected_optimizer_steps=3 * steps)
        write(stage / 'training_v4_config.json', config)
        write(stage / 'count_migration.json', dict(source=str(source), revision=REVISION, **changes,
                                                  omitted_count_rows=len(omitted), teacher_calls=0))
        summary.update(prompt_contract=contract, prompt_revision=REVISION, dataset_revision=REVISION,
                       count_review_revision=REVISION, omitted_count_examples=len(omitted),
                       dataset_directory=str(output), qwen_source_snapshot=str(output / 'qwen_prompt_sources'),
                       active_count_migration_record='count_migration.json',
                       incompatible_count_policy='Require a matching archived action and visual evidence for count SFT.')
        for name in ('train.jsonl', 'val.jsonl', 'manifest.jsonl', 'asset_manifest.jsonl', 'image_integrity.jsonl'):
            if digest(source / name) != summary['dataset_sha256'][name]:
                raise ValueError(f'Source snapshot changed: {name}')
        summary['dataset_sha256'] = {str(p.relative_to(stage)): digest(p) for p in stage.rglob('*')
            if p.is_file() and not p.is_symlink()}
        write(stage / 'summary.json', summary)
        stage.rename(output)
    return dict(changes, output=str(output), omitted_count_rows=len(omitted), counts=summary['counts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(migrate(args.source, args.output), ensure_ascii=False, indent=2))
