"""Freeze common v5 validation inputs and launch a pinned v5 closed-loop evaluation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import evaluate_v4_episodes as evaluation


REPO = evaluation.REPO
DEFAULT_BUNDLE = REPO / 'data/fine_label_v5_eval_20261203'
DEFAULT_PREFLIGHT = REPO / 'output/v5_episode_evaluation_preflight_20261203'
VARIANTS = {
    'rank8': (8, 32, 'ei-songlinze-qwen35-sft-20261203-2300episodes-v5'),
    'rank16': (16, 64, 'ei-songlinze-qwen35-sft-20261203-2300episodes-v5-rank16'),
}
FULL_STEP = 938
FULL_CHECKPOINT = (evaluation.CHECKPOINT_ROOT / 'ei-songlinze-qwen35-sft-20261207-v5-full-3ep'
                   / 'v0-20261207-144808' / f'checkpoint-{FULL_STEP}')
FULL_JOB = 'ei-songlinze-qwen35-test-20261208-v5-full-epoch2-closedloop'
COUNT_POLICY = {'up_to_60': 4, 'up_to_120': 2, 'over_120': 1}
VISION_CHUNK_PATCHES = 16384


def checkpoint_metadata(checkpoint, rank, alpha, step, max_steps, *, verify_weights=False):
    args = evaluation.read(checkpoint / 'args.json')
    state = evaluation.read(checkpoint / 'trainer_state.json')
    adapter = evaluation.read(checkpoint / 'adapter_config.json')
    weights = checkpoint / 'adapter_model.safetensors'
    if (state['global_step'], state['max_steps']) != (step, max_steps):
        raise ValueError(f'Unexpected trainer step in {checkpoint}')
    if (args['lora_rank'], args['lora_alpha']) != (rank, alpha) or (adapter['r'], adapter['lora_alpha']) != (rank, alpha):
        raise ValueError(f'Unexpected LoRA parameters in {checkpoint}')
    if (args['model'] != adapter['base_model_name_or_path'] or not Path(args['model']).is_dir()
            or args['save_strategy'] != 'epoch' or not weights.is_file() or not weights.stat().st_size):
        raise ValueError(f'Incomplete adapter or incompatible model configuration: {checkpoint}')
    if verify_weights:
        from safetensors import safe_open
        with safe_open(weights, framework='pt', device='cpu') as archive:
            if not archive.keys():
                raise ValueError(f'No adapter tensors in {weights}')
    return args


def checked_run(path, variant):
    rank, alpha, _ = VARIANTS[variant]
    candidates = [p for p in path.glob('v*/checkpoint-*') if (p / 'trainer_state.json').is_file()]
    if len({p.parent for p in candidates}) != 1:
        raise ValueError(f'Expected a single training version with saved checkpoints under {path}')
    reference = max(candidates, key=lambda p: int(p.name.split('-')[-1])).resolve()
    step = int(reference.name.split('-')[-1])
    final_step = evaluation.read(reference / 'trainer_state.json')['max_steps']
    args = checkpoint_metadata(reference, rank, alpha, step, final_step)
    if step > final_step or len(args['val_dataset']) != 1:
        raise ValueError(f'Cannot pin a final step and validation dataset for {path}')
    summary_path = path / 'training_dataset_summary.json'
    summary = evaluation.read(summary_path)
    contract = evaluation.read(path / 'prompt_contract.json')
    if summary['prompt_contract'] != contract:
        raise ValueError(f'Prompt contract differs from the checkpoint training summary in {path}')
    return dict(rank=rank, alpha=alpha, model=args['model'], training_run=str(path),
                training_summary_sha256=evaluation.sha(summary_path), final_step=final_step,
                dataset_dir=str(Path(args['val_dataset'][0]).parent.resolve()),
                reference_checkpoint=str(reference),
                checkpoint=str(reference.parent / f'checkpoint-{final_step}')), summary


def prepare(bundle, runs):
    if bundle.exists():
        raise FileExistsError(bundle)
    variants, summaries = {}, {}
    for variant, run in runs.items():
        variants[variant], summaries[variant] = checked_run(run.resolve(), variant)
    summary = summaries['rank8']
    if (summaries['rank16'] != summary or
            {variants[v]['model'] for v in variants} != {evaluation.MODEL} or
            len({v['dataset_dir'] for v in variants.values()}) != 1 or
            len({v['final_step'] for v in variants.values()}) != 1):
        raise ValueError('The rank-8 and rank-16 jobs do not share the same validation contract')
    if summary.get('count_sampling_policy') != COUNT_POLICY or not summary.get('strict_windows'):
        raise ValueError('Expected the strict80 v5 validation data and its 4/2/1 FPS count policy')
    import qwen_protocol as qwen
    for variant in variants.values():
        archive = Path(variant['training_run']) / 'qwen_prompt_sources'
        for key, local in qwen.source_paths().items():
            if evaluation.sha(archive / local.relative_to(REPO / 'scripts')) != summary['prompt_contract']['sources'][key]:
                raise ValueError(f'Archived prompt source changed: {archive}/{local.name}')
    if qwen.contract() != summary['prompt_contract']:
        raise ValueError('Local prompt contract differs from the frozen prompt used for reference parsing')

    dataset = Path(variants['rank8']['dataset_dir'])
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.v5_eval_', dir=bundle.parent) as scratch:
        stage = Path(scratch) / 'bundle'
        inputs = stage / 'inputs'
        pins = evaluation.restore_inputs(dataset, summary, inputs, files=evaluation.V5_SNAPSHOT_FILES)
        groups = evaluation.read_groups(inputs)
        cohorts = evaluation.v5_cohorts(inputs, groups)
        catalog = evaluation.build_catalog(inputs, groups)
        check_counts = dict(episode_count=len(groups), reference_rows=sum(map(len, groups.values())))
        if (check_counts != dict(episode_count=summary['validation_episodes'], reference_rows=summary['counts']['val']['samples'])
                or len(cohorts['cross_version']) != summary['approved_split']['cross_version_episodes']):
            raise ValueError('Frozen reference coverage differs from the training dataset')
        media = evaluation.asset_fingerprints(groups, catalog)
        images = {p for group in groups.values() for row in group for p in row['sample']['images']}
        integrity = {str(dataset / row['path']): row['size_bytes']
                     for row in evaluation.rows(inputs / 'image_integrity.jsonl')}
        if any(media[p]['bytes'] != integrity.get(p) for p in images):
            raise ValueError('Frozen validation image sizes differ from training-time records')
        evaluation.write(stage / 'media_stats.json', media)
        manifest = dict(version=1, protocol=evaluation.V5_PROTOCOL, **check_counts,
            counts=dict(Counter(row['manifest']['kind'] for group in groups.values() for row in group)),
            cohorts={name: dict(episodes=len(ids), reference_rows=sum(len(groups[eid]) for eid in ids))
                     for name, ids in cohorts.items()},
            prompt_contract=summary['prompt_contract'], count_sampling_policy=COUNT_POLICY,
            vision_chunk_patches=VISION_CHUNK_PATCHES, inputs=pins,
            media=dict(images=len(images), videos=len(media)-len(images), sha256=evaluation.sha(stage/'media_stats.json')),
            variants=variants)
        evaluation.write(stage / 'bundle.json', manifest)
        stage.rename(bundle)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def load_bundle(bundle, variant):
    manifest = evaluation.read(bundle / 'bundle.json')
    if (manifest['protocol'] != evaluation.V5_PROTOCOL or
            set(manifest['inputs']) != set(evaluation.V5_SNAPSHOT_FILES) or
            manifest['count_sampling_policy'] != COUNT_POLICY):
        raise ValueError('Invalid v5 validation bundle')
    for name, entry in manifest['inputs'].items():
        if evaluation.sha(bundle / 'inputs' / name) != entry['sha256']:
            raise ValueError(f'Frozen v5 validation input changed: {name}')
    if evaluation.sha(bundle / 'media_stats.json') != manifest['media']['sha256']:
        raise ValueError('Frozen media inventory changed')
    if variant == 'full':
        baseline = manifest['variants']['rank16']
        run = FULL_CHECKPOINT.parent.parent
        spec = {k: baseline[k] for k in ('model', 'training_summary_sha256', 'dataset_dir', 'final_step')}
        spec.update(training_run=str(run), checkpoint=str(FULL_CHECKPOINT), reference_checkpoint=str(FULL_CHECKPOINT))
        if evaluation.read(run / 'prompt_contract.json') != manifest['prompt_contract']:
            raise ValueError('Full checkpoint prompt contract differs from the frozen v5 bundle')
    else:
        spec = manifest['variants'][variant]
    run = Path(spec['training_run'])
    if evaluation.sha(run / 'training_dataset_summary.json') != spec['training_summary_sha256']:
        raise ValueError(f'Training summary changed: {run}')
    return manifest, spec


def selected_checkpoint(spec, *, full=False):
    checkpoint = Path(spec['checkpoint'])
    if full:
        args = evaluation.read(checkpoint / 'args.json')
        expected = dict(model=spec['model'], tuner_type='full', freeze_vit=True, freeze_aligner=True,
                        freeze_llm=False, num_train_epochs=3, val_dataset=[str(Path(spec['dataset_dir']) / 'val.jsonl')])
        state = evaluation.read(checkpoint / 'trainer_state.json')
        if (any(args.get(k) != v for k, v in expected.items()) or
                (state['global_step'], state['max_steps'], state['epoch']) != (FULL_STEP, spec['final_step'], 2)):
            raise ValueError(f'Expected the end-of-epoch-2 v5 full checkpoint: {checkpoint}')
        evaluation.full_model_files(checkpoint)
        return checkpoint
    required = ('trainer_state.json', 'args.json', 'adapter_config.json', 'adapter_model.safetensors')
    if not all((checkpoint / name).is_file() for name in required):
        return None
    args = checkpoint_metadata(checkpoint, spec['rank'], spec['alpha'],
                               spec['final_step'], spec['final_step'], verify_weights=True)
    if args['model'] != spec['model'] or args['val_dataset'] != [str(Path(spec['dataset_dir']) / 'val.jsonl')]:
        raise ValueError(f'Final checkpoint training inputs differ from the prepared bundle: {checkpoint}')
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'describe', 'preflight', 'run', 'resume', 'merge'))
    parser.add_argument('--bundle-dir', type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument('--variant', choices=(*VARIANTS, 'full'), default='rank8')
    parser.add_argument('--rank8-run', type=Path, default=evaluation.CHECKPOINT_ROOT / VARIANTS['rank8'][2])
    parser.add_argument('--rank16-run', type=Path, default=evaluation.CHECKPOINT_ROOT / VARIANTS['rank16'][2])
    parser.add_argument('--require-checkpoint', '--require-final', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--devices')
    parser.add_argument('--max-new-tokens', type=int, default=8192)
    args = parser.parse_args()
    bundle = args.bundle_dir.resolve()
    if args.action == 'prepare':
        prepare(bundle, {'rank8': args.rank8_run, 'rank16': args.rank16_run})
        return
    manifest, spec = load_bundle(bundle, args.variant)
    full = args.variant == 'full'
    checkpoint = selected_checkpoint(spec, full=full)
    if checkpoint is None and (args.require_checkpoint or args.action in ('run', 'resume', 'merge')):
        parser.error(f'Selected checkpoint is not ready: {spec["checkpoint"]}')
    if args.action == 'describe':
        print(json.dumps(dict(variant=args.variant, checkpoint=spec['checkpoint'], checkpoint_ready=checkpoint is not None,
            bundle=str(bundle), episodes=manifest['episode_count'], reference_rows=manifest['reference_rows'],
            cohorts=manifest['cohorts']), ensure_ascii=False))
        return
    if args.action == 'preflight':
        checkpoint = checkpoint or Path(spec['reference_checkpoint'])
        default_preflight = REPO / 'output' / (FULL_JOB + '-preflight') if full else DEFAULT_PREFLIGHT / args.variant
        output = args.output_dir or default_preflight
        print(f'CPU preflight uses {checkpoint}; production is pinned to {spec["checkpoint"]}.', flush=True)
    else:
        suffix = '-rank16' if args.variant == 'rank16' else ''
        job = FULL_JOB if full else f'ei-songlinze-qwen35-test-20261203-2300episodes-v5{suffix}-closedloop'
        output = args.output_dir or REPO / 'output' / job
    model_args = ['--full-model', str(checkpoint)] if full else ['--adapter', str(checkpoint), '--model', spec['model']]
    command = [sys.executable, '-u', str(REPO/'scripts/evaluate_v4_episodes.py'),
               *model_args, '--dataset-dir', spec['dataset_dir'],
               '--input-bundle', str(bundle), '--vision-chunk-patches', str(manifest['vision_chunk_patches']),
               '--output-dir', str(output), '--max-new-tokens', str(args.max_new_tokens)]
    if args.devices:
        command += ['--devices', args.devices]
    command.extend({'preflight': ['--plan-only'], 'resume': ['--resume'], 'merge': ['--merge-only']}.get(args.action, []))
    if args.action == 'preflight' and (output / 'episode_plan.json').is_file():
        command.append('--resume')
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
