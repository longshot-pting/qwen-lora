"""Freeze the v5-video merger experiment and validate it on CPU."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from check_v5_native_video import check
from training_exclusions import digest, materialize

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/'
    'ei-songlinze-qwen35-sft-20261205-v5-video-rank16-retry2/v0-20261205-142100/checkpoint-1407')
NAME = 'ei-songlinze-qwen35-sft-20261211-v5-video-r16-merger'


def run(command, output):
    env = dict(os.environ, DRY_RUN='1', OMP_NUM_THREADS='2')
    for name in ('OUTPUT_DIR', 'MEMORY_PROBE_OUTPUT', 'TRAIN_DATASET', 'MAX_STEPS', 'TRAIN_SHUFFLE'):
        env.pop(name, None)
    result = subprocess.run(command, cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    output.write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}); see {output}')
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/v5_native_video_rank16')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp' / NAME)
    parser.add_argument('--snapshot-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    counts = check(args.dataset)
    training, exclusions = materialize(args.dataset / 'train_4gpu.jsonl')
    baseline = json.loads((BASELINE / 'args.json').read_text())
    baseline_adapter = json.loads((BASELINE / 'adapter_config.json').read_text())
    preview = run(['bash', 'scripts/run_v5_video_merger.sh', 'train'], output / 'train_command.txt')
    run(['bash', 'scripts/run_v5_video_merger.sh', 'memory-probe'], output / 'probe_command.txt')
    tokens = shlex.split(next(s for s in preview.splitlines() if ' sft ' in s))
    options = {}
    for i, token in enumerate(tokens):
        if token.startswith('--'):
            end = next((j for j in range(i + 1, len(tokens)) if tokens[j].startswith('--')), len(tokens))
            options[token[2:]] = tokens[i + 1:end]
    if options['target_regex'] != [baseline_adapter['target_modules']]:
        raise ValueError('LLM LoRA targets differ from the baseline adapter')
    same = {}
    for key in ('model', 'tuner_type', 'lora_rank', 'lora_alpha', 'lora_dropout',
                'learning_rate', 'num_train_epochs', 'per_device_train_batch_size',
                'per_device_eval_batch_size', 'gradient_accumulation_steps',
                'seed', 'data_seed', 'warmup_ratio', 'lr_scheduler_type', 'optim',
                'weight_decay', 'max_grad_norm', 'gradient_checkpointing', 'packing',
                'freeze_vit', 'max_length', 'truncation_strategy', 'save_strategy',
                'save_total_limit', 'eval_strategy', 'eval_steps', 'use_logits_to_keep',
                'enable_thinking', 'add_non_thinking_prefix', 'loss_scale'):
        selected = options[key][0]
        expected = baseline[key]
        if isinstance(expected, bool):
            matches = selected == str(expected).lower()
        elif isinstance(expected, (int, float)):
            matches = float(selected) == expected
        else:
            matches = selected == expected
        if not matches:
            raise ValueError(f'Unexpected baseline difference: {key}: {selected} vs {expected}')
        same[key] = expected
    if (options['freeze_aligner'] != ['false']
            or options['modules_to_save'] != ['model.visual.merger']
            or options['aligner_lr'] != ['1e-5'] or options['optimizer'] != ['multimodal']):
        raise ValueError('Missing full merger settings')
    if options['dataset'] != [str(training)]:
        raise ValueError('Training does not use the reviewed exclusion manifest')
    plans = {}
    for mode in ('train', 'probe'):
        plans[mode] = json.loads(run(['bash', 'scripts/submit_baige_train.sh', f'{mode}-v5-video-merger'],
                                    output / f'{mode}_submission.json'))
        assert plans[mode]['gpus'] == 4 and plans[mode]['submitted'] is False
        assert len(plans[mode]['job_name']) <= 63
    sources = {}
    names = ['scripts/run_v5_video_merger.sh', 'scripts/train_v5_video_merger.sh',
             'scripts/preflight_v5_video_merger.py', 'scripts/qwen35_merger_training.py',
             'scripts/run_v5_native_video.sh', 'scripts/v5_training_config.sh',
             'scripts/submit_baige_train.sh', 'scripts/qwen35_native_template.py',
             'scripts/qwen35_native_chunks.py', 'scripts/qwen35_native_media.py', 'scripts/qwen35_native_layout.py',
             'scripts/gpu_memory_callback.py', 'scripts/training_exclusions.py',
             'tests/test_v5_video_merger.py', 'data/training_exclusions.json',
             'doc/training_v5_video_merger.md', 'AGENTS.md']
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT / 'scripts/prompts').glob('*')) if p.is_file()]
    for name in names:
        source = ROOT / name
        destination = output / 'sources' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        sources[name] = digest(source)
    for source, name in ((training, 'train_4gpu.jsonl'), (args.dataset / 'val.jsonl', 'val.jsonl'),
                         (args.dataset / 'native_video.json', 'native_video.json'),
                         (BASELINE / 'args.json', 'baseline_args.json'),
                         (BASELINE / 'adapter_config.json', 'baseline_adapter_config.json')):
        shutil.copy2(source, output / name)
    results = {}
    if not args.snapshot_only:
        run([str(ROOT / '.venv/bin/python'), '-m', 'unittest', 'discover', '-s', 'tests',
             '-p', 'test_v5_video_merger.py', '-v'], output / 'cpu_integration.log')
        results['merger_gradient_optimizer_save_reload'] = 'passed'
        with (output / 'native_encoding.log').open('w') as stream, redirect_stdout(stream):
            results['native_encoding'] = check(args.dataset, encode=True)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                  status='snapshot_only' if args.snapshot_only else 'cpu_preflight_passed',
                  submitted=False, gpu_used=False, production_weights_loaded=False,
                  baseline_checkpoint=str(BASELINE), initialization=baseline['model'],
                  counts=counts, unchanged_settings=same,
                  intentional_changes=dict(freeze_aligner=False, modules_to_save=['model.visual.merger'],
                      aligner_lr=1e-5, optimizer='multimodal', merger_optimizer_dtype='float32',
                      vision='frozen chunked ViT + checkpointed trainable merger'),
                  training_exclusions=exclusions, expected_training_steps=1407,
                  expected_checkpoints=[469, 938, 1407], source_sha256=sources,
                  runtime_environment={n: os.environ[n] for n in (
                      'AIHC_JOB_NAME', 'DATASET_DIR', 'TRAIN_DATASET', 'OUTPUT_DIR', 'MAX_STEPS',
                      'EPOCHS', 'GRAD_ACCUM', 'SAVE_STRATEGY', 'EVAL_STRATEGY') if n in os.environ},
                  validation_sha256=digest(args.dataset / 'val.jsonl'),
                  software={n: version(n) for n in ('torch', 'transformers', 'peft', 'ms-swift')},
                  checks=results)
    (output / 'preflight.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status=report['status'], output=str(output),
                         unchanged_settings=len(same), training_rows=exclusions['training_rows'],
                         removed_rows=exclusions['removed_rows'], submitted=False), indent=2))


if __name__ == '__main__':
    main()
