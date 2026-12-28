"""Freeze the 27B DDP experiment and encode representative 512x448 inputs on CPU."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess

from check_v5_native_video import check
from training_exclusions import digest, materialize

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.8-27B')


def preview(command, path):
    env = dict(os.environ, DRY_RUN='1', OMP_NUM_THREADS='2')
    for key in ('OUTPUT_DIR', 'MEMORY_PROBE_OUTPUT', 'TRAIN_DATASET', 'MAX_STEPS', 'TRAIN_SHUFFLE'):
        env.pop(key, None)
    result = subprocess.run(command, cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    path.write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f'Preview failed; see {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--snapshot-only', action='store_true')
    parser.add_argument('--variant', choices=['ddp', 'hsdp2'], default='ddp')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    counts = check(args.dataset)
    config = json.loads((MODEL / 'config.json').read_text())
    assert config['architectures'] == ['Qwen3_5ForConditionalGeneration']
    assert config['text_config']['num_hidden_layers'] == 64
    training, exclusions = materialize(args.dataset / 'train_4gpu.jsonl')
    probe, probe_exclusions = materialize(args.dataset / 'memory_probe_4gpu.jsonl')
    if args.variant == 'hsdp2':
        from hsdp2_experiment import prepare_probe, topology, validate_config
        validate_config(ROOT / 'scripts/v5_video_27b_hsdp2.json')
        # Use the same path selected by the execution entrypoint.
        probe_source = ROOT / 'tmp/ei-songlinze-qwen35-test-20261214-v5-27b-r16-448-hsdp2-memory/inputs/memory_probe_4gpu.jsonl'
        prepare_probe(args.dataset / 'memory_probe_4gpu.jsonl', probe_source)
        probe, probe_exclusions = materialize(probe_source)
    sources = {}
    names = ['scripts/v5_video_27b_config.sh', 'scripts/run_v5_video_27b.sh',
             'scripts/preflight_v5_video_27b.py', 'scripts/train.sh', 'scripts/submit_baige_train.sh',
             'scripts/qwen35_native_layout.py', 'scripts/qwen35_native_media.py',
             'scripts/qwen35_native_template.py', 'scripts/qwen35_native_chunks.py',
             'scripts/check_v5_native_video.py', 'scripts/prepare_v5_native_video_448.py',
             'scripts/prepare_v5_native_video.py', 'scripts/gpu_memory_callback.py',
             'scripts/training_exclusions.py', 'scripts/current_training_dataset.sh',
             'scripts/v5_training_config.sh', 'data/training_exclusions.json',
             'doc/training_v5_video_27b_448.md', 'AGENTS.md']
    if args.variant == 'hsdp2':
        names += ['scripts/v5_video_27b_hsdp2.json', 'scripts/run_v5_video_27b_hsdp2.sh',
                  'scripts/hsdp2_experiment.py', 'scripts/hsdp2_runtime.py', 'scripts/baige_hsdp_job.py',
                  'tests/check_hsdp2_distributed.py', 'doc/training_v5_video_27b_hsdp2.md']
    names += [str(p.relative_to(ROOT)) for p in (ROOT / 'scripts/prompts').glob('*') if p.is_file()]
    for name in names:
        destination = output / 'sources' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
        sources[name] = digest(ROOT / name)
    for source, name in [(training, 'train_4gpu.jsonl'), (probe, 'memory_probe_4gpu.jsonl'),
                         (args.dataset / 'val.jsonl', 'val.jsonl'),
                         (args.dataset / 'native_video.json', 'native_video.json')]:
        shutil.copy2(source, output / name)
    for name in ('config.json', 'preprocessor_config.json', 'video_preprocessor_config.json',
                 'tokenizer_config.json', 'chat_template.jinja'):
        target = output / 'model_metadata' / name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(MODEL / name, target)
    checks = {}
    if not args.snapshot_only:
        if args.variant == 'hsdp2':
            from hsdp2_experiment import validate_trainer_bridge
            checks['trainer_fsdp_bridge'] = validate_trainer_bridge(ROOT / 'scripts/v5_video_27b_hsdp2.json')
        suffix = '-hsdp2' if args.variant == 'hsdp2' else ''
        runner = 'run_v5_video_27b_hsdp2.sh' if args.variant == 'hsdp2' else 'run_v5_video_27b.sh'
        for action in ('train', 'memory-probe'):
            command_file = output / f'{action}_command.txt'
            preview(['bash', f'scripts/{runner}', action], command_file)
            if args.variant == 'hsdp2':
                tokens = shlex.split(next(s for s in command_file.read_text().splitlines() if ' sft ' in s))
                for key, value in {'--fsdp': str(ROOT / 'scripts/v5_video_27b_hsdp2.json'),
                                   '--gradient_checkpointing': 'false', '--save_only_model': 'false',
                                   '--gradient_accumulation_steps': '4'}.items():
                    assert tokens[tokens.index(key) + 1] == value, (action, key)
                assert 'hsdp2_contract' in tokens
        for action in ('train', 'probe'):
            path = output / f'{action}_submission.json'
            preview(['bash', 'scripts/submit_baige_train.sh', f'{action}-v5-video-27b{suffix}'], path)
            plan = json.loads(path.read_text())
            assert plan['submitted'] is False and plan['gpus'] == 4
            assert plan['video_spatial_tokens'] == 224 and len(plan['job_name']) <= 63
            if args.variant == 'hsdp2':
                assert plan['dp_shard_size'] == 2 and plan['dp_replicate_size'] == 2
                assert plan['gradient_accumulation_steps'] == 4
                assert plan['memory_gib'] == 512 and plan['cpu_cores'] == 64
                assert plan['replicas'] == 1 and plan['shared_memory_gib'] == 64
                job = json.loads(Path(plan['job_file']).read_text())
                resources = {item['name']: item['quantity'] for item in job['jobSpec']['resources']}
                assert resources == plan['resources']
                assert resources[plan['gpu_resource']] == 4 and resources['memory'] == 512
        os.environ['MODEL_ID'] = str(MODEL)
        with (output / 'native_encoding.log').open('w') as log, redirect_stdout(log):
            checks['native_encoding'] = check(args.dataset, encode=True)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        status='snapshot_only' if args.snapshot_only else 'cpu_preflight_passed',
        submitted=False, gpu_used=False, production_weights_loaded=False,
        initialization=str(MODEL), variant=args.variant,
        distributed='FSDP2 HSDP; two shards x two replicas' if args.variant == 'hsdp2' else 'DDP; complete BF16 base on each GPU',
        frame_size=[512, 448], video_spatial_tokens=224, counts=counts,
        training_exclusions=exclusions, probe_exclusions=probe_exclusions,
        expected_training_steps=1407, expected_checkpoints=[469, 938, 1407],
        source_sha256=sources, software={n: version(n) for n in ('torch', 'transformers', 'peft', 'ms-swift', 'accelerate')},
        checks=checks, gpu_memory_status='not measured',
        runtime_environment={k: os.environ[k] for k in ('MODEL_ID', 'TRAIN_DATASET', 'OUTPUT_DIR',
            'VAL_DATASET', 'MAX_STEPS', 'EPOCHS', 'GRAD_ACCUM', 'EVAL_STEPS') if k in os.environ})
    if args.variant == 'hsdp2':
        report['topology'] = topology()
        report['checkpoint_format'] = 'sharded DCP model/Adam states plus standard LoRA adapter'
        report['parallelism_environment'] = {k: v for k, v in os.environ.items()
            if k.startswith(('PARALLELISM_CONFIG_', 'FSDP_')) or k == 'ACCELERATE_USE_PARALLELISM_CONFIG'}
        for name in ('cpu_distributed', 'cpu_bf16'):
            result = output / name / 'result.json'
            if result.exists():
                report['checks'][name] = dict(result=json.loads(result.read_text()),
                                              path=str(result), sha256=digest(result))
    (output / 'preflight.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status=report['status'], output=str(output),
        training_rows=exclusions['training_rows'], checks=checks, submitted=False), indent=2))


if __name__ == '__main__':
    main()
