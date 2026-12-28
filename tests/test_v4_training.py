"""Versioned training launchers and their optimization settings."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO.parents[3]/'liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261123-600episodes-v3/v0-20261123-125959/args.json'
V5_DATASET = REPO / 'data/fine_label_v5_20261202_count_fps421'


def v5_training_options(output):
    command = shlex.split(next(line for line in output.splitlines() if ' sft --model ' in line))
    plugin_index = command.index('--external_plugins')
    fields = dict(zip(command[2:plugin_index:2], command[3:plugin_index:2], strict=True))
    fields['--external_plugins'] = command[plugin_index + 1:]
    return fields


class V4TrainingTests(unittest.TestCase):
    def run_script(self, script, *args):
        env = {k:v for k,v in os.environ.items() if not k.startswith(('BAIGE_', 'QWEN_'))}
        for name in ('DATASET_DIR','TRAIN_DATASET','OUTPUT_DIR','MEMORY_PROBE_OUTPUT','MODEL_ID',
                     'IMAGE_MAX_TOKEN_NUM','NPROC_PER_NODE','TRAIN_BATCH_SIZE','EVAL_BATCH_SIZE',
                     'GRAD_ACCUM','EPOCHS','LEARNING_RATE','LR_SCHEDULER_TYPE','WARMUP_RATIO',
                     'OPTIM','WEIGHT_DECAY','MAX_GRAD_NORM','SEED','DATA_SEED','LORA_RANK',
                     'LORA_ALPHA','GRADIENT_CHECKPOINTING','PACKING','MAX_LENGTH','MAX_STEPS',
                     'SAVE_STRATEGY','SAVE_TOTAL_LIMIT','EVAL_STRATEGY','EVAL_STEPS','TRAIN_SHUFFLE',
                     'SWIFT_BIN','USE_LOGITS_TO_KEEP','QWEN35_VISION_CHUNK_PATCHES','TUNER_TYPE'):
            env.pop(name,None)
        env['DRY_RUN']='1'
        return subprocess.check_output(['bash',str(REPO/'scripts'/script),*args],
                                       cwd=REPO,env=env,text=True)

    def test_cloud_modes_use_v4_names_dataset_visual_cap_and_entrypoint(self):
        for mode in ('train-v4','probe-v4'):
            with self.subTest(mode=mode):
                plan=json.loads(self.run_script('submit_baige_train.sh',mode))
                self.assertFalse(plan['submitted'])
                self.assertEqual(plan['gpus'],4)
                self.assertEqual(plan['image_max_token_num'],512)
                self.assertTrue(plan['dataset_dir'].endswith('/data/fine_label_train1000_v4_count_observations'))
                self.assertIn('1000episodes-v4',plan['job_name'])
                self.assertIn('scripts/run_v4_experiment.sh',plan['command'])

    def test_local_training_command_preserves_recorded_v3_hyperparameters(self):
        if not BASELINE.is_file():
            self.skipTest('Recorded v3 args.json is not mounted')
        old=json.loads(BASELINE.read_text())
        output=self.run_script('run_v4_experiment.sh','train')
        command=shlex.split(next(line for line in output.splitlines() if ' sft --model ' in line))
        fields={command[i][2:]:command[i+1] for i in range(2,len(command),2)}
        keys=('model','tuner_type','num_train_epochs','per_device_train_batch_size',
              'per_device_eval_batch_size','gradient_accumulation_steps','learning_rate',
              'lr_scheduler_type','optim','weight_decay','max_grad_norm','seed','data_seed',
              'gradient_checkpointing','packing','lora_rank','lora_alpha','freeze_vit',
              'freeze_aligner','max_length','torch_dtype','save_strategy','eval_strategy',
              'eval_steps','save_total_limit','warmup_ratio','enable_thinking',
              'add_non_thinking_prefix','loss_scale','use_logits_to_keep',
              'dataset_num_proc','dataloader_num_workers','logging_steps','truncation_strategy')
        for key in keys:
            with self.subTest(key=key):
                expected=old[key]
                actual=fields[key]
                if isinstance(expected,bool): self.assertEqual(actual,str(expected).lower())
                elif isinstance(expected,(int,float)): self.assertEqual(float(actual),expected)
                else:self.assertEqual(actual,expected)
        self.assertEqual([fields['target_modules']],old['target_modules'])
        self.assertIn('IMAGE_MAX_TOKEN_NUM=512',output)
        self.assertTrue(fields['dataset'].endswith('/data/fine_label_train1000_v4_count_observations/train_4gpu.jsonl'))
        self.assertIn('1000episodes-v4',fields['output_dir'])
        self.assertNotIn('--resume_from_checkpoint',command)

    def test_v5_baige_routes_train_and_probe_to_the_v5_dataset(self):
        dataset = V5_DATASET
        if not dataset.is_dir():
            self.skipTest('v5 dataset is not mounted')
        for mode, suffix in (('train-v5', 'v5'), ('probe-v5', 'v5-memory')):
            with self.subTest(mode=mode):
                plan = json.loads(self.run_script('submit_baige_train.sh', mode))
                self.assertFalse(plan['submitted'])
                self.assertEqual(plan['gpus'], 4)
                self.assertEqual(plan['image_max_token_num'], 512)
                self.assertEqual(Path(plan['dataset_dir']), dataset)
                self.assertTrue(plan['job_name'].endswith(suffix))
                self.assertIn('train-v5|probe-v5) experiment_script=scripts/run_v5_experiment.sh', plan['command'])

    def test_v5_local_train_and_probe_use_distinct_training_lists(self):
        dataset = V5_DATASET
        if not dataset.is_dir():
            self.skipTest('v5 dataset is not mounted')
        for mode, name in (('train', 'train_4gpu.jsonl'), ('memory-probe', 'memory_probe_4gpu.jsonl')):
            with self.subTest(mode=mode):
                output = self.run_script('run_v5_experiment.sh', mode)
                fields = v5_training_options(output)
                self.assertEqual(Path(fields['--dataset']), dataset / name)
                self.assertEqual(Path(fields['--val_dataset']), dataset / 'val.jsonl')
                self.assertEqual(fields['--max_length'], '65536')
                self.assertEqual(fields['--callbacks'], 'rank_memory')
                self.assertEqual([Path(path).name for path in fields['--external_plugins']],
                                 ['gpu_memory_callback.py', 'qwen35_chunked_vision.py'])
                self.assertIn('QWEN35_VISION_CHUNK_PATCHES=16384', output)
                if mode == 'train':
                    self.assertEqual(fields['--learning_rate'], '1e-4')
                    self.assertEqual(fields['--gradient_accumulation_steps'], '4')
                    self.assertEqual(fields['--eval_steps'], '100')
                    self.assertEqual(fields['--save_total_limit'], '3')
                    self.assertNotIn('--resume_from_checkpoint', fields)
                else:
                    self.assertEqual(fields['--max_steps'], '4')
                    self.assertEqual(fields['--save_strategy'], 'no')
                    self.assertEqual(fields['--eval_strategy'], 'no')
                    self.assertTrue(fields['--output_dir'].endswith('v5-memory'))

    def test_v5_rank16_preserves_scaling_and_other_training_settings(self):
        if not V5_DATASET.is_dir():
            self.skipTest('v5 dataset is not mounted')
        for mode, cloud_mode, suffix in (
            ('train', 'train-v5-rank16', 'v5-rank16'),
            ('memory-probe', 'probe-v5-rank16', 'v5-rank16-memory'),
        ):
            with self.subTest(mode=mode):
                plan = json.loads(self.run_script('submit_baige_train.sh', cloud_mode))
                self.assertFalse(plan['submitted'])
                self.assertEqual((plan['gpus'], plan['lora_rank'], plan['lora_alpha']), (4, 16, 64))
                self.assertTrue(plan['job_name'].endswith(suffix))
                self.assertIn('experiment_args=(rank16)', plan['command'])
                launches = []
                for variant in ((), ('rank16',)):
                    output = self.run_script('run_v5_experiment.sh', mode, *variant)
                    launches.append(v5_training_options(output))
                baseline, ablation = launches
                baseline_lora = (int(baseline.pop('--lora_rank')), int(baseline.pop('--lora_alpha')))
                ablation_lora = (int(ablation.pop('--lora_rank')), int(ablation.pop('--lora_alpha')))
                self.assertEqual((baseline_lora, ablation_lora), ((8, 32), (16, 64)))
                self.assertEqual(baseline_lora[1] / baseline_lora[0], ablation_lora[1] / ablation_lora[0])
                self.assertNotEqual(baseline.pop('--output_dir'), ablation['--output_dir'])
                self.assertTrue(ablation.pop('--output_dir').endswith(suffix))
                self.assertEqual(baseline, ablation)

    def test_v5_launchers_resolve_shared_nvcc_for_runtime_only_pods(self):
        cuda_root = REPO / '.cache/cuda-11.8'
        if not V5_DATASET.is_dir() or not (cuda_root / 'bin/nvcc').is_file():
            self.skipTest('Shared v5 dataset and CUDA compiler are required')
        with patch.dict(os.environ, CUDA_HOME='/missing-cuda-toolkit'):
            for mode in ('train', 'memory-probe'):
                for script, variant in [('run_v5_experiment.sh', ['full']), ('run_v5_native_video.sh', [])]:
                    with self.subTest(mode=mode, script=script):
                        output = self.run_script(script, mode, *variant)
                        self.assertIn(f'CUDA_HOME={cuda_root}', output.splitlines())

    def test_v5_full_uses_eight_gpus_and_replays_probe_after_update(self):
        if not V5_DATASET.is_dir():
            self.skipTest('v5 dataset is not mounted')
        for action, mode, filename in [('train', 'train', 'train_4gpu.jsonl'),
                                       ('probe', 'memory-probe', 'memory_probe_4gpu.jsonl')]:
            with self.subTest(action=action):
                plan = json.loads(self.run_script('submit_baige_train.sh', action + '-v5-full'))
                self.assertEqual((plan['gpus'], plan['image_max_token_num']), (8, 512))
                self.assertEqual(Path(plan['dataset_dir']), V5_DATASET)
                self.assertIn('experiment_args=(full)', plan['command'])
                output = self.run_script('run_v5_experiment.sh', mode, 'full')
                fields = v5_training_options(output)
                expected = {'--tuner_type': 'full', '--deepspeed': 'zero2', '--freeze_llm': 'false',
                            '--freeze_vit': 'true', '--freeze_aligner': 'true', '--learning_rate': '1e-5',
                            '--gradient_accumulation_steps': '2', '--per_device_train_batch_size': '1',
                            '--num_train_epochs': '1', '--max_length': '65536', '--torch_dtype': 'bfloat16',
                            '--gradient_checkpointing': 'true', '--use_logits_to_keep': 'true'}
                for key, value in expected.items():
                    self.assertEqual(fields[key], value, key)
                self.assertFalse({'--lora_rank', '--lora_alpha', '--target_modules', '--adapters'} & fields.keys())
                self.assertEqual(Path(fields['--dataset']), V5_DATASET / filename)
                self.assertEqual(Path(fields['--val_dataset']), V5_DATASET / 'val.jsonl')
                self.assertEqual(Path(fields['--output_dir']).name, plan['job_name'])
                self.assertIn('QWEN35_VISION_CHUNK_PATCHES=16384', output)
                self.assertIn('NPROC_PER_NODE=8', output.splitlines())
                self.assertEqual(Path(fields['--external_plugins'][-1]).name, 'qwen35_chunked_vision.py')
                if action == 'probe':
                    with Path(fields['--dataset']).open() as stream:
                        self.assertEqual(sum(1 for _ in stream), 16)
                    self.assertEqual(fields['--max_steps'], '2')
                    self.assertEqual(fields['--train_dataloader_shuffle'], 'false')
                    self.assertEqual((fields['--save_strategy'], fields['--eval_strategy']), ('no', 'no'))
                else:
                    self.assertNotIn('--max_steps', fields)
                    self.assertEqual((fields['--save_strategy'], fields['--eval_steps']), ('epoch', '100'))

    def test_native_video_rank16_uses_baseline_optimization(self):
        if not (REPO / 'data/v5_native_video_rank16/native_video.json').is_file():
            self.skipTest('Prepared native video dataset is not mounted')
        original = v5_training_options(self.run_script('run_v5_experiment.sh', 'train', 'rank16'))
        native = v5_training_options(self.run_script('run_v5_native_video.sh', 'train'))
        for key in ('--dataset', '--val_dataset', '--output_dir', '--external_plugins'):
            self.assertNotEqual(original.pop(key), native.pop(key))
        self.assertEqual(original, native)
        for action in ('train', 'probe'):
            plan = json.loads(self.run_script('submit_baige_train.sh', action + '-v5-video-rank16'))
            self.assertEqual((plan['submitted'], plan['gpus'], plan['video_spatial_tokens']), (False, 4, 256))
            self.assertIn('experiment_script=scripts/run_v5_native_video.sh', plan['command'])


if __name__=='__main__': unittest.main()
