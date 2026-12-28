import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import v6_dataset as v6


class V6TrainingTests(unittest.TestCase):
    def setUp(self):
        if not (v6.DATASET / 'validation_report.json').exists():
            self.skipTest('v6 dataset must be prepared')
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(('BAIGE_', 'QWEN_', 'QWEN35_'))}
        for key in ['DATASET_DIR', 'OUTPUT_DIR', 'TRAIN_DATASET', 'TUNER_TYPE', 'MAX_STEPS', 'DRY_RUN']:
            self.env.pop(key, None)
        self.env['DRY_RUN'] = '1'

    def command(self, mode):
        text = subprocess.check_output(['bash', 'scripts/run_v6_experiment.sh', mode], cwd=ROOT, env=self.env, text=True)
        line = next(line for line in text.splitlines() if ' sft --model ' in line)
        tokens = shlex.split(line)
        return {tokens[i]: tokens[i+1] for i in range(len(tokens)-1) if tokens[i].startswith('--')}

    def test_training_matches_v5_rank16_recorded_parameters(self):
        args = self.command('train')
        checkpoint = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261203-2300episodes-v5-rank16/v0-20261203-032711/checkpoint-1407/args.json')
        baseline = json.loads(checkpoint.read_text())
        keys = ['lora_rank', 'lora_alpha', 'num_train_epochs', 'per_device_train_batch_size',
                'per_device_eval_batch_size', 'gradient_accumulation_steps', 'learning_rate',
                'weight_decay', 'max_grad_norm', 'seed', 'data_seed', 'warmup_ratio',
                'save_total_limit', 'eval_steps', 'max_length']
        for key in keys:
            self.assertEqual(float(args['--'+key]), float(baseline[key]), key)
        for key in ['model', 'loss_scale', 'lr_scheduler_type', 'optim', 'save_strategy', 'eval_strategy']:
            self.assertEqual(args['--'+key], baseline[key], key)
        for key in ['freeze_vit', 'freeze_aligner', 'gradient_checkpointing', 'use_logits_to_keep']:
            self.assertEqual(args['--'+key], 'true')
        self.assertEqual(args['--dataset'], str(v6.DATASET/'train_4gpu.jsonl'))
        self.assertIn('/liberai-checkpoint/', args['--output_dir'])
        self.assertNotIn('--max_steps', args)

    def test_probe_uses_four_gpu_v5_schedule(self):
        args = self.command('memory-probe')
        self.assertEqual(args['--dataset'], str(v6.DATASET/'memory_probe_4gpu.jsonl'))
        self.assertEqual(args['--eval_strategy'], 'no')
        self.assertEqual(args['--save_strategy'], 'no')
        self.assertEqual(args['--gradient_accumulation_steps'], '1')
        self.assertIn('/output/', args['--output_dir'])

    def test_submission_plan_and_container_dispatch(self):
        for mode in ['train-v6', 'probe-v6']:
            plan = json.loads(subprocess.check_output(['bash', 'scripts/submit_baige_train.sh', mode],
                                                      cwd=ROOT, env=self.env, text=True))
            self.assertFalse(plan['submitted'])
            self.assertEqual(plan['gpus'], 4)
            self.assertEqual(plan['lora_rank'], 16)
            self.assertEqual(plan['lora_alpha'], 64)
            self.assertLessEqual(len(plan['job_name']), 63)
            self.assertEqual(plan['dataset_dir'], str(v6.DATASET))
            self.assertIn('train-v6|probe-v6) experiment_script=scripts/run_v6_experiment.sh', plan['command'])

    def test_pin_and_hash_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'training'
            v6.pin(v6.DATASET, output)
            self.assertEqual(json.loads((output/'prompt_contract.json').read_text()), v6.contract())
            self.assertTrue((output/'qwen_prompt_sources/scripts/prompts/qwen_window_checks_v1.md').exists())
            (output/'v0/checkpoint-1').mkdir(parents=True)
            with self.assertRaises(ValueError):
                v6.pin(v6.DATASET, output)
        with self.assertRaises(ValueError):
            v6.check(v6.DATASET, max_length=1024)
        with self.assertRaises(ValueError):
            v6.check(v6.DATASET, train_dataset=ROOT/'data/unpinned.jsonl')


if __name__ == '__main__':
    unittest.main()
