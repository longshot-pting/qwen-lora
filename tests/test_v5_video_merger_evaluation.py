"""Real PEFT load/generation checks on CPU, without production weights."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ.setdefault('QWEN35_VISION_CHUNK_PATCHES', '16')
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
import evaluate
import v5_video_merger_benchmark as benchmark


def tiny_model():
    config = Qwen3_5Config(
        text_config=dict(vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, layer_types=['full_attention'] * 2, use_cache=False,
            rope_parameters={'rope_type': 'default', 'rope_theta': 10000.,
                             'partial_rotary_factor': 1., 'mrope_section': [1, 1, 2]}),
        vision_config=dict(hidden_size=32, intermediate_size=64, depth=2, num_heads=4,
                           out_hidden_size=32, patch_size=2, num_position_embeddings=16),
        image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123,
        pad_token_id=0, eos_token_id=127)
    config._attn_implementation = 'eager'
    return Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16)


class MergerEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_engine_preserves_fp32_merger_and_native_generation(self):
        torch.manual_seed(42)
        base = tiny_model()
        initial = copy.deepcopy(base.state_dict())
        base.model.visual.merger.float()
        reference = get_peft_model(base, LoraConfig(r=16, lora_alpha=64,
            target_modules=r'^model\.language_model\..*\.(q_proj|v_proj)$',
            modules_to_save=['model.visual.merger'], task_type='CAUSAL_LM')).eval()
        active = reference.get_base_model().model.visual.merger.modules_to_save['default']
        with torch.no_grad():
            active.norm.weight.add_(1e-5)  # Deliberately not representable in BF16.
            active.linear_fc1.weight.add_(3e-6)
        pixels = torch.randn(52, 24).to(torch.bfloat16)
        grid = torch.tensor([[13, 2, 2]])
        with tempfile.TemporaryDirectory() as folder:
            reference.save_pretrained(folder)
            restored_base = tiny_model()
            restored_base.load_state_dict(initial)
            with patch('swift.get_model_processor', return_value=(restored_base, object())), \
                 patch('swift.get_template', return_value=SimpleNamespace()), \
                 patch('swift.infer_engine.TransformersEngine', side_effect=lambda model, **kw: SimpleNamespace(model=model)):
                engine = evaluate.load_engine('tiny', Path(folder), torch_dtype='bfloat16',
                    max_length=128, vision_chunk_patches=16, native_video=True)
            restored = engine.model
            loaded = restored.get_base_model().model.visual.merger.modules_to_save['default']
            for expected, actual in zip(active.parameters(), loaded.parameters()):
                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(expected, actual, atol=0, rtol=0)
            with torch.inference_mode():
                observed = restored.get_base_model().model.get_video_features(pixels, grid, return_dict=True)
                with torch.autocast('cpu', dtype=torch.bfloat16):
                    expected = reference.get_base_model().model.get_video_features(pixels, grid, return_dict=True)
            torch.testing.assert_close(observed.pooler_output[0], expected.pooler_output[0], atol=0, rtol=0)
            ids = torch.tensor([[1, 122] + [121] * 13 + [123, 3]])
            with torch.inference_mode():
                result = restored.generate(input_ids=ids, pixel_values_videos=pixels,
                    video_grid_thw=grid, max_new_tokens=2, do_sample=False, use_cache=False)
            self.assertGreater(result.shape[-1], ids.shape[-1])
            self.assertFalse(any(p.requires_grad for p in restored.parameters()))

    def test_benchmark_plan_covers_same_40_episodes_once(self):
        from v5_video_merger_config import CHECKPOINT, BENCHMARK_BUNDLE
        args = SimpleNamespace(adapter=CHECKPOINT, bundle=BENCHMARK_BUNDLE,
                               output=ROOT / 'tmp/merger-test-unused', max_new_tokens=8192)
        plan = benchmark.make_plan(args)
        ids = [eid for shard in plan['workers'] for eid in shard['episode_ids']]
        self.assertEqual(len(ids), 40)
        self.assertEqual(len(set(ids)), 40)
        truth = benchmark.data.rows(BENCHMARK_BUNDLE / 'ground_truth.jsonl')
        self.assertEqual(set(ids), {r['episode_raw_id'] for r in truth})
        self.assertFalse(plan['fingerprint']['teacher_history_used'])
        self.assertEqual(plan['models'][0]['media'], 'videos')
        self.assertEqual(plan['models'][0]['checkpoint'], str(CHECKPOINT))

    def test_validation_workers_receive_full_merger_flag(self):
        import evaluate_v4_episodes as shared
        from v5_video_merger_config import CHECKPOINT, VIDEO_DATASET, VALIDATION_BUNDLE
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(devices='0,1,2,3', input_bundle=VALIDATION_BUNDLE,
                native_video_dataset=VIDEO_DATASET, dataset_dir=VIDEO_DATASET,
                teacher_repo=ROOT.parent / 'glove_sop_nonsense_quality_check',
                output_dir=Path(folder), max_new_tokens=8192, model=shared.MODEL,
                adapter=CHECKPOINT, vision_chunk_patches=16384, full_merger=True)
            plan = dict(workers=[dict(worker=i, episode_ids=[]) for i in range(4)])
            commands = []
            def popen(command, **kwargs):
                commands.append(command)
                return SimpleNamespace(poll=lambda: 0, wait=lambda **kw: 0)
            with patch('torch.cuda.device_count', return_value=4), \
                 patch.object(shared.subprocess, 'Popen', side_effect=popen):
                shared.orchestrate(args, plan)
            self.assertEqual(len(commands), 4)
            for command in commands:
                self.assertIn('--full-merger', command)
                self.assertIn('--native-video-dataset', command)
                self.assertEqual(command[command.index('--adapter') + 1], str(CHECKPOINT))


if __name__ == '__main__':
    unittest.main()
