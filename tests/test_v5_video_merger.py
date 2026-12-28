"""CPU checks of the actual PEFT/Swift merger gradient and serialization path."""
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
from peft import LoraConfig, PeftModel, get_peft_model
from swift.optimizers.multimodal import MultimodalOptimizerCallback
from swift.template.templates.qwen import Qwen3_5Template
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
import qwen35_merger_training as plugin


def tiny_model():
    config = Qwen3_5Config(
        text_config=dict(vocab_size=128, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8, layer_types=['full_attention'] * 2, use_cache=False,
                         rope_parameters={'rope_type': 'default', 'rope_theta': 10000.,
                                          'partial_rotary_factor': 1., 'mrope_section': [1, 1, 2]}),
        vision_config=dict(hidden_size=32, intermediate_size=64, depth=2, num_heads=4,
                           out_hidden_size=32, patch_size=2, num_position_embeddings=16),
        image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123)
    config._attn_implementation = 'eager'
    base = Qwen3_5ForConditionalGeneration(config)
    base.model_meta = SimpleNamespace(model_arch=SimpleNamespace(
        vision_tower=['model.visual'], aligner=['model.visual.merger'],
        language_model=['model.language_model', 'lm_head']))
    return base


def attach(base):
    return get_peft_model(base, LoraConfig(r=16, lora_alpha=64, lora_dropout=0.05,
        target_modules=r'^(model\.language_model(?=\.).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj))$',
        modules_to_save=['model.visual.merger'], task_type='CAUSAL_LM'))


class MergerTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_chunk_outputs_and_all_merger_gradients_match_unchunked(self):
        torch.manual_seed(42)
        reference = tiny_model().model.visual.requires_grad_(False)
        reference.merger.requires_grad_(True)
        actual = copy.deepcopy(reference)
        # Swift can install this hook for gradient checkpointing even on frozen ViT.
        actual.patch_embed.register_forward_hook(lambda m, a, out: out.requires_grad_(True))
        pixels = torch.randn(52, 24)
        grid = torch.tensor([[3, 4, 4], [1, 2, 2]])
        original = Qwen3_5VisionModel.forward.__wrapped__
        expected = original(reference, pixels, grid, return_dict=True)
        expected.pooler_output.square().sum().backward()
        calls = []
        actual.patch_embed.register_forward_pre_hook(lambda m, a: calls.append(torch.is_grad_enabled()))
        with patch.dict(os.environ, QWEN35_VISION_CHUNK_PATCHES='16'):
            observed = actual(pixels, grid)
            torch.testing.assert_close(observed.pooler_output, expected.pooler_output, atol=1e-6, rtol=1e-5)
            observed.pooler_output.square().sum().backward()
        self.assertEqual(calls, [False] * 4)
        self.assertFalse(observed.last_hidden_state.requires_grad)
        for (name, param), (_, ref) in zip(actual.named_parameters(), reference.named_parameters()):
            if name.startswith('merger.'):
                self.assertGreater(torch.count_nonzero(param.grad).item(), 0, name)
                torch.testing.assert_close(param.grad, ref.grad, atol=1e-6, rtol=1e-5)
            else:
                self.assertIsNone(param.grad, name)

    def test_swift_tuner_prepares_fp32_merger_before_ddp(self):
        from swift.pipelines.train.tuner import TunerMixin
        folder = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/'
                      'ei-songlinze-qwen35-sft-20261205-v5-video-rank16-retry2/'
                      'v0-20261205-142100/checkpoint-1407')
        values = json.loads((folder / 'args.json').read_text())
        values.update(is_adapter=True, modules_to_save=['model.visual.merger'],
                      target_modules=json.loads((folder / 'adapter_config.json').read_text())['target_modules'])
        model = TunerMixin.prepare_model(SimpleNamespace(**values), tiny_model().to(torch.bfloat16))
        merger = plugin.merger_parameters(model)
        self.assertEqual(len(merger), 6)
        self.assertTrue(all(p.dtype == torch.float32 for p in merger.values()))
        self.assertTrue(all(not p.requires_grad for n, p in model.named_parameters()
                            if '.visual.' in n and '.merger.' not in n))

    def test_swift_scatter_optimizer_update_and_adapter_roundtrip(self):
        torch.manual_seed(42)
        base = tiny_model().to(torch.bfloat16)
        initial = copy.deepcopy(base.state_dict())
        model = attach(base).train()
        merger = plugin.validate_trainables(model)
        model.base_model.model.model.language_model.gradient_checkpointing_enable()
        args = SimpleNamespace(learning_rate=1e-4, aligner_lr=1e-5, vit_lr=None,
            weight_decay=.1, optim='adamw_torch', adam_beta1=.9, adam_beta2=.999,
            adam_epsilon=1e-8, optim_args=None)
        # Exercise Swift's real multimodal parameter grouping implementation.
        optimizer = MultimodalOptimizerCallback(args, SimpleNamespace(model=model)).create_optimizer()
        grouped = {id(p): g for g in optimizer.param_groups for p in g['params']}
        for n, p in model.named_parameters():
            self.assertEqual(id(p) in grouped, p.requires_grad, n)
            if p.requires_grad:
                self.assertEqual(grouped[id(p)]['lr'], 1e-5 if n in merger else 1e-4)
        frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
        before = {n: p.clone() for n, p in merger.items()}
        ids = torch.tensor([[1, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 2, 3]])
        inputs = dict(input_ids=ids, pixel_values_videos=torch.randn(52, 24).to(torch.bfloat16),
                      video_grid_thw=torch.tensor([[13, 2, 2]]))
        visual = model.base_model.model.model.visual
        processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2))
        positions = torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1)

        def logits(current):
            embeds = Qwen3_5Template._get_inputs_embeds_hf(
                current.get_input_embeddings()(ids), inputs,
                current.base_model.model.model.visual, processor, current.config)
            return current(inputs_embeds=embeds, position_ids=positions, labels=ids).logits

        with patch.dict(os.environ, QWEN35_VISION_CHUNK_PATCHES='16'):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                output = logits(model)
                loss = torch.nn.functional.cross_entropy(output[:, :-1].float().reshape(-1, 128), ids[:, 1:].reshape(-1))
            loss.backward()
            for n, p in merger.items():
                self.assertIsNotNone(p.grad, n)
                self.assertTrue(torch.isfinite(p.grad).all(), n)
                self.assertGreater(torch.count_nonzero(p.grad).item(), 0, n)
            self.assertTrue(any(p.grad is not None and p.grad.count_nonzero()
                                for n, p in model.named_parameters() if 'lora_B' in n))
            optimizer.step()
            for n, p in merger.items():
                self.assertGreater(torch.count_nonzero(p - before[n]).item(), 0, n)
            for n, p in model.named_parameters():
                if n in frozen:
                    torch.testing.assert_close(p, frozen[n], atol=0, rtol=0)
            model.eval()
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder) / 'checkpoint-1'
                model.save_pretrained(directory)
                callback = plugin.MergerTrainingContract(args, SimpleNamespace(model=model))
                args.output_dir = folder
                callback.on_train_begin(args, SimpleNamespace(is_world_process_zero=True),
                                        None, model=model, optimizer=optimizer)
                callback.on_pre_optimizer_step(args, None, None)
                callback.on_save(SimpleNamespace(output_dir=folder),
                                 SimpleNamespace(global_step=1, is_world_process_zero=True), None)
                restored_base = tiny_model().to(torch.bfloat16)
                restored_base.load_state_dict(initial)
                restored_base.model.visual.merger.float()
                restored = PeftModel.from_pretrained(restored_base, directory).eval()
                with torch.no_grad():
                    torch.testing.assert_close(logits(model), logits(restored), atol=1e-6, rtol=1e-5)
                # HF video path used by generation preserves original video boundaries.
                with torch.no_grad():
                    features = restored.base_model.model.model.get_video_features(
                        inputs['pixel_values_videos'], inputs['video_grid_thw'], return_dict=True)
                self.assertEqual([tuple(t.shape) for t in features.pooler_output], [(13, 32)])


if __name__ == '__main__':
    unittest.main()
