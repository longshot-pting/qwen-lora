import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import torch
from torch.nn import functional as F
from fullvideo_binary_model import GROUP_SIZES, classification_loss, prefix_position, classify_prefix
import fullvideo_binary_plugin
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration


def tiny_model():
    config = Qwen3_5Config(
        text_config=dict(vocab_size=128, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8, layer_types=['full_attention', 'full_attention'],
                         use_cache=False, max_position_embeddings=128, rope_parameters={'rope_type': 'default',
                             'rope_theta': 10000., 'partial_rotary_factor': 1., 'mrope_section': [1, 1, 2]}),
        vision_config=dict(hidden_size=32, intermediate_size=64, depth=1,
                           num_heads=4, out_hidden_size=32, patch_size=16,
                           spatial_merge_size=2, temporal_patch_size=2),
        image_token_id=120, video_token_id=121, vision_start_token_id=122,
        vision_end_token_id=123)
    config._attn_implementation = 'eager'
    return Qwen3_5ForConditionalGeneration(config)


class JointModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_binary_contract_rejects_legacy_states_and_saves_twelve_logits(self):
        from types import SimpleNamespace
        from swift.callbacks import callbacks_map
        from fullvideo_binary_model import decode_classification
        import json
        x = torch.randn(1, 12)
        with self.assertRaises(ValueError):
            classification_loss(x, torch.tensor([[0, 1, 2, 0, 0, 0]]))
        with self.assertRaises(ValueError):
            decode_classification(torch.randn(1, 23))
        decoded = decode_classification(x)[0]
        self.assertTrue(all(v['label'] in (0, 1) and len(v['probabilities']) == 2
                            for v in decoded.values()))
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'checkpoint-1').mkdir()
            callbacks_map['joint_head_contract'](None, None).on_save(
                SimpleNamespace(should_save=True, output_dir=folder),
                SimpleNamespace(global_step=1), None)
            saved = json.loads((Path(folder)/'checkpoint-1/joint_head_config.json').read_text())
            self.assertEqual(saved['sizes'], [2]*6)
            self.assertEqual(saved['states'], [0, 1])
            self.assertEqual(saved['state_names'], ['pass', 'fail'])

    def test_grouped_ce_and_count_mask(self):
        x = torch.randn(2, 12, requires_grad=True)
        y = torch.tensor([[0, 1, 0, 1, 0, 1], [-100] * 6])
        expected = torch.stack([F.cross_entropy(g[:1], y[:1, i])
                                for i, g in enumerate(x.split(GROUP_SIZES, -1))]).mean()
        torch.testing.assert_close(classification_loss(x, y), expected)
        loss = classification_loss(x, torch.full_like(y, -100))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(x.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            classification_loss(x, torch.tensor([[0, -100, 0, 0, 0, 0], [-100] * 6]))

    def test_ddp_output_reconstruction_and_bf16_conversion(self):
        from torch.nn.parallel.distributed import _tree_flatten_with_rref, _tree_unflatten_with_rref
        from accelerate.utils.operations import convert_to_fp32
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5CausalLMOutputWithPast
        from fullvideo_binary_plugin import Qwen3_5JointOutputWithPast

        # Reproduce the actual four-rank failure without allocating GPUs or sockets.
        old = Qwen3_5CausalLMOutputWithPast(logits=torch.ones(1, 2, 128))
        old['classification_logits'] = torch.ones(1, 12)
        with self.assertRaisesRegex(TypeError, 'classification_logits'):
            _tree_unflatten_with_rref(*_tree_flatten_with_rref(old))

        model = tiny_model().train()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with torch.autocast('cpu', dtype=torch.bfloat16):
            output = model(ids, quality_positions=torch.tensor([3]), use_cache=False)
        self.assertIsInstance(output, Qwen3_5JointOutputWithPast)
        rebuilt = _tree_unflatten_with_rref(*_tree_flatten_with_rref(output))
        converted = convert_to_fp32(rebuilt)
        self.assertIsInstance(converted, Qwen3_5JointOutputWithPast)
        self.assertEqual(converted.classification_logits.dtype, torch.float32)
        self.assertEqual(converted.logits.dtype, torch.float32)
        torch.testing.assert_close(converted.classification_logits, output.classification_logits.float())
        targets = torch.tensor([[0, 1, 0, 1, 0, 1]])
        loss = classification_loss(converted.classification_logits, targets)
        loss = loss + F.cross_entropy(converted.logits[:, :-1].reshape(-1, 128), ids[:, 1:].reshape(-1))
        loss.backward()
        self.assertGreater(model.quality_head.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.model.language_model.embed_tokens.weight.grad.abs().sum().item(), 0)

    def test_prefix_and_no_answer_leakage(self):
        self.assertEqual(prefix_position({'labels': [-100, -100, 3, 4]}), 1)
        model = tiny_model().eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        changed = ids.clone()
        changed[:, 4:] = torch.tensor([21, 22, 12, 24])
        with torch.no_grad():
            a = model(ids, quality_positions=torch.tensor([3]), logits_to_keep=2, use_cache=False)
            b = model(changed, quality_positions=torch.tensor([3]), logits_to_keep=2, use_cache=False)
            c = model(ids[:, :4], quality_positions=torch.tensor([3]), logits_to_keep=1, use_cache=False)
        torch.testing.assert_close(a.classification_logits, b.classification_logits)
        torch.testing.assert_close(a.classification_logits, c.classification_logits)
        self.assertEqual(tuple(a.logits.shape), (1, 2, 128))
        self.assertEqual(tuple(a.classification_logits.shape), (1, 12))
        decoded = classify_prefix(model, {'input_ids': ids[:, :4]})
        self.assertEqual(len(decoded[0]), 6)
        self.assertEqual(len(decoded[0]['final_omission']['probabilities']), 2)
        with self.assertRaises(ValueError):
            classify_prefix(model, {'input_ids': ids, 'labels': ids})

    def test_lora_gradients_and_checkpoint_roundtrip(self):
        from peft import LoraConfig, PeftModel, get_peft_model
        torch.manual_seed(42)
        base = tiny_model()
        original = copy.deepcopy(base.state_dict())
        model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4,
            target_modules=['q_proj', 'v_proj'], modules_to_save=['quality_head'], task_type='CAUSAL_LM'))
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        out = model(ids, quality_positions=torch.tensor([3]), use_cache=False)
        loss = classification_loss(out.classification_logits, torch.tensor([[0, 1, 0, 1, 0, 1]]))
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for n, p in model.named_parameters() if 'quality_head' in n and p.requires_grad))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for n, p in model.named_parameters() if 'lora_B' in n))
        torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.1).step()
        model.eval()
        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            restored_base = tiny_model()
            restored_base.load_state_dict(original)
            restored = PeftModel.from_pretrained(restored_base, folder).eval()
            with torch.no_grad():
                a = model(ids, quality_positions=torch.tensor([3]), use_cache=False).classification_logits
                b = restored(ids, quality_positions=torch.tensor([3]), use_cache=False).classification_logits
            torch.testing.assert_close(a, b)

    @patch('accelerate.utils.other.is_deepspeed_available', return_value=False)
    def test_real_swift_trainer_episode_and_count_microbatches(self, _no_optional_deepspeed):
        # This CPU/LoRA test does not use DeepSpeed. Avoid its optional accelerator
        # discovery, which cannot inspect host PIDs in this sandbox.
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from swift.model import get_processor
        from swift.template import get_template
        from swift.trainers import Seq2SeqTrainer, Seq2SeqTrainingArguments
        from fullvideo_binary_model import classification_loss
        p = get_processor('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B',
                          download_model=False)
        base = tiny_model()
        base.model_info, base.model_meta = p.model_info, p.model_meta
        object.__setattr__(base, 'visual', base.model.visual)
        model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'],
                                               modules_to_save=['quality_head'], task_type='CAUSAL_LM'))
        template = get_template(p, template_type='qwen3_5',
                                enable_thinking=False, add_non_thinking_prefix=True,
                                loss_scale='ignore_empty_think', remove_unused_columns=False)
        template.model = model
        template.set_mode('train')
        data = []
        for targets in [[0, 1, 0, 1, 0, 1], [-100] * 6]:
            row = template.encode(dict(messages=[dict(role='user', content='Describe the clip.'),
                                                  dict(role='assistant', content='{"answer": 1}')],
                                       classification_labels=targets))
            # Keep actual template masks/positions but use a tiny vocabulary.
            row['input_ids'] = [x % 100 + 1 for x in row['input_ids']]
            row['labels'] = [x % 100 + 1 if x != -100 else -100 for x in row['labels']]
            data.append(row)
        with tempfile.TemporaryDirectory() as folder:
            args = Seq2SeqTrainingArguments(output_dir=folder, use_cpu=True, report_to=[],
                max_steps=1, per_device_train_batch_size=1, per_device_eval_batch_size=1,
                gradient_accumulation_steps=2, save_strategy='no', eval_strategy='no',
                logging_steps=1, gradient_checkpointing=False, remove_unused_columns=False,
                dataloader_num_workers=0,
                prediction_loss_only=True, use_logits_to_keep=True, check_model=False,
                callbacks=['joint_head_contract'])
            trainer = Seq2SeqTrainer(model=model, args=args, template=template,
                                     train_dataset=Dataset.from_list(data))
            template.register_post_encode_hook([model])
            try:
                trainer.current_gradient_accumulation_steps = 2
                for row in data:
                    batch = trainer._prepare_inputs(template.data_collator([copy.deepcopy(row)]))
                    labels = batch['classification_labels'].clone()
                    n = (batch['labels'] != -100).sum() * 2
                    # Original Swift loss is the reference for unchanged count review.
                    plain = copy.deepcopy(batch)
                    plain.pop('classification_labels')
                    original_loss, out = Seq2SeqTrainer.compute_loss.__wrapped__(
                        trainer, model, plain, return_outputs=True, num_items_in_batch=n)
                    actual, outputs = trainer.compute_loss(model, batch, return_outputs=True,
                                                           num_items_in_batch=n)
                    if (labels == -100).all():
                        torch.testing.assert_close(actual, original_loss)
                    else:
                        expected = .2 * original_loss + classification_loss(out.classification_logits, labels) / 2
                        torch.testing.assert_close(actual, expected)
                # Also exercise logits selection + post-encode + checkpointing context + backward.
            finally:
                template.remove_post_encode_hook()
            before = {n: p.detach().clone() for n, p in model.named_parameters()
                      if 'quality_head' in n and p.requires_grad}
            trainer.train()
            self.assertTrue(any(not torch.equal(before[n], p.detach())
                                for n, p in model.named_parameters() if n in before))


if __name__ == '__main__':
    unittest.main()
