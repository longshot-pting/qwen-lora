"""ms-swift 4.1.3 plugin: Qwen3.5 causal LM + saved/trainable 12-d binary classifier.

Loaded only by the dedicated v8 entry. No edits to installed dependencies.
Compatible with frozen chunked vision, LoRA and logits_to_keep. No packing/SP.
"""
import functools
import json
import os
from pathlib import Path
import sys
from dataclasses import dataclass
from importlib.metadata import version

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5CausalLMOutputWithPast
from fullvideo_binary_model import (CHECK_NAMES, GROUP_SIZES, classification_loss,
                                  classify_hidden, prefix_position)


@dataclass
class Qwen3_5JointOutputWithPast(Qwen3_5CausalLMOutputWithPast):
    """Declare every output field so DDP/Accelerate can reconstruct the object."""
    classification_logits: torch.Tensor | None = None


def install():
    if version('ms-swift') != '4.1.3' or not version('transformers').startswith('5.2.'):
        raise RuntimeError('v8 plugin requires ms-swift==4.1.3 and transformers==5.2.*; revalidate before upgrading')
    from swift.dataset.preprocessor.core import RowPreprocessor
    from swift.template.templates.qwen import Qwen3_5Template
    from swift.trainers.seq2seq_trainer import Seq2SeqTrainer
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    from swift.callbacks import TrainerCallback, callbacks_map

    cls = Qwen3_5ForConditionalGeneration
    installed = getattr(cls, '_fullvideo_joint_installed', None)
    if installed == 'v8_binary12':
        return
    if installed is not None:
        raise RuntimeError('v7 and v8 plugins require separate Python processes')
    cls._fullvideo_joint_installed = 'v8_binary12'
    original_init, original_forward = cls.__init__, cls.forward

    @functools.wraps(original_init)
    def init(self, config):
        original_init(self, config)
        configured = getattr(config, 'quality_head_sizes', list(GROUP_SIZES))
        if tuple(configured) != GROUP_SIZES:
            raise ValueError('Checkpoint classification schema is incompatible')
        self.quality_head = nn.Linear(config.text_config.hidden_size, sum(GROUP_SIZES))
        self._init_weights(self.quality_head)
        config.quality_head_sizes = list(GROUP_SIZES)
        config.quality_head_names = list(CHECK_NAMES)
        config.quality_pooling = 'last_prefix_token_before_assistant_body'

    @functools.wraps(original_forward)
    def forward(self, *args, quality_positions=None, **kwargs):
        if quality_positions is None:
            return original_forward(self, *args, **kwargs)
        captured = []

        def capture(module, inputs, output):
            # Only the final hidden state is inspected; do not request every layer.
            captured.append(classify_hidden(self.quality_head, output[0], quality_positions))

        handle = self.model.register_forward_hook(capture)
        try:
            output = original_forward(self, *args, **kwargs)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError('Expected exactly one decoder forward')
        # DDP flattens ModelOutput and reconstructs it using type(**fields).
        # Dynamically adding a key to the original Qwen output breaks that step.
        return Qwen3_5JointOutputWithPast(**output, classification_logits=captured[0])

    cls.__init__, cls.forward = init, forward
    if 'classification_labels' not in RowPreprocessor.standard_keys:
        RowPreprocessor.standard_keys.append('classification_labels')

    original_encode = Qwen3_5Template._encode
    original_collator = Qwen3_5Template._data_collator
    original_post_encode = Qwen3_5Template._post_encode

    @functools.wraps(original_post_encode)
    def post_encode(self, model, inputs):
        result = original_post_encode(self, model, inputs)
        # Swift's default pre-forward hook only retains a fixed allowlist.
        # Preserve the prefix position through frozen-vision embedding injection.
        if 'quality_positions' in inputs:
            result['quality_positions'] = inputs['quality_positions']
        return result

    Qwen3_5Template._post_encode = post_encode

    @functools.wraps(original_encode)
    def encode(self, inputs):
        result = original_encode(self, inputs)
        targets = inputs.extra_kwargs.get('classification_labels')
        if self.is_training and targets is None:
            raise ValueError('Missing classification_labels: dataset/preprocessor must preserve them')
        if targets is not None and self.is_training:
            if len(targets) != len(GROUP_SIZES):
                raise ValueError('Expected six classification labels')
            result['classification_labels'] = targets
        if self.is_training:
            result['quality_positions'] = prefix_position(result)
        return result

    @functools.wraps(original_collator)
    def collator(self, batch, *, padding_to=None):
        if self.padding_free or self.sequence_parallel_size != 1:
            raise ValueError('Joint classification requires padding_free=false and sequence_parallel_size=1')
        lengths = [len(x['input_ids']) for x in batch]
        positions = [x.get('quality_positions') for x in batch]
        targets = [x.get('classification_labels') for x in batch]
        result = original_collator(self, batch, padding_to=padding_to)
        if not self.is_training:
            # Ordinary LM generation (including unchanged count review) must not
            # carry an absolute prefix position into subsequent cached tokens.
            return result
        width = result['input_ids'].shape[-1]
        side = self.padding_side if self.is_training else 'left'
        if side == 'left':
            positions = [p + width - n for p, n in zip(positions, lengths)]
        result['quality_positions'] = torch.tensor(positions, dtype=torch.long)
        if any(t is not None for t in targets):
            if any(t is None for t in targets):
                raise ValueError('Mixed missing classification labels')
            result['classification_labels'] = torch.tensor(targets, dtype=torch.long)
        return result

    Qwen3_5Template._encode, Qwen3_5Template._data_collator = encode, collator
    original_loss = Seq2SeqTrainer.compute_loss

    @functools.wraps(original_loss)
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        targets = inputs.pop('classification_labels', None)
        if targets is None:
            raise ValueError('Missing classification labels at trainer boundary')
        # Batch size 1 keeps count-review loss exactly equal to the original LM loss.
        # It also avoids coupling an episode CE to the token length of another row.
        if targets.shape[0] != 1:
            raise ValueError('This v8 experiment requires per-device batch size 1')
        lm_loss, outputs = original_loss(self, model, inputs, return_outputs=True,
                                         num_items_in_batch=num_items_in_batch)
        logits = outputs['classification_logits']
        ce = classification_loss(logits, targets)
        is_episode = bool((targets != -100).any())
        lm_weight = float(os.environ.get('QWEN_JOINT_LM_WEIGHT', '0.2')) if is_episode else 1.0
        cls_weight = float(os.environ.get('QWEN_JOINT_CLS_WEIGHT', '1.0'))
        # Swift 4.1.3 sets model_accepts_loss_kwargs=True and normalizes LM
        # tokens across the accumulation group. HF consequently does NOT divide
        # this returned loss again. CE is a per-example mean, so normalize it
        # explicitly by the actual number of microbatches (including a short tail).
        ce_for_backward = ce
        hf_will_divide = ((not self.model_accepts_loss_kwargs or num_items_in_batch is None)
                          and self.compute_loss_func is None)
        if model.training and not hf_will_divide:
            ce_for_backward = ce / self.current_gradient_accumulation_steps
        loss = lm_weight * lm_loss + cls_weight * ce_for_backward
        outputs.loss = loss
        mode = 'train' if model.training else 'eval'
        metrics = self.custom_metrics[mode]
        metrics['episode_lm_loss' if is_episode else 'count_lm_loss'].update(lm_loss.detach())
        if is_episode:
            metrics['classification_loss'].update(ce.detach())
            for i, group in enumerate(logits.split(GROUP_SIZES, -1)):
                metrics[f'cls_acc_{CHECK_NAMES[i]}'].update((group.argmax(-1) == targets[:, i]).float().mean())
        return (loss, outputs) if return_outputs else loss

    Seq2SeqTrainer.compute_loss = compute_loss

    class JointHeadContract(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            if args.per_device_train_batch_size != 1 or args.per_device_eval_batch_size != 1:
                raise ValueError('Per-device batch size must be 1')
            if not any('quality_head' in n and p.requires_grad for n, p in model.named_parameters()):
                raise ValueError('quality_head is frozen: set --modules_to_save quality_head')
            # Saving just a LoRA adapter without the newly trained head is invalid.
            peft = getattr(model, 'peft_config', {})
            if peft and not all('quality_head' in (c.modules_to_save or []) for c in peft.values()):
                raise ValueError('quality_head must be part of PEFT modules_to_save')

        def on_save(self, args, state, control, **kwargs):
            if not args.should_save:
                return
            folder = Path(args.output_dir) / f'checkpoint-{state.global_step}'
            contract = dict(names=CHECK_NAMES, sizes=GROUP_SIZES,
                            states=[0, 1], state_names=['pass', 'fail'],
                            omission_states=[0, 1], protocol='fullvideo_binary_v8_v1',
                            pooling='last_prefix_token_before_assistant_body',
                            classification_weight=float(os.environ.get('QWEN_JOINT_CLS_WEIGHT', '1.0')),
                            episode_lm_weight=float(os.environ.get('QWEN_JOINT_LM_WEIGHT', '0.2')),
                            count_lm_weight=1.0, plugin=Path(__file__).name)
            (folder / 'joint_head_config.json').write_text(json.dumps(contract, indent=2) + '\n')

    callbacks_map['joint_head_contract'] = JointHeadContract


install()
