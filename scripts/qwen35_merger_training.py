"""Frozen, chunked Qwen3.5 ViT with a full trainable PEFT merger.

Keep the upstream vision forward intact. Its detached pre-merger output is
passed through the active merger with autograd, checkpointing only that MLP.
The extra no-grad merger forward avoids copying upstream ViT implementation.
Loaded exclusively by the v5-video-merger experiment.
"""
from functools import wraps
import json
import os
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
from swift.callbacks import TrainerCallback, callbacks_map
from qwen35_native_chunks import vision_batches


def merger_parameters(model):
    return {n: p for n, p in model.named_parameters()
            if p.requires_grad and '.visual.merger.' in n}


def validate_trainables(model):
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    merger = merger_parameters(model)
    if not merger or not all('.modules_to_save.' in n and 'lora_' not in n for n in merger):
        raise ValueError('Expected full merger in PEFT modules_to_save, without merger LoRA')
    full_merger = {n: p for n, p in model.named_parameters()
                   if '.visual.merger.modules_to_save.' in n}
    if set(full_merger) != set(merger) or len(merger) != 6:
        raise ValueError('All six full-merger tensors must be trainable')
    for n in trainable.keys() - merger.keys():
        if '.language_model.' not in n or 'lora_' not in n:
            raise ValueError(f'Unexpected trainable parameter: {n}')
    if len(trainable) == len(merger):
        raise ValueError('Missing LLM LoRA')
    # Low learning rates need FP32 optimizer weights, including LayerNorm.
    # Parameter identity is preserved, so existing optimizer groups remain valid.
    for p in merger.values():
        if p.dtype != torch.float32:
            p.data = p.data.float()
    return merger


def install():
    from swift.pipelines.train.tuner import TunerMixin

    cls = Qwen3_5VisionModel
    if getattr(cls.forward, '_merger_training', False):
        return
    original = cls.forward

    def merger_forward(self, hidden_states, grid_thw, **kwargs):
        if any(p.requires_grad for n, p in self.named_parameters() if not n.startswith('merger.')):
            raise ValueError('Merger experiment requires the entire ViT backbone frozen')
        if kwargs.get('output_hidden_states') or kwargs.get('output_attentions'):
            raise ValueError('Chunked merger training does not collect intermediate ViT outputs')
        limit = int(os.environ['QWEN35_VISION_CHUNK_PATCHES'])
        train_merger = torch.is_grad_enabled() and any(p.requires_grad for p in self.merger.parameters())
        parts, pooled = [], []
        options = dict(kwargs, return_dict=True)
        for patches, grid in vision_batches(grid_thw, limit):
            # Also defeats any input-requires-grad hook installed for LLM GC.
            with torch.no_grad():
                part = original(self, hidden_states[patches].detach(), grid, **options)
            features = part.last_hidden_state.detach()
            parts.append(features)
            if train_merger:
                # No-grad warmup can populate AMP's weight cache. Disable that
                # cache in both checkpoint passes so their saved tensors match.
                device = features.device.type
                enabled = torch.is_autocast_enabled(device)
                dtype = torch.get_autocast_dtype(device)

                def contexts():
                    return tuple(torch.autocast(device, enabled=enabled, dtype=dtype, cache_enabled=False)
                                 for _ in range(2))

                pooled.append(checkpoint(self.merger, features, use_reentrant=False, context_fn=contexts))
            else:
                pooled.append(part.pooler_output)
        result = BaseModelOutputWithPooling(last_hidden_state=torch.cat(parts),
                                            pooler_output=torch.cat(pooled))
        as_dict = kwargs.get('return_dict', self.config.return_dict)
        return result if as_dict else result.to_tuple()

    @wraps(original)
    def forward(self, hidden_states, grid_thw, **kwargs):
        device = hidden_states.device.type
        if hidden_states.dtype in (torch.float16, torch.bfloat16) and not torch.is_autocast_enabled(device):
            # Inference callers need not provide Trainer's AMP context. The
            # saved FP32 merger can coexist with a BF16 frozen backbone.
            with torch.autocast(device, dtype=hidden_states.dtype, cache_enabled=False):
                return merger_forward(self, hidden_states, grid_thw, **kwargs)
        return merger_forward(self, hidden_states, grid_thw, **kwargs)

    forward._merger_training = True
    cls.forward = forward

    original_prepare = TunerMixin.prepare_model.__func__

    @wraps(original_prepare)
    def prepare(cls, args, model, **kwargs):
        # Also preserve FP32 full-merger values when loading/resuming an adapter;
        # casting only after load would already have rounded them to BF16.
        model.model.visual.merger.float()
        result = original_prepare(cls, args, model, **kwargs)
        # Must precede DDP bucket construction and optimizer initialization.
        validate_trainables(result)
        return result

    TunerMixin.prepare_model = classmethod(prepare)


class MergerTrainingContract(TrainerCallback):
    def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        if any(p.dtype != torch.float32 for p in merger_parameters(model).values()):
            raise ValueError('Merger must be promoted to FP32 before DDP/optimizer construction')
        merger = validate_trainables(model)
        if not all('model.visual.merger' in (c.modules_to_save or [])
                   for c in model.peft_config.values()):
            raise ValueError('Full merger must be explicitly saved with the adapter')
        groups = {id(p): group for group in optimizer.param_groups for p in group['params']}
        trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if set(groups) != {id(p) for p in trainable.values()}:
            raise ValueError('Optimizer does not cover exactly the trainable parameters')
        for n, p in trainable.items():
            expected = args.aligner_lr if n in merger else args.learning_rate
            if groups[id(p)].get('initial_lr', groups[id(p)]['lr']) != expected:
                raise ValueError(f'Incorrect optimizer learning rate: {n}')
        self.merger = merger
        self.gradient_checked = False
        report = dict(merger_numel=sum(p.numel() for p in merger.values()),
                      llm_lora_numel=sum(p.numel() for n, p in trainable.items() if n not in merger),
                      merger_parameters=list(merger), merger_dtype='float32',
                      merger_lr=args.aligner_lr, llm_lr=args.learning_rate,
                      optimizer_exact_coverage=True)
        if state.is_world_process_zero:
            path = Path(args.output_dir) / 'merger_training_contract.json'
            path.write_text(json.dumps(report, indent=2) + '\n')

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if not self.gradient_checked:
            for n, p in self.merger.items():
                if p.grad is None or not torch.isfinite(p.grad).all() or not torch.count_nonzero(p.grad):
                    raise ValueError(f'Merger gradient absent, invalid or zero: {n}')
            self.gradient_checked = True

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        from safetensors import safe_open
        directory = Path(args.output_dir) / f'checkpoint-{state.global_step}'
        with safe_open(directory / 'adapter_model.safetensors', framework='pt') as weights:
            saved = {n: tuple(weights.get_slice(n).get_shape()) for n in weights.keys()
                     if '.visual.merger.' in n}
        expected = {n.replace('.modules_to_save.default.', '.'): tuple(p.shape)
                    for n, p in self.merger.items()}
        if saved != expected:
            raise ValueError(f'Incomplete full merger checkpoint: {saved.keys()}')


install()
callbacks_map['merger_training_contract'] = MergerTrainingContract
