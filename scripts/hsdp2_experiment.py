"""Shared contracts for the four-rank, two-shard Qwen LoRA experiment."""
import argparse
import hashlib
import json
from pathlib import Path


def install_fsdp2_interop():
    """Adapt the installed Accelerate/PEFT wrap policy for mixed frozen BF16/FP32 LoRA.

    The installed Trainer replaces the transformer policy with PEFT's FSDP1
    callable, which Accelerate's FSDP2 policy converter does not recognize.
    Scope both adaptations to the explicit Qwen HSDP experiment.
    """
    import os
    import accelerate.accelerator as accelerator_module
    import accelerate.utils.fsdp_utils as fsdp_utils
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
    if getattr(fsdp_utils, '_qwen27b_hsdp_interop', False):
        return
    original_policy = fsdp_utils.fsdp2_prepare_auto_wrap_policy
    original_checkpointing = accelerator_module.fsdp2_apply_ac

    def applies(model):
        return (os.environ.get('QWEN27B_HSDP2') == '1'
                and getattr(getattr(model, 'config', None), 'model_type', None) == 'qwen3_5')

    def policy(plugin, model):
        if not applies(model):
            return original_policy(plugin, model)
        checkpointed = {id(m._checkpoint_wrapped_module) for m in model.modules()
                        if hasattr(m, '_checkpoint_wrapped_module')}
        adapter_leaves = {id(m) for n, m in model.named_modules()
                          if '.lora_' in n and not list(m.children())
                          and getattr(getattr(m, 'weight', None), 'requires_grad', False)}

        def wrap(module):
            if id(module) in checkpointed:
                return False
            target = getattr(module, '_checkpoint_wrapped_module', module)
            return isinstance(target, Qwen3_5DecoderLayer) or id(module) in adapter_leaves
        return wrap

    def checkpointing(accelerator, model):
        if not applies(model):
            return original_checkpointing(accelerator, model)
        # Checkpoint each decoder once, and preserve dropout RNG on recompute.
        for name, module in list(model.named_modules()):
            if isinstance(module, Qwen3_5DecoderLayer):
                model.set_submodule(name, checkpoint_wrapper(module, preserve_rng_state=True))
        return model

    fsdp_utils.fsdp2_prepare_auto_wrap_policy = policy
    accelerator_module.fsdp2_apply_ac = checkpointing
    fsdp_utils._qwen27b_hsdp_interop = True


def topology():
    return dict(world_size=4, dp_shard_size=2, dp_replicate_size=2,
                shard_groups=[[0, 1], [2, 3]], replicate_groups=[[0, 2], [1, 3]],
                per_device_batch=1, gradient_accumulation_steps=4, effective_batch=16)


def validate_config(path):
    config = json.loads(Path(path).read_text())
    expected = dict(fsdp_version=2, reshard_after_forward=True,
        auto_wrap_policy='TRANSFORMER_BASED_WRAP',
        transformer_layer_cls_to_wrap=['Qwen3_5DecoderLayer'],
        ignored_modules=r'.*\.visual(?:\..*)?', cpu_ram_efficient_loading=False,
        cpu_offload=False, state_dict_type='SHARDED_STATE_DICT', activation_checkpointing=True)
    if config != dict(fsdp='full_shard auto_wrap', fsdp_config=expected):
        raise ValueError('Unexpected HSDP2 settings; use a separate experiment for configuration changes')
    return config


def validate_trainer_bridge(path):
    """Exercise the installed Trainer's actual JSON-to-Accelerate translation."""
    import copy
    from types import SimpleNamespace
    from accelerate import FullyShardedDataParallelPlugin, ParallelismConfig
    from transformers import TrainingArguments
    from torch.distributed.fsdp import StateDictType
    config = validate_config(path)
    args = SimpleNamespace(fsdp=config['fsdp'], fsdp_config=copy.deepcopy(config['fsdp_config']),
                           gradient_checkpointing=False)
    options = TrainingArguments._process_fsdp_args(args)
    plugin = FullyShardedDataParallelPlugin(**options)
    plugin.activation_checkpointing = config['fsdp_config']['activation_checkpointing']
    pc = ParallelismConfig()
    assert plugin.fsdp_version == 2 and plugin.reshard_after_forward is True
    assert plugin.state_dict_type == StateDictType.SHARDED_STATE_DICT
    assert plugin.ignored_modules == config['fsdp_config']['ignored_modules']
    assert plugin.cpu_ram_efficient_loading is False
    assert pc.dp_shard_size == 2 and pc.dp_replicate_size == 2 and pc.data_parallel_size == 4
    return dict(plugin_version=plugin.fsdp_version, shard_size=pc.dp_shard_size,
        replicate_size=pc.dp_replicate_size, data_parallel_size=pc.data_parallel_size,
        state_dict_type=str(plugin.state_dict_type), ignored_modules=plugin.ignored_modules,
        activation_checkpointing=plugin.activation_checkpointing, cpu_ram_efficient_loading=False)


def prepare_probe(source, output):
    source, output = Path(source), Path(output)
    raw = source.read_bytes()
    lines = raw.splitlines(keepends=True)
    if not lines or len(lines) % 4:
        raise ValueError('Expected four-rank long-sample probe')
    for i in range(0, len(lines), 4):
        if len(set(lines[i:i + 4])) != 1:
            raise ValueError('Each probe input must be repeated on all four ranks')
    # Preserve each microbatch on all ranks, and accumulate four of these before
    # stepping. Every worst-case input therefore exercises the actual batch16.
    content = b''.join(lines[i] * 16 for i in range(0, len(lines), 4))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.read_bytes() != content:
        raise ValueError('Existing HSDP probe differs; use a new experiment directory')
    output.write_bytes(content)
    report = dict(source=str(source.resolve()), source_sha256=hashlib.sha256(raw).hexdigest(),
                  output=str(output.resolve()), sha256=hashlib.sha256(content).hexdigest(),
                  rows=len(lines) * 4, unique_probe_blocks=len(lines) // 4, **topology())
    output.with_suffix('.manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def inspect_model(model):
    """Fail if a launcher silently used DDP or sharded across all four ranks."""
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, Replicate, Shard
    if not dist.is_initialized() or dist.get_world_size() != 4:
        raise ValueError('This experiment requires exactly four distributed ranks')
    rank = dist.get_rank()
    local_bytes = 0
    trainable = 0
    visual = 0
    meshes = []
    for name, parameter in model.named_parameters():
        if '.visual.' in name:
            if parameter.requires_grad or isinstance(parameter, DTensor):
                raise ValueError(f'Vision must be frozen and replicated: {name}')
            visual += parameter.numel()
        else:
            if not isinstance(parameter, DTensor):
                raise ValueError(f'Language parameter is not sharded: {name}')
            mesh = parameter.device_mesh
            if tuple(mesh.shape) != (2, 2) or parameter.placements != (Replicate(), Shard(0)):
                raise ValueError(f'Expected Replicate x Shard over a 2x2 mesh: {name}')
            meshes.append(mesh)
        local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
        local_bytes += local.numel() * local.element_size()
        if parameter.requires_grad:
            if 'lora_' not in name or '.language_model.' not in name:
                raise ValueError(f'Unexpected trainable parameter: {name}')
            trainable += parameter.numel()
    if not meshes or not trainable or not visual:
        raise ValueError('Missing language LoRA or frozen vision parameters')
    mesh = meshes[0]
    shard = dist.get_process_group_ranks(mesh.get_group(1))
    replica = dist.get_process_group_ranks(mesh.get_group(0))
    if shard != topology()['shard_groups'][rank // 2] or replica != topology()['replicate_groups'][rank % 2]:
        raise ValueError(f'Unexpected rank layout: shard={shard}, replicate={replica}')
    return dict(rank=rank, shard_group=shard, replicate_group=replica,
                trainable_parameters=trainable, frozen_vision_parameters=visual,
                local_parameter_gib=local_bytes / 2**30, **topology())


def save_adapter(model, destination):
    """Gather only trainable LoRA tensors, preserving the DCP resume checkpoint."""
    import torch.distributed as dist
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    state = get_model_state_dict(model, options=StateDictOptions(
        full_state_dict=True, cpu_offload=True, ignore_frozen_params=True))
    if dist.get_rank() == 0:
        if not state or any('lora_' not in key for key in state):
            raise ValueError('Adapter export unexpectedly included frozen weights')
        model.save_pretrained(destination, state_dict=state, safe_serialization=True,
                              save_embedding_layers=False)
    dist.barrier()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare-probe'])
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_probe(args.source, args.output), indent=2))
