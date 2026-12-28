"""Four CPU/Gloo ranks: real HSDP Qwen LoRA updates, adapter save and DCP resume.

Runs only a randomly initialized tiny Qwen3.5, never production weights or GPU
kernels. Requires local inter-process communication, e.g. GLOO_SOCKET_IFNAME=lo.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import uuid
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['QWEN27B_HSDP2'] = '1'
os.environ['QWEN35_VISION_CHUNK_PATCHES'] = '16'
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')
os.environ.setdefault('CUDA_HOME', str(ROOT / '.cache/cuda-11.8'))
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['FSDP_TRANSFORMER_CLS_TO_WRAP'] = 'Qwen3_5DecoderLayer'

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.utils.data import DataLoader
from accelerate import FullyShardedDataParallelPlugin, ParallelismConfig
from accelerate.data_loader import prepare_data_loader
from accelerate.utils.fsdp_utils import (fsdp2_prepare_model, load_fsdp_model,
    load_fsdp_optimizer, save_fsdp_model, save_fsdp_optimizer)
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
# This CPU correctness check must not import optional CUDA/Triton kernels.
import transformers.utils.import_utils as transformer_imports
transformer_imports.is_flash_linear_attention_available = lambda: False
transformer_imports.is_causal_conv1d_available = lambda: False
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from transformers.integrations.fsdp import update_fsdp_plugin_peft
from hsdp2_experiment import inspect_model, install_fsdp2_interop, save_adapter, topology
from qwen35_native_chunks import FrozenVisionChunks
TEST_BF16 = False


def tiny_base():
    torch.manual_seed(42)
    config = Qwen3_5Config(
        text_config=dict(vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            layer_types=['linear_attention', 'full_attention'], use_cache=False,
            linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=8, linear_value_head_dim=8,
            rope_parameters=dict(rope_type='default', rope_theta=10000.,
                                 partial_rotary_factor=1., mrope_section=[1, 1, 2])),
        vision_config=dict(hidden_size=32, intermediate_size=64, depth=2, num_heads=4,
                           out_hidden_size=32, patch_size=2, num_position_embeddings=16),
        image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123)
    config._attn_implementation = 'eager'
    model = Qwen3_5ForConditionalGeneration(config)
    return model.to(torch.bfloat16) if TEST_BF16 else model


def install_video_hook(model):
    def prepare(current, args, kwargs):
        ids = kwargs.pop('input_ids')
        embeds = current.get_input_embeddings()(ids)
        pixels = kwargs.pop('pixel_values_videos')
        grid = kwargs.pop('video_grid_thw')
        visual = current.base_model.model.model.visual
        features = FrozenVisionChunks(visual, 16)(pixels.to(visual.dtype), grid_thw=grid)
        mask = (ids == 121).unsqueeze(-1).expand_as(embeds)
        kwargs['inputs_embeds'] = embeds.masked_scatter(mask, features.reshape(-1))
        kwargs['position_ids'] = torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1)
        return args, kwargs
    model.register_forward_pre_hook(prepare, with_kwargs=True)
    return model


def tiny_model():
    model = get_peft_model(tiny_base(), LoraConfig(r=16, lora_alpha=64, lora_dropout=0.,
        target_modules=r'^model\.language_model.*\.(q_proj|k_proj|v_proj|o_proj|out_proj|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|gate_proj|up_proj|down_proj)$',
        task_type='CAUSAL_LM'))
    if TEST_BF16:
        original_forward = model.forward
        def forward(*args, **kwargs):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                return original_forward(*args, **kwargs)
        model.forward = forward
    return install_video_hook(model).train()


def batch(rank, micro, step):
    ids = torch.tensor([[1] + [121] * 13 + [2 + rank, 10 + micro + step]])
    labels = ids.clone()
    labels[labels == 121] = -100
    generator = torch.Generator().manual_seed(1000 + 100 * rank + 10 * step + micro)
    return dict(input_ids=ids, labels=labels,
                pixel_values_videos=torch.randn(52, 24, generator=generator),
                video_grid_thw=torch.tensor([[13, 2, 2]]))


def sharded_model(accelerator):
    import accelerate.accelerator as accelerator_module
    model = tiny_model()
    # Exercise the same legacy PEFT policy replacement as the actual Trainer,
    # followed by this experiment's FSDP2 compatibility adaptation.
    update_fsdp_plugin_peft(model, accelerator)
    model = accelerator_module.fsdp2_apply_ac(accelerator, model)
    model = fsdp2_prepare_model(accelerator, model)
    return model, torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)


def adapter_state(model):
    state = get_model_state_dict(model, options=StateDictOptions(
        full_state_dict=True, cpu_offload=True, ignore_frozen_params=True))
    return get_peft_model_state_dict(model, state_dict=state) if dist.get_rank() == 0 else {}


def train_step(model, optimizer, rank, step):
    optimizer.zero_grad(set_to_none=True)
    loss_value = 0.
    for micro in range(4):
        model.set_requires_gradient_sync(micro == 3)
        loss = model(**batch(rank, micro, step)).loss
        assert torch.isfinite(loss)
        (loss / 4).backward()
        loss_value += float(loss.detach()) / 4
    optimizer.step()
    return loss_value


def worker(rank, folder, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + str(rendezvous), rank=rank, world_size=4)
    try:
        # NCCL implements AVG directly; Gloo needs the equivalent SUM / size.
        original_all_reduce = dist.all_reduce
        def gloo_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            if op == dist.ReduceOp.AVG:
                tensor.div_(dist.get_world_size(group))
                op = dist.ReduceOp.SUM
            return original_all_reduce(tensor, op=op, group=group, async_op=async_op)
        dist.all_reduce = gloo_all_reduce
        original_reduce_scatter = dist.reduce_scatter_tensor
        def gloo_reduce_scatter(output, input, op=dist.ReduceOp.SUM, group=None, async_op=False):
            if op == dist.ReduceOp.AVG:
                input.div_(dist.get_world_size(group))
                op = dist.ReduceOp.SUM
            return original_reduce_scatter(output, input, op=op, group=group, async_op=async_op)
        dist.reduce_scatter_tensor = gloo_reduce_scatter
        # CPU operations are synchronous; supply its no-op event object where
        # the GPU-oriented HSDP implementation requires a non-None event.
        torch.cpu.Stream.record_event = lambda self: torch.cpu.Event()
        torch.accelerator.current_stream = lambda *args, **kwargs: torch.cpu.current_stream()
        install_fsdp2_interop()
        pc = ParallelismConfig(dp_replicate_size=2, dp_shard_size=2, tp_size=1, cp_size=1, sp_size=1)
        mesh = pc.get_device_mesh('cpu')
        plugin = FullyShardedDataParallelPlugin(fsdp_version=2, reshard_after_forward=True,
            auto_wrap_policy='TRANSFORMER_BASED_WRAP', transformer_cls_names_to_wrap=['Qwen3_5DecoderLayer'],
            ignored_modules=r'.*\.visual(?:\..*)?', cpu_ram_efficient_loading=False,
            activation_checkpointing=True, state_dict_type='SHARDED_STATE_DICT')
        if TEST_BF16:
            plugin.set_mixed_precision('bf16')
        accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin),
            torch_device_mesh=mesh, parallelism_config=pc, device=torch.device('cpu'),
            mixed_precision='bf16' if TEST_BF16 else 'no', is_main_process=rank == 0, process_index=rank,
            num_processes=4, wait_for_everyone=dist.barrier)
        loader = prepare_data_loader(DataLoader(list(range(32)), batch_size=1),
            num_processes=4, process_index=rank, torch_device_mesh=mesh)
        seen = [int(row) for row in loader]
        all_seen = [None] * 4
        dist.all_gather_object(all_seen, seen)
        assert sorted(v for rows in all_seen for v in rows) == list(range(32))
        assert all(len(set(rows)) == 8 for rows in all_seen)
        model, optimizer = sharded_model(accelerator)
        contract = inspect_model(model)
        initial_frozen = {n: p.to_local().clone() if hasattr(p, 'to_local') else p.clone()
                          for n, p in model.named_parameters() if not p.requires_grad}
        reference = tiny_model() if rank == 0 else None
        ref_optimizer = torch.optim.AdamW([p for p in reference.parameters() if p.requires_grad], lr=1e-4) if rank == 0 else None
        losses = []
        gradient_metrics = []
        for step in range(2):
            losses.append(train_step(model, optimizer, rank, step))
            if rank == 0:
                ref_optimizer.zero_grad(set_to_none=True)
                for source_rank in range(4):
                    for micro in range(4):
                        (reference(**batch(source_rank, micro, step)).loss / 16).backward()
                ref_optimizer.step()
            # Adam can hide a constant gradient scaling error; check gradients
            # themselves, in addition to the resulting adapter weights.
            for name, parameter in model.named_parameters():
                if not parameter.requires_grad:
                    continue
                gradient = parameter.grad.full_tensor() if hasattr(parameter.grad, 'full_tensor') else parameter.grad
                if rank == 0:
                    canonical = name.replace('._checkpoint_wrapped_module', '')
                    expected_grad = dict(reference.named_parameters())[canonical].grad
                    difference = (gradient.float() - expected_grad.float()).norm().item()
                    norm = expected_grad.float().norm().item()
                    metric = dict(step=step, parameter=canonical, reference_norm=norm,
                                  actual_norm=gradient.float().norm().item(), l2_difference=difference,
                                  relative_l2=difference / max(norm, 1e-8))
                    gradient_metrics.append(metric)
                    (folder / 'gradient_comparison.json').write_text(json.dumps(gradient_metrics, indent=2) + '\n')
                    if TEST_BF16:
                        # BF16 microbatch accumulation rounds before reduction.
                        assert difference <= 0.05 * norm + 1e-5, metric
                    else:
                        torch.testing.assert_close(gradient, expected_grad, atol=2e-7, rtol=2e-4,
                                                   msg='gradient ' + name)
            actual = adapter_state(model)
            if rank == 0:
                expected = get_peft_model_state_dict(reference)
                assert actual.keys() == expected.keys()
                for name in actual:
                    if TEST_BF16:
                        assert torch.isfinite(actual[name]).all(), name
                    else:
                        torch.testing.assert_close(actual[name], expected[name], atol=2e-6, rtol=2e-4, msg=name)
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                value = parameter.to_local() if hasattr(parameter, 'to_local') else parameter
                torch.testing.assert_close(value, initial_frozen[name], atol=0, rtol=0)
        checkpoint = folder / 'checkpoint-2'
        save_fsdp_model(plugin, accelerator, model, str(checkpoint), adapter_only=True)
        save_fsdp_optimizer(plugin, accelerator, optimizer, model, str(checkpoint))
        save_adapter(model, checkpoint)
        saved_actual = adapter_state(model)
        if rank == 0:
            restored_adapter = PeftModel.from_pretrained(tiny_base(), checkpoint)
            for name, value in get_peft_model_state_dict(restored_adapter).items():
                torch.testing.assert_close(value, saved_actual[name], atol=0, rtol=0)
        restored, restored_optimizer = sharded_model(accelerator)
        load_fsdp_model(plugin, accelerator, restored, str(checkpoint), adapter_only=True)
        load_fsdp_optimizer(plugin, accelerator, restored_optimizer, restored, str(checkpoint))
        train_step(model, optimizer, rank, 2)
        train_step(restored, restored_optimizer, rank, 2)
        actual, resumed = adapter_state(model), adapter_state(restored)
        if rank == 0:
            for name in actual:
                torch.testing.assert_close(actual[name], resumed[name], atol=1e-7, rtol=1e-6, msg=name)
        contract.update(cpu_losses=losses, samples=seen, checks='passed')
        (folder / f'rank{rank}.json').write_text(json.dumps(contract, indent=2) + '\n')
        dist.barrier()
        if rank == 0:
            report = dict(status='cpu_distributed_passed', gpu_used=False,
                production_weights_loaded=False, tiny_model_dtype='bf16 base + fp32 LoRA' if TEST_BF16 else 'float32', topology=topology(),
                cpu_backend_adaptation='Gloo AVG = SUM / group size; synchronous CPU no-op events; production NCCL unchanged',
                checks=['four distinct data streams', '2x2 DTensor placements', 'gradients match global batch16',
                    'mixed precision updates finite' if TEST_BF16 else 'two updates match single-model batch16', 'frozen vision/base unchanged',
                    'frozen chunked visual pre-forward hook', 'activation checkpoint recompute',
                    'standard LoRA adapter roundtrip', 'DCP Adam/model resume matches continuation'])
            report['max_gradient_relative_l2'] = max(m['relative_l2'] for m in gradient_metrics)
            (folder / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(report, indent=2), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bf16', action='store_true')
    args = parser.parse_args()
    TEST_BF16 = args.bf16
    args.output.mkdir(parents=True, exist_ok=True)
    rendezvous = args.output.resolve() / ('rendezvous-' + uuid.uuid4().hex)
    torch.multiprocessing.start_processes(worker, args=(args.output.resolve(), rendezvous), nprocs=4, start_method='fork')
