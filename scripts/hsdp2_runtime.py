"""Swift callbacks validating the HSDP mesh and publishing usable LoRA adapters."""
import json
from pathlib import Path

from swift.callbacks import TrainerCallback, callbacks_map
from hsdp2_experiment import inspect_model, save_adapter, install_fsdp2_interop

install_fsdp2_interop()


class HSDP2Contract(TrainerCallback):
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        report = inspect_model(model)
        if args.gradient_accumulation_steps != 4 or args.per_device_train_batch_size != 1:
            raise ValueError('HSDP2 requires per-device batch1 and accumulation4')
        folder = Path(args.output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'hsdp2.rank{report["rank"]}.json').write_text(json.dumps(report, indent=2) + '\n')

    def on_save(self, args, state, control, model=None, **kwargs):
        # All ranks participate in adapter tensor gathering. The Trainer's DCP
        # model/Adam/scheduler/RNG states remain available for exact continuation.
        save_adapter(model, Path(args.output_dir) / f'checkpoint-{state.global_step}')


callbacks_map['hsdp2_contract'] = HSDP2Contract
