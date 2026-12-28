"""ms-swift plugin recording allocated/reserved peaks separately for every rank."""
import json
import os
import time
from pathlib import Path

import torch
from swift.callbacks import TrainerCallback, callbacks_map


class RankMemoryCallback(TrainerCallback):
    def record(self, state, event):
        if not torch.cuda.is_available():
            return
        device = torch.cuda.current_device()
        folder = Path(os.environ.get("MEMORY_LOG_DIR", self.args.output_dir))
        folder.mkdir(parents=True, exist_ok=True)
        rank = int(os.environ.get("RANK", "0"))
        row = {"time": time.time(), "rank": rank, "device": device, "event": event,
               "step": state.global_step,
               "allocated_gib": torch.cuda.memory_allocated(device) / 2**30,
               "reserved_gib": torch.cuda.memory_reserved(device) / 2**30,
               "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
               "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30}
        with (folder / f"gpu_memory.rank{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def on_train_begin(self, args, state, control, **kwargs):
        self.record(state, "train_begin")

    def on_substep_end(self, args, state, control, **kwargs):
        self.record(state, "substep_end")

    def on_step_end(self, args, state, control, **kwargs):
        self.record(state, "step_end")

    def on_evaluate(self, args, state, control, **kwargs):
        self.record(state, "evaluate")

    def on_train_end(self, args, state, control, **kwargs):
        self.record(state, "train_end")


callbacks_map["rank_memory"] = RankMemoryCallback
