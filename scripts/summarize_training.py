"""Extract logged training/validation metrics and plot the completed SFT run."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/v3_120s_motion_proxy_600episodes_per_action"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/training_analysis_20261119_v2"))
    args = parser.parse_args()
    state = json.loads((args.checkpoint / "trainer_state.json").read_text())
    history = state["log_history"]
    train = [x for x in history if "loss" in x]
    validation = [x for x in history if "eval_loss" in x]
    log = [json.loads(line) for line in (args.checkpoint.parent / "logging.jsonl").read_text().splitlines()]
    epochs = []
    for epoch in range(1, int(state["epoch"]) + 1):
        rows = [x for x in train if epoch - 1 < x["epoch"] <= epoch]
        epochs.append({"epoch": epoch, "steps": len(rows),
                       "mean_logged_train_loss": statistics.mean(x["loss"] for x in rows),
                       "mean_logged_train_token_acc": statistics.mean(x["token_acc"] for x in rows)})
    manifest = [json.loads(s) for s in (args.dataset_dir / "manifest.jsonl").read_text().splitlines()]
    ids = {split: {r["episode_raw_id"] for r in manifest if r["split"] == split} for split in ("train", "val")}
    assert not ids["train"] & ids["val"], "Episode split leakage"
    distribution = {}
    for line in (args.dataset_dir / "val.jsonl").read_text().splitlines():
        answer = json.loads(json.loads(line)["messages"][-1]["content"])
        for row in answer.get("l2_labels", []):
            for dimension in ("object", "sop"):
                for label, value in row[dimension].items():
                    distribution.setdefault(f"{dimension}.{label}", Counter())[str(value)] += 1
        omission = answer.get("final_omission")
        if isinstance(omission, dict):
            distribution.setdefault("final_omission", Counter())[str(omission["label"])] += 1
        for count in answer.get("counts", []):
            distribution.setdefault("count.verdict", Counter())[count["verdict"]] += 1
    report = {
        "checkpoint": str(args.checkpoint), "best_checkpoint": state["best_model_checkpoint"],
        "completed_steps": state["global_step"], "epochs": epochs, "validation": validation,
        "training_totals": next(x for x in reversed(log) if "train_runtime" in x),
        "dataset": json.loads((args.dataset_dir / "summary.json").read_text()),
        "episode_split_overlap": len(ids["train"] & ids["val"]),
        "validation_teacher_distribution": distribution,
        "notes": ["Train means are unweighted means of online optimization-step logs, not a final-checkpoint train-set evaluation.",
                  "Validation token accuracy uses teacher-forced decoding; it is not generated quality-label accuracy.",
                  "No independent test split or complete base/SFT generation comparison was available when this summary was created."],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "training_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    steps = [x["step"] for x in train]
    losses = [x["loss"] for x in train]
    axes[0].plot(steps, losses, alpha=0.3, color="#2563eb", label="Online train loss")
    axes[0].plot(steps, [statistics.mean(losses[max(0, i - 9):i + 1]) for i in range(len(losses))], color="#2563eb", label="Train (10-step average)")
    axes[0].plot([x["step"] for x in validation], [x["eval_loss"] for x in validation], "o-", color="#d97706", label="Validation loss")
    axes[1].plot(steps, [x["token_acc"] * 100 for x in train], alpha=0.35, color="#2563eb", label="Online train")
    axes[1].plot([x["step"] for x in validation], [x["eval_token_acc"] * 100 for x in validation], "o-", color="#d97706", label="Validation")
    for ax, title, ylabel in zip(axes, ("Loss", "Teacher-forced token accuracy"), ("Cross entropy", "Accuracy (%)")):
        ax.set(title=title, xlabel="Optimizer step", ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.legend()
        for boundary in (86, 172):
            ax.axvline(boundary, color="gray", alpha=0.2, linestyle="--")
    fig.savefig(args.output_dir / "learning_curves.png", dpi=170)
    print(json.dumps({"output": str(args.output_dir), "epochs": epochs, "final_validation": validation[-1]}, indent=2))


if __name__ == "__main__":
    main()
