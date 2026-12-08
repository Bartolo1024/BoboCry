"""Read-only validation audit; snapshots checkpoints into a NEW output directory."""

import argparse
import itertools
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax, softmax
from sklearn.metrics import classification_report, confusion_matrix

from infant_cry.settings import load_config
from infant_cry.training.checkpointing import load_model
from infant_cry.training.trainer import Trainer
from infant_cry.training.metrics import metrics
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.common import write_json


def diagnostics(y, z, labels, out, name):
    p = softmax(z, axis=1)
    pred = p.argmax(1)
    confidence = p.max(1)
    correct = pred == y
    nll = -log_softmax(z, axis=1)[np.arange(len(y)), y]
    result = metrics(y, z, labels)
    result["overconfidence"] = {
        "incorrect_count": int((~correct).sum()),
        "incorrect_mean_confidence": float(confidence[~correct].mean())
        if (~correct).any()
        else None,
        "incorrect_mean_nll": float(nll[~correct].mean()) if (~correct).any() else None,
        "incorrect_fraction_of_total_nll": float(nll[~correct].sum() / nll.sum()),
        "incorrect_confidence_ge_90_count": int(((~correct) & (confidence >= 0.9)).sum()),
        "correct_mean_nll": float(nll[correct].mean()) if correct.any() else None,
    }
    cm = confusion_matrix(y, pred, labels=range(len(labels)))
    normalized = np.divide(
        cm,
        cm.sum(1, keepdims=True),
        out=np.zeros_like(cm, dtype=float),
        where=cm.sum(1, keepdims=True) != 0,
    )
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / f"{name}_confusion_counts.csv")
    pd.DataFrame(normalized * 100, index=labels, columns=labels).to_csv(
        out / f"{name}_confusion_percent.csv"
    )
    pd.DataFrame(result["per_class"]).T.to_csv(out / f"{name}_per_class.csv")
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
    for i, j in np.ndindex(cm.shape):
        ax.text(
            j,
            i,
            f"{cm[i, j]}\n{normalized[i, j]:.1%}",
            ha="center",
            va="center",
            color="white" if normalized[i, j] > 0.5 else "black",
        )
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="Actual",
        title=f"{name}: validation counts and row percentages",
    )
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / f"{name}_confusion.png", dpi=160)
    plt.close(fig)
    bins = np.minimum((confidence * 10).astype(int), 9)
    rows = []
    for b in range(10):
        m = bins == b
        rows.append(
            {
                "bin": b,
                "count": int(m.sum()),
                "confidence": float(confidence[m].mean()) if m.any() else None,
                "accuracy": float(correct[m].mean()) if m.any() else None,
            }
        )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    valid = [r for r in rows if r["count"]]
    axes[0].plot([r["confidence"] for r in valid], [r["accuracy"] for r in valid], "o-")
    axes[0].set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean confidence",
        ylabel="Observed accuracy",
        title=f"{name}: reliability (10 bins)",
    )
    axes[1].hist(
        [confidence[correct], confidence[~correct]],
        bins=np.linspace(0, 1, 11),
        label=["Correct", "Incorrect"],
        stacked=True,
    )
    axes[1].set(xlabel="Confidence", ylabel="Validation recordings")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / f"{name}_reliability.png", dpi=160)
    plt.close(fig)
    write_json(out / f"{name}_reliability_bins.json", rows)
    np.savez_compressed(out / f"{name}_validation_predictions.npz", y=y, logits=z)
    write_json(out / f"{name}_metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.run / "split"
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    # Freeze input artifacts before evaluation. No source checkpoint writes.
    shutil.copytree(source / "best_model", out / "best_snapshot")
    for file in (
        "split_manifest.parquet",
        "split_report.json",
        "training_history.csv",
        "config.yaml",
        "tracking.json",
    ):
        if (source / file).exists():
            shutil.copy2(source / file, out / file)
    state = torch.load(source / "last_checkpoint/state.pt", map_location="cpu", weights_only=True)
    latest_epoch = state["epoch"] + 1
    history = pd.DataFrame(state["history"])
    history.to_csv(out / "history_snapshot.csv", index=False)
    torch.save(state["model"], out / "latest_weights.pt")
    learning_rates = [g["lr"] for g in state["optimizer"]["param_groups"]]
    best_score = state["best"]
    del state
    cfg = load_config(out / "config.yaml", [])
    cfg.training.num_workers = 0
    torch.set_num_threads(cfg.training.cpu_threads)
    df = pd.read_parquet(out / "split_manifest.parquet")
    labels = cfg.data.labels
    train = df[df.partition == "train"]
    val = df[df.partition == "validation"].reset_index(drop=True)
    distribution = pd.DataFrame(
        {
            p: df[df.partition == p].normalized_label.value_counts().reindex(labels, fill_value=0)
            for p in ["train", "validation"]
        }
    )
    distribution["train_weight"] = len(train) / (len(labels) * distribution.train)
    distribution.to_csv(out / "class_distributions.csv")
    leakage = {}
    for a, b in itertools.combinations(["train", "validation", "test"], 2):
        da, db = df[df.partition == a], df[df.partition == b]
        leakage[f"{a}/{b}"] = {
            k: len(set(da[k].dropna()) & set(db[k].dropna()))
            for k in ["sample_id", "recording_id", "duplicate_group_id", "sha256", "infant_id"]
        }
    cross_duplicates = df.groupby("duplicate_group_id").filter(
        lambda g: g.dataset_name.nunique() > 1
    )
    audit = {
        "pairwise_shared_groups": leakage,
        "verified_infant_ids": int(df.infant_id.notna().sum()),
        "infant_independence": "unverifiable when IDs missing",
        "cross_dataset_duplicate_groups": int(cross_duplicates.duplicate_group_id.nunique()),
        "cross_dataset_duplicate_groups_spanning_partitions": int(
            (cross_duplicates.groupby("duplicate_group_id").partition.nunique() > 1).sum()
        ),
        "limitation": "Exact file/PCM and declared recording IDs only; near duplicates and unrecorded infant relationships cannot be ruled out.",
    }
    write_json(out / "leakage_audit.json", audit)
    model, meta = load_model(out / "best_snapshot", "cpu")
    trainer = Trainer(cfg, None, out)
    trainer.device = "cpu"
    processor = AudioProcessor(cfg.audio.model_dump(), cfg.model.architecture, model.extractor)
    loader = trainer.loader(val, processor, sliding=True)
    results = {}
    for name in ["best", "latest"]:
        if name == "latest":
            model.load_state_dict(
                torch.load(out / "latest_weights.pt", map_location="cpu", weights_only=True)
            )
        _, y, z, _ = trainer.evaluate_loader(
            model, loader, torch.nn.CrossEntropyLoss(), f"Audit {name} validation"
        )
        results[name] = diagnostics(y, z, labels, out, name)
    majority = labels.index(distribution.train.idxmax())
    baseline = classification_report(
        y,
        np.full_like(y, majority),
        labels=range(len(labels)),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    write_json(out / "majority_baseline.json", baseline)
    best_epoch = int(history.loc[history.val_macro_f1.idxmax(), "epoch"])
    summary = {
        "latest_epoch": latest_epoch,
        "best_epoch_by_macro_f1": best_epoch,
        "checkpoint_best_score": best_score,
        "best_checkpoint_recomputed_macro_f1": results["best"]["macro_f1"],
        "learning_rates_next_epoch": dict(zip(["backbone", "head"], learning_rates)),
        "majority_class": labels[majority],
        "majority_accuracy": float((y == majority).mean()),
        "majority_macro_f1": baseline["macro avg"]["f1-score"],
        "checkpoints": results,
        "test_evaluated": False,
        "original_checkpoint_temperature": meta.get("temperature", 1),
    }
    write_json(out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "checkpoints"}, indent=2))


if __name__ == "__main__":
    main()
