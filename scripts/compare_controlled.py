"""Consolidate completed validation-only runs without inspecting test metrics."""

import argparse
import json
from pathlib import Path
import pandas as pd
import yaml
from infant_cry.common import write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    results = []
    for path in sorted(Path("artifacts/experiments").glob("controlled_ast_*/split")):
        if not (path / "metrics.json").exists():
            continue
        m = json.loads((path / "metrics.json").read_text())
        cfg = yaml.safe_load((path / "config.yaml").read_text())
        if cfg["training"]["evaluate_test"]:
            raise ValueError("Refusing to compare a test-enabled development run")
        raw = m["validation_raw"]
        cal = m["validation"]
        before = json.loads((path / "calibration.json").read_text())
        tracking = json.loads((path / "tracking.json").read_text())
        row = {
            "experiment": cfg["experiment"]["name"],
            "architecture": cfg["model"]["architecture"],
            "transfer": cfg["model"]["transfer_learning"]["mode"],
            "trainable_parameters": m["parameters"]["trainable"],
            "split": cfg["split"]["strategy"],
            "split_sha256": cfg["split"]["manifest_sha256"],
            "seed": cfg["experiment"]["seed"],
            "backbone_lr": cfg["training"]["learning_rate"]["backbone"],
            "head_lr": cfg["training"]["learning_rate"]["head"],
            "class_balance": cfg["training"]["class_balance"]["strategy"],
            "label_smoothing": cfg["training"]["label_smoothing"],
            "augmentation": cfg["augmentation"]["enabled"],
            "best_epoch": m["best_epoch"],
            "completed_epochs": len(pd.read_csv(path / "training_history.csv")),
            "macro_f1": raw["macro_f1"],
            "balanced_accuracy": raw["balanced_accuracy"],
            "nll_raw": raw["nll"],
            "nll_calibrated": cal["nll"],
            "ece_raw": raw["ece_10_bins"],
            "ece_calibrated": cal["ece_10_bins"],
            "brier_raw": raw["brier"],
            "brier_calibrated": cal["brier"],
            "temperature": m["temperature"],
            "incorrect_high_confidence_raw": before["before"]["incorrect_high_confidence"],
            "incorrect_high_confidence_calibrated": before["after"]["incorrect_high_confidence"],
            "peak_gpu_allocated_mib": m["peak_gpu_memory_bytes"] / 1024**2,
            "training_seconds": m["training_seconds"],
            "budget_exhausted": m["budget_exhausted"],
            "wandb_url": tracking.get("url"),
        }
        for label in cfg["data"]["labels"]:
            for field in ("precision", "recall", "f1-score", "support"):
                row[label + "_" + field] = raw["per_class"][label][field]
        row["minority_mean_recall"] = (row["discomfort_recall"] + row["tired_recall"]) / 2
        results.append(row)
        cm = pd.DataFrame(
            raw["confusion_matrix"], index=cfg["data"]["labels"], columns=cfg["data"]["labels"]
        )
        cm.to_csv(a.output / (cfg["experiment"]["name"] + "_confusion.csv"))
    frame = pd.DataFrame(results)
    if frame.empty:
        raise ValueError("No completed runs")
    if frame.split_sha256.nunique() != 1 or frame.seed.nunique() != 1:
        raise ValueError("Experiments differ in split/seed")
    frame = frame.sort_values(
        ["macro_f1", "minority_mean_recall", "nll_calibrated"], ascending=[False, False, True]
    )
    frame.to_csv(a.output / "comparison.csv", index=False)
    write_json(a.output / "comparison.json", frame.to_dict("records"))
    columns = [
        "experiment",
        "best_epoch",
        "macro_f1",
        "balanced_accuracy",
        "discomfort_recall",
        "tired_recall",
        "nll_raw",
        "nll_calibrated",
        "ece_raw",
        "ece_calibrated",
        "peak_gpu_allocated_mib",
        "training_seconds",
    ]
    lines = [
        "# Controlled experiment results",
        "",
        "Validation development scores only. Each run uses the same pinned split and seed; test evaluation is disabled. Calibrated scores are apparent estimates on the validation data used to fit temperature. Equal time budgets do not imply equal completed epochs or optimizer steps.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, r in frame.iterrows():
        lines.append(
            "| "
            + " | ".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in columns)
            + " |"
        )
    lines += [
        "",
        "Full architecture, learning rates, balancing, per-class precision/recall/F1/support, Brier scores and W&B URLs are in comparison.csv. Peak memory means PyTorch allocated memory, not total GPU usage.",
        "",
        "## W&B runs",
        "",
    ]
    for _, r in frame.iterrows():
        lines.append(f"- [{r.experiment}]({r.wandb_url})")
    lines += [
        "",
        "## Selection caveats",
        "",
        "Ordering uses validation Macro F1, then mean discomfort/tired recall, then calibrated NLL. It is not a claim of independent generalization. Inspect minority support and coverage before deploying any candidate. No infant-independent or independent-source evaluation is available; repeated seeds and new verified annotations are needed. Do not select by accuracy alone.",
    ]
    (a.output / "COMPARISON.md").write_text("\n".join(lines) + "\n")
    print(frame[columns].to_string(index=False))


if __name__ == "__main__":
    main()
