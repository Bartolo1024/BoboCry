"""Validation-fitted calibration; apparent performance is not an independent test."""

import numpy as np
import pandas as pd
from scipy.special import softmax
from infant_cry.common import write_json
from infant_cry.training.metrics import calibrate, metrics


def calibration_report(y, logits, labels, output, min_samples=50):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    temperature, fitted = calibrate(y, logits, min_samples, len(labels))
    report = {
        "temperature": temperature,
        "fitted": fitted,
        "fit_partition": "validation",
        "evaluation_partition": "same validation (apparent)",
        "high_confidence_threshold": 0.9,
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    coverage = []
    for ax, (name, temp) in zip(axes, [("before", 1.0), ("after", temperature)]):
        p = softmax(logits / temp, axis=1)
        conf = p.max(1)
        correct = p.argmax(1) == y
        result = metrics(y, logits, labels, temp)
        result["incorrect_high_confidence"] = int(((~correct) & (conf >= 0.9)).sum())
        report[name] = result
        buckets = np.minimum((conf * 10).astype(int), 9)
        points = [
            (float(conf[buckets == b].mean()), float(correct[buckets == b].mean()))
            for b in range(10)
            if (buckets == b).any()
        ]
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.plot(*np.array(points).T, "o-")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence", ylabel="Accuracy", title=name)
        for threshold in np.linspace(0, 1, 21):
            keep = conf >= threshold
            row = {
                "calibration": name,
                "threshold": threshold,
                "coverage": float(keep.mean()),
                "accepted": int(keep.sum()),
                "accuracy": float(correct[keep].mean()) if keep.any() else None,
            }
            for i, label in enumerate(labels):
                mask = y == i
                row[label + "_coverage"] = float(keep[mask].mean()) if mask.any() else None
            coverage.append(row)
    fig.suptitle("Validation reliability — temperature fitted on this same partition")
    fig.tight_layout()
    fig.savefig(output / "reliability.png", dpi=150)
    plt.close(fig)
    frame = pd.DataFrame(coverage)
    frame.to_csv(output / "coverage_accuracy.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, group in frame.groupby("calibration"):
        ax.plot(group.coverage, group.accuracy, "o-", label=name)
    ax.set(
        xlabel="Prediction coverage",
        ylabel="Accuracy of accepted predictions",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "coverage_accuracy.png", dpi=150)
    plt.close(fig)
    write_json(output / "calibration.json", report)
    return report
