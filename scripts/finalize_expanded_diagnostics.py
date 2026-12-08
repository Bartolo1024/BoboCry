"""Saved-prediction diagnostics only; no model selection or test evaluation."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from infant_cry.common import ROOT, write_json
from infant_cry.training.metrics import metrics


def main():
    out = ROOT / "artifacts/expanded/representation_comparison_v1"
    root = ROOT / "artifacts/data_centric/v1/features"
    frame = pd.read_parquet(root / "metadata.parquet")
    train = frame.partition.eq("train").to_numpy()
    val = frame[~train].reset_index(drop=True)
    labels = ["hungry", "belly_pain", "burping", "discomfort", "tired"]
    report = {}
    with threadpool_limits(limits=2):
        for name, path in [
            ("original_ast", root / "ast.npy"),
            ("adapted_ast", out / "adapted.npy"),
        ]:
            x = np.load(path)
            z = StandardScaler().fit(x[train]).transform(x)
            report[name] = {
                "training_class_silhouette_cosine": float(
                    silhouette_score(z[train], frame[train].normalized_label, metric="cosine")
                ),
                "training_source_silhouette_cosine": float(
                    silhouette_score(z[train], frame[train].dataset_name, metric="cosine")
                ),
            }
            pca = PCA(2, random_state=42).fit(z[train])
            xy = pca.transform(z)
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for ax, column in zip(axes, ["normalized_label", "dataset_name"]):
                for value in sorted(frame[column].unique()):
                    mask = frame[column] == value
                    ax.scatter(*xy[mask].T, s=8, alpha=0.5, label=value)
                ax.legend(fontsize=7)
                ax.set_title(column)
            fig.suptitle(name + " PCA — exploratory; fit on training only")
            fig.tight_layout()
            fig.savefig(out / (name + "_pca.png"), dpi=140)
            plt.close(fig)
        for folder in out.iterdir():
            if not folder.is_dir() or not (folder / "validation_logits.npz").exists():
                continue
            values = np.load(folder / "validation_logits.npz")
            y, z = values["y"], values["logits"]
            cm = np.array(metrics(y, z, labels)["confusion_matrix"])
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for ax, a, title in [
                (axes[0], cm, "Counts"),
                (axes[1], cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100, "Row percentages"),
            ]:
                ax.imshow(a, cmap="Blues")
                ax.set_xticks(range(5), labels, rotation=35, ha="right")
                ax.set_yticks(range(5), labels)
                ax.set_title(title)
                for i in range(5):
                    for j in range(5):
                        ax.text(
                            j,
                            i,
                            f"{a[i, j]:.1f}" if title != "Counts" else str(a[i, j]),
                            ha="center",
                            va="center",
                            fontsize=8,
                        )
            fig.tight_layout()
            fig.savefig(folder / "confusion_matrix.png", dpi=140)
            plt.close(fig)
            slices = {}
            for source, idx in val.groupby("dataset_name").indices.items():
                slices["source:" + source] = metrics(y[idx], z[idx], labels)
            for low, high in [(0, 3), (3, 5), (5, 300)]:
                mask = (val.duration_seconds > low) & (val.duration_seconds <= high)
                if mask.any():
                    slices[f"duration_{low}_{high}"] = metrics(y[mask], z[mask], labels)
            write_json(
                folder / "validation_slices.json",
                {
                    "slices": slices,
                    "recording_condition_analysis": "Unavailable: conditions are not verified in the historical manifest",
                    "source_independence": False,
                },
            )
    write_json(out / "geometry.json", report)


if __name__ == "__main__":
    main()
