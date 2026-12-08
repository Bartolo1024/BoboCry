"""Consistent train-fit unsupervised UMAP/PCA; upload only aggregate plots to W&B."""

import argparse
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from umap import UMAP
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.metric_learning import LABELS
from infant_cry.training.tracking import configure_credentials

COLORS = dict(zip(LABELS, ["#3977bd", "#e59222", "#9c62b3", "#079b87", "#d2495c"]))
COLORS["isolation"] = "#857b4a"
PARAMS = dict(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric="cosine",
    random_state=42,
    transform_seed=42,
    n_jobs=1,
)


def scatter(ax, xy, frame, partition, focus=None, labels=None):
    labels = LABELS if labels is None else labels
    mask = frame.partition.eq(partition).to_numpy()
    if focus is not None:
        m = mask & frame.normalized_label.ne(focus).to_numpy()
        ax.scatter(*xy[m].T, c="#d4d8df", s=12, alpha=0.3, linewidths=0)
    for label in labels:
        if focus is not None and label != focus:
            continue
        m = mask & frame.normalized_label.eq(label).to_numpy()
        ax.scatter(
            *xy[m].T,
            c=COLORS[label],
            s=18 if partition == "train" else 28,
            alpha=0.55 if partition == "train" else 0.9,
            marker="o" if partition == "train" else "D",
            linewidths=0,
        )
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(alpha=0.12)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_plots(x, frame, out, title, labels=None):
    label_names = LABELS if labels is None else labels
    out.mkdir(parents=True, exist_ok=True)
    tr = frame.partition.eq("train").to_numpy()
    assert frame.partition.isin(["train", "validation"]).all()
    assert set(frame.normalized_label) == set(label_names)
    assert x.shape[0] == len(frame) and np.isfinite(x).all()
    legend = [
        Line2D(
            [0], [0], color=COLORS[k], marker="o", linestyle="", label=k.replace("_", " ").title()
        )
        for k in label_names
    ]
    coords = {}
    for name in ["umap", "pca"]:
        target = out / (name + "_coordinates.npy")
        if target.exists():
            xy = np.load(target)
        else:
            reducer = UMAP(**PARAMS) if name == "umap" else PCA(n_components=2, random_state=42)
            reducer.fit(x[tr])
            xy = np.zeros((len(x), 2))
            xy[tr] = reducer.embedding_ if name == "umap" else reducer.transform(x[tr])
            xy[~tr] = reducer.transform(x[~tr])
            np.save(target, xy)
        coords[name] = xy
        fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
        for ax, split in zip(axes, ["train", "validation"]):
            scatter(ax, xy, frame, split, labels=label_names)
            ax.set_title(split.title() + f" · {int(frame.partition.eq(split).sum())} samples")
        fig.suptitle(title + " · " + name.upper(), fontsize=16)
        fig.legend(
            handles=legend,
            loc="lower center",
            ncol=len(label_names),
            frameon=False,
            bbox_to_anchor=(0.5, 0.04),
        )
        fig.text(
            0.5,
            0.01,
            "Fit without labels on training only. Validation projected afterward. Test excluded. Visual separation is not a generalization metric.",
            ha="center",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.10, 1, 0.93))
        save(fig, out / (name + ".png"))
    fig, axes = plt.subplots(2, len(label_names), figsize=(20, 9), sharex=True, sharey=True)
    for row, split in enumerate(["train", "validation"]):
        for ax, label in zip(axes[row], label_names):
            scatter(ax, coords["umap"], frame, split, label, labels=label_names)
            ax.set_title(label.replace("_", " ").title() + " · " + split)
    fig.suptitle(title + " · class-highlight UMAP", fontsize=16)
    fig.text(
        0.5,
        0.01,
        "Same coordinates within this figure. Grey points: other classes. Distances across separately fitted experiment plots are not comparable.",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    save(fig, out / "umap_highlights.png")
    # High-dimensional training geometry, not distances from the visualization.
    normalized = x[tr] / np.maximum(np.linalg.norm(x[tr], axis=1, keepdims=True), 1e-12)
    labels = frame.normalized_label[tr].to_numpy()
    centroids = np.stack([normalized[labels == k].mean(0) for k in label_names])
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    distance = 1 - centroids @ centroids.T
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(distance, cmap="viridis", vmin=0)
    for i in range(len(label_names)):
        for j in range(len(label_names)):
            ax.text(
                j,
                i,
                f"{distance[i, j]:.2f}",
                ha="center",
                color="white" if distance[i, j] < distance.max() / 2 else "black",
            )
    ax.set(
        xticks=range(len(label_names)),
        yticks=range(len(label_names)),
        xticklabels=label_names,
        yticklabels=label_names,
        title=title + "\nHigh-dimensional centroid cosine distance",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    save(fig, out / "centroid_distances.png")
    similarities = normalized @ normalized.T
    upper = np.triu(np.ones_like(similarities, dtype=bool), 1)
    same = labels[:, None] == labels[None]
    from infant_cry.splits.strategies import components

    groups = components(frame[tr].reset_index(drop=True))
    upper &= groups[:, None] != groups[None]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(
        1 - similarities[upper & same],
        bins=40,
        alpha=0.5,
        density=True,
        label="Same class, distinct recording groups",
    )
    ax.hist(
        1 - similarities[upper & ~same], bins=40, alpha=0.5, density=True, label="Different classes"
    )
    ax.set(
        title=title + " · original embedding distances", xlabel="Cosine distance", ylabel="Density"
    )
    ax.legend()
    fig.tight_layout()
    save(fig, out / "distance_histogram.png")
    result_file = out.parent / "results.json"
    if result_file.exists():
        result = json.loads(result_file.read_text())
        counts = np.asarray(result["classification"]["confusion_matrix"])
        if counts.shape != (len(label_names), len(label_names)):
            raise ValueError("Confusion matrix does not match the label space")
        normalized = counts / np.maximum(counts.sum(1, keepdims=True), 1)
        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        for ax, values, percent in zip(axes, [counts, normalized], [False, True]):
            ax.imshow(values, cmap="Blues", vmin=0)
            for i in range(len(label_names)):
                for j in range(len(label_names)):
                    ax.text(
                        j,
                        i,
                        f"{values[i, j]:.1%}" if percent else str(counts[i, j]),
                        ha="center",
                        va="center",
                        color="white" if values[i, j] > values.max() / 2 else "black",
                    )
            ax.set(
                xticks=range(len(label_names)),
                yticks=range(len(label_names)),
                xticklabels=label_names,
                yticklabels=label_names,
                xlabel="Predicted",
                ylabel="Annotated",
                title="Row percentages" if percent else "Counts",
            )
            plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        fig.suptitle(title + " · held-out validation confusion")
        fig.tight_layout()
        save(fig, out / "confusion_matrix.png")
    write_json(
        out / "method.json",
        {
            "umap": PARAMS,
            "fit_partition": "train",
            "labels_used_for_fitting": False,
            "test_included": False,
            "input_dimensions": x.shape[1],
            "train": int(tr.sum()),
            "validation": int((~tr).sum()),
            "limitations": [
                "Same-partition duplicate versions retained",
                "Infant independence depends on the experiment manifest and identity evidence",
                "UMAP layouts fitted separately; compare high-dimensional metrics, not visual gaps",
            ],
        },
    )
    return coords["umap"]


def upload(run_dir, images):
    tracking_file = run_dir / "tracking.json"
    if not tracking_file.exists():
        return
    tracking = json.loads(tracking_file.read_text())
    marker = run_dir / "visualizations/upload_receipt.json"
    previous = json.loads(marker.read_text()).get("images", []) if marker.exists() else []
    images = [p for p in images if p.name not in previous]
    if not images:
        return
    configure_credentials()
    import wandb
    from urllib.parse import urlparse

    parts = urlparse(tracking["url"]).path.strip("/").split("/")
    if len(parts) != 4 or parts[2] != "runs" or parts[3] != tracking["run_id"]:
        raise ValueError("Tracking URL does not identify the saved run")

    run = wandb.init(
        entity=parts[0],
        project=parts[1],
        id=tracking["run_id"],
        resume="must",
        dir=str(run_dir),
        settings=wandb.Settings(
            console="off",
            disable_git=True,
            disable_code=True,
            save_code=False,
            x_disable_meta=True,
            x_disable_stats=True,
            x_disable_machine_info=True,
        ),
    )
    try:
        run.log({"embeddings/" + p.stem: wandb.Image(str(p)) for p in images})
    finally:
        run.finish()
    write_json(
        marker,
        {
            "url": tracking["url"],
            "images": previous + [p.name for p in images],
            "raw_audio_uploaded": False,
            "sample_or_infant_identifiers_uploaded": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default="artifacts/five_class_metric_learning/campaign_v1")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    root = ROOT / args.campaign
    if (root / "manifest.parquet").exists():
        frame = pd.read_parquet(root / "manifest.parquet")
        cfg = json.loads((root / "config.json").read_text())
        selected = json.loads((root / "selection.json").read_text())["representation"]
    else:
        protocol = json.loads((root / "protocol.json").read_text())
        if protocol.get("primary_labels") != LABELS:
            raise ValueError("Not a verified five-class auxiliary campaign")
        frame = pd.read_parquet(ROOT / "artifacts/data_centric/v1/features/metadata.parquet")
        frame.to_parquet(root / "manifest.parquet", index=False)
        selected = "original_ast"
        cfg = {
            "representations": {
                selected: "artifacts/five_class_metric_learning/caches/original_ast/native.npy"
            }
        }
        write_json(root / "config.json", cfg)
        write_json(
            root / "selection.json",
            {
                "representation": selected,
                "criterion": "Fixed original-AST auxiliary ablation, not validation selection",
            },
        )
    sources = [("frozen_" + selected, None, np.load(ROOT / cfg["representations"][selected]))]
    sources += [
        (path.parent.name, path.parent, np.load(path))
        for path in sorted(root.glob("*/embeddings.npy"))
        if (path.parent / "tracking.json").exists()
    ]
    overview = []
    for name, run_dir, x in sources:
        out = (run_dir or root / "frozen_baseline") / "visualizations"
        xy = make_plots(x, frame, out, name)
        if run_dir:
            write_json(
                out / "input_provenance.json",
                {
                    "embeddings_sha256": checksum(run_dir / "embeddings.npy"),
                    "manifest_sha256": checksum(root / "manifest.parquet"),
                },
            )
            if args.upload:
                upload(run_dir, sorted(out.glob("*.png")))
        overview.append((name, xy))
        print("Plotted", name, flush=True)
    fig, axes = plt.subplots(len(overview), 2, figsize=(12, 4 * len(overview)))
    for row, (name, xy) in enumerate(overview):
        for ax, split in zip(axes[row], ["train", "validation"]):
            scatter(ax, xy, frame, split)
            ax.set_title(name + " · " + split)
    fig.suptitle("Five-class representation experiments · fixed UMAP parameters", fontsize=16)
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    target = root / "umap_comparison.png"
    save(fig, target)
    print(target)


if __name__ == "__main__":
    main()
