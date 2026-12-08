"""Exploratory AST embeddings; train-fit PCA/UMAP, no test audio, no external uploads."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from umap import UMAP
from infant_cry.common import write_json
from infant_cry.settings import load_config
from infant_cry.training.checkpointing import load_model
from infant_cry.training.trainer import Trainer
from infant_cry.data.preprocessing import AudioProcessor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for bounded embedding extraction")
    cfg = load_config("configs/experiments/controlled/02_partial_control.yaml", [])
    cfg.training.batch_size = 8
    cfg.training.num_workers = 2
    torch.set_num_threads(2)
    rows = pd.read_parquet(cfg.split.manifest_path)
    rows = rows[rows.partition.isin(["train", "validation"])].reset_index(drop=True)
    model, metadata = load_model(a.checkpoint, "cuda")
    processor = AudioProcessor(cfg.audio.model_dump(), cfg.model.architecture, model.extractor)
    trainer = Trainer(cfg, None, a.output)
    trainer.device = "cuda"
    loader = trainer.loader(rows, processor, sliding=True)
    sums = {}
    counts = {}
    from tqdm.auto import tqdm

    with torch.inference_mode():
        for x, _, indices in tqdm(loader, desc="AST embeddings"):
            embeddings = model.extract_embeddings(x.cuda(non_blocking=True)).cpu().numpy()
            for i, vector in zip(indices.tolist(), embeddings):
                sums[i] = sums.get(i, 0) + vector
                counts[i] = counts.get(i, 0) + 1
    features = np.stack([sums[i] / counts[i] for i in range(len(rows))])
    np.save(a.output / "embeddings.npy", features)
    # Metadata is private/ignored; never uploaded to W&B.
    rows[
        [
            "sample_id",
            "normalized_label",
            "dataset_name",
            "infant_id",
            "partition",
            "duplicate_group_id",
        ]
    ].to_parquet(a.output / "embedding_metadata.parquet", index=False)
    train = rows.partition.eq("train").to_numpy()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pca = PCA(n_components=2, random_state=42).fit(features[train])
    umap = UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
        transform_seed=42,
        n_jobs=1,
    ).fit(features[train])
    for name, reducer in [("PCA", pca), ("UMAP", umap)]:
        projection = np.empty((len(rows), 2))
        projection[train] = (
            reducer.embedding_ if name == "UMAP" else reducer.transform(features[train])
        )
        projection[~train] = reducer.transform(features[~train])
        np.save(a.output / (name.lower() + "_coordinates.npy"), projection)
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        for ax, column in zip(axes, ["normalized_label", "dataset_name", "infant_id"]):
            if not rows[column].notna().any():
                ax.text(
                    0.5,
                    0.5,
                    "No verified infant identifiers\nInfant coloring unavailable",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_axis_off()
                continue
            for value in sorted(rows[column].dropna().unique()):
                mask = rows[column].eq(value).to_numpy()
                ax.scatter(projection[mask, 0], projection[mask, 1], s=12, alpha=0.5, label=value)
            ax.set_title(column)
            ax.legend(fontsize=8)
            ax.set_xlabel(name + " 1")
            ax.set_ylabel(name + " 2")
        fig.suptitle(f"{name}: train-fitted projection, train + validation shown; exploratory only")
        fig.tight_layout()
        fig.savefig(a.output / (name.lower() + ".png"), dpi=160)
        plt.close(fig)
    write_json(
        a.output / "method.json",
        {
            "checkpoint": str(a.checkpoint),
            "model_experiment": metadata["config"]["experiment"]["name"],
            "rows": len(rows),
            "embedding_dimension": features.shape[1],
            "fit_partition": "train",
            "shown_partitions": ["train", "validation"],
            "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
            "umap": {"seed": 42, "neighbors": 15, "min_dist": 0.1, "metric": "cosine"},
            "warnings": [
                "Visualization is not evidence of separability or generalization.",
                "Same-partition duplicate versions remain and may overlap in the plot.",
                "No verified infant IDs; no identities inferred.",
            ],
        },
    )


if __name__ == "__main__":
    main()
