"""Exploratory representation analysis; all fitted transforms use training only."""

import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist, pdist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, balanced_accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from umap import UMAP
from infant_cry.common import ROOT, write_json
from infant_cry.splits.strategies import components


def main():
    root = ROOT / "artifacts/data_centric/v1"
    out = root / "representations"
    out.mkdir(exist_ok=False)
    df = pd.read_parquet(root / "features/metadata.parquet")
    train = df.partition.eq("train").to_numpy()
    ids = np.flatnonzero(train)
    groups = components(df)
    labels = sorted(df.normalized_label.unique())
    neighbors = {}
    scores = {}
    with threadpool_limits(limits=2):
        for kind in ["mfcc", "acoustic", "ast", "combined"]:
            x = np.load(root / "features" / (kind + ".npy"))
            scaler = StandardScaler().fit(x[train])
            z = scaler.transform(x)
            distances = cdist(z, z[train], metric="cosine")
            distances[groups[:, None] == groups[train][None, :]] = np.inf
            nearest = np.argsort(distances, axis=1)[:, :5]
            purity = np.mean(
                df.normalized_label.to_numpy()[ids[nearest]]
                == df.normalized_label.to_numpy()[:, None],
                axis=1,
            )
            centroids = np.stack(
                [z[train & df.normalized_label.eq(k).to_numpy()].mean(0) for k in labels]
            )
            pd.DataFrame(
                cdist(centroids, centroids, "cosine"), index=labels, columns=labels
            ).to_csv(out / (kind + "_centroid_cosine.csv"))
            t = df[train].reset_index(drop=True)
            pair_dist = pdist(z[train], metric="cosine")
            i, j = np.triu_indices(len(t), 1)
            valid = groups[train][i] != groups[train][j]
            same = t.normalized_label.to_numpy()[i] == t.normalized_label.to_numpy()[j]
            rng = np.random.default_rng(42)
            pair_rows = []
            for name, mask in [("within_class", valid & same), ("between_class", valid & ~same)]:
                values = pair_dist[mask]
                chosen = rng.choice(values, min(10000, len(values)), replace=False)
                pair_rows.extend({"type": name, "distance": float(v)} for v in chosen)
            pd.DataFrame(pair_rows).to_csv(
                out / (kind + "_distance_distributions.csv"), index=False
            )
            fig, ax = plt.subplots(figsize=(7, 4))
            for name in ["within_class", "between_class"]:
                ax.hist(
                    [r["distance"] for r in pair_rows if r["type"] == name],
                    bins=40,
                    density=True,
                    alpha=0.5,
                    label=name,
                )
            ax.set(
                xlabel="Cosine distance (training-standardized features)",
                ylabel="Density",
                title=kind + " — distinct recording groups",
            )
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / (kind + "_distances.png"), dpi=140)
            plt.close(fig)
            result = {
                "silhouette_train_class": float(
                    silhouette_score(z[train], t.normalized_label, metric="cosine")
                ),
                "silhouette_train_dataset": float(
                    silhouette_score(z[train], t.dataset_name, metric="cosine")
                ),
                "neighborhood_purity": {
                    part: {
                        k: float(purity[(df.partition == part) & (df.normalized_label == k)].mean())
                        for k in labels
                    }
                    for part in ["train", "validation"]
                },
            }
            # Identical grouped folds for both prediction targets; source baseline differs from reason baseline.
            folds = list(
                StratifiedGroupKFold(3, shuffle=True, random_state=42).split(
                    x[train], t.normalized_label, groups[train]
                )
            )
            result["predictability"] = {}
            for target in ["normalized_label", "dataset_name"]:
                yy = t[target].to_numpy()
                pred = np.empty(len(t), dtype=object)
                for a, b in folds:
                    assert not set(groups[train][a]) & set(groups[train][b])
                    ss = StandardScaler().fit(x[train][a])
                    xa = ss.transform(x[train][a])
                    xb = ss.transform(x[train][b])
                    if xa.shape[1] > 64:
                        pp = PCA(64, random_state=42).fit(xa)
                        xa = pp.transform(xa)
                        xb = pp.transform(xb)
                    model = LogisticRegression(
                        C=1, class_weight="balanced", max_iter=1000, random_state=42
                    ).fit(xa, yy[a])
                    pred[b] = model.predict(xb)
                ba = balanced_accuracy_score(yy, pred)
                chance = 1 / len(set(yy))
                result["predictability"][target] = {
                    "training_group_cv_balanced_accuracy": ba,
                    "macro_f1": f1_score(yy, pred, average="macro"),
                    "chance_balanced_accuracy": chance,
                    "normalized_above_chance": (ba - chance) / (1 - chance),
                }
            scores[kind] = result
            if kind == "ast":
                for i, row in df.iterrows():
                    neighbors[row.sample_id] = [
                        {
                            "sample_id": df.iloc[ids[j]].sample_id,
                            "dataset_name": df.iloc[ids[j]].dataset_name,
                            "normalized_label": df.iloc[ids[j]].normalized_label,
                            "distance": float(distances[i, j]),
                            "metric": "cosine, training-standardized frozen AST",
                        }
                        for j in nearest[i]
                    ]
                pca = PCA(n_components=2, random_state=42).fit(z[train])
                coords = {"pca": pca.transform(z)}
                reducer = UMAP(
                    n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42, n_jobs=1
                ).fit(z[train])
                uv = np.empty((len(df), 2))
                uv[train] = reducer.embedding_
                uv[~train] = reducer.transform(z[~train])
                coords["umap"] = uv
                for method, xy in coords.items():
                    pd.DataFrame(
                        {
                            "sample_id": df.sample_id,
                            "x": xy[:, 0],
                            "y": xy[:, 1],
                            "partition": df.partition,
                        }
                    ).to_csv(out / (method + "_coordinates.csv"), index=False)
                    for color in [
                        "normalized_label",
                        "dataset_name",
                        "duration_seconds",
                        "recording_condition",
                    ]:
                        fig, ax = plt.subplots(figsize=(8, 5))
                        if color == "duration_seconds":
                            points = ax.scatter(*xy.T, c=df[color], s=13, cmap="viridis", alpha=0.7)
                            fig.colorbar(points, ax=ax, label="Seconds")
                        else:
                            values = df[color].fillna("unavailable").astype(str)
                            for v in sorted(values.unique()):
                                mask = values == v
                                ax.scatter(*xy[mask].T, s=13, alpha=0.65, label=v)
                            ax.legend(fontsize=8, loc="best")
                        ax.set(
                            title=f"Frozen AST {method.upper()} — {color}\nExploratory; transform fitted on training only",
                            xlabel="Component 1",
                            ylabel="Component 2",
                        )
                        fig.tight_layout()
                        fig.savefig(out / f"{method}_{color}.png", dpi=150)
                        plt.close(fig)
    write_json(out / "neighbors.json", neighbors)
    write_json(out / "metrics.json", scores)
    write_json(
        out / "scope.json",
        {
            "training": int(train.sum()),
            "validation": int((~train).sum()),
            "test_used": False,
            "verified_infants": int(df.infant_id.nunique()),
            "infant_plot": "Unavailable: no verified infant identifiers",
            "neighbors": "training only, excluding same connected recording/PCM component",
            "interpretation": "Exploratory geometry is not proof of class separability or annotation correctness. Source predictability is group-CV within training, not independent generalization.",
        },
    )
    df.groupby(["partition", "normalized_label", "dataset_name"]).size().rename("samples").to_csv(
        out / "class_source_counts.csv"
    )
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
