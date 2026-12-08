"""High-dimensional evaluation; no selection on validation or 2-D appearance."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, silhouette_score
from infant_cry.metric_learning import LABELS
from infant_cry.training.metrics import metrics
from infant_cry.splits.strategies import components


def linear_probe(x, frame, seed=42, labels=None):
    labels = LABELS if labels is None else labels
    train = frame.partition.eq("train").to_numpy()
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1, max_iter=1000, class_weight="balanced", random_state=seed),
    )
    model.fit(x[train], frame.normalized_label[train])
    p = model.predict_proba(x[~train])[:, [list(model.classes_).index(k) for k in labels]]
    y = np.array([labels.index(k) for k in frame.normalized_label[~train]])
    return metrics(y, np.log(p.clip(1e-12)), labels)


def grouped_cv(x, frame, seed=42, source=False, strict_infant=False):
    if not frame.partition.eq("train").all():
        raise ValueError("Selection CV must contain training rows only")
    groups = components(frame, infant=strict_infant)
    y = frame.dataset_name.to_numpy() if source else frame.normalized_label.to_numpy()
    if len(set(y)) < 2:
        return {"status": "not_applicable", "reason": "Only one source/class"}
    splitter = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
    scores = []
    for tr, va in splitter.split(x, y, groups):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1, max_iter=1000, class_weight="balanced", random_state=seed),
        )
        model.fit(x[tr], y[tr])
        pred = model.predict(x[va])
        scores.append(
            {
                "macro_f1": f1_score(y[va], pred, average="macro", zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(y[va], pred),
            }
        )
    return {
        "folds": scores,
        "macro_f1": float(np.mean([s["macro_f1"] for s in scores])),
        "balanced_accuracy": float(np.mean([s["balanced_accuracy"] for s in scores])),
    }


def evaluate_embedding(x, frame, labels=None, strict_infant=False):
    labels = LABELS if labels is None else labels
    train = frame.partition.eq("train").to_numpy()
    groups = components(frame)
    y = np.array([labels.index(k) for k in frame.normalized_label])
    # Collapse reference recordings before ranking so copied files cannot fill top K.
    refs, targets, ref_groups = [], [], []
    for group in np.unique(groups[train]):
        mask = train & (groups == group)
        if len(set(y[mask])) != 1:
            raise ValueError("Conflicting retrieval reference labels")
        refs.append(x[mask].mean(0))
        targets.append(y[mask][0])
        ref_groups.append(group)
    refs, targets, ref_groups = np.asarray(refs), np.asarray(targets), np.asarray(ref_groups)
    query = np.flatnonzero(~train)
    distance = cdist(x[query], refs, "cosine")
    distance[groups[query, None] == ref_groups[None]] = np.inf
    order = np.argsort(distance, axis=1)
    relevance = (targets[order] == y[query, None]) & np.isfinite(
        np.take_along_axis(distance, order, 1)
    )
    precision = relevance.cumsum(1) / np.arange(1, len(refs) + 1)
    ap = (precision * relevance).sum(1) / np.maximum(relevance.sum(1), 1)
    recalls = {k: relevance[:, :k].any(1) for k in [1, 5, 10]}
    purity = relevance[:, :5].mean(1)
    per_class = {}
    for label, name in enumerate(labels):
        mask = y[query] == label
        per_class[name] = {
            "queries": int(mask.sum()),
            "average_precision": float(ap[mask].mean()),
            "purity_at_5": float(purity[mask].mean()),
            **{f"recall_at_{k}": float(v[mask].mean()) for k, v in recalls.items()},
        }
    votes = np.array(
        [np.bincount(targets[indices[:5]], minlength=len(labels)) for indices in order], dtype=float
    )
    prediction = votes.argmax(1)
    cosine = cdist(refs, refs, "cosine")
    upper = np.triu(np.ones_like(cosine, dtype=bool), 1)
    same = targets[:, None] == targets[None]
    singular = np.linalg.svd(refs - refs.mean(0), compute_uv=False)
    probability = singular / max(singular.sum(), 1e-12)
    rank = float(np.exp(-(probability * np.log(probability.clip(1e-12))).sum()))
    result = {
        "linear_probe": linear_probe(x, frame, labels=labels),
        "knn_macro_f1": f1_score(y[query], prediction, average="macro", zero_division=0),
        "knn_balanced_accuracy": balanced_accuracy_score(y[query], prediction),
        "retrieval_per_class": per_class,
        "class_balanced_recall": {
            str(k): float(np.mean([v[f"recall_at_{k}"] for v in per_class.values()]))
            for k in recalls
        },
        "mean_average_precision": float(ap.mean()),
        "class_balanced_map": float(np.mean([v["average_precision"] for v in per_class.values()])),
        "train_intra_class_cosine_distance": float(cosine[upper & same].mean()),
        "train_inter_class_cosine_distance": float(cosine[upper & ~same].mean()),
        "train_silhouette": float(silhouette_score(refs, targets, metric="cosine")),
        "train_effective_rank_singular_values": rank,
        "train_source_predictability": grouped_cv(
            x[train], frame[train].reset_index(drop=True), source=True, strict_infant=strict_infant
        ),
        "reference_recording_groups": len(refs),
        "retrieval_definition": "Recall@K is at least one same-class independent recording in top K, macro-averaged by query class; mAP uses all ranked reference groups",
        "nearest_neighbors": [
            {
                "query_sample_id": frame.iloc[i].sample_id,
                "reference_groups": ref_groups[order[j, :10]].tolist(),
                "labels": [labels[k] for k in targets[order[j, :10]]],
                "cosine_distance": distance[j, order[j, :10]].tolist(),
            }
            for j, i in enumerate(query)
        ],
    }
    # Probe evaluated on connected recording groups, not duplicate rows.
    grouped_rows, grouped_x = [], []
    for group in np.unique(groups):
        mask = groups == group
        row = frame[mask].iloc[0].copy()
        if frame[mask].partition.nunique() != 1:
            raise ValueError("Recording group crosses partitions")
        grouped_rows.append(row)
        grouped_x.append(x[mask].mean(0))
    result["recording_group_linear_probe"] = linear_probe(
        np.asarray(grouped_x), pd.DataFrame(grouped_rows).reset_index(drop=True), labels=labels
    )
    return result
