"""Predeclared small grid; selection uses training-only group CV, never validation."""

import time
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, balanced_accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
from infant_cry.common import ROOT, write_json
from infant_cry.splits.strategies import components

GRIDS = {
    "logistic": [0.1, 1.0],
    "linear_svm": [0.1, 1.0],
    "rbf_svm": [1.0, 10.0],
    "random_forest": [5, None],
    "xgboost": [3, 5],
    "knn": [5, 15],
    "small_mlp": [0.001, 0.01],
}


def estimator(name, p):
    if name == "logistic":
        return LogisticRegression(C=p, max_iter=500, random_state=42)
    if name == "linear_svm":
        return LinearSVC(C=p, max_iter=3000, random_state=42)
    if name == "rbf_svm":
        return SVC(C=p, kernel="rbf", gamma="scale", random_state=42)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, max_depth=p, n_jobs=2, random_state=42)
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=100,
            max_depth=p,
            learning_rate=0.05,
            n_jobs=2,
            tree_method="hist",
            random_state=42,
            objective="multi:softprob",
        )
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=p, n_jobs=2)
    return MLPClassifier(
        hidden_layer_sizes=(32,), alpha=p, max_iter=200, early_stopping=False, random_state=42
    )


def preprocessing(train, other):
    scaler = StandardScaler().fit(train)
    a = scaler.transform(train)
    b = scaler.transform(other)
    pca = None
    if a.shape[1] > 64:
        pca = PCA(n_components=min(64, len(a) - 1), random_state=42).fit(a)
        a = pca.transform(a)
        b = pca.transform(b)
    return a, b, scaler, pca


def fit(name, p, x, y, balanced):
    model = estimator(name, p)
    if balanced and name == "knn":
        # kNN has no sample_weight; rebalance within this training fold only.
        rng = np.random.default_rng(42)
        n = max(np.bincount(y))
        idx = np.concatenate(
            [rng.choice(np.flatnonzero(y == k), n, replace=True) for k in np.unique(y)]
        )
        model.fit(x[idx], y[idx])
    elif balanced:
        model.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(x, y)
    return model


def main():
    root = ROOT / "artifacts/data_centric/v1"
    out = root / "benchmark"
    out.mkdir(exist_ok=False)
    frame = pd.read_parquet(root / "features/metadata.parquet")
    labels = ["hungry", "belly_pain", "burping", "discomfort", "tired"]
    y = np.array([labels.index(x) for x in frame.normalized_label])
    train = frame.partition.eq("train").to_numpy()
    validation = ~train
    assert set(frame.partition) == {"train", "validation"}
    groups = components(frame[train])
    splits = list(
        StratifiedGroupKFold(3, shuffle=True, random_state=42).split(
            np.zeros(train.sum()), y[train], groups
        )
    )
    for a, b in splits:
        assert not set(groups[a]) & set(groups[b])
    write_json(
        out / "protocol.json",
        {
            "seed": 42,
            "inner_folds": 3,
            "grouping": "connected recording and duplicate groups; infant independence unavailable",
            "grid": GRIDS,
            "pca": "64 dimensions only when original dimension >64; fitted inside each training fold",
            "balance": "inverse-frequency training sample weights; kNN uses training-fold-only replacement oversampling",
            "selection": "training CV Macro F1; validation evaluated once after selection for each model/feature/balance combination",
            "test_used": False,
        },
    )
    pd.DataFrame(
        {
            "sample_id": frame[train].sample_id,
            "inner_fold": [
                next(i for i, (_, b) in enumerate(splits) if j in set(b))
                for j in range(train.sum())
            ],
        }
    ).to_csv(out / "inner_folds.csv", index=False)
    results = []
    with threadpool_limits(limits=2):
        for feature in ["mfcc", "acoustic", "ast", "combined"]:
            x = np.load(root / "features" / (feature + ".npy"))
            xt = x[train]
            yt = y[train]
            prepared = [(*preprocessing(xt[a], xt[b])[:2], yt[a], yt[b]) for a, b in splits]
            xf, xv, _, _ = preprocessing(xt, x[validation])
            for name, grid in GRIDS.items():
                for balanced in [False, True]:
                    tick = time.perf_counter()
                    search = []
                    warning_count = 0
                    for p in grid:
                        scores = []
                        for a, b, ya, yb in prepared:
                            with warnings.catch_warnings(record=True) as caught:
                                model = fit(name, p, a, ya, balanced)
                            warning_count += len(caught)
                            scores.append(
                                f1_score(
                                    yb,
                                    model.predict(b),
                                    average="macro",
                                    labels=range(5),
                                    zero_division=0,
                                )
                            )
                        search.append(
                            {"parameter": p, "scores": scores, "mean": float(np.mean(scores))}
                        )
                    best = max(search, key=lambda r: r["mean"])
                    selection_seconds = time.perf_counter() - tick
                    tick = time.perf_counter()
                    with warnings.catch_warnings(record=True) as caught:
                        model = fit(name, best["parameter"], xf, yt, balanced)
                    warning_count += len(caught)
                    fit_seconds = time.perf_counter() - tick
                    predictions = model.predict(xv)
                    times = []
                    for _ in range(10):
                        tick = time.perf_counter()
                        model.predict(xv)
                        times.append(time.perf_counter() - tick)
                    report = classification_report(
                        y[validation],
                        predictions,
                        labels=range(5),
                        target_names=labels,
                        output_dict=True,
                        zero_division=0,
                    )
                    result = {
                        "features": feature,
                        "classifier": name,
                        "balanced": balanced,
                        "parameter": best["parameter"],
                        "inner_cv_macro_f1": best["mean"],
                        "macro_f1": report["macro avg"]["f1-score"],
                        "balanced_accuracy": balanced_accuracy_score(y[validation], predictions),
                        "per_class": {label: report[label] for label in labels},
                        "selection_seconds": selection_seconds,
                        "fit_seconds": fit_seconds,
                        "inference_ms_per_recording": float(np.median(times) * 1000 / len(xv)),
                        "latency_scope": "classifier on cached/transformed features; audio extraction excluded",
                        "warnings": warning_count,
                        "search": search,
                    }
                    results.append(result)
                    stem = f"{feature}_{name}_{'balanced' if balanced else 'unweighted'}"
                    np.save(out / (stem + "_predictions.npy"), predictions)
                    write_json(out / (stem + ".json"), result)
                    print(feature, name, balanced, round(result["macro_f1"], 4), flush=True)
    write_json(out / "results.json", results)
    pd.DataFrame(
        [{k: v for k, v in r.items() if k not in ("per_class", "search")} for r in results]
    ).to_csv(out / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
