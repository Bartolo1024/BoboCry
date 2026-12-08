"""Family-grouped repeated cross-validation of frozen five-class reason representations.

Uses only the 990 cached development rows (train + validation); test rows are never read.
Groups join app installation, recording, duplicate group and audio hash, so one Donate a Cry
app installation (an imperfect infant/family proxy) never spans training and held-out folds.
Kaggle copies inherit the installation of their Donate a Cry duplicate through these links.
"""

import argparse
import json
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from infant_cry.common import ROOT, write_json

LABELS = ["hungry", "belly_pain", "burping", "discomfort", "tired"]
FEATURES = ROOT / "artifacts/data_centric/v1/features"
CACHES = ROOT / "artifacts/five_class_metric_learning/caches"
HARMONIZED = ROOT / "artifacts/five_class_metric_learning/caches_harmonized8k_v1"
C_GRID = [0.001, 0.01, 0.1]
ENSEMBLE = ["original_ast", "wavlm_l9_mean_std", "emotion2vec_mean_std"]


def family_groups(df):
    """Connected components over shared app, recording, duplicate group or hash."""
    parent = list(range(len(df)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(df.itertuples(index=False)):
        for field in ("app_instance", "recording_id", "duplicate_group_id", "sha256"):
            value = getattr(row, field)
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            key = (field, value)
            if key in seen:
                parent[root(i)] = root(seen[key])
            seen[key] = i
    return np.array([root(i) for i in range(len(df))])


def load(meta):
    def stack(path):
        names = path / "metadata.parquet"
        if names.exists() and not (pd.read_parquet(names).sha256.values == meta.sha256.values).all():
            raise ValueError(f"Row order mismatch in {path}")

    def per_hash(name):
        return np.stack([np.load(CACHES / name / f"{h}.npy") for h in meta.sha256])

    stack(CACHES / "wavlm_base_plus")
    stack(CACHES / "emotion2vec")
    reps = {
        "mfcc": np.load(FEATURES / "mfcc.npy"),
        "acoustic": np.load(FEATURES / "acoustic.npy"),
        "original_ast": per_hash("original_ast"),
        "cryceleb_ast": per_hash("cryceleb_ast"),
        "enes_ast": per_hash("enes_ast"),
        "wavlm_l6_mean_std": np.load(CACHES / "wavlm_base_plus/layer6_mean_std.npy"),
        "wavlm_l9_mean_std": np.load(CACHES / "wavlm_base_plus/layer9_mean_std.npy"),
        "wavlm_l12_mean_std": np.load(CACHES / "wavlm_base_plus/layer12_mean_std.npy"),
        "emotion2vec_mean_std": np.load(CACHES / "emotion2vec/mean_std.npy"),
    }
    reps["ast_x3"] = np.hstack([reps["original_ast"], reps["cryceleb_ast"], reps["enes_ast"]])
    reps["ast+wavlm9"] = np.hstack([reps["original_ast"], reps["wavlm_l9_mean_std"]])
    reps["ast+wavlm9+e2v"] = np.hstack([reps["ast+wavlm9"], reps["emotion2vec_mean_std"]])
    for name, x in reps.items():
        if len(x) != len(meta) or not np.isfinite(x).all():
            raise ValueError(f"Invalid representation {name}")
    return reps


def load_harmonized(meta):
    if not (pd.read_parquet(HARMONIZED / "metadata.parquet").sha256.values == meta.sha256.values).all():
        raise ValueError("Row order mismatch in harmonized cache")
    reps = {n: np.load(HARMONIZED / f"{n}.npy") for n in ("original_ast", "cryceleb_ast")}
    reps["wavlm_l9_mean_std"] = np.load(HARMONIZED / "wavlm_l9_mean_std.npy")
    reps["ast+wavlm9"] = np.hstack([reps["original_ast"], reps["wavlm_l9_mean_std"]])
    return reps


def format_probe(reps, meta, g):
    """Grouped CV AUC for predicting the 44.1 kHz Kaggle format from each representation."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    target = (meta.sample_rate == 44100).values.astype(int)
    out = {}
    for name, x in reps.items():
        scores = np.zeros(len(target))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for a, b in GroupKFold(5).split(x, target, g):
                scores[b] = model(0.01, True).fit(x[a], target[a]).predict_proba(x[b])[:, 1]
        out[name] = float(roc_auc_score(target, scores))
    return out


def by_source(y, probs, meta):
    out = {}
    pred = probs.argmax(1)
    for source in sorted(meta.dataset_name.unique()):
        m = (meta.dataset_name == source).values
        rec = recall_score(y[m], pred[m], labels=range(5), average=None, zero_division=0)
        out[source] = {label: float(r) for label, r in zip(LABELS, rec)}
    d = (meta.dataset_name == "donateacry").values
    out["donateacry_macro_f1"] = float(
        f1_score(y[d], pred[d], labels=range(5), average="macro", zero_division=0)
    )
    return out


def model(c, balanced):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced" if balanced else None, max_iter=3000),
    )


def fit_select(x, y, g, balanced, seed):
    """Choose C by inner family-grouped CV on the training fold only, then refit."""
    inner = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
    scores = []
    for c in C_GRID:
        fold = []
        for a, b in inner.split(x, y, g):
            pred = model(c, balanced).fit(x[a], y[a]).predict(x[b])
            fold.append(f1_score(y[b], pred, labels=range(5), average="macro", zero_division=0))
        scores.append(np.mean(fold))
    best = C_GRID[int(np.argmax(scores))]
    return model(best, balanced).fit(x, y), best


def oof(x, y, g, balanced, seed, folds=5):
    probs = np.zeros((len(y), 5))
    chosen = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for a, b in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(x, y, g):
            clf, c = fit_select(x[a], y[a], g[a], balanced, seed)
            probs[b] = clf.predict_proba(x[b])
            chosen.append(c)
    return probs, chosen


def metrics(y, probs):
    pred = probs.argmax(1)
    recall = recall_score(y, pred, labels=range(5), average=None, zero_division=0)
    conf = probs.max(1)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(
        abs((pred[bins == k] == y[bins == k]).mean() - conf[bins == k].mean()) * (bins == k).mean()
        for k in range(10)
        if (bins == k).any()
    )
    return {
        "macro_f1": f1_score(y, pred, labels=range(5), average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": float((pred == y).mean()),
        "nll": log_loss(y, np.clip(probs, 1e-7, 1), labels=range(5)),
        "ece": float(ece),
        **{f"recall_{label}": float(r) for label, r in zip(LABELS, recall)},
    }


def pinned_check(meta, reps, y, g):
    """Re-run the historical train->validation protocol, split by family overlap."""
    train = (meta.partition == "train").values
    val = ~train
    seen = val & np.isin(g, g[train])
    out = {"validation_rows": int(val.sum()), "validation_rows_family_seen_in_train": int(seen.sum())}
    for name in ("original_ast", "wavlm_l9_mean_std"):
        x = reps[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf, c = fit_select(x[train], y[train], g[train], True, 42)
            # Decontaminated: drop training rows from families present in validation.
            clean = train & ~np.isin(g, g[val])
            clf_clean, _ = fit_select(x[clean], y[clean], g[clean], True, 42)
        p = clf.predict_proba(x[val])
        p_clean = clf_clean.predict_proba(x[val])
        yv, sv = y[val], seen[val]
        out[name] = {
            "C": c,
            "all_validation": metrics(yv, p),
            "family_seen_accuracy": float((p[sv].argmax(1) == yv[sv]).mean()),
            "family_unseen_accuracy": float((p[~sv].argmax(1) == yv[~sv]).mean()),
            "decontaminated_training_rows": int(clean.sum()),
            "decontaminated_all_validation": metrics(yv, p_clean),
        }
    return out


def summarize(rows):
    frame = pd.DataFrame(rows)
    keys = [k for k in frame.columns if k not in ("config", "repeat", "C")]
    agg = frame.groupby("config")[keys].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.sort_values("macro_f1_mean", ascending=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="artifacts/five_class_grouped_cv_v1")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--features", choices=["native", "harmonized"], default="native")
    a = p.parse_args()
    out = ROOT / a.output
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new --output")
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    meta = pd.read_parquet(FEATURES / "metadata.parquet")
    if not meta.partition.isin(["train", "validation"]).all():
        raise ValueError("Test rows are forbidden in this analysis")
    y = meta.normalized_label.map({label: i for i, label in enumerate(LABELS)}).values
    if np.isnan(y.astype(float)).any():
        raise ValueError("Unexpected label")
    y = y.astype(int)
    g = family_groups(meta)
    reps = load(meta) if a.features == "native" else load_harmonized(meta)
    ensemble = [n for n in ENSEMBLE if n in reps]

    jobs = [(name, True) for name in reps] + [("original_ast", False), ("wavlm_l9_mean_std", False)]
    seeds = [1000 + r for r in range(a.repeats)]
    results = Parallel(n_jobs=a.jobs)(
        delayed(oof)(reps[name], y, g, bal, seed) for name, bal in jobs for seed in seeds
    )
    rows, oof_store = [], {}
    i = 0
    for name, bal in jobs:
        config = name + ("" if bal else "_unweighted")
        for r, seed in enumerate(seeds):
            probs, chosen = results[i]
            i += 1
            oof_store[(config, r)] = probs
            rows.append({"config": config, "repeat": r, "C": json.dumps(chosen), **metrics(y, probs)})
    for r in range(a.repeats):
        probs = np.mean([oof_store[(n, r)] for n in ensemble], axis=0)
        oof_store[("ensemble", r)] = probs
        rows.append({"config": "ensemble_" + "+".join(ensemble), "repeat": r, "C": "", **metrics(y, probs)})
    hungry = np.tile(np.array([0.996, 0.001, 0.001, 0.001, 0.001]), (len(y), 1))
    rows.append({"config": "baseline_always_hungry", "repeat": 0, "C": "", **metrics(y, hungry)})
    prior = np.tile(np.bincount(y, minlength=5) / len(y), (len(y), 1))
    rows.append({"config": "baseline_class_prior", "repeat": 0, "C": "", **metrics(y, prior)})

    pd.DataFrame(rows).to_csv(out / "per_repeat.csv", index=False)
    table = summarize(rows)
    table.to_csv(out / "summary.csv")
    np.savez(out / "oof_probabilities.npz", **{f"{c}__r{r}": v for (c, r), v in oof_store.items()})
    sizes = pd.Series(g).value_counts()
    write_json(
        out / "results.json",
        {
            "rows": int(len(y)),
            "class_counts": dict(zip(LABELS, np.bincount(y, minlength=5).tolist())),
            "family_groups": int(len(sizes)),
            "largest_family_group_rows": int(sizes.max()),
            "protocol": "5-fold StratifiedGroupKFold x repeats; inner 3-fold grouped C selection; "
            "scaler fit per fold; test rows excluded",
            "repeats": a.repeats,
            "c_grid": C_GRID,
            "features": a.features,
            "ensemble": ensemble,
            "format_probe_auc_44k": format_probe(
                {k: v for k, v in reps.items() if "+" not in k and k != "ast_x3"}, meta, g
            ),
            "per_source_recall_repeat0": {
                c: by_source(y, oof_store[(c, 0)], meta)
                for c in ("original_ast", "wavlm_l9_mean_std", "ast+wavlm9", "ensemble")
                if (c, 0) in oof_store
            },
            "pinned_split_check": pinned_check(meta, reps, y, g),
            "seconds": time.monotonic() - start,
        },
    )
    cols = ["macro_f1_mean", "macro_f1_std", "balanced_accuracy_mean", "nll_mean"]
    cols += [f"recall_{label}_mean" for label in LABELS]
    print(table[cols].round(3).to_string())


if __name__ == "__main__":
    main()
