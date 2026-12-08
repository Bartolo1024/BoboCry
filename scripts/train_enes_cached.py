"""Permission-gated Enes cached-feature baselines with infant-grouped selection."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from infant_cry.common import ROOT, write_json
from infant_cry.research.features import FrozenEncoder, cached_features
from infant_cry.training.metrics import metrics
from infant_cry.training.calibration import calibration_report


def balanced_recording_weights(frame):
    n = frame.groupby("recording_id").sample_id.transform("size")
    parents = frame.groupby("infant_id").recording_id.transform("nunique")
    weights = 1 / (n * parents)
    return weights.to_numpy() / weights.mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    dec = json.loads((ROOT / "artifacts/expanded/eligibility/decisions.json").read_text())[
        "enes_baby_cries"
    ]
    if not dec["eligible"]:
        raise RuntimeError("Enes blocked: " + dec["blocker"])
    c = cfg["training_config"]
    out = ROOT / "artifacts/experiments" / c["experiment"]["name"]
    out.mkdir(parents=True, exist_ok=False)
    df = pd.read_parquet(ROOT / c["split"]["manifest_path"])
    df = df[df.partition.isin(["train", "validation"])].reset_index(drop=True)
    train = df.partition.eq("train").to_numpy()
    assert not set(df[train].infant_id) & set(df[~train].infant_id)
    labels = c["data"]["labels"]
    y = np.array([labels.index(k) for k in df.normalized_label])
    torch.set_num_threads(2)
    kind = cfg["features"]
    arrays = []
    for feature in ["ast", "acoustic"] if kind == "combined" else [kind]:
        encoder = FrozenEncoder(
            feature,
            ROOT / c["model"]["checkpoint"] if feature == "ast" else None,
            device="cuda" if feature == "ast" else "cpu",
        )
        x, cache = cached_features(df, encoder, ROOT / "data/features/enes")
        arrays.append(x)
        write_json(out / (feature + "_cache.json"), cache)
    x = np.concatenate(arrays, axis=1)
    start = time.monotonic()
    tr = df[train].reset_index(drop=True)
    folds = list(
        StratifiedGroupKFold(3, shuffle=True, random_state=42).split(
            x[train], y[train], tr.infant_id
        )
    )
    scores = []
    for strength in [0.1, 1.0]:
        values = []
        for ia, ib in folds:
            ss = StandardScaler().fit(x[train][ia])
            model = LogisticRegression(C=strength, max_iter=2000, random_state=42).fit(
                ss.transform(x[train][ia]),
                y[train][ia],
                sample_weight=balanced_recording_weights(tr.iloc[ia]),
            )
            values.append(
                f1_score(
                    y[train][ib],
                    model.predict(ss.transform(x[train][ib])),
                    average="macro",
                    labels=range(len(labels)),
                    zero_division=0,
                )
            )
        scores.append((float(np.mean(values)), strength))
    strength = max(scores)[1]
    ss = StandardScaler().fit(x[train])
    model = LogisticRegression(C=strength, max_iter=2000, random_state=42).fit(
        ss.transform(x[train]), y[train], sample_weight=balanced_recording_weights(tr)
    )
    z = model.decision_function(ss.transform(x[~train]))
    cal = calibration_report(y[~train], z, labels, out)
    val = df[~train].reset_index(drop=True)
    perinfant = {}
    groupz = []
    groupy = []
    for identity, indices in val.groupby("infant_id").indices.items():
        perinfant[identity] = metrics(y[~train][indices], z[indices], labels)
    for _, indices in val.groupby("recording_id").indices.items():
        if len(set(y[~train][indices])) == 1:
            groupz.append(z[indices].mean(0))
            groupy.append(int(y[~train][indices][0]))
    rng = np.random.default_rng(42)
    groups = list(val.groupby("infant_id").indices.values())
    boot = []
    for _ in range(500):
        indices = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boot.append(
            f1_score(
                y[~train][indices],
                z[indices].argmax(1),
                labels=range(len(labels)),
                average="macro",
                zero_division=0,
            )
        )
    write_json(
        out / "evaluation.json",
        {
            "segment": cal,
            "recording": metrics(groupy, np.array(groupz), labels),
            "per_infant": perinfant,
            "infant_bootstrap_macro_f1_interval": np.percentile(boot, [2.5, 97.5]).tolist(),
            "uncertainty": "Only four validation source infants; percentile bootstrap is exploratory and unstable",
            "inner_cv": scores,
            "test_enabled": False,
            "seconds": time.monotonic() - start,
        },
    )
    np.savez(
        out / "linear.npz",
        mean=ss.mean_,
        scale=ss.scale_,
        coef=model.coef_,
        intercept=model.intercept_,
    )
    write_json(
        out / "metadata.json",
        {
            "kind": "frozen_linear",
            "labels": labels,
            "task": "enes_context",
            "features": "original_ast" if kind == "ast" else kind,
            "encoder": c["model"]["checkpoint"],
            "temperature": cal["temperature"],
            "calibrated": cal["fitted"],
            "annotation_type": "parent context, not confirmed cause",
        },
    )
    from infant_cry.training.tracking import configure_credentials

    configure_credentials()
    import wandb

    run = wandb.init(
        project="infant-cry-ai",
        name=c["experiment"]["name"],
        dir=str(out),
        mode=c["tracking"]["mode"],
        settings=wandb.Settings(
            disable_git=True,
            disable_code=True,
            save_code=False,
            x_disable_meta=True,
            x_disable_stats=True,
            console="off",
        ),
    )
    run.log(
        {
            k: cal["before"][k]
            for k in ["accuracy", "macro_f1", "balanced_accuracy", "nll", "brier", "ece_10_bins"]
        }
    )
    write_json(out / "tracking.json", {"url": run.url})
    run.finish()


if __name__ == "__main__":
    main()
