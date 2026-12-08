"""One fixed downstream comparison; no validation tuning or test inference."""

import argparse
import time
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics.pairwise import cosine_distances
from threadpoolctl import threadpool_limits
from infant_cry.common import ROOT, write_json, checksum
from infant_cry.research.features import FrozenEncoder, cached_features
from infant_cry.training.metrics import metrics
from infant_cry.training.calibration import calibration_report
from infant_cry.splits.strategies import components


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    root = ROOT / "artifacts/data_centric/v1/features"
    out = ROOT / a.output
    out.mkdir(parents=True, exist_ok=False)
    rows = pd.read_parquet(root / "metadata.parquet")
    assert set(rows.partition) == {"train", "validation"}
    torch.set_num_threads(2)
    encoder = FrozenEncoder("ast", ROOT / a.encoder, device="cuda")
    adapted, cache = cached_features(rows, encoder, ROOT / "data/features/expanded")
    np.save(out / "adapted.npy", adapted)
    write_json(out / "cache.json", cache)
    arrays = {
        "acoustic": np.load(root / "acoustic.npy"),
        "original_ast": np.load(root / "ast.npy"),
        "adapted_ast": adapted,
        "original_combined": np.load(root / "combined.npy"),
        "adapted_combined": np.c_[adapted, np.load(root / "acoustic.npy")],
    }
    labels = ["hungry", "belly_pain", "burping", "discomfort", "tired"]
    train = rows.partition.eq("train").to_numpy()
    y = np.array([labels.index(k) for k in rows.normalized_label])
    g = components(rows)
    results = {}
    from infant_cry.training.tracking import configure_credentials

    configure_credentials()
    import wandb

    run = wandb.init(
        project="infant-cry-ai",
        name="reason_ast_adapted_v1",
        dir=str(out),
        config={
            "train": int(train.sum()),
            "validation": int((~train).sum()),
            "C": 1,
            "balanced": True,
            "test_enabled": False,
        },
        settings=wandb.Settings(
            disable_git=True,
            disable_code=True,
            save_code=False,
            x_disable_meta=True,
            x_disable_stats=True,
            console="off",
        ),
    )
    try:
        with threadpool_limits(limits=2):
            for name, x in arrays.items():
                start = time.monotonic()
                scaler = StandardScaler().fit(x[train])
                xt = scaler.transform(x[train])
                xv = scaler.transform(x[~train])
                model = LogisticRegression(
                    C=1, class_weight="balanced", max_iter=2000, random_state=42
                ).fit(xt, y[train])
                z = model.decision_function(xv)
                folder = out / name
                folder.mkdir()
                cal = calibration_report(y[~train], z, labels, folder)
                raw = cal["before"]
                majority = int(np.bincount(y[train]).argmax())
                majority_logits = np.full_like(z, -15.0)
                majority_logits[:, majority] = 0
                grouped = []
                groupy = []
                val = rows[~train].reset_index(drop=True)
                for _, indices in val.groupby("recording_id").indices.items():
                    if len(set(y[~train][indices])) != 1:
                        continue
                    grouped.append(z[indices].mean(0))
                    groupy.append(int(y[~train][indices][0]))
                gd = metrics(groupy, np.array(grouped), labels, cal["temperature"])
                distances = cosine_distances(xv, xt)
                near = distances.argsort(axis=1)[:, :5]
                agreement = (y[train][near] == y[~train, None]).mean(1)
                purity = {
                    label: float(agreement[y[~train] == i].mean()) for i, label in enumerate(labels)
                }
                # Probe source only inside training, using identical group CV and no validation tuning.
                source = rows.dataset_name.to_numpy()[train]
                oof = np.empty(len(source), dtype=object)
                for ia, ib in StratifiedGroupKFold(3, shuffle=True, random_state=42).split(
                    x[train], y[train], g[train]
                ):
                    ss = StandardScaler().fit(x[train][ia])
                    probe = LogisticRegression(
                        C=1, class_weight="balanced", max_iter=1000, random_state=42
                    ).fit(ss.transform(x[train][ia]), source[ia])
                    oof[ib] = probe.predict(ss.transform(x[train][ib]))
                results[name] = {
                    "raw": raw,
                    "calibrated": cal["after"],
                    "recording_group": gd,
                    "majority_baseline": metrics(y[~train], majority_logits, labels),
                    "neighbor_purity": purity,
                    "source_train_group_cv_balanced_accuracy": balanced_accuracy_score(source, oof),
                    "seconds": time.monotonic() - start,
                    "embedding_std_mean": float(x[train].std(0).mean()),
                }
                np.savez(
                    folder / "linear.npz",
                    mean=scaler.mean_,
                    scale=scaler.scale_,
                    coef=model.coef_,
                    intercept=model.intercept_,
                )
                np.savez(folder / "validation_logits.npz", y=y[~train], logits=z)
                write_json(
                    folder / "metadata.json",
                    {
                        "kind": "frozen_linear",
                        "labels": labels,
                        "task": "everyday_reason",
                        "annotation_type": "weak source-suspected cry reasons",
                        "encoder": a.encoder if "adapted" in name else "models/pretrained/ast",
                        "features": name,
                        "temperature": cal["temperature"],
                        "calibrated": cal["fitted"],
                        "calibration_scope": "same validation apparent",
                        "training_datasets": sorted(rows.dataset_name.unique()),
                        "validation_metrics": raw,
                        "known_limitations": [
                            "No verified infant independence",
                            "Historical validation only",
                            "Model output does not establish cause",
                        ],
                        "version": checksum(folder / "linear.npz"),
                    },
                )
                run.log(
                    {
                        name + "/macro_f1": raw["macro_f1"],
                        name + "/balanced_accuracy": raw["balanced_accuracy"],
                        name + "/discomfort_recall": raw["per_class"]["discomfort"]["recall"],
                        name + "/tired_recall": raw["per_class"]["tired"]["recall"],
                    }
                )
        write_json(
            out / "comparison.json",
            {
                "results": results,
                "train": int(train.sum()),
                "validation": int((~train).sum()),
                "test_evaluated": False,
                "wandb_url": run.url,
                "selection": "Fixed balanced C=1, no validation search; calibration apparent",
            },
        )
    finally:
        run.finish()


if __name__ == "__main__":
    main()
