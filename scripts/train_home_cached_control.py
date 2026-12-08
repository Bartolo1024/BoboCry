"""Training-only infant-group CV for a stronger-regularized frozen AST control."""

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.research.features import fingerprint
from infant_cry.training.calibration import calibration_report
from infant_cry.training.metrics import metrics
from infant_cry.training.tracking import configure_credentials
from infant_cry.adaptation.sampling import balanced_recording_weights


def main():
    start = time.monotonic()
    out = ROOT / "artifacts/experiments/enes_home_regularized_frozen_v1"
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "artifacts/experiments/enes_ast_frozen_permission_v1"
    cache = json.loads((source / "ast_cache.json").read_text())
    meta = json.loads((source / "metadata.json").read_text())
    labels = meta["labels"]
    manifest = ROOT / "data/domain_adaptation/enes_permission_v1/enes_supervised_reserved.parquet"
    frame = pd.read_parquet(manifest)
    frame = frame[frame.partition.isin(["train", "validation"])].reset_index(drop=True)
    train = frame.partition.eq("train").to_numpy()
    assert not set(frame[train].infant_id) & set(frame[~train].infant_id)
    rows = []
    for r in frame.itertuples():
        if checksum(Path(r.audio_path)) != r.sha256:
            raise ValueError("Source changed")
        key = fingerprint({"file_sha256": r.sha256, "encoder": cache["encoder_fingerprint"]})
        rows.append(
            np.load(
                ROOT / "data/features/enes" / cache["encoder_fingerprint"] / (key + ".npy"),
                allow_pickle=False,
            )
        )
    x = np.stack(rows)
    y = np.array([labels.index(k) for k in frame.normalized_label])
    tr = frame[train].reset_index(drop=True)
    cv = list(
        StratifiedGroupKFold(3, shuffle=True, random_state=42).split(
            x[train], y[train], tr.infant_id
        )
    )
    scores = []
    for strength in [0.001, 0.01, 0.1]:
        fold_scores = []
        for ia, ib in cv:
            scale = StandardScaler().fit(x[train][ia])
            model = LogisticRegression(C=strength, max_iter=1000, random_state=42).fit(
                scale.transform(x[train][ia]),
                y[train][ia],
                sample_weight=balanced_recording_weights(tr.iloc[ia]),
            )
            fold_scores.append(
                f1_score(
                    y[train][ib],
                    model.predict(scale.transform(x[train][ib])),
                    average="macro",
                    labels=range(len(labels)),
                    zero_division=0,
                )
            )
        scores.append(
            {
                "C": strength,
                "mean_training_cv_macro_f1": float(np.mean(fold_scores)),
                "fold_scores": fold_scores,
            }
        )
        print(scores[-1], flush=True)
    chosen = max(scores, key=lambda s: s["mean_training_cv_macro_f1"])["C"]
    scale = StandardScaler().fit(x[train])
    model = LogisticRegression(C=chosen, max_iter=1000, random_state=42).fit(
        scale.transform(x[train]), y[train], sample_weight=balanced_recording_weights(tr)
    )
    z = model.decision_function(scale.transform(x[~train]))
    cal = calibration_report(y[~train], z, labels, out)
    perinfant = {
        str(k): metrics(y[~train][ids], z[ids], labels)
        for k, ids in frame[~train].reset_index(drop=True).groupby("infant_id").indices.items()
    }
    result = {
        "selected_C": chosen,
        "selection": "training-only infant-group cross validation",
        "cv": scores,
        "validation": cal,
        "per_infant": perinfant,
        "train_samples": int(train.sum()),
        "validation_samples": int((~train).sum()),
        "test_enabled": False,
        "seconds": time.monotonic() - start,
        "limitation": "Only four validation source infants; not actual home recordings",
    }
    write_json(out / "evaluation.json", result)
    np.savez(
        out / "linear.npz",
        mean=scale.mean_,
        scale=scale.scale_,
        coef=model.coef_,
        intercept=model.intercept_,
    )
    meta.update(
        temperature=cal["temperature"],
        calibrated=cal["fitted"],
        validation_metrics=cal["before"],
        training_datasets=["enes_baby_cries"],
        version=checksum(out / "linear.npz"),
    )
    write_json(out / "metadata.json", meta)
    configure_credentials()
    import wandb

    with wandb.init(
        project="infant-cry-ai",
        name=out.name,
        dir=str(out),
        config={
            "C": chosen,
            "selection": "training-only infant-group CV",
            "seed": 42,
            "test_enabled": False,
        },
        settings=wandb.Settings(
            console="off",
            disable_git=True,
            disable_code=True,
            save_code=False,
            x_disable_meta=True,
            x_disable_stats=True,
            x_disable_machine_info=True,
        ),
    ) as run:
        run.log(
            {
                k: cal["before"][k]
                for k in [
                    "macro_f1",
                    "balanced_accuracy",
                    "accuracy",
                    "nll",
                    "ece_10_bins",
                    "brier",
                ]
            },
            commit=True,
        )
        write_json(out / "tracking.json", {"url": run.url})
    print("Completed", out, flush=True)


if __name__ == "__main__":
    main()
