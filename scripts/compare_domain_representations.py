"""Fixed linear probes on pinned train/validation only; never tune on test.

Uses the existing audited base caches. Adapted embeddings are content-addressed
by model bytes through FrozenEncoder. No validation hyperparameter search.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from infant_cry.common import ROOT, checksum
from infant_cry.research.features import FrozenEncoder, cached_features


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapted-encoder", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/domain_adaptation/representation_baselines"
    )
    a = p.parse_args()
    root = ROOT / "artifacts/data_centric/v1/features"
    rows = pd.read_parquet(root / "metadata.parquet")
    pinned = pd.read_parquet(ROOT / "data/splits/controlled_ast_20261203.parquet")
    expected = pinned[pinned.partition.isin(["train", "validation"])]
    if (
        set(rows.sample_id) != set(expected.sample_id)
        or not rows.partition.isin(["train", "validation"]).all()
    ):
        raise ValueError("Caches differ from pinned development samples")
    ordered = expected.set_index("sample_id").loc[rows.sample_id]
    if not (ordered.partition.to_numpy() == rows.partition.to_numpy()).all():
        raise ValueError("Cached partition mismatch")
    if not (ordered.sha256.to_numpy() == rows.sha256.to_numpy()).all():
        raise ValueError("Cached audio provenance mismatch")
    a.output.mkdir(parents=True, exist_ok=False)
    arrays = {
        "original_ast": np.load(root / "ast.npy"),
        "mfcc_pitch": np.load(root / "acoustic.npy"),
        "original_ast_handcrafted": np.load(root / "combined.npy"),
    }
    if a.adapted_encoder:
        summary = json.loads((a.adapted_encoder.parent / "summary.json").read_text())
        if summary["status"] == "technical_smoke_only":
            raise ValueError(
                "Technical smoke checkpoint is not a representation benchmark candidate"
            )
        encoder = FrozenEncoder("ast", a.adapted_encoder, device=a.device)
        arrays["adapted_ast"], cache = cached_features(
            rows, encoder, ROOT / "data/features/domain_adaptation"
        )
        arrays["adapted_ast_handcrafted"] = np.c_[arrays["adapted_ast"], arrays["mfcc_pitch"]]
        (a.output / "adapted_cache.json").write_text(json.dumps(cache, indent=2))
    train = rows.partition.eq("train").to_numpy()
    labels = sorted(rows.normalized_label.unique())
    results = []
    with threadpool_limits(limits=2):
        for name, x in arrays.items():
            if len(x) != len(rows) or not np.isfinite(x).all():
                raise ValueError("Invalid cache")
            for balance in [None, "balanced"]:
                start = time.monotonic()
                probe = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=1, max_iter=2000, class_weight=balance, random_state=42),
                )
                probe.fit(x[train], rows.normalized_label[train])
                pred = probe.predict(x[~train])
                report = classification_report(
                    rows.normalized_label[~train],
                    pred,
                    labels=labels,
                    output_dict=True,
                    zero_division=0,
                )
                results.append(
                    {
                        "representation": name,
                        "balance": balance,
                        "macro_f1": f1_score(rows.normalized_label[~train], pred, average="macro"),
                        "balanced_accuracy": balanced_accuracy_score(
                            rows.normalized_label[~train], pred
                        ),
                        "per_class": {label: report[label] for label in labels},
                        "seconds": time.monotonic() - start,
                    }
                )
    (a.output / "comparison.json").write_text(
        json.dumps(
            {
                "split_sha256": checksum(ROOT / "data/splits/controlled_ast_20261203.parquet"),
                "train": int(train.sum()),
                "validation": int((~train).sum()),
                "test_evaluated": False,
                "hyperparameters": "Fixed C=1; no validation search",
                "adaptation_comparison": "executed"
                if a.adapted_encoder
                else "blocked: no completed domain adaptation pilot",
                "results": results,
            },
            indent=2,
        )
    )
    print(json.dumps([{k: v for k, v in r.items() if k != "per_class"} for r in results], indent=2))


if __name__ == "__main__":
    main()
