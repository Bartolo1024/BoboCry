import argparse
import hashlib
from pathlib import Path
import pandas as pd
import yaml
from infant_cry.settings import load_config, path_from_root
from infant_cry.data.manifest import select, build
from infant_cry.splits.registry import create_strategy
from infant_cry.splits.base import SplitFold
from infant_cry.splits.validation import save_fold
from infant_cry.training.trainer import Trainer
from infant_cry.common import write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    if a.smoke_test:
        cfg.training.epochs = 1
        cfg.training.batch_size = 2
        cfg.training.max_seconds = 180
        cfg.experiment.name += "_smoke"
    root = path_from_root(cfg.output.directory) / cfg.experiment.name
    if root.exists() and any(root.iterdir()) and not a.resume:
        p.error("Experiment directory already contains results; choose a new experiment.name")
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False))
    try:
        if cfg.split.manifest_path:
            split_path = path_from_root(cfg.split.manifest_path)
            digest = hashlib.sha256(split_path.read_bytes()).hexdigest()
            if not cfg.split.manifest_sha256 or digest != cfg.split.manifest_sha256:
                raise ValueError("Pinned split manifest checksum missing or changed")
            rows = pd.read_parquet(split_path)
            if set(rows.partition) != {"train", "validation", "test"}:
                raise ValueError("Pinned split must contain train, validation and test partitions")
            if set(rows.normalized_label) != set(cfg.data.labels):
                raise ValueError("Pinned split label space mismatch")
            df = rows.drop(columns="partition")
            eligible, excluded = select(df, cfg)
            if set(eligible.sample_id) != set(df.sample_id):
                raise ValueError("Data filters would change pinned samples")
            folds = [
                SplitFold(
                    "split",
                    {
                        k: rows[rows.partition == k].drop(columns="partition").copy()
                        for k in ("train", "validation", "test")
                    },
                    excluded,
                    risks=[
                        "Pinned development split; missing infant IDs prevent infant independence claims."
                    ],
                    strict_infant=cfg.split.strategy == "infant_group",
                    dataset_holdout=cfg.split.strategy == "dataset_holdout",
                )
            ]
        else:
            manifest_path = path_from_root(cfg.data.manifest)
            if not manifest_path.exists():
                build(output=manifest_path)
            df, excluded = select(pd.read_parquet(manifest_path), cfg)
            folds = create_strategy(cfg.split.strategy).split(df, cfg.split.model_dump())
        df.to_parquet(root / "dataset_manifest.parquet", index=False)
        results = []
        for fold in folds:
            if a.smoke_test:
                fold.partitions = {
                    k: v.groupby("normalized_label", group_keys=False)
                    .head(4 if k == "train" else 2)
                    .copy()
                    for k, v in fold.partitions.items()
                }
                fold.risks.append(
                    "Bounded technical smoke test; scores are not research performance estimates."
                )
            fold.excluded = pd.concat([fold.excluded, excluded])
            out = root / fold.name
            report = save_fold(fold, out, cfg.data.labels, cfg.split.model_dump())
            fold.fingerprint = report["fingerprint"]
            if not a.prepare_only:
                results.append(Trainer(cfg, fold, out, a.resume).run())
        aggregate = {
            "status": "prepared" if a.prepare_only else "completed",
            "smoke_test": a.smoke_test,
            "folds": len(folds),
            "test_macro_f1_mean": float(
                pd.Series([r["test"]["macro_f1"] for r in results if r.get("test")]).mean()
            )
            if results
            else None,
        }
        write_json(root / "completed.json", aggregate)
        print(root)
    except Exception as e:
        write_json(
            root / "failure.json",
            {
                "status": "blocked"
                if type(e).__name__ in ("OSError", "ConnectionError", "LocalEntryNotFoundError")
                else "failed",
                "error_type": type(e).__name__,
                "message": "Inspect configuration, local model availability, split coverage, and network access. No metric fabricated.",
            },
        )
        # Library errors can contain URLs; print type and safe project validation errors only.
        if isinstance(e, (ValueError, NotImplementedError, TimeoutError)):
            p.exit(2, str(e) + "\n")
        p.exit(2, f"{type(e).__name__}: pipeline blocked; see {root}/failure.json\n")


if __name__ == "__main__":
    main()
