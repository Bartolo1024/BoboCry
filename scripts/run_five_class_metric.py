"""Run frozen baselines then controlled five-class metric heads; never select on validation."""

import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.metric_learning import LABELS
from infant_cry.metric_learning.evaluation import evaluate_embedding, grouped_cv
from infant_cry.metric_learning.train_cached import select_epoch, fit
from infant_cry.training.metrics import metrics
from infant_cry.training.tracking import MetricTracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/experiments/five_class_metric_learning/campaign_v1.yaml"
    )
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    out = ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=False)
    rows = pd.read_parquet(ROOT / "artifacts/data_centric/v1/features/metadata.parquet")
    pinned = pd.read_parquet(ROOT / cfg["manifest"])
    expected = (
        pinned[pinned.partition.isin(["train", "validation"])]
        .set_index("sample_id")
        .loc[rows.sample_id]
    )
    for field in ["partition", "normalized_label", "sha256", "duplicate_group_id"]:
        assert np.array_equal(rows[field].to_numpy(), expected[field].to_numpy())
    assert checksum(ROOT / cfg["manifest"]) == cfg["manifest_sha256"]
    assert (
        set(rows.normalized_label) == set(LABELS)
        and rows.partition.isin(["train", "validation"]).all()
    )
    train = rows.partition.eq("train").to_numpy()
    rows.to_parquet(out / "manifest.parquet", index=False)
    write_json(out / "config.json", cfg)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    arrays = {}
    for name, file in cfg["representations"].items():
        path = ROOT / file
        if not path.exists():
            raise FileNotFoundError(f"Prepare declared cache first: {path}")
        x = np.load(path)
        assert len(x) == len(rows) and np.isfinite(x).all()
        cache_rows = pd.read_parquet(path.parent / "metadata.parquet")
        assert np.array_equal(rows.sample_id, cache_rows.sample_id)
        arrays[name] = x
    cv = {}
    started = time.monotonic()
    with threadpool_limits(limits=2):
        for name, x in arrays.items():
            cv[name] = grouped_cv(x[train], rows[train].reset_index(drop=True), cfg["seed"])
            write_json(out / "backbone_cv.json", cv)
            print("Training CV", name, cv[name]["macro_f1"], flush=True)
        selected = max(cv, key=lambda name: cv[name]["macro_f1"])
        write_json(
            out / "selection.json",
            {
                "representation": selected,
                "criterion": "training-only 3-fold group CV linear-probe Macro F1",
                "validation_used": False,
            },
        )
        baseline = {}
        for name, x in arrays.items():
            baseline[name] = evaluate_embedding(x, rows)
            write_json(out / "baselines.json", baseline)
        # Matched architecture/PK batches for CE, CE+SupCon and ArcFace on selected features.
        comparisons = {}
        for objective in cfg["objectives"]:
            if time.monotonic() - started > cfg["max_total_seconds"]:
                break
            run = out / objective
            run.mkdir(exist_ok=False)
            params = {**cfg["head"], "seed": cfg["seed"], "objective": objective}
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            x = arrays[selected]
            best, inner = select_epoch(x[train], rows[train].reset_index(drop=True), params, device)
            model, scaler, history, optimizer, proxy = fit(
                x[train], rows[train].reset_index(drop=True), params, best, device=device
            )
            with torch.inference_mode():
                logits, embeddings = model(
                    torch.tensor(scaler.transform(x), dtype=torch.float32, device=device)
                )
                z, e = logits.cpu().numpy(), embeddings.cpu().numpy()
            y = np.array([LABELS.index(k) for k in rows.normalized_label[~train]])
            result = {
                "classification": metrics(y, z[~train], LABELS),
                "embedding": evaluate_embedding(e, rows),
                "epoch": len(history),
                "selected_epoch": best,
                "seconds": time.monotonic() - t,
                "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20
                if device == "cuda"
                else 0,
                "trainable_parameters": sum(p.numel() for p in model.parameters()),
                "device": device,
            }
            np.save(run / "embeddings.npy", e)
            np.savez(run / "validation_logits.npz", logits=z[~train], labels=y)
            np.savez(run / "scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer,
                    "proxy": proxy,
                    "epoch": len(history),
                    "torch_rng": torch.get_rng_state(),
                },
                run / "checkpoint.pt",
            )
            meta = {
                "kind": "five_class_metric",
                "labels": LABELS,
                "representation": selected,
                "feature_path": cfg["representations"][selected],
                "input_dim": x.shape[1],
                "config": params,
                "temperature": 1.0,
                "calibrated": False,
                "training_datasets": ["donateacry", "kaggle_baby_cry"],
                "validation_metrics": {
                    k: result["classification"][k] for k in ["macro_f1", "balanced_accuracy"]
                },
                "test_enabled": False,
            }
            write_json(run / "metadata.json", meta)
            write_json(run / "inner_cv.json", inner)
            write_json(run / "results.json", result)
            pd.DataFrame(history).to_csv(run / "history.csv", index=False)
            comparisons[objective] = {k: v for k, v in result.items() if k != "embedding"}
            if cfg["wandb"]:
                base = json.loads(
                    (
                        ROOT
                        / "artifacts/experiments/controlled_ast_02_partial_control/split/best_model/metadata.json"
                    ).read_text()
                )["config"]
                base["experiment"]["name"] = "five_class_metric_" + objective + "_" + out.name
                base["model"]["architecture"] = selected
                base["model"]["transfer_learning"] = {"mode": "frozen_backbone"}
                base["model"]["head"] = params
                base["tracking"].update(backend="wandb", mode="online", run_id=None)
                base["training"].update(
                    epochs=len(history),
                    learning_rate={"head": params["lr"], "backbone": 0.0},
                    batch_size=5 * params["sampling"]["k"],
                )
                tracker = MetricTracker(base, run, "primary_five_class")
                try:
                    for row in history:
                        tracker.log(row)
                    tracker.log(
                        {
                            f"validation/{k}": result["classification"][k]
                            for k in ["macro_f1", "balanced_accuracy", "nll", "ece_10_bins"]
                        }
                    )
                    tracker.log(
                        {
                            f"validation/{label}/recall": result["classification"]["per_class"][
                                label
                            ]["recall"]
                            for label in LABELS
                        }
                    )
                    tracker.log(
                        {
                            "peak_vram_mb": result["peak_vram_mb"],
                            "training_seconds": result["seconds"],
                        }
                    )
                finally:
                    tracker.finish()
            write_json(out / "comparisons.json", comparisons)
            if cfg.get("visualize", True):
                from plot_metric_experiments import make_plots, upload

                visualization_dir = run / "visualizations"
                make_plots(
                    np.load(run / "embeddings.npy"),
                    rows,
                    visualization_dir,
                    out.name + " / " + objective,
                )
                if cfg["wandb"]:
                    upload(run, sorted(visualization_dir.glob("*.png")))
            print(
                objective,
                "epoch",
                best,
                "validation F1",
                result["classification"]["macro_f1"],
                flush=True,
            )
    write_json(
        out / "execution.json",
        {
            "seconds": time.monotonic() - started,
            "device": device,
            "completed_objectives": list(comparisons),
            "test_enabled": False,
        },
    )


if __name__ == "__main__":
    main()
