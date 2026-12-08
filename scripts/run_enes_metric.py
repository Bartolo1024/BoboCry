"""Enes source-infant-grouped frozen representation and metric-head ablations."""

import argparse
import copy
import json
import time
import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.metric_learning.train_cached import select_epoch, fit
from infant_cry.metric_learning.evaluation import evaluate_embedding, grouped_cv
from infant_cry.training.metrics import metrics
from infant_cry.training.tracking import MetricTracker
from plot_metric_experiments import make_plots, upload


def tracker_config(name, labels, backbone, head):
    cfg = json.loads(
        (
            ROOT
            / "artifacts/experiments/controlled_ast_02_partial_control/split/best_model/metadata.json"
        ).read_text()
    )["config"]
    cfg = copy.deepcopy(cfg)
    cfg["experiment"]["name"] = name
    cfg["split"] = {"strategy": "infant_group", "seed": 42, "missing_group_policy": "error"}
    cfg["data"].update(
        task="enes_context", labels=labels, datasets={"include": ["enes_baby_cries"], "exclude": []}
    )
    cfg["model"].update(
        architecture=backbone, transfer_learning={"mode": "frozen_backbone"}, head=head
    )
    cfg["training"].update(
        learning_rate={"backbone": 0.0, "head": head["lr"]},
        batch_size=len(labels) * head["sampling"]["k"],
    )
    cfg["tracking"].update(backend="wandb", mode="online", run_id=None)
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/experiments/metric_learning/enes_frozen_v1.yaml")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    root = ROOT / cfg["output"]
    root.mkdir(exist_ok=args.resume, parents=True)
    if args.resume and json.loads((root / "config.json").read_text()) != cfg:
        raise ValueError("Resume config differs from original")
    source = ROOT / cfg["cache"]
    frame = pd.read_parquet(source / "manifest.parquet")
    if not frame.partition.isin(["train", "validation"]).all():
        raise ValueError("Test forbidden")
    tr = frame.partition.eq("train").to_numpy()
    names = cfg["labels"]
    y = np.array([names.index(k) for k in frame.normalized_label])
    if set(frame.infant_id[tr]) & set(frame.infant_id[~tr]):
        raise ValueError("Infant leakage")
    frame.to_parquet(root / "manifest.parquet", index=False)
    write_json(root / "config.json", cfg)
    write_json(
        root / "provenance.json",
        {"manifest_sha256": checksum(source / "manifest.parquet"), "test_enabled": False},
    )
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cv = {}
    baselines = {}
    started = time.monotonic()
    with threadpool_limits(limits=2):
        for representation in cfg["representations"]:
            x = np.load(source / (representation + ".npy"))
            cv[representation] = grouped_cv(
                x[tr], frame[tr].reset_index(drop=True), strict_infant=True
            )
            write_json(root / "backbone_cv.json", cv)
        best = max(cv, key=lambda n: cv[n]["macro_f1"])
        write_json(
            root / "selection.json",
            {
                "representation": best,
                "criterion": "training-only source-infant-grouped CV Macro F1",
                "validation_used": False,
            },
        )
        for representation in cfg["representations"]:
            x = np.load(source / (representation + ".npy"))
            baselines[representation] = evaluate_embedding(
                x, frame, labels=names, strict_infant=True
            )
            write_json(root / "baselines.json", baselines)
        x = np.load(source / (best + ".npy"))
        make_plots(x, frame, root / "frozen_baseline/visualizations", best, labels=names)
        summary = {}
        for objective in cfg["objectives"]:
            out = root / objective
            if (out / "results.json").exists():
                result = json.loads((out / "results.json").read_text())
                upload(out, sorted((out / "visualizations").glob("*.png")))
                summary[objective] = {k: v for k, v in result.items() if k != "embedding"}
                write_json(root / "comparisons.json", summary)
                continue
            out.mkdir()
            params = {
                **cfg["head"],
                "labels": names,
                "strict_infant": True,
                "seed": 42,
                "objective": objective,
            }
            epoch, inner = select_epoch(x[tr], frame[tr].reset_index(drop=True), params, device)
            tracker = MetricTracker(
                tracker_config(root.name + "_" + objective, names, best, params),
                out,
                "enes_context",
            )
            t = time.monotonic()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            try:
                model, scaler, history, opt, proxy = fit(
                    x[tr], frame[tr].reset_index(drop=True), params, epoch, device=device
                )
                with torch.inference_mode():
                    logits, emb = model(
                        torch.tensor(scaler.transform(x), dtype=torch.float32, device=device)
                    )
                logits, emb = logits.cpu().numpy(), emb.cpu().numpy()
                r = {
                    "classification": metrics(y[~tr], logits[~tr], names),
                    "seconds": time.monotonic() - t,
                    "selected_epoch": epoch,
                    "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20
                    if device == "cuda"
                    else 0,
                    "trainable_parameters": sum(v.numel() for v in model.parameters()),
                    "embedding": evaluate_embedding(emb, frame, labels=names, strict_infant=True),
                }
                per_infant = {}
                for infant, indices in frame[~tr].groupby("infant_id").groups.items():
                    per_infant[infant] = metrics(y[indices], logits[indices], names)
                write_json(out / "per_infant_local.json", per_infant)
                # Infant-unweighted summary, with only four independent validation infants.
                r["infant_macro_f1_mean"] = float(
                    np.mean([v["macro_f1"] for v in per_infant.values()])
                )
                r["validation_infants"] = len(per_infant)
                torch.save(
                    {"model": model.state_dict(), "optimizer": opt, "proxy": proxy, "epoch": epoch},
                    out / "checkpoint.pt",
                )
                np.savez(out / "scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
                np.save(out / "embeddings.npy", emb)
                np.savez(out / "validation_logits.npz", logits=logits[~tr], labels=y[~tr])
                write_json(out / "results.json", r)
                write_json(out / "inner_cv.json", inner)
                pd.DataFrame(history).to_csv(out / "history.csv", index=False)
                write_json(
                    out / "metadata.json",
                    {
                        "labels": names,
                        "task": "enes_context",
                        "representation": best,
                        "head": params,
                        "test_enabled": False,
                        "deployed": False,
                        "calibrated": False,
                    },
                )
                for row in history:
                    tracker.log(row)
                tracker.log(
                    {
                        f"validation/{k}": r["classification"][k]
                        for k in ["macro_f1", "balanced_accuracy", "nll", "ece_10_bins"]
                    }
                )
                tracker.log(
                    {
                        "peak_vram_mb": r["peak_vram_mb"],
                        "trainable_parameters": r["trainable_parameters"],
                    }
                )
            finally:
                tracker.finish()
            make_plots(
                emb, frame, out / "visualizations", root.name + " / " + objective, labels=names
            )
            upload(out, sorted((out / "visualizations").glob("*.png")))
            summary[objective] = {k: v for k, v in r.items() if k != "embedding"}
            write_json(root / "comparisons.json", summary)
            print(objective, r["classification"]["macro_f1"], flush=True)
    write_json(
        root / "execution.json",
        {"seconds": time.monotonic() - started, "device": device, "test_enabled": False},
    )


if __name__ == "__main__":
    main()
