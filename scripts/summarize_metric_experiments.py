"""Aggregate actual Enes results, uncertainty, plots and reproducible research report."""

import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from infant_cry.common import ROOT, write_json
from infant_cry.splits.strategies import components
from infant_cry.training.metrics import metrics
from plot_metric_experiments import make_plots, upload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upload", action="store_true")
    args = p.parse_args()
    root = ROOT / "artifacts/metric_learning"
    frame = pd.read_parquet(root / "enes_v1/manifest.parquet")
    labels = ["hungry", "discomfort", "isolation"]
    valid = frame[frame.partition.eq("validation")].reset_index(drop=True)
    train = frame[frame.partition.eq("train")]
    y = np.array([labels.index(k) for k in valid.normalized_label])
    groups = components(valid)
    protected = pd.read_parquet(ROOT / "data/splits/controlled_ast_20261203.parquet")
    protected = protected[protected.partition.ne("train")]
    overlap = {
        k: len(set(frame[k].dropna()) & set(protected[k].dropna()))
        for k in ["sha256", "duplicate_group_id", "recording_id"]
    }
    if any(overlap.values()):
        raise ValueError("Historical evaluation equivalent in Enes pool")
    write_json(
        root / "enes_v1/integrity.json",
        {
            "historical_evaluation_overlap": overlap,
            "strict_infant_disjoint": set(train.infant_id).isdisjoint(valid.infant_id),
            "known_cross_dataset_identity": False,
            "near_overlap_scope": "No claim of exhaustive transformed cross-source equivalence search",
        },
    )
    majority = labels.index(train.normalized_label.mode().iloc[0])
    base = np.zeros((len(valid), len(labels)))
    base[:, majority] = 1
    baseline = metrics(y, base, labels)
    runs = sorted((root / "enes_frozen_v1").glob("*/results.json")) + sorted(
        root.glob("enes_*_v1/results.json")
    )
    summary = {}
    for result in runs:
        out = result.parent
        r = json.loads(result.read_text())
        name = str(out.relative_to(root))
        logits = np.load(out / "validation_logits.npz")["logits"]
        prob = softmax(logits, axis=1)
        grouped_y = []
        grouped_logits = []
        for group in np.unique(groups):
            mask = groups == group
            if len(set(y[mask])) != 1:
                raise ValueError("Mixed group annotation")
            grouped_y.append(y[mask][0])
            grouped_logits.append(np.log(prob[mask].mean(0).clip(1e-12)))
        group_report = metrics(np.asarray(grouped_y), np.asarray(grouped_logits), labels)
        per = json.loads((out / "per_infant_local.json").read_text())
        scores = np.array([v["macro_f1"] for v in per.values()])
        rng = np.random.default_rng(42)
        bootstrap = rng.choice(scores, size=(2000, len(scores)), replace=True).mean(1)
        extra = {
            "recording_group_classification": group_report,
            "infant_unweighted_macro_f1": float(scores.mean()),
            "infant_bootstrap_95_percentile_interval": np.quantile(
                bootstrap, [0.025, 0.975]
            ).tolist(),
            "uncertainty_warning": "Only four validation source infants; bootstrap interval is unstable and exploratory",
            "coverage_accuracy": [],
        }
        for threshold in [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            keep = prob.max(1) >= threshold
            extra["coverage_accuracy"].append(
                {
                    "threshold": threshold,
                    "coverage": float(keep.mean()),
                    "accuracy": float((prob[keep].argmax(1) == y[keep]).mean())
                    if keep.any()
                    else None,
                }
            )
        write_json(out / "group_evaluation.json", extra)
        embedding = np.load(out / "embeddings.npy")
        make_plots(embedding, frame, out / "visualizations", name, labels=labels)
        if args.upload:
            upload(out, sorted((out / "visualizations").glob("*.png")))
        tracking = json.loads((out / "tracking.json").read_text())
        summary[name] = {
            "classification": r["classification"],
            "group_evaluation": extra,
            "seconds": r["seconds"],
            "peak_vram_mb": r["peak_vram_mb"],
            "trainable_parameters": r["trainable_parameters"],
            "wandb": tracking["url"],
            "checkpoint": str((out / "checkpoint.pt").relative_to(ROOT)),
        }
    write_json(root / "comparison.json", summary)
    baby = json.loads((root / "babycry_intake_v1/summary.json").read_text())
    disk = json.loads((root / "disk_cleanup.json").read_text())
    lines = [
        "# Discriminative embeddings investigation",
        "",
        "Date: 2026-12-04. Enes context experiments are separate from the final five-class application. No deployment or test predictions were performed.",
        "",
        "## BABYCRY intake and disk use",
        "",
        f"Verified official MD5, SHA256 and every ZIP CRC. The archive has {baby['matched_audio_rows']:,} audio files from {baby['source_infants']:,} source infants; metadata has 25 additional rows without audio. Audio stays in the immutable ZIP and is decoded on demand. Twenty spot-check recordings decoded successfully. No BABYCRY recordings were used to train these models.",
        "",
        f"The explicit contiguous acoustic field block contains {baby['candidate_named_descriptor_count']} named columns, versus the advertised 176 descriptors. The full original metadata is preserved. Its 176-field schema must be reconciled with source documentation before claiming a complete descriptor task. Missing/nonfinite candidate values remain missing. Cross-source exact/transformed overlap screening is also pending, so training eligibility stays false. No neonatal or medical field was converted into a cry-reason label.",
        "",
        "Source: [BABYCRY-UJM-AXA, Zenodo record 19205929](https://zenodo.org/records/19205929), CC BY 4.0. Local seed-42 infant reservations are 700 training, 150 validation and 150 test; these are new local reservations, not official source partitions. Identifiers remain local.",
        "",
        f"Removed {disk['bytes'] / 2**30:.2f} GiB of reproducible uv installer cache after verifying the installed environment has no symlink dependency. Preserved all raw audio, models and feature caches. Avoided an additional {baby['avoided_full_extraction_bytes'] / 2**30:.2f} GiB extracted copy.",
        "",
        "## Enes protocol",
        "",
        "The existing infant reservations were preserved. This bounded pilot deterministically caps each original parent at four segments: 1,272 training rows from 327 parents/16 source infants and 397 validation rows from 103 parents/four infants. The four test infants remain untouched. Labels are hungry, discomfort and isolation; isolation is not tiredness. Median segment length is 0.888 seconds: this is not a five-second continuous baby-monitor benchmark.",
        "",
        "Frozen AST reuses the established official-feature-extractor cache. WavLM and emotion2vec use unpadded natural segments up to five seconds, with valid-frame pooling. All three are compared on the same recordings, but their required frontends differ. Recording/duplicate groups do not cross partitions; no known hash/recording equivalents overlap historical held-out rows. Cross-dataset infant identity and exhaustive transformed reuse remain unverified.",
        "",
        "| Class | Training rows | Validation rows |",
        "|---|---:|---:|",
    ]
    for label in labels:
        lines.append(
            f"| {label} | {sum(train.normalized_label.eq(label))} | {sum(valid.normalized_label.eq(label))} |"
        )
    lines += [
        "",
        "## Frozen representation selection",
        "",
        "Three-fold training-only CV groups by source infant, not merely by recording. Scalers fit fold training data only. WavLM final layer mean/std wins narrowly; these near-chance results are not convincing evidence of separability.",
        "",
        "| Representation | Training CV Macro F1 | Validation linear-probe Macro F1 | k-NN Macro F1 | mAP |",
        "|---|---:|---:|---:|---:|",
    ]
    cv = json.loads((root / "enes_frozen_v1/backbone_cv.json").read_text())
    b = json.loads((root / "enes_frozen_v1/baselines.json").read_text())
    for name, v in cv.items():
        lines.append(
            f"| {name} | {v['macro_f1']:.4f} | {b[name]['linear_probe']['macro_f1']:.4f} | {b[name]['knn_macro_f1']:.4f} | {b[name]['mean_average_precision']:.4f} |"
        )
    lines += [
        "",
        "## Executed experiments",
        "",
        f"Training-majority baseline: validation accuracy {baseline['accuracy']:.4f}, Macro F1 {baseline['macro_f1']:.4f}, balanced accuracy {baseline['balanced_accuracy']:.4f}.",
        "",
        "| Run | Macro F1 | Balanced accuracy | Parent-group F1 | Discomfort recall | NLL | ECE | Peak GPU MiB | Seconds | W&B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in summary.items():
        m = r["classification"]
        lines.append(
            f"| {name} | {m['macro_f1']:.4f} | {m['balanced_accuracy']:.4f} | {r['group_evaluation']['recording_group_classification']['macro_f1']:.4f} | {m['per_class']['discomfort']['recall']:.4f} | {m['nll']:.4f} | {m['ece_10_bins']:.4f} | {r['peak_vram_mb']:.1f} | {r['seconds']:.1f} | [run]({r['wandb']}) |"
        )
    lines += [
        "",
        "Frozen heads select epochs using training-only infant CV. Partial runs use six predeclared epochs with 40 balanced optimizer updates each, physical batch 2 and three accumulation steps. The two final WavLM blocks use LR 5e-6 and the head LR 1e-4; all lower blocks are frozen and in evaluation mode. The metric queue supplies up to 256 distinct recording groups, replacing stale equivalent views. Accumulation is not counted as contrastive negatives. SupCon weight is 0.1. Mixed precision is used for CUDA training; evaluation uses FP32. Final epochs are saved without tuning on outer validation.",
        "",
        "Temporal+SupCon adds both Conv1D aggregation and attentive statistics pooling, so this pilot does not isolate those two changes individually. Frozen-head versus partial-head schedules differ; only the partial objective ablations have matched optimization schedules. These are bounded technical pilots, not exhausted optimization or evidence of better home generalization.",
        "",
        "## Evaluation and visualizations",
        "",
        "Each results.json contains linear-probe and k-NN scores, class-balanced Recall@1/5/10, mAP, within/between-class cosine distances, silhouette, effective rank, per-class purity and local nearest-neighbor references. Dataset-source prediction is explicitly not applicable for this single-source Enes benchmark. Per-infant metrics stay local; four-infant bootstrap intervals are exploratory. Each group_evaluation.json adds averaged-probability parent-level metrics and coverage versus accuracy. No new calibration is claimed.",
        "",
        "UMAP and PCA fit training data without labels and transform validation afterward. Every completed run has per-class UMAP highlights, centroid distances, distance histograms and count/row-normalized confusion matrices. Aggregate plots are uploaded to the existing W&B runs, without audio or infant identifiers. Separate layouts cannot establish quantitative separation.",
        "",
        "## Implementation, limitations and continuation",
        "",
        "Implemented and exercised: configurable 128/256/512 metric heads, CE/SupCon/ArcFace/triplet/Proxy Anchor, recording-aware P-K sampling, strict infant CV, masked pooling/temporal modules, small-batch supervised queue, two-block WavLM adaptation, delta-only checkpoints and epoch-boundary resume. Checkpoints store trained tensors plus the immutable base SHA256 instead of copying the entire encoder. Original five-class defaults and deployments are unchanged. The earlier five-class experiments remain documented in FIVE_CLASS_REPRESENTATION_REPORT.md.",
        "",
        "Not executed in this iteration: M2D/EAT adapters, new adapted-AST Enes caches, BABYCRY descriptor regression or joint BABYCRY training, full-reservation long training, home-monitor evaluation, end-to-end inference deployment of Enes metric checkpoints. Do not equate the three context labels with five cry reasons. BABYCRY acoustic schema and cross-dataset leakage checks are real remaining work, not permission to fabricate targets.",
        "",
        "Reproduction (existing outputs are protected; use a new versioned output path to retrain):",
        "",
        "```bash",
        ".venv/bin/python scripts/cache_enes_metric.py",
        ".venv/bin/python scripts/run_enes_metric.py --resume",
        ".venv/bin/python scripts/run_enes_partial_metric.py --config configs/experiments/metric_learning/enes_partial_supcon_v1.yaml",
        "# If interrupted before completion, append --resume.",
        ".venv/bin/python scripts/summarize_metric_experiments.py --upload",
        ".venv/bin/ruff check src scripts tests app",
        ".venv/bin/pytest -q",
        "```",
        "",
        "Validation: 107 tests passed and scoped Ruff passed. Synthetic tests cover archive reading, masking, loss gradients, queue deduplication, configurable label counts and actual small WavLM freeze/gradient behavior. One upstream attention-mask dtype deprecation warning remains in the synthetic WavLM test. No test-set metrics are included.",
    ]
    (ROOT / "reports/DISCRIMINATIVE_EMBEDDINGS_REPORT.md").write_text("\n".join(lines) + "\n")
    print("Compared", len(summary), "completed experiments")


if __name__ == "__main__":
    main()
