"""Command line stages sharing manifests and explicit provenance."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
from infant_cry.common import ROOT, checksum, config, jsonl, write_json, write_jsonl
from infant_cry.preprocessing.audio import load_audio, windows
from infant_cry.features.acoustic import extract, FEATURE_VERSION


def preprocess(args):
    cfg = config("preprocessing")
    out = []
    args.output.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(str(sorted(cfg.items())).encode()).hexdigest()[:12]
    for r in jsonl(args.manifest):
        if not r.get("valid"):
            continue
        y, sr = load_audio(r["path"], cfg["sample_rate"])
        if len(y) / sr < cfg["min_seconds"]:
            continue
        for start, valid_samples, segment in windows(
            y, sr, cfg["window_seconds"], cfg["hop_seconds"]
        ):
            cid = f"{r['id']}_{r['sha256'][:12]}_{signature}_{start}"
            path = args.output / f"{cid}.wav"
            if not path.exists():
                sf.write(path, segment, sr, subtype="FLOAT")
            out.append(
                dict(
                    r,
                    clip_id=cid,
                    processed_path=str(path.resolve()),
                    start_seconds=start / sr,
                    valid_samples=valid_samples,
                    sample_rate=sr,
                    preprocessing=cfg,
                    preprocessing_signature=signature,
                )
            )
    write_jsonl(args.output / "manifest.jsonl", out)
    if not out:
        raise ValueError("No valid audio available; acquire and validate datasets first")
    print(f"Prepared {len(out)} windows")


def features(args):
    rows = jsonl(args.manifest)
    if not rows:
        raise ValueError("Empty processed manifest")
    cfg = config("preprocessing")
    embed = None
    if args.kind == "ast":
        from infant_cry.features.embeddings import ASTEmbedder

        embed = ASTEmbedder(args.model_id, args.revision)
    X, kept = [], []
    for r in rows:
        y, sr = load_audio(r["processed_path"], cfg["sample_rate"])
        # Do not let zero padding determine clip features.
        y = y[: r["valid_samples"]]
        X.append(
            embed(y, sr)
            if embed
            else extract(y, sr, **{k: cfg[k] for k in ("n_mfcc", "n_fft", "hop_length", "n_mels")})
        )
        kept.append(r)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    version = FEATURE_VERSION if not embed else f"ast:{args.model_id}@{args.revision}"
    np.savez_compressed(
        args.output,
        X=np.stack(X),
        ids=np.array([r["clip_id"] for r in kept]),
        feature_version=version,
    )
    write_jsonl(args.output.with_suffix(".jsonl"), kept)
    print(f"Extracted {len(X)} feature vectors")


def splits(args):
    from infant_cry.datasets.splits import prepare

    rows = prepare(jsonl(args.manifest), config("training")["seed"])
    if not rows:
        raise ValueError("Empty manifest; cannot create splits")
    write_jsonl(args.output, rows)
    print(f"Assigned {len(rows)} recordings to leakage groups")


def training_data(args):
    meta = jsonl(args.features.with_suffix(".jsonl"))
    partitions = {r["id"]: r for r in jsonl(args.splits)}
    with np.load(args.features, allow_pickle=False) as f:
        X, ids, version = f["X"], f["ids"], str(f["feature_version"])
    if len(X) != len(meta) or list(ids) != [r["clip_id"] for r in meta]:
        raise ValueError("Feature/manifest alignment mismatch")
    selected, labels, kept = [], [], []
    for i, r in enumerate(meta):
        p = partitions.get(r["id"])
        if not p or p["sha256"] != r["sha256"]:
            raise ValueError("Missing or stale recording split")
        if p.get("quarantined") or r["dataset"] == "chillanto":
            continue
        target = r[args.task]
        if p["split"] == args.partition and target not in (None, "unknown"):
            selected.append(i)
            labels.append(target)
            kept.append(dict(r, group=p["group"]))
    if not selected:
        raise ValueError(f"No eligible {args.task} samples in {args.partition}")
    # Audit every split, not merely the selected partition.
    assignment = {}
    for r in partitions.values():
        for field in ("group", "sha256", "pcm_sha256"):
            key = (field, r.get(field))
            if key[1]:
                if key in assignment and assignment[key] != r["split"]:
                    raise ValueError("Leakage across partitions")
                assignment[key] = r["split"]
    return X[selected], np.array(labels), kept, version


def train(args):
    from infant_cry.training.baseline import fit

    args.partition = "train"
    X, y, rows, version = training_data(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cfg = config("preprocessing")
    fit(X, y, args.output, args.task, version, cfg["sample_rate"], cfg["window_seconds"])
    write_json(
        args.output.with_suffix(".json"),
        {
            "task": args.task,
            "feature_version": version,
            "train_clips": len(y),
            "train_groups": sorted({r["group"] for r in rows}),
            "features_sha256": checksum(args.features),
            "splits_sha256": checksum(args.splits),
            "preprocessing": cfg,
            "classes": sorted(set(y)),
            "research_only": True,
            "clinical_validation": False,
        },
    )
    print(f"Trained {args.task} baseline on {len(y)} clips")


def evaluate(args):
    from infant_cry.training.baseline import evaluate as run

    X, y, rows, version = training_data(args)
    with np.load(args.model, allow_pickle=False) as m:
        if str(m["feature_version"]) != version or str(m["task"]) != args.task:
            raise ValueError("Model task/feature mismatch")
    from infant_cry.common import read_json

    training = read_json(args.model.with_suffix(".json"))
    if {r["group"] for r in rows} & set(training["train_groups"]):
        raise ValueError("Evaluation group overlaps training")
    result = run(args.model, X, y)
    result.update(
        partition=args.partition,
        task=args.task,
        model_sha256=checksum(args.model),
        research_only=True,
        clinical_validation=False,
    )
    write_json(args.output, result)
    print(f"Evaluated {len(y)} held-out clips")


def predict(args):
    from infant_cry.training.baseline import probabilities
    from infant_cry.common import read_json

    metadata = read_json(args.model.with_suffix(".json"))
    cfg = metadata["preprocessing"]
    with np.load(args.model, allow_pickle=False) as m:
        if str(m["feature_version"]) != FEATURE_VERSION:
            raise ValueError("This streaming CLI supports acoustic baseline exports only")
        task = str(m["task"])
    y, sr = load_audio(args.audio, cfg["sample_rate"])
    predictions = []
    for start, n, segment in windows(y, sr, cfg["window_seconds"], cfg["hop_seconds"]):
        x = extract(
            segment[:n], sr, **{k: cfg[k] for k in ("n_mfcc", "n_fft", "hop_length", "n_mels")}
        )
        classes, prob = probabilities(args.model, x[None, :])
        predictions.append(
            {
                "start_seconds": start / sr,
                "end_seconds": (start + n) / sr,
                "label": str(classes[prob.argmax()]),
                "scores": dict(zip(classes.tolist(), prob[0].tolist())),
            }
        )
    result = {
        "task": task,
        "windows": predictions,
        "research_only": True,
        "note": "Uncalibrated model scores. Reason classification requires a cry-positive input; no diagnostic interpretation.",
    }
    write_json(args.output, result)
    print(f"Wrote {len(predictions)} window predictions to {args.output}")


def main(stage):
    p = argparse.ArgumentParser(description=f"Infant cry research: {stage}")
    if stage == "preprocess":
        p.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/audio.jsonl")
        p.add_argument("--output", type=Path, default=ROOT / "data/processed")
    elif stage == "features":
        p.add_argument("--manifest", type=Path, default=ROOT / "data/processed/manifest.jsonl")
        p.add_argument("--output", type=Path, default=ROOT / "data/features/acoustic.npz")
        p.add_argument("--kind", choices=["acoustic", "ast"], default="acoustic")
        p.add_argument("--model-id", default=config("training")["embedding_model"])
        p.add_argument("--revision")
    elif stage == "splits":
        p.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/audio.jsonl")
        p.add_argument("--output", type=Path, default=ROOT / "data/splits/recordings.jsonl")
    elif stage in ("train", "evaluate"):
        p.add_argument("--features", type=Path, default=ROOT / "data/features/acoustic.npz")
        p.add_argument("--splits", type=Path, default=ROOT / "data/splits/recordings.jsonl")
        p.add_argument("--task", choices=["detection", "reason"], default="detection")
        p.add_argument(
            "--output",
            type=Path,
            default=ROOT
            / ("models/baseline.npz" if stage == "train" else "reports/evaluation.json"),
        )
        if stage == "evaluate":
            p.add_argument("--model", type=Path, default=ROOT / "models/baseline.npz")
            p.add_argument("--partition", choices=["validation", "test"], default="test")
    elif stage == "predict":
        p.add_argument("audio", type=Path)
        p.add_argument("--model", type=Path, default=ROOT / "models/baseline.npz")
        p.add_argument("--output", type=Path, default=ROOT / "artifacts/prediction.json")
    args = p.parse_args()
    try:
        globals()[stage](args)
    except (ValueError, FileNotFoundError, ModuleNotFoundError) as e:
        p.exit(2, f"{e}\n")
