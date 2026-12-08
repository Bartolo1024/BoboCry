"""Inventory audio without guessing unobserved labels or clinical annotations."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import re
import soundfile as sf
from infant_cry.common import ROOT, checksum, config, jsonl, write_json, write_jsonl
from infant_cry.preprocessing.audio import AUDIO_EXTENSIONS, load_audio, quality

UUID = re.compile(r"^([0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})-(.+)$")


def labels(dataset, path, taxonomy):
    row = dict(
        original_label=None,
        detection=None,
        reason="unknown",
        medical_label=None,
        subject_group=None,
        official_split=None,
        label_evidence="unresolved",
        source_recording=None,
        source_dataset=dataset,
    )
    parts = path.parts
    for part in parts:
        if part in ("train", "test", "dev", "validation", "val"):
            row["official_split"] = {"dev": "validation", "val": "validation"}.get(part, part)
    if dataset == "donateacry":
        match = UUID.match(path.stem)
        tag = path.stem.rsplit("-", 1)[-1].lower()
        parent = path.parent.name.lower().replace(" ", "_")
        original = tag if tag in taxonomy["donateacry"] else parent
        reason = taxonomy["donateacry"].get(original, taxonomy["aliases"].get(original, "unknown"))
        row.update(
            original_label=original,
            reason=reason,
            detection="cry" if reason != "unknown" or original == "dk" else None,
            label_evidence="contributor_suspected_reason_not_clinically_verified",
        )
        if match:
            row["subject_group"] = "app:" + match[1].lower()
            row["source_recording"] = match[1].lower() + ":" + match[2].split("-")[0]
    elif dataset == "cryceleb2023":
        row.update(detection="cry", label_evidence="dataset_card_expirations_only")
        if path.parent.name in ("B", "D"):
            row["subject_group"] = "cryceleb:" + path.parent.parent.name
    elif dataset == "axondata":
        row.update(detection="cry", label_evidence="source_card_positive_only_public_sample")
    elif dataset == "chillanto":
        row.update(medical_label=path.parent.name, label_evidence="unverified_directory_annotation")
    # Other datasets require inspected metadata or an explicit reviewed overlay.
    return row


def validate(raw_root, manifest, overlay=None):
    taxonomy = config("labels")
    overrides = {r["path"]: r for r in jsonl(overlay)} if overlay else {}
    rows, bad, tables, images = [], [], [], []
    for p in sorted(Path(raw_root).rglob("*")):
        if not p.is_file() or any(x in p.parts for x in (".git", ".cache")):
            continue
        rel = p.relative_to(raw_root)
        dataset = rel.parts[0]
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            if dataset == "roboflow":
                images.append({"path": str(p.resolve()), "sha256": checksum(p), "dataset": dataset})
            continue
        if p.suffix.lower() == ".csv":
            import pandas as pd

            try:
                df = pd.read_csv(p)
                tables.append(
                    {
                        "path": str(p.resolve()),
                        "dataset": dataset,
                        "rows": len(df),
                        "columns": list(df.columns),
                        "sha256": checksum(p),
                        "training_eligible": False,
                        "reason": "Requires reviewed label, feature and recording-group mapping",
                    }
                )
            except Exception as e:
                bad.append({"path": str(rel), "error": type(e).__name__})
        if p.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        row = dict(
            path=str(p.resolve()),
            relative_path=str(rel),
            dataset=dataset,
            sha256=checksum(p),
            bytes=p.stat().st_size,
            **labels(dataset, p, taxonomy),
        )
        if str(rel) in overrides:
            override = overrides[str(rel)]
            if not override.get("evidence"):
                raise ValueError("Every annotation overlay needs evidence")
            for k in (
                "original_label",
                "detection",
                "reason",
                "medical_label",
                "subject_group",
                "source_recording",
                "source_dataset",
                "official_split",
            ):
                if k in override:
                    row[k] = override[k]
            row["label_evidence"] = override["evidence"]
        if (
            row["detection"] not in (None, *taxonomy["detection"])
            or row["reason"] not in taxonomy["reason"]
        ):
            raise ValueError("Overlay contains unknown canonical label")
        try:
            y, sr = load_audio(p)
            row.update(
                duration=len(y) / sr,
                pcm_sha256=hashlib.sha256(y.astype("<f4").tobytes()).hexdigest(),
                quality=quality(y),
                valid=True,
            )
            try:
                info = sf.info(p)
                row.update(
                    original_sample_rate=info.samplerate,
                    channels=info.channels,
                    subtype=info.subtype,
                )
            except RuntimeError:
                row.update(original_sample_rate=None, channels=None, subtype="ffmpeg_decode")
        except Exception as e:
            row.update(valid=False, decode_error=type(e).__name__)
            bad.append({"path": str(rel), "error": type(e).__name__})
        row["id"] = hashlib.sha256(str(rel).encode()).hexdigest()[:24]
        rows.append(row)
    write_jsonl(manifest, rows)
    by_hash = defaultdict(list)
    for r in rows:
        by_hash[r.get("pcm_sha256", r["sha256"])].append(r["id"])
    summary = {
        "audio_files": len(rows),
        "valid_audio": sum(r["valid"] for r in rows),
        "duration_seconds": sum(r.get("duration", 0) for r in rows),
        "datasets": dict(Counter(r["dataset"] for r in rows)),
        "labels": dict(Counter(str(r["original_label"]) for r in rows)),
        "duplicate_groups": [v for v in by_hash.values() if len(v) > 1],
        "errors": bad,
        "tables": tables,
        "images": len(images),
        "limitations": "Exact byte and decoded-PCM duplicates only. Crops, re-encodings and untracked subjects need provenance review; unresolved ICSD and feature tables remain quarantined.",
    }
    write_json(Path(manifest).with_suffix(".summary.json"), summary)
    write_jsonl(Path(manifest).with_name("images.jsonl"), images)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, default=ROOT / "data/raw")
    p.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/audio.jsonl")
    p.add_argument("--overlay", type=Path)
    args = p.parse_args()
    summary = validate(args.raw_root, args.manifest, args.overlay)
    print(f"Validated {summary['audio_files']} audio files; {len(summary['errors'])} errors.")
    write_json(ROOT / "reports/validation.json", summary)
    data = config("datasets")
    rows = jsonl(args.manifest)
    for name, e in data["datasets"].items():
        selected = [r for r in rows if r["dataset"] == name]
        e["observed_audio"] = len(selected)
        e["observed_labels"] = sorted(
            {r["original_label"] for r in selected if r["original_label"]}
        )
    write_json(ROOT / "configs/datasets.yaml", data)
    return 0 if summary["valid_audio"] and not summary["errors"] else 2
