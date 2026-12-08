"""Inventory imported local sources separately; never change training assignments."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import soundfile as sf
from infant_cry.common import ROOT, write_json
from infant_cry.preprocessing.audio import AUDIO_EXTENSIONS


def inspect_file(item):
    root, row = item
    path = root / row["path"]
    result = dict(row, audio_path=str(path), filename=path.name)
    try:
        info = sf.info(path)
        result.update(
            duration_seconds=info.duration,
            sample_rate=info.samplerate,
            channels=info.channels,
            frames=info.frames,
            subtype=info.subtype,
            header_valid=info.frames > 0,
        )
    except (RuntimeError, sf.LibsndfileError):
        result["header_valid"] = False
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["infantcry_dbl", "enes_baby_cries"], required=True)
    a = p.parse_args()
    root = ROOT / "data/raw" / a.dataset
    receipt = json.loads((root / "import_receipt.json").read_text())
    inventory = [json.loads(line) for line in (root / "checksums.jsonl").read_text().splitlines()]
    audio = [r for r in inventory if Path(r["path"]).suffix.lower() in AUDIO_EXTENSIONS]
    out = ROOT / "data/manifests/local_imports"
    out.mkdir(parents=True, exist_ok=True)
    target = out / (a.dataset + ".jsonl")
    if target.exists():
        raise ValueError("Inventory already exists; preserve it")
    annotations = {}
    metadata_files = []
    if a.dataset == "infantcry_dbl":
        metadata = next(root.rglob("metadata.csv"))
        metadata_files = [str(metadata.relative_to(root))]
        for row in csv.DictReader(metadata.open()):
            annotations.setdefault(row["filename"], []).append(row)
    else:
        metadata_files = [str(x.relative_to(root)) for x in root.rglob("*.csv")]
    labels = Counter()
    invalid = 0
    duration = 0.0
    sizes = Counter()
    with target.open("x") as stream, ThreadPoolExecutor(max_workers=8) as pool:
        for row in pool.map(inspect_file, [(root, r) for r in audio]):
            row.update(
                dataset_name=a.dataset,
                training_eligible=False,
                infant_id=None,
                normalized_label=None,
                validation_scope="archive CRC plus audio headers; not full waveform decoding",
            )
            if a.dataset == "infantcry_dbl":
                row["original_label"] = Path(row["path"]).parent.name
                row["original_metadata_candidates"] = annotations.get(row["filename"], [])
                row["annotation_provenance"] = (
                    "Supplied folder category and unchanged metadata.csv; source claims not independently verified"
                )
                labels[row["original_label"]] += 1
            else:
                row["original_label"] = None
                row["annotation_provenance"] = (
                    "Original CSV tables retained; context and infant-ID linkage require source verification"
                )
            if row["header_valid"]:
                duration += row["duration_seconds"]
                sizes[str(row["sample_rate"])] += 1
            else:
                invalid += 1
            stream.write(json.dumps(row) + "\n")
    summary = {
        "dataset": a.dataset,
        "audio_files": len(audio),
        "unique_audio_file_sha256": len({r["sha256"] for r in audio}),
        "header_invalid": invalid,
        "total_audio_hours_including_copies": duration / 3600,
        "sample_rates": dict(sizes),
        "original_label_counts": dict(labels),
        "metadata_files": metadata_files,
        "archive_sha256": receipt["archive_sha256"],
        "training_eligible": False,
        "independent_evaluation_eligible": False,
        "validation_scope": "ZIP CRC and all audio headers checked; no full audio decode or cross-corpus deduplication yet",
    }
    write_json(out / (a.dataset + "_summary.json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "metadata_files"}, indent=2))


if __name__ == "__main__":
    main()
