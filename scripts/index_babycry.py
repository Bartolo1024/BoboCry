"""Index BABYCRY in-place; preserve original metadata inside ZIP. No reason labels."""

import hashlib
import json
from pathlib import PurePosixPath
import zipfile
import numpy as np
import pandas as pd
from infant_cry.common import ROOT, write_json
from infant_cry.metric_learning.archive_audio import read_zip_audio


def main():
    archive = ROOT / "data/raw/babycry_ujm_axa/BABYCRY-UJM-AXA.zip"
    receipt = json.loads((archive.parent / "acquisition.json").read_text())
    if receipt.get("md5") != "2d5c16e3911ad6cb7442e9ecc6531739":
        raise ValueError("Archive verification required")
    out = ROOT / "artifacts/metric_learning/babycry_intake_v1"
    out.mkdir(exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        names = {
            PurePosixPath(n).name.lower(): n for n in z.namelist() if n.lower().endswith(".wav")
        }
        df = pd.read_csv(z.open("BABYCRY-UJM-AXA/metadata.csv"), low_memory=False)
    valid = df["file.name"].fillna("").str.lower().isin(names)
    audio = df.loc[valid].copy()
    if audio["file.name"].duplicated().any() or audio.baby.isna().any():
        raise ValueError("Duplicate metadata or missing infant IDs")
    infants = sorted(audio.baby.astype(str).unique())
    np.random.default_rng(42).shuffle(infants)
    partition = {
        v: "train" if i < 700 else "validation" if i < 850 else "test"
        for i, v in enumerate(infants)
    }
    manifest = pd.DataFrame(
        {
            "sample_id": [
                "babycry_" + hashlib.sha256(n.encode()).hexdigest()[:20] for n in audio["file.name"]
            ],
            "archive_path": str(archive.relative_to(ROOT)),
            "archive_member": audio["file.name"].str.lower().map(names),
            "dataset_name": "babycry_ujm_axa",
            "infant_id": "babycry:" + audio.baby.astype(str),
            "recording_id": "babycry:"
            + audio.baby.astype(str)
            + ":"
            + audio["src.file"].astype(str),
            "partition": audio.baby.astype(str).map(partition),
            "task_type": "unlabeled_acoustic_research",
            "normalized_label": None,
            "original_label": None,
            "metadata_row": audio.index,
        }
    )
    manifest.to_parquet(out / "manifest.parquet", index=False)
    # The named block is not assumed to be the advertised complete 176-feature schema.
    candidates = list(df.columns[df.columns.get_loc("duration") : df.columns.get_loc("V1")])
    descriptors = (
        audio[candidates].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    )
    descriptors.insert(0, "sample_id", manifest.sample_id.values)
    descriptors.to_parquet(out / "candidate_descriptors.parquet", index=False)
    failures = []
    decoded = []
    for r in manifest.sample(n=20, random_state=42).itertuples():
        try:
            y, sr = read_zip_audio(archive, r.archive_member)
            decoded.append({"sample_rate": sr, "duration_seconds": len(y) / sr})
        except Exception as e:
            failures.append({"sample_id": r.sample_id, "error": str(e)})
    summary = {
        "archive_sha256": receipt["sha256"],
        "metadata_rows": len(df),
        "matched_audio_rows": len(manifest),
        "metadata_only_rows": int((~valid).sum()),
        "source_infants": len(infants),
        "partitions": manifest.groupby("partition").size().to_dict(),
        "partition_infants": manifest.groupby("partition").infant_id.nunique().to_dict(),
        "candidate_named_descriptor_count": len(candidates),
        "advertised_descriptor_count": 176,
        "descriptor_schema_verified": False,
        "descriptor_missing_fraction": float(descriptors[candidates].isna().to_numpy().mean()),
        "decode_spot_check": decoded,
        "decode_failures": failures,
        "license": "CC-BY-4.0; source Zenodo record 19205929",
        "audio_extracted_bytes": 0,
        "avoided_full_extraction_bytes": receipt["uncompressed_bytes"],
        "training_eligible": False,
        "remaining_gates": [
            "Cross-dataset exact and transformed overlap screening",
            "Verify complete descriptor schema against publication",
            "Full audio validation before large-scale training",
        ],
        "infant_partition_rule": "Seed 42 permutation of source infants; 700/150/150; new local reservation, not official",
        "privacy": "Original metadata immutable in ZIP; no infant IDs or audio uploaded",
    }
    write_json(out / "summary.json", summary)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ["decode_spot_check", "decode_failures"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
