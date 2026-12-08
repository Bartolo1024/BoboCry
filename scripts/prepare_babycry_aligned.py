"""Extract aligned 2 s windows of BABYCRY training-infant clips for self-supervised alignment.

Reads audio directly from the immutable ZIP (no full extraction). Only the local 700-infant
training reservation is used; validation/test infants are never read. Each clip gets the same
alignment as scripts/build_aligned_five_class.py and its decoded-PCM hash is screened against
the aligned five-class validation/test partitions. The user overrode the license/eligibility
gate on 2026-12-07 for local research.
"""

import argparse
import io
import zipfile
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from infant_cry.common import ROOT, write_json

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "build_aligned_five_class", ROOT / "scripts/build_aligned_five_class.py"
)
_build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_build)
align, SR = _build.align, _build.SR

INTAKE = ROOT / "artifacts/metric_learning/babycry_intake_v1"


def work(chunk, archive, out_dir):
    rows = []
    with zipfile.ZipFile(archive) as z:
        for sample_id, member in chunk:
            y, sr = sf.read(io.BytesIO(z.read(member)), dtype="float32", always_2d=True)
            z_, digest, seconds, looped = align(y.mean(axis=1), sr)
            path = out_dir / f"{sample_id}.wav"
            sf.write(path, z_, SR, subtype="PCM_16")
            rows.append({"sample_id": sample_id, "audio_path": str(path), "pcm_sha256": digest,
                         "source_seconds": seconds, "looped": looped, "source_sample_rate": sr})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="babycry_aligned_v1")
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--limit", type=int, default=0, help="Debug: first N clips only")
    a = p.parse_args()
    out_dir = ROOT / "data/processed" / a.name / "audio"
    manifest_path = ROOT / "data/processed" / a.name / "manifest.parquet"
    if manifest_path.exists():
        raise SystemExit("Output exists; choose a new --name")
    out_dir.mkdir(parents=True, exist_ok=True)
    m = pd.read_parquet(INTAKE / "manifest.parquet")
    valid = pd.read_parquet(INTAKE / "audio_validation.parquet")
    m = m.merge(valid[["sample_id", "valid"]], on="sample_id")
    m = m[m.valid & m.partition.eq("train")].reset_index(drop=True)
    if a.limit:
        m = m.head(a.limit)
    archive = ROOT / m.archive_path.iloc[0]
    items = list(zip(m.sample_id, m.archive_member))
    chunks = [items[i : i + 500] for i in range(0, len(items), 500)]
    done = Parallel(n_jobs=a.jobs, verbose=5)(delayed(work)(c, archive, out_dir) for c in chunks)
    rows = pd.DataFrame([r for chunk in done for r in chunk])
    frame = m[["sample_id", "infant_id", "recording_id", "archive_member"]].merge(rows, on="sample_id")
    frame["dataset_name"] = "babycry_ujm_axa"

    held = pd.read_parquet(ROOT / "data/splits/aligned_five_class_v1.parquet")
    held = held[held.partition.ne("train")]
    overlap = frame.pcm_sha256.isin(held.pcm_sha256)
    frame = frame[~overlap].reset_index(drop=True)
    frame.to_parquet(manifest_path, index=False)
    write_json(
        manifest_path.parent / "provenance.json",
        {
            "source": "BABYCRY-UJM-AXA ZIP, local 700-infant training reservation only",
            "license_override": "User instructed 'ignore licence' on 2026-12-07; intake "
            "training_eligible=false unchanged.",
            "alignment": "same as build_aligned_five_class.align",
            "clips": int(len(frame)),
            "infants": int(frame.infant_id.nunique()),
            "dropped_exact_overlap_with_aligned_val_test": int(overlap.sum()),
            "looped_fraction": float(frame.looped.mean()),
        },
    )
    print(len(frame), "clips;", int(overlap.sum()), "dropped for overlap")


if __name__ == "__main__":
    main()
