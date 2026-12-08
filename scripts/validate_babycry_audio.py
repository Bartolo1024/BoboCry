"""Resumable in-ZIP BABYCRY audio audit, with native and canonical exact overlap."""

import argparse
import hashlib
import io
import json
import math
import time
import zipfile
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from infant_cry.common import ROOT, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-seconds", type=int, default=14400)
    args = p.parse_args()
    root = ROOT / "artifacts/metric_learning/babycry_intake_v1"
    manifest = pd.read_parquet(root / "manifest.parquet")
    archive = ROOT / manifest.archive_path.iloc[0]
    seen = set()
    ledger = root / "audio_validation.jsonl"
    if ledger.exists():
        with ledger.open() as f:
            for line in f:
                if line.strip():
                    seen.add(json.loads(line)["sample_id"])
    started = time.monotonic()
    with zipfile.ZipFile(archive) as z, ledger.open("a") as log:
        for r in manifest.itertuples():
            if r.sample_id in seen:
                continue
            result = {"sample_id": r.sample_id}
            try:
                data = z.read(r.archive_member)
                pcm, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
                if len(pcm) == 0 or not np.isfinite(pcm).all():
                    raise ValueError("Nonfinite or empty audio")
                mono = pcm.mean(axis=1)
                divisor = math.gcd(sr, 16000)
                canonical = (
                    resample_poly(mono, 16000 // divisor, sr // divisor).astype("float32")
                    if sr != 16000
                    else mono
                )
                result.update(
                    valid=True,
                    sha256=hashlib.sha256(data).hexdigest(),
                    native_pcm_sha256=hashlib.sha256(
                        str((sr, pcm.shape[1])).encode() + pcm.astype("<f4").tobytes()
                    ).hexdigest(),
                    pcm_sha256=hashlib.sha256(canonical.astype("<f4").tobytes()).hexdigest(),
                    duration_seconds=len(pcm) / sr,
                    sample_rate=sr,
                    channels=pcm.shape[1],
                    rms=float(np.sqrt(np.mean(mono.astype("float64") ** 2))),
                    clipped_fraction=float(np.mean(np.abs(mono) >= 0.999)),
                )
            except Exception as e:
                result.update(valid=False, error=str(e))
            log.write(json.dumps(result) + "\n")
            log.flush()
            seen.add(r.sample_id)
            if len(seen) % 1000 == 0:
                write_json(
                    root / "validation_progress.json",
                    {
                        "processed": len(seen),
                        "total": len(manifest),
                        "elapsed_seconds": time.monotonic() - started,
                        "state": "running",
                    },
                )
                print("Validated", len(seen), "/", len(manifest), flush=True)
            if time.monotonic() - started > args.max_seconds:
                break
    rows = pd.read_json(ledger, lines=True)
    rows.to_parquet(root / "audio_validation.parquet", index=False)
    merged = manifest.merge(rows, on="sample_id", validate="one_to_one")
    valid = merged[merged.valid]
    conflicts = valid.groupby("pcm_sha256").partition.nunique()
    bad = set(conflicts[conflicts > 1].index)
    protected = pd.read_parquet(ROOT / "data/splits/controlled_ast_20261203.parquet")
    protected = protected[protected.partition.ne("train")]
    known = valid[
        valid.pcm_sha256.isin(protected.duplicate_group_id) | valid.sha256.isin(protected.sha256)
    ]
    known.to_parquet(root / "historical_evaluation_exact_overlap.parquet", index=False)
    summary = {
        "processed": len(rows),
        "expected": len(manifest),
        "valid": int(rows.valid.sum()),
        "invalid": int((~rows.valid).sum()),
        "cross_partition_exact_groups": len(bad),
        "historical_evaluation_exact_matching_rows": len(known),
        "duration_quantiles": valid.duration_seconds.quantile([0, 0.5, 0.95, 1]).to_dict(),
        "source_infants": valid.infant_id.nunique(),
        "status": "complete" if len(rows) == len(manifest) else "partial",
        "training_eligible": False,
        "remaining": "Near/cropped overlap screening, descriptor schema reconciliation; exact screening alone does not establish independence",
    }
    write_json(root / "full_audio_validation_summary.json", summary)
    write_json(root / "validation_progress.json", summary)


if __name__ == "__main__":
    main()
