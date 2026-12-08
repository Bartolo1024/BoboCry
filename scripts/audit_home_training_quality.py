"""Read-only technical quality audit; never relabel by model prediction or alter reservations."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from infant_cry.common import ROOT, checksum, write_json


def inspect(row):
    result = {
        "sample_id": row.sample_id,
        "valid_decode": False,
        "byte_integrity": False,
        "technical_exclusion": None,
    }
    try:
        result["byte_integrity"] = checksum(Path(row.audio_path)) == row.sha256
        wave, sr = sf.read(row.audio_path, dtype="float32", always_2d=True)
        if not len(wave) or not np.isfinite(wave).all():
            raise ValueError("empty_or_nonfinite")
        x = wave.mean(axis=1)
        rms = float(np.sqrt(np.mean(x.astype("float64") ** 2)))
        peak = float(np.max(np.abs(wave)))
        result.update(
            valid_decode=True,
            duration_seconds=len(x) / sr,
            rms=rms,
            rms_dbfs=20 * float(np.log10(max(rms, 1e-12))),
            peak=peak,
            clipped_fraction=float((np.abs(wave) >= 0.999).mean()),
            dc_offset=float(np.mean(x)),
            digital_silence=bool(peak == 0),
            near_silence_review=bool(rms < 1e-4),
            heavy_clipping_review=bool((np.abs(wave) >= 0.999).mean() >= 0.01),
        )
        if not result["byte_integrity"]:
            result["technical_exclusion"] = "source_checksum_changed"
        elif peak == 0:
            result["technical_exclusion"] = "digital_silence"
    except Exception as error:
        result["technical_exclusion"] = type(error).__name__
    return result


def main():
    out = ROOT / "artifacts/expanded/home_quality_v1"
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "data/domain_adaptation/enes_permission_v1/enes_supervised_reserved.parquet"
    fingerprint = checksum(source)
    allrows = pd.read_parquet(source)
    train = allrows[allrows.partition.eq("train")].reset_index(drop=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        quality = pd.DataFrame(pool.map(inspect, train.itertuples()))
    quality.to_parquet(out / "training_quality.parquet", index=False)
    joined = train.merge(
        quality.drop(columns=["duration_seconds"]), on="sample_id", validate="one_to_one"
    )
    joined[joined.technical_exclusion.notna()].to_parquet(
        out / "technical_exclusions.parquet", index=False
    )
    joined[joined.technical_exclusion.isna()].to_parquet(
        out / "proposed_train_manifest.parquet", index=False
    )
    flagged = joined[
        joined.near_silence_review.fillna(False) | joined.heavy_clipping_review.fillna(False)
    ]
    flagged.to_parquet(out / "review_candidates.parquet", index=False)
    summary = {
        "training_rows": len(train),
        "source_infants": int(train.infant_id.nunique()),
        "parent_recordings": int(train.recording_id.nunique()),
        "invalid_or_changed": int((~quality.valid_decode | ~quality.byte_integrity).sum()),
        "technical_excluded": int(quality.technical_exclusion.notna().sum()),
        "near_silence_review": int(quality.near_silence_review.fillna(False).sum()),
        "heavy_clipping_review": int(quality.heavy_clipping_review.fillna(False).sum()),
        "unique_decoded_groups": int(train.duplicate_group_id.nunique()),
        "conflicting_decoded_groups": int(
            (train.groupby("duplicate_group_id").normalized_label.nunique() > 1).sum()
        ),
        "annotation_disagreements": int((~train.annotation_agreement).sum()),
        "duration_quantiles": train.duration_seconds.quantile([0.1, 0.5, 0.9, 0.99]).to_dict(),
        "rms_dbfs_quantiles": quality.rms_dbfs.quantile([0.01, 0.1, 0.5, 0.9, 0.99]).to_dict(),
        "classes": train.groupby("normalized_label")
        .agg(
            rows=("sample_id", "size"),
            parents=("recording_id", "nunique"),
            infants=("infant_id", "nunique"),
        )
        .to_dict("index"),
        "source_manifest_sha256": fingerprint,
        "current_training_changed": False,
        "raw_files_changed": False,
        "test_audio_inspected": False,
        "notes": "Clipping/low level are review flags, not automatic exclusions. No model-based relabelling. Quiet recordings may represent legitimate distant microphones.",
    }
    assert checksum(source) == fingerprint
    write_json(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
