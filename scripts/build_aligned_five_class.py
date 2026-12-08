"""Build a format-aligned five-class dataset from Donate a Cry, Kaggle and InfantCry-DBL.

Raw sources are read only. Each clip is decoded to mono, band-limited through 8 kHz, resampled
to 16 kHz, reduced to its highest-energy WINDOW-second region (short clips are looped), and
RMS-normalized. Derived WAVs and a pinned split manifest go to new, versioned paths.

DBL labels use the repository's reviewed Dunstan mapping (weak, not clinical). The user
explicitly overrode the DBL license/eligibility gate for local research on 2026-12-07; this is
recorded in the provenance file and does not change the source's recorded eligibility.
The historical Donate a Cry/Kaggle test partition is preserved unchanged.
"""

import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.metric_learning.weak_labels import DBL_MAPPING
from infant_cry.preprocessing.alignment import BAND_SR, SR, TARGET_DBFS, WINDOW, align
from infant_cry.preprocessing.audio import load_audio

TIER_FOLDERS = {1: "dunstan  337", 2: "1214 Collected Data"}
PINNED = ROOT / "data/splits/controlled_ast_20261203.parquet"
PINNED_SHA = "8e708e07571eebb3439a54613cd8e7199130dce2aeef81637937db9d5003924e"
DBL_ROOT = ROOT / "data/raw/infantcry_dbl/original/InfantCry-DBL A Two-Tier Annotated Corpus of Infan/Datasets"


def native_rate(row):
    try:
        return int(sf.info(row["audio_path"]).samplerate)
    except RuntimeError:
        return int(row["sample_rate"]) if pd.notna(row.get("sample_rate")) else None


def process(row, out_dir):
    y, sr = load_audio(row["audio_path"], SR)  # decoded and resampled to SR
    z, digest, seconds, looped = align(y, sr)
    target = out_dir / f"{row['sample_id'].split(':')[0]}.wav"
    sf.write(target, z, SR, subtype="PCM_16")
    return {"aligned_path": str(target), "pcm_sha256": digest, "source_seconds": seconds,
            "looped": looped, "source_sample_rate": native_rate(row)}


def dbl_rows():
    meta = pd.read_csv(DBL_ROOT / "metadata.csv")
    rows = []
    for r in meta.itertuples(index=False):
        path = DBL_ROOT / TIER_FOLDERS[r.tier] / r.class_folder / r.filename
        if not path.exists():
            raise FileNotFoundError(path)
        sha = checksum(path)
        rows.append({
            "audio_path": str(path),
            "dataset_name": "infantcry_dbl",
            "original_label": r.class_folder,
            "infant_id": None,
            "recording_id": f"infantcry_dbl:{r.relative_path}",
            "sha256": sha,
            "annotation_evidence": "dbl_dual_expert_dunstan_class_weak_reason_mapping",
            "license": "user_override_2026-12-07_local_research_only",
            "dataset_version": "mendeley_v1.0",
            "recording_condition": f"tier{r.tier}:{r.source}",
            "app_instance": None,
            "sample_id": hashlib.sha256(f"dbl:{r.relative_path}".encode()).hexdigest()[:24]
            + ":cry_reason_classification",
            "task_type": "cry_reason_classification",
            "normalized_label": DBL_MAPPING[r.class_folder],
            "official_split": None,
        })
    return pd.DataFrame(rows)


def family_groups(df):
    parent = list(range(len(df)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(df[["app_instance", "recording_id", "pcm_sha256", "sha256"]].itertuples(index=False)):
        for field, value in zip(row._fields, row):
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            if (field, value) in seen:
                parent[root(i)] = root(seen[(field, value)])
            seen[(field, value)] = i
    return np.array([root(i) for i in range(len(df))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="aligned_five_class_v1")
    p.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    out_dir = ROOT / "data/processed" / a.name / "audio"
    split_path = ROOT / "data/splits" / f"{a.name}.parquet"
    if out_dir.exists() or split_path.exists():
        raise SystemExit("Output exists; choose a new --name")
    out_dir.mkdir(parents=True)
    if checksum(PINNED) != PINNED_SHA:
        raise ValueError("Pinned historical split changed")

    old = pd.read_parquet(PINNED)
    old["historical_partition"] = old.partition
    dbl = dbl_rows()
    dbl["historical_partition"] = None
    rows = pd.concat([old.drop(columns="partition"), dbl], ignore_index=True)
    derived = Parallel(n_jobs=a.jobs)(delayed(process)(r, out_dir) for r in rows.to_dict("records"))
    rows = pd.concat([rows, pd.DataFrame(derived)], axis=1)

    # Exact decoded duplicates: one label only, one row per source copy group.
    rows["duplicate_group_id"] = rows.pcm_sha256
    conflict = rows.groupby("pcm_sha256").normalized_label.nunique()
    bad = rows.pcm_sha256.isin(conflict[conflict > 1].index)
    excluded = rows[bad].assign(exclusion_reason="conflicting labels on identical decoded audio")
    rows = rows[~bad]
    dup = rows.duplicated(["dataset_name", "pcm_sha256"])
    excluded = pd.concat([excluded, rows[dup].assign(exclusion_reason="within-source duplicate")])
    rows = rows[~dup].reset_index(drop=True)

    rows["family"] = family_groups(rows)
    # New family-grouped reservation for all sources (~14% test, ~14% validation), stratified by
    # source and label. The historical test was never evaluated, so redrawing does not leak;
    # its membership is kept in historical_partition for auditing.
    strata = (rows.dataset_name + ":" + rows.normalized_label).values
    fam = rows.family.values
    rows["partition"] = "train"
    idx = np.arange(len(rows))
    _, test_idx = next(StratifiedGroupKFold(7, shuffle=True, random_state=20261207).split(
        idx.reshape(-1, 1), strata, fam))
    rows.loc[test_idx, "partition"] = "test"
    idx = np.where(rows.partition == "train")[0]
    _, va = next(StratifiedGroupKFold(6, shuffle=True, random_state=20261207).split(
        idx.reshape(-1, 1), strata[idx], fam[idx]))
    rows.loc[idx[va], "partition"] = "validation"

    rows["source_audio_path"] = rows.audio_path
    rows["audio_path"] = rows.aligned_path
    rows["duration_seconds"] = WINDOW
    rows["sample_rate"] = SR
    keep = list(dict.fromkeys(list(old.columns) + ["source_audio_path", "pcm_sha256", "source_seconds", "looped",
                                "source_sample_rate", "historical_partition", "family"]))
    final = rows[keep].copy()
    final["family"] = final.family.astype(str)
    final.to_parquet(split_path, index=False)
    excluded.drop(columns=["aligned_path"], errors="ignore").to_parquet(
        out_dir.parent / "exclusions.parquet", index=False)
    cross = final.groupby("family").partition.nunique()
    summary = {
        "name": a.name,
        "split_manifest": str(split_path.relative_to(ROOT)),
        "split_sha256": checksum(split_path),
        "alignment": f"mono; band-limit via {BAND_SR} Hz; {SR} Hz; max-energy {WINDOW}s window, "
        f"loop if shorter; RMS {TARGET_DBFS} dBFS; clip +-0.99",
        "license_override": "User instructed 'ignore licence' on 2026-12-07 for local research. "
        "DBL import_receipt training_eligible=false is unchanged.",
        "label_mapping": {"dbl": DBL_MAPPING, "others": "historical pinned normalized_label"},
        "historical_test_preserved": int((final.historical_partition == "test").sum()),
        "families_spanning_partitions": int((cross > 1).sum()),
        "excluded": excluded.exclusion_reason.value_counts().to_dict(),
        "counts": {
            str(k): v for k, v in final.groupby(["partition", "dataset_name", "normalized_label"])
            .size().to_dict().items()
        },
        "looped_fraction_by_source": final.groupby("dataset_name").looped.mean().round(3).to_dict(),
    }
    write_json(out_dir.parent / "provenance.json", summary)
    print(json.dumps({k: summary[k] for k in ("split_sha256", "historical_test_preserved",
                                              "families_spanning_partitions", "excluded",
                                              "looped_fraction_by_source")}, indent=1))
    print(final.groupby(["partition", "dataset_name", "normalized_label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
