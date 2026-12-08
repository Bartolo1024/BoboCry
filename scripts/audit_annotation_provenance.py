"""Audit all exact conflicts without relabeling or mutating any source."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from infant_cry.common import ROOT, checksum, jsonl, write_json
from infant_cry.preprocessing.audio import load_audio


def main():
    out = ROOT / "artifacts/data_centric/v1/provenance"
    out.mkdir(parents=True, exist_ok=False)
    df = pd.read_parquet(ROOT / "data/manifests/unified.parquet")
    reasons = df[
        (df.task_type == "cry_reason_classification")
        & df.normalized_label.isin(["hungry", "belly_pain", "burping", "discomfort", "tired"])
        & df.dataset_name.isin(["donateacry", "kaggle_baby_cry"])
        & df.duration_seconds.between(0.5, 300)
    ]
    bad = reasons.groupby("duplicate_group_id").normalized_label.nunique()
    bad = bad[bad > 1].index
    metadata = {r["path"]: r for r in jsonl(ROOT / "data/manifests/audio.jsonl")}
    taxonomy = yaml.safe_load((ROOT / "configs/labels.yaml").read_text())
    annotations = yaml.safe_load((ROOT / "configs/annotation_mapping.yaml").read_text())
    registry = json.loads((ROOT / "configs/datasets.yaml").read_text())["datasets"]
    groups = []
    records = []
    for key in bad:
        group = reasons[reasons.duplicate_group_id == key]
        members = []
        for row in group.to_dict("records"):
            path = Path(row["audio_path"])
            raw = metadata[str(path)]
            canonical, _ = load_audio(path)
            pcm, sr = sf.read(path, dtype="float32", always_2d=True)
            native_hash = hashlib.sha256(
                str((sr, pcm.shape[1])).encode() + pcm.astype("<f4").tobytes()
            ).hexdigest()
            canonical_hash = hashlib.sha256(canonical.astype("<f4").tobytes()).hexdigest()
            suffix = path.stem.rsplit("-", 1)[-1].lower()
            name_label = taxonomy["donateacry"].get(suffix)
            folder_label = (
                annotations.get(row["dataset_name"], {}).get("reasons", {}).get(path.parent.name)
            )
            expected = folder_label if row["dataset_name"] == "kaggle_baby_cry" else name_label
            item = {
                **row,
                "file_sha256_recomputed": checksum(path),
                "native_pcm_sha256": native_hash,
                "canonical_pcm_sha256_recomputed": canonical_hash,
                "native_sample_rate": sr,
                "native_channels": pcm.shape[1],
                "original_metadata": raw,
                "folder_annotation": path.parent.name,
                "filename_reason_tag": suffix if name_label else None,
                "filename_normalized_reason": name_label,
                "mapping_matches_source_rule": expected == row["normalized_label"],
                "source_url": registry[row["dataset_name"]]["source"],
                "annotation_provenance": row["annotation_evidence"],
            }
            members.append(item)
            records.append(item)
        native_count = len({m["native_pcm_sha256"] for m in members})
        filename_folder_disagreements = sum(
            m["filename_normalized_reason"] is not None
            and m["filename_normalized_reason"] != m["normalized_label"]
            for m in members
        )
        groups.append(
            {
                "duplicate_group_id": key,
                "members": members,
                "native_pcm_identical": native_count == 1,
                "canonical_hash_verified": all(
                    m["canonical_pcm_sha256_recomputed"] == key for m in members
                ),
                "file_hash_verified": all(
                    m["file_sha256_recomputed"] == m["sha256"] for m in members
                ),
                "source_rule_verified": all(m["mapping_matches_source_rule"] for m in members),
                "filename_folder_disagreements": filename_folder_disagreements,
                "potential_original_dataset": "donateacry"
                if "donateacry" in group.dataset_name.values
                else "unresolved",
                "origin_confidence": "Matching corpus member supports shared lineage, not temporal ownership proof.",
                "reason": "Identical decoded source recordings appear under conflicting source category folders; normalization preserves those categories."
                if native_count == 1
                else "Canonical decoded match; inspect encoding/resampling and source annotations before attributing conflict.",
                "resolution": "unresolved; excluded from supervised selection; no automatic correction proposed",
            }
        )
    with (out / "conflict_groups.jsonl").open("x") as f:
        for g in groups:
            f.write(json.dumps(g, default=str) + "\n")
    pd.DataFrame(
        [{k: v for k, v in r.items() if k != "original_metadata"} for r in records]
    ).to_parquet(out / "conflict_members.parquet", index=False)
    summary = {
        "groups": len(groups),
        "member_rows": len(records),
        "all_native_pcm_identical": sum(g["native_pcm_identical"] for g in groups),
        "all_canonical_hashes_verified": all(g["canonical_hash_verified"] for g in groups),
        "all_file_hashes_verified": all(g["file_hash_verified"] for g in groups),
        "all_source_mapping_verified": all(g["source_rule_verified"] for g in groups),
        "filename_folder_disagreement_rows": sum(
            g["filename_folder_disagreements"] for g in groups
        ),
        "groups_with_donateacry_match": sum(
            g["potential_original_dataset"] == "donateacry" for g in groups
        ),
        "corrections_applied": 0,
    }
    write_json(out / "summary.json", summary)
    # Full inventory matrix: unique shared hashes, not the Cartesian count of file pairs.
    raw = pd.DataFrame(metadata.values())
    datasets = list(registry)
    for field, name in [("sha256", "exact_file_overlap"), ("pcm_sha256", "decoded_overlap")]:
        sets = {d: set(raw[raw.dataset == d][field].dropna()) for d in datasets}
        matrix = pd.DataFrame(
            {
                b: {a: len(sets[a] & sets[b]) if sets[a] and sets[b] else np.nan for a in datasets}
                for b in datasets
            }
        )
        matrix.to_csv(out / (name + ".csv"))
    write_json(
        out / "inventory_scope.json",
        {
            "audio_files": len(raw),
            "datasets": raw.dataset.value_counts().to_dict(),
            "zero_audio_sources": "N/A, not evidence of no overlap",
            "counting": "unique shared hashes; diagonal unique inventory hashes",
            "test_usage": "inventory hashes only; no classifier evaluation",
        },
    )
    print(summary)


if __name__ == "__main__":
    main()
