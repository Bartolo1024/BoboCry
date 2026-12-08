"""Prepare gated bout representation using existing source reservations; no new labels."""

import pandas as pd
from infant_cry.common import ROOT, write_json


def main():
    out = ROOT / "data/domain_adaptation/expanded_v1"
    reserved = pd.read_parquet(ROOT / "data/domain_adaptation/v1/enes_strict_reserved.parquet")
    inventory = pd.read_json(
        ROOT / "data/manifests/local_imports/enes_baby_cries.jsonl", lines=True
    )
    bouts = inventory[
        inventory.path.str.contains("audio_EnesBabyCries1A_bouts", regex=False)
    ].set_index("filename")
    if bouts.empty:
        bouts = inventory[inventory.filename.isin(reserved.file_seq_S.unique())].set_index(
            "filename"
        )
    rows = []
    missing = []
    ambiguous = []
    for parent, group in reserved.groupby("file_seq_S"):
        if parent not in bouts.index:
            missing.append(parent)
            continue
        if (
            group.normalized_label.nunique() != 1
            or group.partition.nunique() != 1
            or group.infant_id.nunique() != 1
        ):
            ambiguous.append(parent)
            continue
        original = bouts.loc[parent].to_dict()
        original.update(
            sample_id="enes_bout:" + parent,
            recording_id=group.recording_id.iloc[0],
            source_session_id=group.source_session_id.iloc[0],
            infant_id=group.infant_id.iloc[0],
            normalized_label=group.normalized_label.iloc[0],
            partition=group.partition.iloc[0],
            task_type="context_cry_classification",
            training_eligible=False,
            segment_count=len(group),
            representation="bout deterministic five-second windows; aggregate windows before reporting bout metrics",
        )
        rows.append(original)
    frame = pd.DataFrame(rows)
    frame.to_parquet(out / "enes_bouts_reserved.parquet", index=False)
    assert reserved.groupby("infant_id").partition.nunique().max() == 1
    assert reserved.groupby("recording_id").partition.nunique().max() == 1
    report = {
        "source_bouts": len(bouts),
        "reserved_bouts": len(frame),
        "missing_parent_files": len(missing),
        "ambiguous_parents_excluded": len(ambiguous),
        "partition_counts": frame.partition.value_counts().to_dict(),
        "segment_rows": len(reserved),
        "parent_mapping": "Source file_seq_S exactly matches original bout filename; segment start/end annotations remain in segment manifest. Do not mix bouts and their children as independent training/evaluation units.",
        "training_eligible": False,
        "blocker": "OSF license null; no training performed",
        "old_reservations_changed": False,
    }
    write_json(out / "enes_bout_relationships.json", report)
    print(report)


if __name__ == "__main__":
    main()
