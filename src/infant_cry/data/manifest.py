import argparse
from pathlib import Path
import pandas as pd
import yaml
from infant_cry.common import ROOT, jsonl, config, write_json

REQUIRED = [
    "sample_id",
    "audio_path",
    "dataset_name",
    "original_label",
    "normalized_label",
    "infant_id",
    "recording_id",
    "duplicate_group_id",
    "duration_seconds",
    "sample_rate",
    "task_type",
    "official_split",
]


def validate_manifest(df):
    if set(REQUIRED) - set(df):
        raise ValueError(f"Missing columns: {set(REQUIRED) - set(df)}")
    if df.sample_id.duplicated().any():
        raise ValueError("Duplicate sample IDs")
    if df.empty:
        raise ValueError("No eligible recordings")
    if df[["sample_id", "audio_path", "recording_id", "duplicate_group_id"]].isna().any().any():
        raise ValueError("Missing provenance")
    if (df.duration_seconds <= 0).any():
        raise ValueError("Invalid duration")
    return df


def build(
    source=ROOT / "data/manifests/audio.jsonl", output=ROOT / "data/manifests/unified.parquet"
):
    mapping = yaml.safe_load((ROOT / "configs/annotation_mapping.yaml").read_text())
    registry = config("datasets")["datasets"]
    result = []
    for r in jsonl(source):
        if not r.get("valid"):
            continue
        ds = r["dataset"]
        reason = r.get("reason", "unknown")
        detect = r.get("detection")
        label = r.get("original_label")
        evidence = r.get("label_evidence")
        if ds in mapping:
            rule = mapping[ds]
            label = Path(r["path"]).parent.name
            if label in rule["reasons"]:
                reason = rule["reasons"][label]
                detect = "cry"
            elif label in rule["negatives"]:
                detect = "non_cry"
            evidence = rule["evidence"]
        infant = None
        # Installation UUIDs are NOT infant IDs.
        if ds == "cryceleb2023" and r.get("subject_group"):
            infant = ds + ":" + r["subject_group"].removeprefix("cryceleb:")
        recording = r.get("source_recording")
        if not recording:
            recording = ds + ":" + Path(r["path"]).stem
        else:
            recording = ds + ":" + recording
        common = dict(
            audio_path=r["path"],
            dataset_name=ds,
            original_label=label,
            infant_id=infant,
            recording_id=recording,
            duplicate_group_id=r.get("pcm_sha256", r["sha256"]),
            duration_seconds=r["duration"],
            sample_rate=r.get("original_sample_rate") or 16000,
            official_split=r.get("official_split"),
            sha256=r["sha256"],
            annotation_evidence=evidence,
            license=str(registry.get(ds, {}).get("license")),
            dataset_version=str(registry.get(ds, {}).get("version")),
            recording_condition=None,
            app_instance=r.get("subject_group") if ds == "donateacry" else None,
        )
        tasks = []
        if ds == "chillanto":
            tasks = [("medical_research", r.get("medical_label"))]
        else:
            if detect:
                tasks.append(("cry_detection", detect))
            if reason not in (None, "unknown"):
                tasks.append(("cry_reason_classification", reason))
            if ds == "cryceleb2023":
                tasks.append(("representation_learning", None))
        if not tasks:
            tasks = [("representation_learning", None)]
        for task, target in tasks:
            result.append(
                dict(
                    common, sample_id=r["id"] + ":" + task, task_type=task, normalized_label=target
                )
            )
    df = pd.DataFrame(result)
    validate_manifest(df)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output, index=False)
    write_json(
        ROOT / "reports/unified_manifest.json",
        {
            "task_rows": len(df),
            "audio_files": df.audio_path.nunique(),
            "by_task": df.task_type.value_counts().to_dict(),
            "by_dataset": df.groupby("dataset_name").audio_path.nunique().to_dict(),
            "infant_id_policy": "Only source anonymous infant IDs; app installation is not an infant.",
        },
    )
    return df


def select(df, cfg):
    d = cfg.data
    mask = (
        (df.task_type == d.task)
        & df.normalized_label.isin(d.labels)
        & (df.duration_seconds >= d.min_duration_seconds)
        & (df.duration_seconds <= d.max_duration_seconds)
    )
    if d.datasets.include:
        mask &= df.dataset_name.isin(d.datasets.include)
    mask &= ~df.dataset_name.isin(d.datasets.exclude)
    selected = df[mask].copy()
    excluded = df[~mask].copy()
    # Conflicting targets on exact duplicate audio are unsafe supervision.
    conflict = selected.groupby("duplicate_group_id").normalized_label.nunique()
    bad = selected.duplicate_group_id.isin(conflict[conflict > 1].index)
    excluded = pd.concat([excluded, selected[bad]])
    selected = selected[~bad]
    # Retain cross-dataset copies for holdout overlap auditing; deduplicate within each source.
    if d.deduplicate:
        dup = selected.duplicated(["dataset_name", "duplicate_group_id"])
        excluded = pd.concat([excluded, selected[dup]])
        selected = selected[~dup]
    validate_manifest(selected)
    missing = set(d.labels) - set(selected.normalized_label)
    if missing:
        raise ValueError(f"No eligible examples for labels: {sorted(missing)}")
    return selected.reset_index(drop=True), excluded


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=ROOT / "data/manifests/audio.jsonl")
    p.add_argument("--output", type=Path, default=ROOT / "data/manifests/unified.parquet")
    a = p.parse_args()
    df = build(a.source, a.output)
    print(f"Unified manifest: {len(df)} task rows from {df.audio_path.nunique()} audio files")
