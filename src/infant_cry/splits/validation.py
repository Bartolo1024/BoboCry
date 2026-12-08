import hashlib
import itertools
import pandas as pd
from infant_cry.common import write_json


def validate_fold(fold, labels, config):
    parts = fold.partitions
    fields = ["sample_id", "recording_id", "duplicate_group_id"] + (
        ["infant_id"] if fold.strict_infant else []
    )
    if fold.dataset_holdout:
        fields += ["dataset_name"]
    for a, b in itertools.combinations(parts, 2):
        for field in fields:
            if set(parts[a][field].dropna()) & set(parts[b][field].dropna()):
                raise ValueError(f"Critical leakage: {field} shared by {a} and {b}")
    report = {
        "fold": fold.name,
        "excluded_samples": len(fold.excluded),
        "risks": fold.risks,
        "partitions": {},
    }
    for name, df in parts.items():
        missing = set(labels) - set(df.normalized_label)
        if name == "train" and (missing or len(df) < config["min_samples"]):
            raise ValueError(f"Training partition insufficient; missing classes {sorted(missing)}")
        if name != "train" and missing and config["missing_class_policy"] == "error":
            raise ValueError(f"{name} missing classes {sorted(missing)}")
        report["partitions"][name] = {
            "recordings": len(df),
            "unique_infants": df.infant_id.nunique(),
            "recording_groups": df.recording_id.nunique(),
            "duplicate_groups": df.duplicate_group_id.nunique(),
            "class_distribution": df.normalized_label.value_counts().to_dict(),
            "dataset_distribution": df.dataset_name.value_counts().to_dict(),
            "duration_hours": float(df.duration_seconds.sum() / 3600),
            "missing_classes": sorted(missing),
        }
    return report


def save_fold(fold, path, labels, config):
    path.mkdir(parents=True, exist_ok=True)
    report = validate_fold(fold, labels, config)
    rows = pd.concat([df.assign(partition=name) for name, df in fold.partitions.items()])
    fingerprint = hashlib.sha256(
        rows[["sample_id", "partition", "sha256"]].sort_values("sample_id").to_json().encode()
    ).hexdigest()
    rows.to_parquet(path / "split_manifest.parquet", index=False)
    fold.excluded.to_parquet(path / "excluded.parquet", index=False)
    report["fingerprint"] = fingerprint
    write_json(path / "split_report.json", report)
    return report
