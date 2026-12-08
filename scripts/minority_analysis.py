"""Manifest-only minority/provenance and strict-versus-relaxed identity audit."""

from pathlib import Path
import pandas as pd
from infant_cry.settings import load_config
from infant_cry.splits.strategies import InfantGroupSplit
from infant_cry.splits.validation import save_fold
from infant_cry.common import write_json

out = Path("artifacts/research/minority_20261203")
out.mkdir(parents=True, exist_ok=False)
cfg = load_config("configs/experiments/controlled/02_partial_control.yaml", [])
df = pd.read_parquet(cfg.split.manifest_path)
dev = df[df.partition.isin(["train", "validation"])]
rows = []
for (part, label), g in dev.groupby(["partition", "normalized_label"]):
    rows.append(
        {
            "partition": part,
            "class": label,
            "rows": len(g),
            "unique_pcm_groups": g.duplicate_group_id.nunique(),
            "verified_infants": g.infant_id.nunique(),
            "unknown_infant_rows": int(g.infant_id.isna().sum()),
        }
    )
pd.DataFrame(rows).to_csv(out / "class_counts.csv", index=False)
dev.groupby(["partition", "normalized_label", "dataset_name"]).size().rename("rows").to_csv(
    out / "class_dataset_counts.csv"
)
full = pd.read_parquet(cfg.data.manifest)
eligible = full[
    (full.task_type == cfg.data.task)
    & full.normalized_label.isin(cfg.data.labels)
    & full.dataset_name.isin(cfg.data.datasets.include)
]
conflicts = eligible.groupby("duplicate_group_id").normalized_label.nunique()
conflicting = eligible[eligible.duplicate_group_id.isin(conflicts[conflicts > 1].index)]
conflicting.groupby(["dataset_name", "normalized_label"]).size().rename("rows").to_csv(
    out / "conflicting_labels_by_source.csv"
)
write_json(
    out / "label_consistency.json",
    {
        "conflicting_pcm_groups_before_selection": int((conflicts > 1).sum()),
        "conflicting_rows": len(conflicting),
        "selected_conflicting_groups": int(
            (df.groupby("duplicate_group_id").normalized_label.nunique() > 1).sum()
        ),
        "evidence": "Weak source filename/folder annotations; exact-duplicate conflicts were excluded. Absence of exact conflicts does not establish semantic label consistency.",
    },
)
# Identity experiments use development pool only. The original test membership is untouched.
c = cfg.split.model_dump()
c.update(
    strategy="infant_group",
    group_column="infant_id",
    train_ratio=0.85,
    val_ratio=0.15,
    test_ratio=0.0,
    missing_group_policy="exclude",
)
identity = {
    "pool": "original train+validation only; original test remains sealed",
    "strict": {
        "excluded_samples": int(dev.infant_id.isna().sum()),
        "eligible_samples": int(dev.infant_id.notna().sum()),
        "unique_verified_infants": int(dev.infant_id.nunique()),
    },
}
try:
    fold = InfantGroupSplit().split(dev, c)[0]
    save_fold(fold, out / "strict", cfg.data.labels, c)
    identity["strict"]["status"] = "prepared"
except ValueError as e:
    identity["strict"].update(status="blocked", reason=str(e))
c["missing_group_policy"] = "recording_group_fallback"
fold = InfantGroupSplit().split(dev, c)[0]
save_fold(fold, out / "relaxed", cfg.data.labels, c)
identity["relaxed"] = {
    "status": "prepared",
    "excluded_samples": len(fold.excluded),
    "unique_verified_infants": int(dev.infant_id.nunique()),
    "infant_independence": "unverified; recording-level fallback",
    "risks": fold.risks,
}
identity["dataset_holdout"] = {
    "status": "not_prepared",
    "reason": "Available label-compatible reason datasets share original recordings; independence is not established. CryCeleb infant IDs do not supply reason labels.",
}
write_json(out / "identity_modes.json", identity)
print(out)
