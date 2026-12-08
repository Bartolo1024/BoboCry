"""Explicit weak hypotheses; never corrections of immutable source annotations."""

DBL_MAPPING = {
    "neh": "hungry",
    "eairh": "belly_pain",
    "eh": "burping",
    "heh": "discomfort",
    "owh": "tired",
}


def expand_dbl(frame, eligibility, excluded_groups, weight=0.2):
    if not eligibility.get("eligible"):
        raise ValueError("DBL source permissions and lineage are not cleared")
    if not 0 < weight < 1:
        raise ValueError("Weak-label experimental weight must be between zero and one")
    needed = {
        "original_label",
        "recording_id",
        "duplicate_group_id",
        "partition",
        "sample_id",
        "annotation_provenance",
        "lineage_verified",
    }
    if not needed.issubset(frame.columns) or not frame.lineage_verified.all():
        raise ValueError("Verified per-recording lineage required")
    result = frame[frame.partition.eq("train")].copy()
    blocked = result.recording_id.isin(excluded_groups) | result.duplicate_group_id.isin(
        excluded_groups
    )
    result = result[~blocked].copy()
    result["source_label"] = result.original_label
    result["mapped_label"] = result.original_label.map(DBL_MAPPING)
    if result.mapped_label.isna().any():
        raise ValueError("Unrecognized DBL annotation; do not guess mapping")
    result["annotation_type"] = "experimental_dbl_weak_mapping"
    result["supervision_weight"] = weight
    result["weight_interpretation"] = (
        "Loss weighting hyperparameter, not verified annotation probability"
    )
    return result
