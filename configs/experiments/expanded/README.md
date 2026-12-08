# Expanded supervised stages

Run through the eligibility gate:

```bash
.venv/bin/python scripts/run_eligible_expanded.py --config configs/experiments/expanded/enes_ast_frozen_v1.yaml
.venv/bin/python scripts/run_eligible_expanded.py --config configs/experiments/expanded/enes_ast_partial_v1.yaml
.venv/bin/python scripts/run_eligible_expanded.py --config configs/experiments/expanded/enes_acoustic_baseline_v1.yaml
.venv/bin/python scripts/run_eligible_expanded.py --config configs/experiments/expanded/enes_combined_v1.yaml
```

These currently fail closed: OSF identifies the exact imported release, but its `node_license` is null. Obtain an explicit license or owner permission covering these recordings and local noncommercial ML training, preserve the evidence in `artifacts/expanded/eligibility/`, and revise the eligibility decision only after reviewing that evidence. Do not toggle eligibility merely to get past the check.

E1/E2/E4 use cached features and a fixed two-candidate logistic regression search using training-only source-infant CV. Scalers fit on training folds; inverse infant/bout/segment weights limit high-volume contributors. E3 uses the existing AST Trainer, hierarchical sampling, last-two-block fine-tuning, and the original reserved partitions. No Enes training has been executed. Bout representation is separately prepared at `data/domain_adaptation/expanded_v1/enes_bouts_reserved.parquet`; no bout/segment dual-counting is enabled.

No DBL training config is executable until per-source rights and lineage are resolved. Original DBL categories must remain a separate vocalization task. Explicit Enes-to-everyday-label merging is disabled; `isolation` is never `tired`.
