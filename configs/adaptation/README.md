# Infant cry adaptation

These are isolated experiments. Original supervised manifests, the 181-recording test set and existing checkpoints are unchanged.

## Data preparation

Existing archives are reused through `scripts/import_supplied_archives.py`; no additional downloads are needed for the inspected local releases. Exact correspondence to OSF EnesBabyCries2 and the Mendeley v2 download is not established. Do not silently replace the archives. The OSF license check requires network access to https://osf.io/ru7na/ or its API; this environment could not resolve the API host.

`python scripts/prepare_domain_adaptation.py --output data/domain_adaptation/new_version` creates an additive unified manifest, source-ID-disjoint Enes reservations, full decoded-audio hashes, overlap counts and CryCeleb pools. It refuses to overwrite a directory. Configurations pin the current v1 files and audit hashes; preparing a new version requires updating those paths/hashes before use.

Enes context and DBL vocalization labels remain different tasks. `enes_strict_supervised.yaml` is a validated configuration for the existing trainer, using a context-only adapter manifest and source-provided infant groups. OSF license and exact release verification remain outstanding, so supervised training has not been launched. Its test evaluation is disabled. `isolation` is a context category, not an alias for tired or discomfort.

## Bounded adaptation

```bash
.venv/bin/python -m infant_cry.adaptation.train --config configs/adaptation/pilot_1000.yaml
```

This selects at most 1,000 existing CryCeleb recordings, runs at most 500 microbatches or 600 seconds of the training loop, and requires CUDA. Loading, one in-flight step and saving can extend wall-clock time beyond the loop budget. It uses two independently augmented views, a momentum encoder and a 1,024-key queue. Same-infant negatives are masked. Gradient accumulation changes optimizer frequency, not the simultaneous negative pool. No pitch shifting is applied.

Partial adaptation trains the final two transformer blocks. `frozen_control.yaml` trains only the projection head and does not adapt the encoder. `subset_5000.yaml` and `full_eligible.yaml` are prepared but retain the same 500-step/600-second cap; they do not imply a full pass. No automatic sweep or unrestricted training is launched.

Each output directory must be new. Change `output` in a copied configuration for reruns. W&B logs aggregate metrics only; no audio, source identifiers or manifests are uploaded. Online W&B needs working network access. Set `wandb_mode: offline` for local logging. The technical smoke test disables external tracking and uses two steps with a 120-second loop cap:

```bash
.venv/bin/python -m infant_cry.adaptation.train --config configs/adaptation/pilot_1000.yaml --smoke-test
```

The completed smoke checkpoint is already at `artifacts/domain_adaptation/pilot_1000_smoke/encoder`. It is only a technical artifact. Both complete contrastive state (`last.pt`) and a standard Hugging Face encoder directory are saved. Exact resume is not implemented.

## Representation comparison

```bash
.venv/bin/python scripts/compare_domain_representations.py \
  --adapted-encoder artifacts/domain_adaptation/pilot_1000/encoder \
  --device cuda --output artifacts/domain_adaptation/comparison_pilot
```

The comparison reuses the established 810/180 development split and original feature caches. New encoder bytes and preprocessing fingerprints produce separate cache namespaces. Fixed logistic probes fit scalers and class weights only on training data. No validation hyperparameter search or test evaluation occurs. Smoke-only encoders are deliberately rejected as research benchmark candidates. The comparison currently logs local JSON, not W&B.

Optional `MaskedTaskHeads` supports a shared encoder with detection, context and DBL heads. A `-100` target means unavailable annotation and contributes no loss. It is unit tested but has no multi-task training runner yet.

DBL cannot be used to evaluate a CryCeleb-adapted model: 306 exact matching groups are excluded, but unresolved cropped/source-derived overlaps remain. Enes group independence is within its source-provided IDs; no cross-dataset infant identity independence is claimed.
