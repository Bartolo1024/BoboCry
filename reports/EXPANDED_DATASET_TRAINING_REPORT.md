# Expanded dataset training — executed results

## What actually trained

Completed sequential **1k → 5k → full CryCeleb adaptation** on the RTX 3060. The final pool contains **13,417 unique clips from 441 source infants**. The three stages process 19,417 clip presentations in total; the smaller stages are subsets of the full pool, not additional unique recordings. The old 810-row training set then fits fixed frozen-feature linear classifiers. Thus 14,227 distinct manifest rows participate in adaptation or supervised fitting, with duplicates within the historical 810-row set retained for comparability.

No Enes or DBL supervised training occurred: their licensing gates remain unresolved. No multi-task training occurred because only one annotated task remains eligible. These are explicit blockers, not fabricated completed experiments.

| Run | Clips processed | Source infants | Optimizer updates | Training/saving seconds | Peak PyTorch MiB | Tracking |
| --- | --- | --- | --- | --- | --- | --- |
| cryceleb_ssl_1k_v1 | 1000 | 360 | 63 | 43.7 | 1105.5 | [W&B](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/nfarpde5) |
| cryceleb_ssl_5k_v1 | 5000 | 436 | 313 | 236.0 | 1105.5 | [W&B](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/fxa3w5zb) |
| cryceleb_ssl_full_v1 | 13417 | 441 | 839 | 576.3 | 1105.5 | [W&B](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/7xexps87) |

Total measured adaptation training/saving time: **856.0 seconds (14.27 minutes)**, within the configured **7,200-second** budget. Downstream feature extraction/probes are separately timed in `artifacts/expanded/downstream_execution.json`. These are one-pass stages, not 20-epoch convergence claims. No reason-class performance is inferred from contrastive loss.

## Eligibility evidence and exclusions

- **Enes release resolved:** all five local nested ZIP SHA256 values match official OSF file records, including EnesBabyCries1A/1B. Source: [OSF metadata](https://api.osf.io/v2/nodes/ru7na/files/osfstorage/). This does not establish a different EnesBabyCries2 release.
- **Enes permission unresolved:** the [official node API](https://api.osf.io/v2/nodes/ru7na/) explicitly returns `node_license: null`; its wiki is empty. The bundled materials provide no explicit recording/model-training license. Public access and the associated article's license are not treated as blanket permission for separately hosted infant recordings. Obtain an owner permission statement or explicit dataset license covering these files and research training. E1–E4 remain blocked.
- **DBL blocked:** [Mendeley v2](https://data.mendeley.com/datasets/x493z8nmwc/2) declares CC BY 4.0, but its source description includes instructional-video, online-video, CryCeleb-derived and volunteer streams. The release-wide declaration does not resolve underlying rights or per-file lineage. Numeric clip IDs are not verified infant IDs. No DBL split/performance is presented as independent.
- **CryCeleb locally eligible:** authenticated official card and existing access agreement confirm noncommercial CC BY-NC-ND use. [License section 2(a)(1)(B)](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en) permits producing/reproducing adapted material for noncommercial purposes, not sharing it. This run keeps recordings and checkpoints local; it does not assert permission to redistribute learned artifacts or decide whether a particular weight file legally constitutes adapted material.

Evidence snapshots/checksums and decisions: [eligibility directory](../artifacts/expanded/eligibility/). No existing audio was downloaded again. No permissions were bypassed.

The previous 17,912-clip pool was conservatively reduced by **4,495 additional clips**: every source infant associated with any known DBL exact match is excluded, not just the matching file. The mapping finds 165 linked infants across official partitions; 145 occur in the prior training pool (586 → 441). Final manifests, exclusion reasons and hashes are at [expanded_v1](../data/domain_adaptation/expanded_v1/).

Official CryCeleb validation/test infants, original historical evaluation recordings, and known exact overlaps are excluded. Same-infant negatives are masked, conservatively covering overlapping source segments within an infant. Unknown cross-dataset infant identities and unrecognized cropped copies remain unresolved. **DBL evaluation is prohibited after this adaptation** until complete lineage can be verified; no DBL evaluation subset was used or declared independent.

## Recording groups and Enes reservations

CryCeleb `recording_id` currently identifies individual expiration clips. Counts of 1,000/5,000/13,417 are therefore **clip groups**, not verified original continuous recordings. Conservative source infant+birth/discharge period groups number **478/684/699**, respectively. Anonymous source IDs are grouping evidence, not an attempt to identify children.

The Enes 15,123/4,181/3,129 reservations remain unchanged. The reserved 22,433 clips map exactly to **504 source bouts**: train 327, validation 103, test 74. No parent file is missing; no parent or source infant crosses partitions. All 677 original bouts remain immutable. A separate bout manifest supports deterministic five-second window extraction and bout-level aggregation, rather than counting a bout and its children as independent observations. This preparation is not Enes training.

Hierarchical training sampling selects task/dataset → source infant (recording fallback) → parent recording → segment. Sampling/weight statistics use training rows only. Enes E1/E2/E4 cached runners include training-only infant-group CV and per-infant/bout evaluation; E3 reuses the AST Trainer with hierarchical sampling. With only four reserved validation infants, any future confidence interval will be unstable and must be described as exploratory.

## Model and adaptation implementation

AudioSet AST starts from `models/pretrained/ast`. Only the final two transformer blocks are unfrozen: **14,175,744 encoder parameters**. Physical batch 2, accumulation 8, backbone LR 5e-6, projection LR 1e-4, AdamW, CUDA AMP, clipping at 1.0, 1,024-key momentum queue, temperature 0.2, momentum 0.999. The queue supplies negatives; accumulation does not create simultaneous negatives. Same-infant negatives are excluded. Two independently augmented views use mild gain/noise and conservative windowing. Optional time shifting and spectrogram masks are implemented but were not enabled in these controlled runs. Official AST preprocessing/positional embeddings were preserved; no shorter sequence format was silently substituted.

Each next stage initializes its encoder from the preceding encoder but reinitializes projection/teacher/queue and optimizer. Saved `last.pt` contains model, optimizer, scaler, queue, processed cursor and RNG state for same-run resume. A short final accumulation is flushed; bitwise equivalence to an uninterrupted run is not claimed. OOM fallback is implemented in the stage launcher (batch 1, corresponding accumulation, new output directory), but was not needed.

The 5k pilot's training-only 24-recording check found finite losses and mean embedding standard deviation 0.8081; this justified a bounded full-pool pass as a technical stability check, not evidence of improved crying-context recognition. GPU telemetry covers the latter portion of the full stage: mean utilization **93.2%** across 22 samples. Device-wide memory includes the desktop/browser; PyTorch peak memory above isolates this process's tensor allocator.

## Fixed downstream comparison

Exactly the historical 810 training / 180 validation rows, five original reason labels, fixed balanced Logistic Regression C=1, identical classifier/scaling procedures across representations. No validation hyperparameter search, no 56-classifier rerun, no final-test predictions. Scalers fit training only. Validation is historical comparison evidence, not an independent generalization benchmark. Raw probabilities are evaluated before apparent temperature calibration.

| Representation | Accuracy | Macro F1 | Balanced accuracy | Discomfort recall | Tired recall | NLL | ECE | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| acoustic | 0.4944 | 0.3506 | 0.4445 | 0.0000 | 0.4167 | 1.5932 | 0.2422 | 0.7489 |
| original_ast | 0.7667 | 0.4919 | 0.4840 | 0.0000 | 0.0833 | 1.1600 | 0.1485 | 0.3776 |
| adapted_ast | 0.7722 | 0.5043 | 0.4855 | 0.0000 | 0.0833 | 1.1542 | 0.1478 | 0.3703 |
| original_combined | 0.7611 | 0.4646 | 0.4674 | 0.0000 | 0.0833 | 1.1696 | 0.1557 | 0.3782 |
| adapted_combined | 0.7611 | 0.4680 | 0.4674 | 0.0000 | 0.0833 | 1.1582 | 0.1536 | 0.3737 |

Adapted AST minus original AST Macro F1: **+0.0125**. This comparison alone does not establish statistically reliable improvement. Per-class metrics for all representations: [CSV](../artifacts/expanded/per_class_comparison.csv). Full counts/confusion matrices, majority baselines, recording-group metrics and raw logits are in [comparison artifacts](../artifacts/expanded/representation_comparison_v1/). The majority class is determined using training labels only.

| Representation | Discomfort 5-NN purity | Tired 5-NN purity | Source grouped-CV balanced accuracy | Recording-group Macro F1 |
| --- | --- | --- | --- | --- |
| acoustic | 0.0750 | 0.1500 | 0.8195 | 0.3670 |
| original_ast | 0.0000 | 0.0167 | 0.7903 | 0.5019 |
| adapted_ast | 0.0000 | 0.0500 | 0.7903 | 0.5145 |
| original_combined | 0.0000 | 0.0333 | 0.8010 | 0.4744 |
| adapted_combined | 0.0000 | 0.0333 | 0.8080 | 0.4731 |

Source predictability is measured only within training using grouped CV. Increased source or infant-identity predictability is not evidence of better cry-reason generalization. The within-adaptation-pool identity diagnostic uses 100 source infants, three reference recordings and one distinct query each: original 1-NN accuracy **0.1200**, adapted **0.1200**. These queries were seen during self-supervised adaptation, so this is a descriptive identity-encoding check, not independent evaluation.

## Calibration and uncertainty

| Representation | Raw NLL | Raw ECE | Raw Brier | Cal NLL | Cal ECE | Cal Brier |
| --- | --- | --- | --- | --- | --- | --- |
| acoustic | 1.5932 | 0.2422 | 0.7489 | 1.2233 | 0.0956 | 0.6472 |
| original_ast | 1.1600 | 0.1485 | 0.3776 | 0.7636 | 0.1143 | 0.3583 |
| adapted_ast | 1.1542 | 0.1478 | 0.3703 | 0.7583 | 0.1361 | 0.3548 |
| original_combined | 1.1696 | 0.1557 | 0.3782 | 0.7613 | 0.1226 | 0.3563 |
| adapted_combined | 1.1582 | 0.1536 | 0.3737 | 0.7574 | 0.1178 | 0.3543 |

Temperatures are fitted on the same historical validation partition: post-calibration metrics are **apparent**, not held-out calibration estimates. Each model folder includes reliability diagrams and coverage/accuracy CSV/plots. The research inference registry reads the saved temperature and uses a configurable default abstention threshold of 0.6. High confidence does not establish a true cause or infant health.

## Checkpoints, application and tracking

- `artifacts/domain_adaptation/cryceleb_ssl_1k_v1/encoder` and `last.pt`
- `artifacts/domain_adaptation/cryceleb_ssl_5k_v1/encoder` and `last.pt`
- `artifacts/domain_adaptation/cryceleb_ssl_full_v1/encoder` and `last.pt`
- `artifacts/expanded/representation_comparison_v1/adapted_ast/linear.npz` and `metadata.json` form the trained frozen-encoder reason classifier; metadata points to the full adapted encoder. [Downstream W&B run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/w8rxva0v).

The existing deployed model is unchanged. Research Mode has an explicit model selector with separate everyday/context/DBL/multi-task entries; untrained/blocked entries remain unavailable. Local routes: `GET /api/research/models`, `POST /api/research/predict?model_id=adapted_reason`. Trained models are cached after first explicit use. The updated CPU research server is available at `http://localhost:8002/#models`; standard launch remains `make serve` on localhost:8000. No microphone/audio persistence or external audio upload is added. Only aggregate experiment metrics go to W&B.

## Reproduction, continuation and blockers

The three adaptation stages are complete one-pass runs and need no resume. Existing output directories are protected. To repeat, copy a configuration under `configs/domain_adaptation/`, choose a **new output name**, and preserve its audited manifest checksum. The launcher enforces the aggregate 7,200-second budget. Exact same-run resume syntax is documented in that directory's README.

To repeat the fixed comparison into a fresh output directory:

```bash
.venv/bin/python scripts/compare_expanded_representations.py --encoder artifacts/domain_adaptation/cryceleb_ssl_full_v1/encoder --output artifacts/expanded/representation_comparison_v2
```

Do not repeatedly select hyperparameters against the historical validation set. Enes permission must be resolved before running the E1–E4 commands in [expanded configurations](../configs/experiments/expanded/README.md). DBL needs per-source rights and lineage clarification before supervised training or an evaluation split. Multi-task execution remains gated; see [multi-task report](MULTITASK_LEARNING_REPORT.md). Explicit compatible-label expansion is disabled; isolation is not tired, and DBL labels are not reasons.

Implemented but not yet verified by an eligible real-data run: Enes cached and partial trainers, multi-task runner, OOM retry, exact same-run resume, and future Enes/DBL task-specific inference. No Enes, DBL or multi-task metrics are fabricated. Final tests, lint, API/browser checks and source/split hashes are recorded in `artifacts/expanded/verification.json`.

## Representation geometry

Training-only cosine silhouette for class labels changed from −0.0523 to −0.0469; dataset-source silhouette changed from 0.0213 to 0.0229. Both class values remain negative: this is not evidence of well-separated reason classes. PCA fits training embeddings only; validation projections are exploratory. Geometry, PCA figures, confusion count/percentage diagrams and dataset/duration validation slices are saved in the comparison directory.

## Verification outcome

Final automated suite: **73 passed**. Scoped repository Ruff checks passed. Actual local training-audio inference agrees with offline calibrated probabilities within absolute tolerance 0.00002. Headless Chromium verified model selection, local file upload, desktop/mobile layouts, no JavaScript errors, and no horizontal overflow. Screenshots are in `design/implementation/expanded-research-models-{desktop,mobile}.png`. Microphone behavior was not retested in this change. The new selector currently controls research file inference only; existing live microphone model selection is unchanged. Final aggregate counts, timing, learning rates and memory were added to all three existing W&B adaptation runs; no raw recordings, source identifiers or checkpoints were uploaded.


## Permission-confirmed follow-up

The user subsequently confirmed Enes local research/model-training permission. The historical Enes permission blocker above is superseded for this local use. See [Enes permission training campaign](ENES_PERMISSION_TRAINING_REPORT.md) for the audited 52,387-segment training pool and actual execution status. DBL rights remain unresolved.
