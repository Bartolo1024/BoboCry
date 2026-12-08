# Discriminative embeddings investigation

Date: 2026-12-04. Enes context experiments are separate from the final five-class application. No deployment or test predictions were performed.

## BABYCRY intake and disk use

Verified official MD5, SHA256 and every ZIP CRC. The archive has 107,312 audio files from 1,000 source infants; metadata has 25 additional rows without audio. Audio stays in the immutable ZIP and is decoded on demand. Twenty spot-check recordings decoded successfully. No BABYCRY recordings were used to train these models.

The explicit contiguous acoustic field block contains 163 named columns, versus the advertised 176 descriptors. The full original metadata is preserved. Its 176-field schema must be reconciled with source documentation before claiming a complete descriptor task. Missing/nonfinite candidate values remain missing. Cross-source exact/transformed overlap screening is also pending, so training eligibility stays false. No neonatal or medical field was converted into a cry-reason label.

Source: [BABYCRY-UJM-AXA, Zenodo record 19205929](https://zenodo.org/records/19205929), CC BY 4.0. Local seed-42 infant reservations are 700 training, 150 validation and 150 test; these are new local reservations, not official source partitions. Identifiers remain local.

Removed 1.62 GiB of reproducible uv installer cache after verifying the installed environment has no symlink dependency. Preserved all raw audio, models and feature caches. Avoided an additional 81.48 GiB extracted copy.

## Enes protocol

The existing infant reservations were preserved. This bounded pilot deterministically caps each original parent at four segments: 1,272 training rows from 327 parents/16 source infants and 397 validation rows from 103 parents/four infants. The four test infants remain untouched. Labels are hungry, discomfort and isolation; isolation is not tiredness. Median segment length is 0.888 seconds: this is not a five-second continuous baby-monitor benchmark.

Frozen AST reuses the established official-feature-extractor cache. WavLM and emotion2vec use unpadded natural segments up to five seconds, with valid-frame pooling. All three are compared on the same recordings, but their required frontends differ. Recording/duplicate groups do not cross partitions; no known hash/recording equivalents overlap historical held-out rows. Cross-dataset infant identity and exhaustive transformed reuse remain unverified.

| Class | Training rows | Validation rows |
|---|---:|---:|
| hungry | 557 | 174 |
| discomfort | 406 | 91 |
| isolation | 309 | 132 |

## Frozen representation selection

Three-fold training-only CV groups by source infant, not merely by recording. Scalers fit fold training data only. WavLM final layer mean/std wins narrowly; these near-chance results are not convincing evidence of separability.

| Representation | Training CV Macro F1 | Validation linear-probe Macro F1 | k-NN Macro F1 | mAP |
|---|---:|---:|---:|---:|
| original_ast | 0.3302 | 0.3268 | 0.2919 | 0.3580 |
| wavlm_layer6_mean_std | 0.3196 | 0.2716 | 0.2740 | 0.3544 |
| wavlm_layer9_mean_std | 0.3287 | 0.2933 | 0.2878 | 0.3556 |
| wavlm_layer12_mean_std | 0.3333 | 0.3384 | 0.2876 | 0.3554 |
| emotion2vec_mean | 0.3234 | 0.3504 | 0.3341 | 0.3590 |
| emotion2vec_mean_std | 0.2961 | 0.3437 | 0.3485 | 0.3582 |

## Executed experiments

Training-majority baseline: validation accuracy 0.4383, Macro F1 0.2032, balanced accuracy 0.3333.

| Run | Macro F1 | Balanced accuracy | Parent-group F1 | Discomfort recall | NLL | ECE | Peak GPU MiB | Seconds | W&B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| enes_frozen_v1/arcface | 0.3330 | 0.3464 | 0.3396 | 0.2198 | 1.0979 | 0.0039 | 37.3 | 0.4 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/bjjq5cxf) |
| enes_frozen_v1/ce | 0.3317 | 0.3490 | 0.3192 | 0.3626 | 1.1939 | 0.1733 | 37.3 | 0.3 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/c3xh1hs3) |
| enes_frozen_v1/ce_supcon | 0.3351 | 0.3362 | 0.3210 | 0.2418 | 1.4899 | 0.2981 | 40.8 | 1.2 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/kgohf7wn) |
| enes_partial_arcface_v1 | 0.3098 | 0.3104 | 0.2554 | 0.2418 | 1.4561 | 0.2942 | 710.9 | 37.1 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/bez5d2p6) |
| enes_partial_ce_v1 | 0.3165 | 0.3345 | 0.3081 | 0.3077 | 1.1044 | 0.0506 | 710.2 | 34.6 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/su5xr39d) |
| enes_partial_supcon_v1 | 0.3240 | 0.3306 | 0.3322 | 0.1429 | 1.0954 | 0.0060 | 710.2 | 44.7 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/hzyuv7t9) |
| enes_temporal_supcon_v1 | 0.3348 | 0.3588 | 0.3310 | 0.2747 | 1.0960 | 0.0033 | 737.7 | 35.5 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/b7xi9k6m) |

Frozen heads select epochs using training-only infant CV. Partial runs use six predeclared epochs with 40 balanced optimizer updates each, physical batch 2 and three accumulation steps. The two final WavLM blocks use LR 5e-6 and the head LR 1e-4; all lower blocks are frozen and in evaluation mode. The metric queue supplies up to 256 distinct recording groups, replacing stale equivalent views. Accumulation is not counted as contrastive negatives. SupCon weight is 0.1. Mixed precision is used for CUDA training; evaluation uses FP32. Final epochs are saved without tuning on outer validation.

Temporal+SupCon adds both Conv1D aggregation and attentive statistics pooling, so this pilot does not isolate those two changes individually. Frozen-head versus partial-head schedules differ; only the partial objective ablations have matched optimization schedules. These are bounded technical pilots, not exhausted optimization or evidence of better home generalization.

## Evaluation and visualizations

Each results.json contains linear-probe and k-NN scores, class-balanced Recall@1/5/10, mAP, within/between-class cosine distances, silhouette, effective rank, per-class purity and local nearest-neighbor references. Dataset-source prediction is explicitly not applicable for this single-source Enes benchmark. Per-infant metrics stay local; four-infant bootstrap intervals are exploratory. Each group_evaluation.json adds averaged-probability parent-level metrics and coverage versus accuracy. No new calibration is claimed.

UMAP and PCA fit training data without labels and transform validation afterward. Every completed run has per-class UMAP highlights, centroid distances, distance histograms and count/row-normalized confusion matrices. Aggregate plots are uploaded to the existing W&B runs, without audio or infant identifiers. Separate layouts cannot establish quantitative separation.

## Implementation, limitations and continuation

Implemented and exercised: configurable 128/256/512 metric heads, CE/SupCon/ArcFace/triplet/Proxy Anchor, recording-aware P-K sampling, strict infant CV, masked pooling/temporal modules, small-batch supervised queue, two-block WavLM adaptation, delta-only checkpoints and epoch-boundary resume. Checkpoints store trained tensors plus the immutable base SHA256 instead of copying the entire encoder. Original five-class defaults and deployments are unchanged. The earlier five-class experiments remain documented in FIVE_CLASS_REPRESENTATION_REPORT.md.

Not executed in this iteration: M2D/EAT adapters, new adapted-AST Enes caches, BABYCRY descriptor regression or joint BABYCRY training, full-reservation long training, home-monitor evaluation, end-to-end inference deployment of Enes metric checkpoints. Do not equate the three context labels with five cry reasons. BABYCRY acoustic schema and cross-dataset leakage checks are real remaining work, not permission to fabricate targets.

Reproduction (existing outputs are protected; use a new versioned output path to retrain):

```bash
.venv/bin/python scripts/cache_enes_metric.py
.venv/bin/python scripts/run_enes_metric.py --resume
.venv/bin/python scripts/run_enes_partial_metric.py --config configs/experiments/metric_learning/enes_partial_supcon_v1.yaml
# If interrupted before completion, append --resume.
.venv/bin/python scripts/summarize_metric_experiments.py --upload
.venv/bin/ruff check src scripts tests app
.venv/bin/pytest -q
```

Validation: 107 tests passed and scoped Ruff passed. Synthetic tests cover archive reading, masking, loss gradients, queue deduplication, configurable label counts and actual small WavLM freeze/gradient behavior. One upstream attention-mask dtype deprecation warning remains in the synthetic WavLM test. No test-set metrics are included.

## Long-campaign addendum

The user subsequently authorized a 12-hour budget. A separate sequential campaign is running under `artifacts/metric_learning/campaign_12h_v1/`. Its controller records a real wall-clock deadline, child PID, current job and completion/failure list in `controller.json`. The full Enes pool contains 15,123 training and 4,181 outer-validation segments, with its test infants excluded. Original five-class downstream experiments remain separate tasks.

Each long experiment first selects an epoch using an inner group holdout drawn exclusively from training data (source infants for Enes, recording equivalents for the historical five-class task), then refits from the initial encoder on all training rows and evaluates outer validation once. The initial limits are 60 epochs, patience 8 and 5,400 seconds per fit, subject to the 12-hour global deadline. Checkpoints use validation Macro F1 only on that training-only inner partition. The controller does not deploy models or use the independent test set. Long-run results are not yet claimed.

BABYCRY source-code inspection resolved the available target schema: 163 named soundgen summary columns plus V1–V12 MFCC means, totaling **175 numeric acoustic targets**. The official page advertises 176; the neighboring `file` column is a filename and is not included as a numeric target. No target was invented. The checksum-verified official `code.zip` contains `acoustic_descriptors_1000.R`, which specifies `analyze(wav)$summary` and `colMeans(melfcc(wav))`. The versioned schema is `artifacts/metric_learning/babycry_intake_v1/descriptor_schema_v2.json`. The previous 163-column derived copy was removed only after verifying equality with the corresponding columns in the new 175-target Parquet file.

A separate low-priority, resumable in-ZIP validation job is auditing all 107,312 recordings, calculating byte/native-PCM/canonical-PCM hashes and checking historical evaluation exact overlaps. No BABYCRY audio is used for training while transformed-overlap eligibility remains unresolved.
