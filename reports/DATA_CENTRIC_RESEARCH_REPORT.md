# BoboCry: data quality and frozen representation investigation

Research date: 2026-12-03. No additional AST fine-tuning was launched. Existing checkpoints, raw sources, annotations, and the pinned split were preserved. Independent test predictions were neither generated nor used for selection.

## Findings and scope

- Audited all **345 conflicting duplicate groups**, expanded beyond the five-class discovery filter to **1036 original files**. All 345 groups are identical at native decoded PCM level, before our resampling or preprocessing. File checksums and canonical decoded hashes were recomputed.
- The initial five-class audit contained 1,028 members and 338 Donate a Cry matches. The full-inventory audit adds eight out-of-task members: seven Donate a Cry `ch` files and one Kaggle `cold_hot` file. **All 345 groups now have a Donate a Cry member.** This establishes shared lineage, not temporal ownership or correct labels.
- All 990 development rows received deterministic frozen AST, MFCC, acoustic and combined features. Completed **56 classical comparisons** with training-only grouped inner CV and one validation evaluation per predeclared combination.
- All eight discomfort validation files correspond to only **four** recording groups; twelve tired files correspond to **eight**. No verified infant identifiers exist for these development rows.
- Minority-class problems persist. The training-CV-selected comparator recognizes **0/8 discomfort and 0/12 tired** validation files. The highest *observed* validation score comes from a different comparator and is not an independent model-selection result.
- Local annotation workbench implemented and browser-tested. Review histories are separate and append-only. No original annotation was corrected automatically.

## Provenance and conflicting annotations

Primary audit: [full-inventory conflict records](../artifacts/data_centric/v1/provenance/conflict_groups_full_inventory.jsonl). Each group includes original paths, dataset source, original and normalized labels, byte and native/canonical PCM hashes, original metadata, annotation evidence, source-field conflicts, potential original corpus, and an unresolved disposition. The [five-class audit](../artifacts/data_centric/v1/provenance/conflict_groups.jsonl) is retained, along with [member table](../artifacts/data_centric/v1/provenance/conflict_members.parquet) and [expanded summary](../artifacts/data_centric/v1/provenance/full_inventory_conflict_summary.json).

**Verified:** the five-class parser outputs agree with the documented source rules for all 1,028 initial members. Conflicts already exist in the downloaded sources. They are not produced by model predictions, resampling, or majority-vote normalization. There are seven filename-versus-folder disagreements in the initial audit. The expanded audit additionally exposes seven original Donate a Cry files tagged `ch` (temperature discomfort) inside its `discomfort` folder. Donate a Cry parsing follows the filename tag; Kaggle parsing follows its category folder. Consequently source-field selection contributes to disagreement where the upstream source itself supplies inconsistent fields. Neither field is proven correct.

**Unresolved:** why the repackager assigned contradictory folders, whether a source annotation was accidental, and the true crying context. Historical intent cannot be reconstructed from audio hashes. Proposed action is provenance review with dataset owners and quarantine of conflicts, not choosing the majority label or the model prediction. Raw files and both annotation fields remain intact. The original conflict exclusion remains in force for supervised development.

[Donate a Cry's official repository](https://github.com/gveres/donateacry-corpus) documents contributor-supplied suspected reasons and app installation identifiers; an installation UUID is not a verified infant identifier. The [Kaggle collection](https://www.kaggle.com/datasets/mennaahmed23/baby-crying-sounds-dataset) is substantially repackaged Donate a Cry audio: 457 canonical PCM hashes are shared. Its downloaded metadata does not establish independent annotation provenance or a verified redistribution license. Do not treat these sources as independent validation corpora.

## Exact and near overlap

Canonical decoded overlap below counts unique shared hashes, not all pair combinations. Diagonal entries are unique hashes within each inventory. N/A means no acquired audio; it does not mean independence.

| dataset | donateacry | chillanto | kaggle_baby_cry | donateacry_features | axondata | icsd | cryceleb2023 | roboflow |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| donateacry | 1584.0000 | N/A | 457.0000 | N/A | 0.0000 | 0.0000 | 0.0000 | N/A |
| chillanto | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| kaggle_baby_cry | 457.0000 | N/A | 857.0000 | N/A | 0.0000 | 0.0000 | 0.0000 | N/A |
| donateacry_features | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| axondata | 0.0000 | N/A | 0.0000 | N/A | 18.0000 | 0.0000 | 0.0000 | N/A |
| icsd | 0.0000 | N/A | 0.0000 | N/A | 0.0000 | 4.0000 | 0.0000 | N/A |
| cryceleb2023 | 0.0000 | N/A | 0.0000 | N/A | 0.0000 | 0.0000 | 26093.0000 | N/A |
| roboflow | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

Separate [byte-exact matrix](../artifacts/data_centric/v1/provenance/exact_file_overlap.csv), [decoded matrix](../artifacts/data_centric/v1/provenance/decoded_overlap.csv), [near-match matrix](../artifacts/data_centric/v1/provenance/near_overlap_candidates.csv), and rendered heatmaps are saved in the provenance folder. Feature-only Donate a Cry CSVs and images are not audio inventories and cannot receive audio-overlap counts.

The full-recording near search confirmed **457 additional unequal-hash pairs**, all Donate a Cry↔Kaggle, with absolute waveform correlation ≥0.995 after ≤100 ms alignment at 8 kHz. These are pair counts, not 457 new unique recording identities, and must not be added directly to 457 exact hashes. Candidate retrieval uses both directions, three spectral/envelope neighbors, cosine distance ≤0.05, duration difference ≤5%, and a 10,000-pair cap (not reached). No near candidate was confirmed for other available source pairs.

Scope: 28,555 unique dataset/PCM entries were fingerprinted; one Donate a Cry CAF file failed decoding with empty/nonfinite audio and is recorded in [failures](../artifacts/data_centric/v1/provenance/near_decode_failures.json). It is outside development. Full-recording matching can miss cropped, subsequence, or heavily transformed reuse; zero detected overlap is not proof of independence.

## Splitting integrity

Pinned split SHA256: `8e708e07571eebb3439a54613cd8e7199130dce2aeef81637937db9d5003924e`. It remains unchanged. Model work uses train 810 / validation 180 only; the 181-row test partition remains unevaluated. Hash/recording duplication audits may inspect test-associated source metadata/audio solely to prevent leakage, without prediction or hyperparameter decisions.

No shared sample IDs, exact PCM groups, or connected recording groups cross development partitions. Of 457 near pairs, 112 have both equivalent PCM groups represented in the pinned split: **0 cross partitions**, and **0 cross training inner-CV folds**. See [integrity summary](../artifacts/data_centric/v1/provenance/integrity_summary.json) and [all near-pair partition assignments](../artifacts/data_centric/v1/provenance/near_partition_groups.json).

Strict infant mode excludes all 990 development rows, leaving zero eligible rows and zero verified infants. Relaxed recording-group mode retains 990 rows but cannot establish infant independence. The app excludes pinned test recordings plus known exact, recording-level, and detected near equivalents. Existing raw copies within a partition are retained to preserve the controlled comparison; they inflate row counts relative to independent recordings. A future deduplicated benchmark must use a separately versioned protocol.

| partition | normalized_label | samples | recording_groups | decoded_groups | verified_infants |
| --- | --- | --- | --- | --- | --- |
| train | belly_pain | 47 | 45 | 46 | 0 |
| train | burping | 31 | 29 | 30 | 0 |
| train | discomfort | 43 | 29 | 36 | 0 |
| train | hungry | 634 | 520 | 577 | 0 |
| train | tired | 55 | 39 | 47 | 0 |
| validation | belly_pain | 12 | 12 | 12 | 0 |
| validation | burping | 8 | 8 | 8 | 0 |
| validation | discomfort | 8 | 4 | 6 | 0 |
| validation | hungry | 140 | 110 | 125 | 0 |
| validation | tired | 12 | 8 | 10 | 0 |

Original source distribution:

| partition | normalized_label | dataset_name | samples |
| --- | --- | --- | --- |
| train | belly_pain | donateacry | 17 |
| train | belly_pain | kaggle_baby_cry | 30 |
| train | burping | donateacry | 15 |
| train | burping | kaggle_baby_cry | 16 |
| train | discomfort | donateacry | 36 |
| train | discomfort | kaggle_baby_cry | 7 |
| train | hungry | donateacry | 577 |
| train | hungry | kaggle_baby_cry | 57 |
| train | tired | donateacry | 47 |
| train | tired | kaggle_baby_cry | 8 |
| validation | belly_pain | donateacry | 7 |
| validation | belly_pain | kaggle_baby_cry | 5 |
| validation | burping | donateacry | 1 |
| validation | burping | kaggle_baby_cry | 7 |
| validation | discomfort | donateacry | 6 |
| validation | discomfort | kaggle_baby_cry | 2 |
| validation | hungry | donateacry | 125 |
| validation | hungry | kaggle_baby_cry | 15 |
| validation | tired | donateacry | 10 |
| validation | tired | kaggle_baby_cry | 2 |

## Frozen feature extraction and reuse

[Encoder implementation](../src/infant_cry/research/features.py) and [general CLI](../scripts/extract_frozen_embeddings.py) cache content-addressed NumPy vectors. The namespace includes model file hashes/revision, preprocessing configuration and source hashes, encoder source hash, library versions, and source-file SHA256. Source bytes are checked before using a cache hit. Metadata retains labels, datasets, sample IDs, recording/duplicate groups and pinned partition. Configurations or model versions cannot silently reuse the same namespace.

- **AST:** original AudioSet pretrained backbone, revision `f826b80d28226b62986cc218e5cec390b1096902`, eval mode, all parameters frozen, official feature extractor, mono 16 kHz, deterministic five-second windows and mean window embeddings, 768 dimensions. No cry-task fine-tuned encoder is substituted.
- **MFCC:** 48 whole-recording statistics from the existing versioned SciPy implementation (20 MFCC means/stds plus centroid, bandwidth, ZCR and RMS means/stds).
- **Acoustic:** MFCC plus eight autocorrelation-pitch/harmonicity/level descriptors, 56 dimensions. F0 is an exploratory 80–1500 Hz proxy, not a validated infant pitch measurement. Zero F0 with zero voiced fraction means no accepted voiced frames, not a physiological claim.
- **Combined:** frozen AST + acoustic descriptors, 824 dimensions.
- **Wav2Vec2:** implemented optional frozen adapter; local tiny-model deterministic technical test passed. A full pretrained Wav2Vec2 benchmark was not run. Its window pooling includes padded frames; compare preprocessing explicitly before future use.
- **BEATs:** deferred. The [official Microsoft code and weight share](https://github.com/microsoft/unilm/tree/master/beats) were investigated; the public share landing page loaded, but direct weight acquisition returned HTTP 401. No restrictions were bypassed, unofficial weights substituted, or unverified embeddings reported. An authenticated authorized download and reviewed adapter remain required.

Artifacts: [feature metadata](../artifacts/data_centric/v1/features/metadata.parquet), arrays, [cache specifications](../artifacts/data_centric/v1/features/cache_report.json), and [cache verification](../artifacts/data_centric/v1/cache_verification.json). Initial extraction reused 93 duplicate-byte entries per encoder. A separate actual-recording check obtained five cache hits for both AST/MFCC and exactly zero difference between freshly extracted and cached vectors for the checked recording. This is a deterministic check on that recording, not an exhaustive cross-device equivalence claim.

## Classical benchmark protocol and results

Predeclared 4 representations × 7 classifiers × weighted/unweighted = 56 combinations. Three-fold StratifiedGroupKFold on training rows only; groups connect recording IDs and decoded duplicates. Two candidate hyperparameters per model; choose mean inner-CV Macro F1. Scaler and optional PCA (64 components when input dimension >64) fit within each training fold, then refit only on all training data for final validation. Weighted variants use inverse-frequency training-fold sample weights; kNN uses training-fold-only replacement oversampling. MLP early stopping is disabled to avoid an ungrouped internal validation split. No augmentation or test optimization is performed.

[Protocol](../artifacts/data_centric/v1/benchmark/protocol.json), [all comparisons](../artifacts/data_centric/v1/benchmark/comparison.csv), [all 280 per-class reports](../artifacts/data_centric/v1/benchmark/per_class_metrics.csv), per-trial JSON with inner scores/warning counts, and prediction arrays are saved locally. Timing reports CV search and final fit separately. Prediction latency excludes audio extraction and transformation; these are cached-feature CPU classifier timings, not application end-to-end latency. Some fits emitted warnings; counts are retained but individual messages were not persisted, so their causes require inspection before future use. No grid was expanded in response to validation scores.

**Selection by training CV:** balanced acoustic RBF SVM, C=10, inner-CV Macro F1 **0.5526**. Validation Macro F1 **0.4959**, balanced accuracy **0.4745**. This fails both minority classes:

| class | precision | recall | f1-score | support |
| --- | --- | --- | --- | --- |
| hungry | 0.8477 | 0.9143 | 0.8797 | 140.0000 |
| belly_pain | 0.7778 | 0.5833 | 0.6667 | 12.0000 |
| burping | 1.0000 | 0.8750 | 0.9333 | 8.0000 |
| discomfort | 0.0000 | 0.0000 | 0.0000 | 8.0000 |
| tired | 0.0000 | 0.0000 | 0.0000 | 12.0000 |

**Descriptive highest validation observation (not a validated winner):** balanced combined-feature Random Forest, depth 5, inner-CV F1 0.5099, validation F1 **0.5710**, balanced accuracy 0.5338. Its 3/8 correct discomfort files are all versions of **one recording group**, while 2/12 tired files are two groups. This does not establish a general solution. Selecting this configuration because it tops 56 validation comparisons would introduce selection bias.

| class | precision | recall | f1-score | support |
| --- | --- | --- | --- | --- |
| hungry | 0.8417 | 0.8357 | 0.8387 | 140.0000 |
| belly_pain | 0.6250 | 0.4167 | 0.5000 | 12.0000 |
| burping | 1.0000 | 0.8750 | 0.9333 | 8.0000 |
| discomfort | 0.6000 | 0.3750 | 0.4615 | 8.0000 |
| tired | 0.0952 | 0.1667 | 0.1212 | 12.0000 |

All predeclared comparisons (balanced = training weighting/oversampling as specified):

| features | classifier | balanced | inner_cv_macro_f1 | macro_f1 | balanced_accuracy | selection_seconds | fit_seconds | inference_ms_per_recording |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mfcc | logistic | False | 0.4591 | 0.4833 | 0.4526 | 0.0295 | 0.0038 | 0.0003 |
| mfcc | logistic | True | 0.3575 | 0.3024 | 0.3650 | 0.0425 | 0.0081 | 0.0003 |
| mfcc | linear_svm | False | 0.4634 | 0.4716 | 0.4526 | 0.0397 | 0.0086 | 0.0003 |
| mfcc | linear_svm | True | 0.3408 | 0.2884 | 0.3745 | 0.0477 | 0.0119 | 0.0003 |
| mfcc | rbf_svm | False | 0.5463 | 0.5038 | 0.4802 | 0.0483 | 0.0104 | 0.0147 |
| mfcc | rbf_svm | True | 0.5407 | 0.4900 | 0.4760 | 0.0615 | 0.0106 | 0.0167 |
| mfcc | random_forest | False | 0.4462 | 0.4861 | 0.4583 | 0.5482 | 0.1196 | 0.0597 |
| mfcc | random_forest | True | 0.5278 | 0.4814 | 0.4693 | 0.4884 | 0.0792 | 0.0597 |
| mfcc | xgboost | False | 0.4705 | 0.4735 | 0.4555 | 1.7245 | 0.3591 | 0.0024 |
| mfcc | xgboost | True | 0.4566 | 0.4415 | 0.4626 | 0.9946 | 0.1402 | 0.0017 |
| mfcc | knn | False | 0.4749 | 0.5176 | 0.4817 | 0.3813 | 0.0002 | 0.0021 |
| mfcc | knn | True | 0.4200 | 0.3881 | 0.4383 | 0.0140 | 0.0004 | 0.0050 |
| mfcc | small_mlp | False | 0.4854 | 0.4709 | 0.4526 | 0.4548 | 0.1163 | 0.0004 |
| mfcc | small_mlp | True | 0.4122 | 0.3508 | 0.4240 | 0.4971 | 0.1304 | 0.0005 |
| acoustic | logistic | False | 0.4693 | 0.4651 | 0.4469 | 0.0296 | 0.0075 | 0.0003 |
| acoustic | logistic | True | 0.3665 | 0.3506 | 0.4445 | 0.0348 | 0.0090 | 0.0003 |
| acoustic | linear_svm | False | 0.4832 | 0.4833 | 0.4526 | 0.0485 | 0.0097 | 0.0003 |
| acoustic | linear_svm | True | 0.3741 | 0.3043 | 0.3983 | 0.0593 | 0.0165 | 0.0003 |
| acoustic | rbf_svm | False | 0.5509 | 0.5022 | 0.4760 | 0.0578 | 0.0124 | 0.0190 |
| acoustic | rbf_svm | True | 0.5526 | 0.4959 | 0.4745 | 0.0710 | 0.0123 | 0.0203 |
| acoustic | random_forest | False | 0.4742 | 0.4802 | 0.4583 | 0.6088 | 0.1395 | 0.0597 |
| acoustic | random_forest | True | 0.4979 | 0.4766 | 0.4512 | 0.4854 | 0.0891 | 0.0597 |
| acoustic | xgboost | False | 0.4941 | 0.4788 | 0.4555 | 1.5983 | 0.4145 | 0.0024 |
| acoustic | xgboost | True | 0.4821 | 0.4794 | 0.4688 | 1.1249 | 0.3590 | 0.0025 |
| acoustic | knn | False | 0.4631 | 0.4994 | 0.4636 | 0.0100 | 0.0002 | 0.0022 |
| acoustic | knn | True | 0.4025 | 0.4177 | 0.4840 | 0.0136 | 0.0004 | 0.0052 |
| acoustic | small_mlp | False | 0.5224 | 0.4811 | 0.4483 | 0.4514 | 0.1167 | 0.0004 |
| acoustic | small_mlp | True | 0.4259 | 0.4318 | 0.4521 | 0.5029 | 0.1312 | 0.0004 |
| ast | logistic | False | 0.5057 | 0.4818 | 0.4621 | 0.1075 | 0.0123 | 0.0003 |
| ast | logistic | True | 0.3906 | 0.3662 | 0.5210 | 0.1001 | 0.0178 | 0.0003 |
| ast | linear_svm | False | 0.5150 | 0.4907 | 0.4650 | 0.0972 | 0.0113 | 0.0003 |
| ast | linear_svm | True | 0.3546 | 0.3478 | 0.5095 | 0.1454 | 0.0157 | 0.0003 |
| ast | rbf_svm | False | 0.5251 | 0.5081 | 0.4874 | 0.0544 | 0.0111 | 0.0172 |
| ast | rbf_svm | True | 0.5155 | 0.5330 | 0.5026 | 0.0643 | 0.0113 | 0.0180 |
| ast | random_forest | False | 0.4237 | 0.4679 | 0.4417 | 0.6473 | 0.1804 | 0.0596 |
| ast | random_forest | True | 0.5279 | 0.4776 | 0.4560 | 0.4869 | 0.0800 | 0.0598 |
| ast | xgboost | False | 0.4448 | 0.4679 | 0.4417 | 1.8877 | 0.2160 | 0.0017 |
| ast | xgboost | True | 0.4992 | 0.4831 | 0.4621 | 1.3085 | 0.4373 | 0.0025 |
| ast | knn | False | 0.4747 | 0.4571 | 0.4412 | 0.0103 | 0.0002 | 0.0022 |
| ast | knn | True | 0.4188 | 0.3339 | 0.3974 | 0.0139 | 0.0004 | 0.0057 |
| ast | small_mlp | False | 0.4851 | 0.4913 | 0.4650 | 0.4667 | 0.1201 | 0.0004 |
| ast | small_mlp | True | 0.4610 | 0.3918 | 0.4431 | 0.5176 | 0.1349 | 0.0004 |
| combined | logistic | False | 0.5043 | 0.4796 | 0.4621 | 0.1113 | 0.0117 | 0.0003 |
| combined | logistic | True | 0.3901 | 0.3302 | 0.4543 | 0.1073 | 0.0314 | 0.0003 |
| combined | linear_svm | False | 0.5132 | 0.4915 | 0.4679 | 0.0971 | 0.0110 | 0.0003 |
| combined | linear_svm | True | 0.3612 | 0.3535 | 0.4917 | 0.1848 | 0.0162 | 0.0003 |
| combined | rbf_svm | False | 0.5251 | 0.5354 | 0.5040 | 0.0534 | 0.0103 | 0.0173 |
| combined | rbf_svm | True | 0.5223 | 0.5354 | 0.5040 | 0.0619 | 0.0102 | 0.0160 |
| combined | random_forest | False | 0.4393 | 0.4672 | 0.4402 | 0.6484 | 0.1794 | 0.0601 |
| combined | random_forest | True | 0.5099 | 0.5710 | 0.5338 | 0.5000 | 0.0795 | 0.0602 |
| combined | xgboost | False | 0.4402 | 0.5673 | 0.5083 | 1.8910 | 0.5001 | 0.0027 |
| combined | xgboost | True | 0.5136 | 0.4694 | 0.4483 | 1.3283 | 0.4334 | 0.0025 |
| combined | knn | False | 0.4869 | 0.4718 | 0.4550 | 0.0103 | 0.0002 | 0.0023 |
| combined | knn | True | 0.4333 | 0.3419 | 0.3974 | 0.0143 | 0.0004 | 0.0055 |
| combined | small_mlp | False | 0.4734 | 0.5515 | 0.5093 | 0.4701 | 0.1212 | 0.0004 |
| combined | small_mlp | True | 0.4489 | 0.5112 | 0.5517 | 0.5168 | 0.1309 | 0.0004 |

## Acoustic representation analysis

| features | class silhouette | source silhouette | reason CV balanced accuracy | source CV balanced accuracy | reason above-chance score | source above-chance score |
| --- | --- | --- | --- | --- | --- | --- |
| mfcc | -0.0488 | 0.0461 | 0.4105 | 0.8108 | 0.2632 | 0.6216 |
| acoustic | -0.0516 | 0.0409 | 0.4237 | 0.8155 | 0.2796 | 0.6310 |
| ast | -0.0523 | 0.0213 | 0.4385 | 0.7545 | 0.2981 | 0.5090 |
| combined | -0.0500 | 0.0227 | 0.4513 | 0.7651 | 0.3141 | 0.5303 |

Reason/source chance balanced accuracies are 0.2/0.5. Above-chance score is `(balanced_accuracy − chance)/(1 − chance)`; raw two-class and five-class accuracies should not be equated. Frozen AST source score 0.509 exceeds reason score 0.298 under the same grouped training folds and fixed balanced linear probe. A label-only source probe already achieves balanced accuracy **0.6754**, versus AST **0.7545**; therefore label/source composition explains part of source predictability. These results suggest dataset effects, not a causal demonstration that source dominates all cry information.

Frozen AST class silhouette is **−0.0523** and source silhouette **0.0213** (training-standardized cosine geometry). Silhouette depends on scaling, imbalance and distribution shape; it is not a proof that no useful classifier exists. Mean five-neighbor label purity for validation discomfort is **0.0000**, tired **0.0167**, hungry **0.7986**. Neighbors are always training recordings, excluding the same connected recording/PCM component for training queries.

[PCA and UMAP plots](../artifacts/data_centric/v1/representations/) are colored separately by cry reason, source dataset, duration, and recording-condition metadata. PCA/UMAP fit training features only; validation points are transformed afterward. Recording conditions are unavailable in this development manifest, so that panel explicitly displays unavailable. No infant-colored plot is fabricated. Class centroid cosine matrices, sampled within/between-class distance CSVs/histograms excluding same recording groups, group-aware nearest-neighbor records, source-association controls and audio-level summaries are preserved. Visual clusters are exploratory, not proof of separability.

## Twenty minority validation recordings

[Per-recording dossier](../artifacts/data_centric/v1/minority/records.json) includes all eight discomfort and twelve tired rows, original source metadata and labels, waveform/spectrogram PNG, pitch/harmonic/RMS/MFCC/spectral statistics, five nearest training recordings and distances, plus raw logits, raw probabilities and calibrated probabilities from all six controlled AST best checkpoints. Saved validation logits were matched against each run's exact sample ordering and label vector; no inference was run on test. Temperature calibration was fitted/evaluated on the same validation partition and is reported as apparent calibration.

[Six-model confusion summary](../artifacts/data_centric/v1/minority/confusion_summary.csv): every controlled model sends all eight discomfort files and eleven of twelve tired files to hungry. Four-group/eight-group support and weak source provenance prevent broad inference about these categories. Some recordings are extremely quiet: one discomfort file has RMS about 0.000095 (−80.5 dBFS), another 0.00272; low-level tired recordings also occur. These measured conditions warrant listening and acquisition review, not automatic exclusion or relabeling. Waveform display may autoscale for visibility, with the factor shown; audio and model inputs are not amplified by the workbench.

## Independent evaluation and annotation strategy

| Source | Identity evidence | Compatible everyday reason labels | Independence / acquisition |
| --- | --- | --- | --- |
| Donate a Cry | Installation UUID, not verified infant | Five selected weak contributor labels; additional tags preserved | Original/reencoded variants; source-field discrepancies. ODbL/DbCL terms. |
| Kaggle baby crying | No verified infant IDs | Folder labels, weak/unclear provenance | 457 shared PCM hashes with Donate a Cry; substantial repackaging. License/provenance clarification needed. |
| CryCeleb2023 | Source-provided anonymous baby_id, birth/discharge and partitions | No everyday reason labels | 26,093 local segments; metadata has 946 ID strings (train 586/dev 40/test 320), but card reports 786 infants. Request clarification before interpreting unique-infant counts; preserve source grouping conservatively. Access gate and CC-BY-NC-ND terms. |
| AxonData public snapshot | No verified infant IDs locally | No cry-reason labels | 18 local audio examples, not the commercial full collection. No detected cross-source overlap under this audit. Obtain contextual/identity metadata and full access terms from owner. |
| ICSD | No verified infant identity in four downloaded demo clips | Event detection, not verified reason categories | Full collection remains access-restricted. Owner permission/access terms apply; no redistribution assumption. |
| Baby Chillanto | Not acquired; identity structure unverified | Clinical research labels must remain separate; everyday compatibility unverified | Request institutional permission and documentation from original owners. No independent benchmark can be asserted without authorized data. |
| Donate a Cry features | Derived-feature lineage suspected; no identity proof | CSV labels only | Do not treat as independent from original corpus or mix rows into a separate test source. |

Primary references: [CryCeleb card](https://huggingface.co/datasets/Ubenwa/CryCeleb2023), [ICSD official dataset](https://huggingface.co/datasets/QingyuLiu1/ICSD), [AxonData source](https://huggingface.co/datasets/AxonData/infant-cry-detection-dataset), [INAOE research group](https://ccc.inaoep.mx/~kargaxxi/). Local metadata discrepancies are detailed in [identity audit](../artifacts/data_centric/v1/provenance/identity_audit.json).

No acquired dataset provides both verified infant identity and genuinely independent, compatible everyday-reason annotations. Therefore no dataset-holdout experiment is presented as independent generalization. CryCeleb is potentially useful for identity-aware representation research, not a reason-label test set.

Recommended next data work: ask owners for annotation lineage and pseudonymous identity continuity; review all conflicting groups with access to recording context; distinguish uncertain acoustic labels from caregiver-observed circumstances. For new collection, require appropriate caregiver consent, pseudonymous infant IDs, access-controlled storage, deletion/withdrawal procedures, and contemporaneous contextual annotations. Predefine unknown/ambiguous states and collect different conditions per infant so devices/environments do not proxy labels. Reserve unseen infants/sites before model selection. Audio-only reviewers cannot confirm hunger, discomfort, tiredness or medical conditions from sound alone.

## Local Dataset Explorer and verification

Run `.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`, then open `http://localhost:8000/#datasets`. Stop/restart an older server to load the updated routes. The final default server is not exposed publicly. Optional `CRY_REVIEW_DB`, `CRY_RESEARCH_MANIFEST` and `CRY_DATA_ROOT` configure local paths.

Endpoints: `GET /api/explorer/samples`, `/sample/{sample_id}`, `/audio/{sample_id}`, `/visualization/{sample_id}`; `POST /api/explorer/review/{sample_id}`. Features include dataset/label/status/conflict filters, pagination, sample-ID lookup, manual playback, waveform/spectrogram, immutable source metadata, duplicate variants, nearest training audio, six-model minority probabilities and versioned notes/history. Statuses: unreviewed, reviewed, ambiguous, poor_audio_quality, conflicting_annotation, needs_independent_verification, excluded. Review status does **not** silently change the pinned split or training labels.

Reviews use append-only SQLite events and separate per-revision JSON manifests in `data/annotations/`; concurrent stale edits return 409. Audio routes accept catalog IDs, enforce the dataset root and local/same-origin access, and never accept arbitrary file paths. No recordings are sent to external services. QA review entries were written only to a temporary database, not the actual annotation manifest.

Automated tests cover cache reuse/content-change detection, preprocessing fingerprints, train-only scaling, Wav2Vec2 adapter eval/freeze/determinism, append-only history/concurrent edits, filters, audio/visualization, path/origin restrictions, and hiding test equivalents, alongside the existing training/inference suite. Exact final test/lint outcomes are in [verification](../artifacts/data_centric/v1/verification.json).

Chromium checks cover filtering/pagination, known-sample lookup, playback/pause, plots, neighbors, model probabilities, conflicting provenance, temporary review history, and mobile overflow. No browser JS errors were observed. [Desktop screenshot](../design/implementation/dataset-explorer-desktop.png), [mobile screenshot](../design/implementation/dataset-explorer-mobile.png). Human listening quality and substantive annotation review remain manual.

## Execution status and remaining limits

**Executed:** full 345-group provenance expansion, available-source exact/near scan, 990-row frozen extraction/cache verification, 56 classical comparisons, representation analyses, 20-case six-model dossiers, browser/API tests. **Preserved:** raw data, six controlled experiments/checkpoints, pinned partitions and original labels. **Implemented but not benchmarked:** full-size Wav2Vec2 adapter. **Blocked/deferred:** authorized BEATs weights/adapter, missing/restricted datasets, verified infant identity for reason data, independent reason evaluation, human contextual annotation review.

Do not resume expensive fine-tuning on the premise that a different optimizer will resolve annotation ambiguity. First obtain provenance clarification, use the local review workflow, and define a separate deduplicated, infant-aware collection/evaluation protocol. The highest validation score in this report is descriptive and is not a deployment recommendation.
