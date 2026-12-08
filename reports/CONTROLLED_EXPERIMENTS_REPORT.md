# Controlled AST experiments and minority-class research

## Execution and interpretation

Six existing controlled configurations were executed sequentially on the RTX 3060 (12 GB). Each had a 300-second training budget, 420-second hard process limit, 20-epoch ceiling and validation-Macro-F1 early stopping. The suite had a 42-minute cap. Setup, validation, calibration, checkpoint writing and W&B finalization add wall time beyond the training budget. An incomplete budget-ending epoch is discarded; the best completed-epoch checkpoint is evaluated. Actual durations and completed epochs appear below. This is an equal-time development pass, not an equal-optimizer-step or convergence comparison.

The original configs were reused with only the common budget override and explicit test-disable override. All runs used the identical SHA-256-pinned split, seed 42, pretrained AST revision, head architecture, batch size 2, gradient accumulation 4, two data-loader workers, and deterministic sliding-window validation. Loss/calibration reporting is identical across the six new runs. Original epoch-4 results are a historical reference, not a fully paired control: the original loader/crop RNG sequence and loss reporting differed. Use the new partial-control run for controlled comparisons.

Independent test evaluation stayed disabled. No original checkpoints or results were overwritten. Best-model updates within each new run are normal checkpoint selection. Outputs include config, training history, validation logits, weights, calibration metadata and W&B run URL.

## Experiment comparison (validation only)

| Experiment | Best/completed epoch | Macro F1 | Balanced accuracy | Discomfort recall | Tired recall | Raw NLL | Calibrated NLL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| controlled_ast_02_partial_control | 4/6 | 0.5398 | 0.5026 | 0.000 | 0.083 | 0.7485 | 0.6237 |
| controlled_ast_04_weighted_ce | 4/6 | 0.5390 | 0.5012 | 0.000 | 0.083 | 0.6975 | 0.6330 |
| controlled_ast_01_frozen | 4/7 | 0.5302 | 0.4888 | 0.000 | 0.083 | 0.6750 | 0.5975 |
| controlled_ast_03_reduced_lr | 4/6 | 0.5282 | 0.4888 | 0.000 | 0.083 | 0.6486 | 0.6160 |
| controlled_ast_05_label_smoothing | 4/5 | 0.5251 | 0.4860 | 0.000 | 0.083 | 0.6307 | 0.6302 |
| controlled_ast_06_audio_augmentation | 5/6 | 0.5205 | 0.4874 | 0.000 | 0.083 | 0.9594 | 0.6616 |

All rows use AST and the random stratified grouping strategy (recording/duplicate groups indivisible). Initial learning rates are shown below; actual schedules are saved per epoch. Memory is peak PyTorch allocation, excluding desktop/driver memory.

| Experiment | Transfer | Trainable parameters | Backbone/head LR | Balancing | Peak MiB | Duration sec | Budget reached |
| --- | --- | --- | --- | --- | --- | --- | --- |
| controlled_ast_02_partial_control | partial_finetune | 14375429 | 1e-05/0.001 | none | 996.0 | 342.3 | True |
| controlled_ast_04_weighted_ce | partial_finetune | 14375429 | 1e-05/0.001 | weighted_loss | 996.0 | 355.8 | True |
| controlled_ast_01_frozen | frozen_backbone | 199685 | 1e-05/0.001 | none | 830.3 | 361.2 | True |
| controlled_ast_03_reduced_lr | partial_finetune | 14375429 | 3e-06/0.0003 | none | 996.0 | 335.8 | True |
| controlled_ast_05_label_smoothing | partial_finetune | 14375429 | 1e-05/0.001 | none | 996.0 | 325.1 | True |
| controlled_ast_06_audio_augmentation | partial_finetune | 14375429 | 1e-05/0.001 | none | 996.0 | 343.0 | True |

[Complete comparison CSV](../artifacts/research/comparison_20261203/comparison.csv) includes per-class precision/recall/F1/support, seeds, split checksums, Brier scores and URLs.

## Calibration and abstention

| Experiment | Temperature | ECE before/after | Brier before/after | Incorrect ≥90% before/after |
| --- | --- | --- | --- | --- |
| controlled_ast_02_partial_control | 1.674 | 0.1020/0.0564 | 0.2936/0.2873 | 15/5 |
| controlled_ast_04_weighted_ce | 1.466 | 0.1037/0.0584 | 0.2942/0.2927 | 14/2 |
| controlled_ast_01_frozen | 1.485 | 0.1062/0.0715 | 0.2860/0.2776 | 20/2 |
| controlled_ast_03_reduced_lr | 1.295 | 0.0719/0.0575 | 0.2824/0.2804 | 14/1 |
| controlled_ast_05_label_smoothing | 0.970 | 0.0270/0.0462 | 0.2940/0.2937 | 4/5 |
| controlled_ast_06_audio_augmentation | 2.130 | 0.1376/0.0806 | 0.2962/0.2864 | 19/6 |

Scalar temperature is fitted by minimizing unweighted validation NLL (bounded to 0.1–10). The same validation set is used to report the before/after calibration metrics: these are **apparent calibration estimates**, not independent performance. Temperature preserves argmax labels and therefore F1/recall. ECE uses ten equal-width top-confidence bins; Brier sums squared errors across classes. Each new `best_model/metadata.json` stores temperature and calibrated status; the FastAPI engine divides logits by that temperature before softmax. A test verifies this behavior and configurable abstention.

The historical baseline was separately copied and calibrated at `artifacts/research/baseline_calibrated_20261203/model/`. Temperature 1.7247 changed NLL 0.7556 → 0.6178, ECE 0.1181 → 0.0714, Brier 0.2969 → 0.2875 and incorrect ≥90%-confidence predictions 19 → 2. The original model was unchanged.

Each run contains `reliability.png`, `calibration.json`, `coverage_accuracy.png` and `coverage_accuracy.csv`. Coverage is the fraction accepted above a threshold, and selective accuracy is measured only among accepted predictions. Class-specific coverage is included so higher overall accuracy cannot conceal abstaining on most minority recordings. Thresholds from 0 to 1 in steps of .05 are exploratory validation settings; no test threshold tuning occurred. The app setting `reason_confidence_threshold` remains configurable; no threshold or candidate was automatically deployed.

### controlled_ast_02_partial_control

![Reliability](../artifacts/experiments/controlled_ast_02_partial_control/split/reliability.png)

![Coverage](../artifacts/experiments/controlled_ast_02_partial_control/split/coverage_accuracy.png)

| Threshold | Coverage | Accepted accuracy | Discomfort coverage | Tired coverage |
| --- | --- | --- | --- | --- |
| 0.50 | 0.939 | 0.852 | 0.625 | 1.000 |
| 0.60 | 0.894 | 0.870 | 0.500 | 1.000 |
| 0.70 | 0.811 | 0.877 | 0.500 | 0.833 |
| 0.80 | 0.678 | 0.877 | 0.375 | 0.750 |
| 0.90 | 0.328 | 0.915 | 0.000 | 0.333 |
### controlled_ast_04_weighted_ce

![Reliability](../artifacts/experiments/controlled_ast_04_weighted_ce/split/reliability.png)

![Coverage](../artifacts/experiments/controlled_ast_04_weighted_ce/split/coverage_accuracy.png)

| Threshold | Coverage | Accepted accuracy | Discomfort coverage | Tired coverage |
| --- | --- | --- | --- | --- |
| 0.50 | 0.939 | 0.852 | 0.625 | 0.917 |
| 0.60 | 0.878 | 0.861 | 0.500 | 0.917 |
| 0.70 | 0.778 | 0.871 | 0.500 | 0.833 |
| 0.80 | 0.650 | 0.880 | 0.375 | 0.667 |
| 0.90 | 0.228 | 0.951 | 0.000 | 0.083 |
### controlled_ast_01_frozen

![Reliability](../artifacts/experiments/controlled_ast_01_frozen/split/reliability.png)

![Coverage](../artifacts/experiments/controlled_ast_01_frozen/split/coverage_accuracy.png)

| Threshold | Coverage | Accepted accuracy | Discomfort coverage | Tired coverage |
| --- | --- | --- | --- | --- |
| 0.50 | 0.967 | 0.851 | 1.000 | 0.917 |
| 0.60 | 0.939 | 0.852 | 1.000 | 0.917 |
| 0.70 | 0.872 | 0.873 | 0.500 | 0.917 |
| 0.80 | 0.728 | 0.870 | 0.500 | 0.833 |
| 0.90 | 0.300 | 0.963 | 0.000 | 0.083 |
### controlled_ast_03_reduced_lr

![Reliability](../artifacts/experiments/controlled_ast_03_reduced_lr/split/reliability.png)

![Coverage](../artifacts/experiments/controlled_ast_03_reduced_lr/split/coverage_accuracy.png)

| Threshold | Coverage | Accepted accuracy | Discomfort coverage | Tired coverage |
| --- | --- | --- | --- | --- |
| 0.50 | 0.978 | 0.847 | 1.000 | 1.000 |
| 0.60 | 0.939 | 0.846 | 0.875 | 0.917 |
| 0.70 | 0.833 | 0.860 | 0.500 | 0.917 |
| 0.80 | 0.711 | 0.875 | 0.375 | 0.833 |
| 0.90 | 0.256 | 0.978 | 0.000 | 0.083 |
### controlled_ast_05_label_smoothing

![Reliability](../artifacts/experiments/controlled_ast_05_label_smoothing/split/reliability.png)

![Coverage](../artifacts/experiments/controlled_ast_05_label_smoothing/split/coverage_accuracy.png)

| Threshold | Coverage | Accepted accuracy | Discomfort coverage | Tired coverage |
| --- | --- | --- | --- | --- |
| 0.50 | 0.944 | 0.847 | 1.000 | 0.917 |
| 0.60 | 0.900 | 0.858 | 0.625 | 0.917 |
| 0.70 | 0.878 | 0.854 | 0.625 | 0.917 |
| 0.80 | 0.711 | 0.891 | 0.375 | 0.667 |
| 0.90 | 0.294 | 0.906 | 0.000 | 0.333 |
### controlled_ast_06_audio_augmentation

![Reliability](../artifacts/experiments/controlled_ast_06_audio_augmentation/split/reliability.png)

![Coverage](../artifacts/experiments/controlled_ast_06_audio_augmentation/split/coverage_accuracy.png)

| Threshold | Coverage | Accepted accuracy | Discomfort coverage | Tired coverage |
| --- | --- | --- | --- | --- |
| 0.50 | 0.944 | 0.847 | 1.000 | 0.833 |
| 0.60 | 0.889 | 0.863 | 0.875 | 0.750 |
| 0.70 | 0.800 | 0.896 | 0.500 | 0.667 |
| 0.80 | 0.667 | 0.892 | 0.375 | 0.667 |
| 0.90 | 0.300 | 0.889 | 0.000 | 0.500 |

## Minority data and provenance

| Partition | Class | Rows | Unique PCM groups | Verified infants | Unknown infant rows |
| --- | --- | --- | --- | --- | --- |
| train | belly_pain | 47 | 46 | 0 | 47 |
| train | burping | 31 | 30 | 0 | 31 |
| train | discomfort | 43 | 36 | 0 | 43 |
| train | hungry | 634 | 577 | 0 | 634 |
| train | tired | 55 | 47 | 0 | 55 |
| validation | belly_pain | 12 | 12 | 0 | 12 |
| validation | burping | 8 | 8 | 0 | 8 |
| validation | discomfort | 8 | 6 | 0 | 8 |
| validation | hungry | 140 | 125 | 0 | 140 |
| validation | tired | 12 | 10 | 0 | 12 |

Original source distribution within the selected development data:

| Partition | Class | Dataset | Rows |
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

No verified infant identifiers exist for these reason samples. Unknown does not mean unique; infant independence cannot be established. Validation support is small, including only 6 unique discomfort recordings and 10 unique tired recordings. Row counts include same-partition copies, so their precision/recall estimates have high uncertainty and are not independent Bernoulli observations.

The pre-selection provenance audit found **345 exact-PCM groups with conflicting labels**, all present within the Kaggle source, of which 338 also overlap Donate a Cry. Their 1,028 conflicting rows were excluded by the existing selection pipeline; none remains in the pinned experiment split. This is direct evidence of source label inconsistency. It does not establish which conflicting label was correct. Remaining source labels are weak filename/folder annotations and are not verified causes of crying.

## Per-class validation metrics and confusions

### controlled_ast_02_partial_control

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| hungry | 0.8447 | 0.9714 | 0.9037 | 140 |
| belly_pain | 1.0000 | 0.5833 | 0.7368 | 12 |
| burping | 1.0000 | 0.8750 | 0.9333 | 8 |
| discomfort | 0.0000 | 0.0000 | 0.0000 | 8 |
| tired | 0.2500 | 0.0833 | 0.1250 | 12 |

- discomfort: 8/8 (100.0%) predicted hungry. Full predicted distribution: hungry=8, belly_pain=0, burping=0, discomfort=0, tired=0.
- tired: 11/12 (91.7%) predicted hungry. Full predicted distribution: hungry=11, belly_pain=0, burping=0, discomfort=0, tired=1.

### controlled_ast_04_weighted_ce

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| hungry | 0.8438 | 0.9643 | 0.9000 | 140 |
| belly_pain | 1.0000 | 0.5833 | 0.7368 | 12 |
| burping | 1.0000 | 0.8750 | 0.9333 | 8 |
| discomfort | 0.0000 | 0.0000 | 0.0000 | 8 |
| tired | 0.2500 | 0.0833 | 0.1250 | 12 |

- discomfort: 8/8 (100.0%) predicted hungry. Full predicted distribution: hungry=8, belly_pain=0, burping=0, discomfort=0, tired=0.
- tired: 11/12 (91.7%) predicted hungry. Full predicted distribution: hungry=11, belly_pain=0, burping=0, discomfort=0, tired=1.

### controlled_ast_01_frozen

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| hungry | 0.8415 | 0.9857 | 0.9079 | 140 |
| belly_pain | 1.0000 | 0.5000 | 0.6667 | 12 |
| burping | 1.0000 | 0.8750 | 0.9333 | 8 |
| discomfort | 0.0000 | 0.0000 | 0.0000 | 8 |
| tired | 0.5000 | 0.0833 | 0.1429 | 12 |

- discomfort: 8/8 (100.0%) predicted hungry. Full predicted distribution: hungry=8, belly_pain=0, burping=0, discomfort=0, tired=0.
- tired: 11/12 (91.7%) predicted hungry. Full predicted distribution: hungry=11, belly_pain=0, burping=0, discomfort=0, tired=1.

### controlled_ast_03_reduced_lr

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| hungry | 0.8415 | 0.9857 | 0.9079 | 140 |
| belly_pain | 1.0000 | 0.5000 | 0.6667 | 12 |
| burping | 1.0000 | 0.8750 | 0.9333 | 8 |
| discomfort | 0.0000 | 0.0000 | 0.0000 | 8 |
| tired | 0.3333 | 0.0833 | 0.1333 | 12 |

- discomfort: 8/8 (100.0%) predicted hungry. Full predicted distribution: hungry=8, belly_pain=0, burping=0, discomfort=0, tired=0.
- tired: 11/12 (91.7%) predicted hungry. Full predicted distribution: hungry=11, belly_pain=0, burping=0, discomfort=0, tired=1.

### controlled_ast_05_label_smoothing

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| hungry | 0.8395 | 0.9714 | 0.9007 | 140 |
| belly_pain | 1.0000 | 0.5000 | 0.6667 | 12 |
| burping | 1.0000 | 0.8750 | 0.9333 | 8 |
| discomfort | 0.0000 | 0.0000 | 0.0000 | 8 |
| tired | 0.2500 | 0.0833 | 0.1250 | 12 |

- discomfort: 8/8 (100.0%) predicted hungry. Full predicted distribution: hungry=8, belly_pain=0, burping=0, discomfort=0, tired=0.
- tired: 11/12 (91.7%) predicted hungry. Full predicted distribution: hungry=11, belly_pain=0, burping=0, discomfort=0, tired=1.

### controlled_ast_06_audio_augmentation

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| hungry | 0.8405 | 0.9786 | 0.9043 | 140 |
| belly_pain | 0.8571 | 0.5000 | 0.6316 | 12 |
| burping | 1.0000 | 0.8750 | 0.9333 | 8 |
| discomfort | 0.0000 | 0.0000 | 0.0000 | 8 |
| tired | 0.3333 | 0.0833 | 0.1333 | 12 |

- discomfort: 8/8 (100.0%) predicted hungry. Full predicted distribution: hungry=8, belly_pain=0, burping=0, discomfort=0, tired=0.
- tired: 11/12 (91.7%) predicted hungry. Full predicted distribution: hungry=11, belly_pain=0, burping=0, discomfort=0, tired=1.


## Exploratory embeddings

Pooled 768-dimensional embeddings were extracted from the historical best epoch-4 AST backbone for the original train+validation data only. Sliding-window embeddings are averaged per recording. PCA and UMAP are fitted on training embeddings, then validation is transformed; no labels are supplied to either reducer. UMAP uses cosine distance, 15 neighbors, min_dist .1 and seed 42. Metadata/embeddings remain local.

![PCA by class and source](../artifacts/research/embeddings_20261203/pca.png)

![UMAP by class and source](../artifacts/research/embeddings_20261203/umap.png)

Infant coloring is explicitly unavailable rather than fabricated. These projections are exploratory, not proof of separability, causality, or generalization. Same-partition duplicates can overlap; recording conditions and dataset provenance can produce apparent clusters. The backbone itself was trained with class labels, even though the projection algorithms are unsupervised.

Observed projection pattern: the first two principal components explain **21.15%** of training embedding variance. Discomfort and tired points overlap the broad hungry region in both plots. Some compact belly-pain/burping islands in UMAP correspond predominantly to the Kaggle source, raising a dataset/provenance-confounding hypothesis. This is exploratory evidence, not proof: supervised backbone training, duplicate recordings and projection distortion can all contribute.

## Split integrity and generalization limits

The pinned original split has no detected cross-partition sample-ID, recording-group, SHA-256 or exact-PCM overlap. It contains 112 groups shared by datasets, with all copies kept within a single partition. Near duplicates or undocumented recording relationships are not ruled out.

Strict infant-group feasibility was checked using only the 990-row original development pool: all 990 excluded, zero verified infants and zero eligible samples, so this mode is blocked. Relaxed grouping excluded zero, retained recording/duplicate grouping and explicitly reports infant independence unverified. Its feasibility manifests are separate and were not substituted into the controlled suite. Original test membership was not changed.

No dataset-holdout experiment was prepared: no genuinely independent label-compatible reason dataset is established. Donate a Cry and the Kaggle dataset are overlapping corpora; CryCeleb identities do not supply cry-reason labels. Further generalization claims require new independently sourced and reliably annotated data.

## Additional configurations and verification

`configs/experiments/additional/` contains balanced sampling, square-root inverse-frequency weighting, unweighted focal loss (gamma 2), reduced head LR only, and rank-8 LoRA. They were schema-validated and split-prepared, not trained. Weight calculation uses only training counts; augmentation is guarded by the training flag. Focal loss rejects simultaneous class balancing or label smoothing by default. LoRA targets inspected AST query/value projection modules; adapter backward and checkpoint save/load were verified with a tiny synthetic technical model. Synthetic tests are not research results.

Research dependencies are pinned in `requirements-research.txt`. Temperature persistence, inference application, abstention, train-only augmentation, class-weight formulas, focal-loss behavior and existing API/split tests pass. See `artifacts/research/execution_summary.json` for exact final test results. A full-size calibrated AST was also loaded in the actual inference engine on a real validation recording; the output matched softmax(logits / temperature).

## W&B runs

- [controlled_ast_02_partial_control](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/lwdso2ia)
- [controlled_ast_04_weighted_ce](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/q8xwux3h)
- [controlled_ast_01_frozen](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/1ytssj4b)
- [controlled_ast_03_reduced_lr](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/3fe6avoy)
- [controlled_ast_05_label_smoothing](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/rjqkmn9w)
- [controlled_ast_06_audio_augmentation](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/bqjdi19i)

## Recommended interpretation

Use validation Macro F1 and verified discomfort/tired recall together with calibration, not accuracy alone. The comparison is a small, single-seed, time-limited development pass; a marginal numerical lead is not evidence of superior generalization. If none substantially improves minority recall, prioritize reliable new minority annotations and independent subjects over repeatedly tuning this validation set. Repeated-seed, matched-update comparisons are needed before concluding that a training method is better. The test set remains reserved for a final selected method.

## Final execution outcome

All six runs completed successfully in **2,087.5 seconds (34.8 minutes)**. All used budget-limited checkpoints from 5–7 completed epochs; none constitutes a fully converged 20-epoch comparison. Every model still recognized **0/8 discomfort** and **1/12 tired** validation rows. The partial control had the highest Macro F1 (0.5398), but its tiny lead over weighted CE (0.5390) does not establish superiority. Frozen AST had the best apparent calibrated NLL (0.5975) with 199,685 trainable parameters. No candidate was promoted to the application.

**54 tests passed; Ruff passed.** Exact split assignments matched across all six outputs. All independent test metrics are null. The calibrated full-size AST inference check and PCA/UMAP extraction completed on actual eligible recordings. Five additional configurations are prepared but unexecuted.
