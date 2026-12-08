# AST training run analysis — validation only

Run: `ast_rtx3060_run01`. Snapshot includes epochs 1–9. Original results/checkpoints were not overwritten. Test audio was not opened or evaluated; only split metadata was audited. Diagnostic artifacts: `artifacts/diagnostics/ast_rtx3060_validation_audit01/`.

## Findings

Historical validation loss reached its minimum at epoch 2 (0.7820), whereas Macro F1 peaked at epoch 4 (0.5317). By epoch 9 training loss was 0.1189 and historical validation loss 1.4848. The divergence is consistent with overfitting and increasing confidence on errors; calibration diagnostics below substantiate the latter for the two surviving checkpoints. Accuracy/F1 depend on argmax labels; cross-entropy additionally penalizes the probability assigned to the true label. Thus improved class decisions can coexist with worse probability estimates.

Epoch-2/3 model checkpoints and per-recording predictions were not retained, so we cannot prove which specific minority examples drove improvements from epoch 2 to 4, or establish the precise onset of overconfidence. These are development results on only 180 recordings, including duplicated versions of some recordings, with very small minority supports.

## Checkpoint selection and learning rates

Code selects `best_model` only when `val_macro_f1 > best`, and early stopping monitors that same score. Saved checkpoint best score: 0.531667; re-evaluated saved best score: 0.531667. This matches epoch 4; it does not select by loss. Ties retain the earlier checkpoint.

Optimizer state after epoch 9 contains backbone LR **5.782172325e-06** and head LR **0.0005782172325**. These are post-cosine-scheduler rates for the next epoch, not necessarily an active process's instantaneous rates. Epoch 9 used backbone 6.545084972e-6 and head 6.545084972e-4. Initial rates were 1e-5 and 1e-3. Historical logging saved only the head rate; new runs save both.

## Training and validation distributions

| Class | Train | Train % | Validation | Validation % | Training-only weight |
| --- | --- | --- | --- | --- | --- |
| hungry | 634 | 78.3% | 140 | 77.8% | 0.2555 |
| belly_pain | 47 | 5.8% | 12 | 6.7% | 3.4468 |
| burping | 31 | 3.8% | 8 | 4.4% | 5.2258 |
| discomfort | 43 | 5.3% | 8 | 4.4% | 3.7674 |
| tired | 55 | 6.8% | 12 | 6.7% | 2.9455 |

Weights are calculated exclusively from `fold.partitions["train"]`, using N_train / (number_of_classes × train_class_count). Neither validation nor test counts enter this calculation. Train: 810 rows / 736 PCM groups. Validation: 180 rows / 161 PCM groups. Within-partition duplicated versions remain and can influence scores; they are not independent observations.

## Validation model versus majority baseline

The majority class is determined from training only: hungry. Always predicting hungry on validation gives the baseline below. Its balanced accuracy is 0.20.

| Model | Accuracy | Macro F1 | Balanced accuracy | NLL | ECE (10 bins) | Multiclass Brier |
| --- | --- | --- | --- | --- | --- | --- |
| Majority (hungry) | 0.7778 | 0.1750 | 0.2000 | — | — | — |
| Best (epoch 4) | 0.8333 | 0.5317 | 0.5012 | 0.7556 | 0.1181 | 0.2969 |
| Latest (epoch 9) | 0.8000 | 0.5094 | 0.4926 | 1.2480 | 0.1597 | 0.3435 |

NLL is unweighted cross-entropy of recording-aggregated logits. Brier is the mean sum of squared errors across all classes (not divided by class count). ECE compares top-label confidence and accuracy in ten equal-width bins; it is sample- and bin-dependent. Raw probabilities are used, without fitting any new temperature on this validation set. These are not independent calibration test estimates.

## Per-class validation metrics — best checkpoint

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| hungry | 0.8438 | 0.9643 | 0.9000 | 140 |
| belly_pain | 0.8750 | 0.5833 | 0.7000 | 12 |
| burping | 1.0000 | 0.8750 | 0.9333 | 8 |
| discomfort | 0.0000 | 0.0000 | 0.0000 | 8 |
| tired | 0.2500 | 0.0833 | 0.1250 | 12 |

Latest checkpoint per-class results are also saved in `latest_per_class.csv`.

## Confusion matrices

Rows are actual classes; columns are predictions. Each cell shows absolute count and row-normalized percentage. CSVs preserve exact values.

![Best confusion](../artifacts/diagnostics/ast_rtx3060_validation_audit01/best_confusion.png)

![Latest confusion](../artifacts/diagnostics/ast_rtx3060_validation_audit01/latest_confusion.png)

## Calibration and overconfident errors

| Measure | Best epoch 4 | Latest epoch 9 |
| --- | --- | --- |
| incorrect_count | 30 | 36 |
| incorrect_mean_confidence | 0.8318473696708679 | 0.8641379475593567 |
| incorrect_mean_nll | 4.153101921081543 | 6.137937545776367 |
| incorrect_fraction_of_total_nll | 0.9160801768302917 | 0.9836229085922241 |
| incorrect_confidence_ge_90_count | 19 | 24 |
| correct_mean_nll | 0.07609106600284576 | 0.025548815727233887 |

![Best reliability](../artifacts/diagnostics/ast_rtx3060_validation_audit01/best_reliability.png)

![Latest reliability](../artifacts/diagnostics/ast_rtx3060_validation_audit01/latest_reliability.png)

The reliability diagonal means confidence equals observed accuracy. Points below it indicate overconfidence. Confidence histograms separate correct and incorrect predictions. Small validation size makes bin estimates noisy.

Historical `val_loss` was a sample-count average of batch-weighted CE, not the global weighted CE and not unweighted recording-level NLL. Therefore its absolute values must not be equated to the NLL table. The audit uses consistent unweighted recording-level probabilities for both checkpoints. Future experiments now log recording NLL as `val_loss`/`val_nll` and separately log window NLL. Training loss reporting now uses summed target weights as its denominator; gradients are unchanged. Weighted CE with small batches and gradient accumulation remains batch-normalized and is not equivalent to one large weighted batch.

## Leakage and source integrity

- Zero overlapping sample IDs, recording IDs, file SHA-256 values or PCM duplicate groups across train/validation/test.
- 112 PCM duplicate groups occur in multiple datasets, with zero groups spanning partitions. Donate a Cry and the Kaggle corpus are therefore not independent corpora. This is not a dataset-holdout experiment.
- No verified infant IDs exist in the selected manifest. Infant-level leakage cannot be ruled out; zero shared IDs does not establish infant independence.
- The recording-group audit covers declared recording identifiers. Missing provenance, edited/near-duplicate audio or segments with unrelated filenames can evade these checks. Exact-match checks do not prove their absence.
- All 990 train/validation audio file checksums matched the saved manifest; no missing files. Test audio was not read.

## Controlled experiments

See `configs/experiments/controlled/README.md` for six configurations and execution instructions. Partial last-two-block fine-tuning with unweighted CE is the control; other experiments change only freezing, learning rates, weighting, smoothing or waveform augmentation. Each starts from the same pretrained AST and head settings with seed 42. The exact sample assignments are pinned by SHA-256 and verified identical in all six prepared experiments. Test evaluation is disabled. Local pinned manifests must be preserved; modified/missing manifests fail explicitly.

All configs enable existing W&B online tracking with new experiment names. They have been prepared and validated, not trained or uploaded as fabricated runs. Each retains the 20-epoch ceiling, early stopping and one-hour budget. They should be executed sequentially within an approved resource allocation. No test-based selection is permitted. New runs save per-epoch validation logits and log per-class metrics, NLL, ECE, Brier and both learning rates. Existing nonempty experiment directories are protected against accidental reuse.

## Verification and limitations

Automated suite and Ruff results are recorded in the accompanying execution summary. Technical tests use synthetic fixtures only. A technical training test verifies label smoothing, checkpoint/metric generation and that disabled test evaluation never opens test audio. The inference audit used actual eligible validation recordings on CPU. No clinical claims or true cry-cause conclusions follow from these weakly annotated acoustic categories.

Verification completed: **48 tests passed; repository Ruff passed**. All six controlled configurations passed preparation with exactly matching sample/partition/hash assignments.

The original run has already completed and its old pipeline enabled final test evaluation. Those test metrics were not inspected for this analysis or used to select configurations. New controlled runs disable test evaluation to prevent further test-driven selection.
