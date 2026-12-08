# Five-class reason model: original recording duration test

The primary task is **Hungry, Belly pain, Burping, Discomfort, Tired**. Enes context classification (hungry, discomfort, isolation) is a separate auxiliary task; its metrics are not five-class reason results. Isolation is never mapped to tiredness.

Checkpoint: `artifacts/experiments/controlled_ast_02_partial_control/split/best_model`. Existing controlled partial-finetuning reference, unchanged. No new training or checkpoint selection was performed.

Evaluated all **180 validation rows**, representing **161 recording groups**, with all five labels. Test evaluation remained disabled. Pinned split SHA256: `8e708e07571eebb3439a54613cd8e7199130dce2aeef81637937db9d5003924e`.

| Class | Validation rows |
|---|---:|
| hungry | 140 |
| belly_pain | 12 |
| burping | 8 |
| discomfort | 8 |
| tired | 12 |

Original files span 5.00–7.06 seconds, median 6.96s. **No validation file reaches ten seconds.** There is no genuine 10–20-second five-class comparison available in this pinned inventory. No clips were concatenated, repeated, or relabeled.

Compared each center five-second crop with its full original recording. Five-second source files are unchanged between conditions. The official AST extractor retains its 1024-frame shape; full input changes audio duration, not positional embeddings. The reference model was trained using five-second crops.

## Row-level results

| Input | Accuracy | Macro F1 | Balanced accuracy | NLL | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|
| center_5s | 0.8167 | 0.5690 | 0.5440 | 0.7686 | 0.1267 | 0.3093 |
| full_original | 0.8222 | 0.5885 | 0.5843 | 0.8376 | 0.1208 | 0.3180 |

## Per-class results

| Input | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| center_5s | hungry | 0.8497 | 0.9286 | 0.8874 | 140 |
| center_5s | belly_pain | 0.5833 | 0.5833 | 0.5833 | 12 |
| center_5s | burping | 1.0000 | 0.8750 | 0.9333 | 8 |
| center_5s | discomfort | 0.4000 | 0.2500 | 0.3077 | 8 |
| center_5s | tired | 0.3333 | 0.0833 | 0.1333 | 12 |
| full_original | hungry | 0.8658 | 0.9214 | 0.8927 | 140 |
| full_original | belly_pain | 0.6667 | 0.6667 | 0.6667 | 12 |
| full_original | burping | 0.8750 | 0.8750 | 0.8750 | 8 |
| full_original | discomfort | 0.3750 | 0.3750 | 0.3750 | 8 |
| full_original | tired | 0.3333 | 0.0833 | 0.1333 | 12 |

## Recording-group aggregation

Mean logits within 142 connected recording/duplicate groups. This accounts for recordings shared under different source recording IDs; the 161 raw recording IDs are not 161 independent recordings.

| Input | Macro F1 | Balanced accuracy |
|---|---:|---:|
| center_5s | 0.5874 | 0.5539 |
| full_original | 0.5883 | 0.5706 |

## Limits

No verified infant identifiers exist for these development recordings, so infant-independent generalization cannot be established. Donate a Cry and the Kaggle repackaging are not independent source corpora. Original annotation conflicts remain excluded by the existing pinned protocol.

This is a historical development diagnostic, not independent home evaluation or hyperparameter optimization. The earlier reference Macro F1 used its existing sliding-window procedure and is not directly interchangeable with the center-crop/full-input results above. Previously fitted temperature results are saved in JSON; calibration was not refitted here and is not independently assessed.

Longer five-class testing requires genuine longer source recordings with compatible context annotations. Enes audio cannot invent missing belly-pain, burping, or tired labels. No deployed model or active training configuration was changed.

CPU evaluation time: 387.7s. Confusion matrices: `artifacts/expanded/five_class_duration_v1/confusion_matrices.png`. Full logits and metrics: `artifacts/expanded/five_class_duration_v1`.

## Reproduction

Choose a new output directory in a copy of the YAML; existing artifacts are protected.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python scripts/evaluate_five_class_duration.py --config configs/evaluation/five_class_duration.yaml
.venv/bin/python scripts/report_five_class_duration.py --wandb
```

Local playable examples for all five classes: `artifacts/expanded/five_class_duration_v1/listen.html`.

W&B aggregate metrics: https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/h0er34cm

## Observed outcome and verification

Full original audio increased row-level Macro F1 from 0.5690 to 0.5885 and balanced accuracy from 0.5440 to 0.5843. Discomfort recall increased from 2/8 to 3/8; Tired remained 1/12. Raw NLL worsened from 0.7686 to 0.8376. These mixed development results do not establish better calibration or reliable home generalization. No new model was selected or deployed.

Final verification: 94 pytest tests passed; scoped Ruff passed. Chromium played actual local recordings from the five-class example page, verified ten players covering all five labels, checked desktop/mobile overflow and found no JavaScript errors. Screenshots are saved under `design/implementation/five-class-duration-{desktop,mobile}.png`. Audio stayed local.
