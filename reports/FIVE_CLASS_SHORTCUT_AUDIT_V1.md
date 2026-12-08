# Five-class reason model: shortcut and leakage audit (v1)

Executed 2026-12-07. No encoder training, checkpoint selection on validation, or test evaluation. Test rows (181) were never read. Task: hungry, belly_pain, burping, discomfort, tired. All results are development evidence on contributor-suspected labels, not clinical validity.

## Data

990 development rows (pinned split `controlled_ast_20261203.parquet`, SHA-256 `8e708e07…924e`, train + validation): hungry 774, belly_pain 59, burping 39, discomfort 51, tired 67. Family groups join app installation, recording ID, duplicate group and audio hash: **404 groups**, largest 20 rows. App installations are an imperfect infant/family proxy; no verified infant IDs exist.

## Finding 1 — family overlap in the pinned split (minor effect)

120 of 180 validation rows belong to a family group that also has training rows. Earlier five-class protocols grouped only recordings/duplicates, not app installations. Measured effect is small: balanced logistic regression on original AST reaches accuracy 0.725 on family-seen and 0.733 on family-unseen validation rows. Removing overlapping families from training (810 → 569 rows) gives validation macro F1 0.489 → 0.415 (AST) and 0.444 → 0.473 (WavLM L9): within the variance of a 180-row validation set.

## Finding 2 — belly_pain/burping are a source-format shortcut (major)

56 Kaggle clips (34 belly_pain, 22 burping) are the only 44.1 kHz rows. They are **not linked to any Donate a Cry recording** (no shared hash, duplicate group or near-duplicate), are exactly 5.00 s, peak-normalized (median peak ≈ 0.99 vs 0.45–0.69 for Donate a Cry) and have no leading silence. They are 56 of the 98 belly_pain+burping rows.

- A grouped logistic probe predicts this format from every representation with AUC 0.998–1.000 (MFCC, acoustic, AST ×3, WavLM ×3, emotion2vec).
- Band-limiting every clip through 8 kHz before re-extraction (`caches_harmonized8k_v1`) leaves the probe at AUC ≥ 0.998.
- Family-grouped CV (original AST, repeat 0): belly_pain recall 0.97 on the Kaggle 44.1 kHz clips vs 0.08 on Donate a Cry; burping 0.96 vs 0.00. MFCC shows the same split.

The ~0.45–0.52 macro F1 reported in earlier five-class work is therefore driven mostly by this source cue, not by cry acoustics.

## Family-grouped repeated CV (all 990 rows)

5-fold StratifiedGroupKFold × 5 repeats; C chosen by inner 3-fold grouped CV on training folds only; balanced logistic regression on standardized frozen embeddings. Artifacts: `artifacts/five_class_grouped_cv_native_v2/`, `artifacts/five_class_grouped_cv_harmonized8k_v1/`.

| Representation | Macro F1 (mean ± sd) | Balanced acc. | Belly pain rec. | Burping rec. | Discomfort rec. | Tired rec. |
|---|---:|---:|---:|---:|---:|---:|
| AST + WavLM L9 + emotion2vec | 0.481 ± 0.011 | 0.447 | 0.593 | 0.564 | 0.094 | 0.042 |
| Ensemble AST / WavLM / emotion2vec | 0.480 ± 0.013 | 0.439 | 0.576 | 0.564 | 0.059 | 0.024 |
| AST + WavLM L9 | 0.472 ± 0.019 | 0.449 | 0.614 | 0.564 | 0.102 | 0.042 |
| WavLM L9 mean/std | 0.449 ± 0.011 | 0.441 | 0.597 | 0.574 | 0.075 | 0.063 |
| Always hungry | 0.176 | 0.200 | 0 | 0 | 0 | 0 |

Burping recall 0.564 ≈ 22/39, the share of burping rows that are Kaggle 44.1 kHz clips.

## Format-homogeneous evaluation (shortcut removed)

Excluding the 56 clips leaves 934 rows (hungry 774, belly_pain 25, burping 17, discomfort 51, tired 67; 348 family groups). Same protocol, 3 repeats:

| Representation | Macro F1 | Balanced acc. | Discomfort rec. | Tired rec. |
|---|---:|---:|---:|---:|
| AST + WavLM L9 | 0.219 | 0.219 | 0.137 | 0.124 |
| emotion2vec | 0.216 | 0.217 | 0.157 | 0.065 |
| WavLM L9 | 0.206 | 0.207 | 0.085 | 0.129 |
| WavLM L9, 8 kHz harmonized | 0.203 | 0.202 | 0.046 | 0.104 |
| original AST | 0.190 | 0.187 | 0.105 | 0.055 |
| MFCC | 0.162 | 0.177 | 0.065 | 0.199 |

Label-permutation null (AST + WavLM L9, 12 shuffles): macro F1 mean 0.194, max 0.219; balanced accuracy mean 0.197, max 0.216. **The best real score does not exceed the shuffled-label range.** No reason signal beyond hungry-vs-rest frequency is detectable with these frozen encoders and labels.

## Implications

- Do not report earlier five-class macro F1 as cry-reason recognition; belly_pain/burping performance reflects source format.
- Further AST fine-tuning on the same rows would be expected to learn the same shortcut more strongly; it was not run.
- Useful next steps need different data, not more training: verified infant-level labels, recordings of all five classes from the same device/source, or a reason task with independently confirmed context. Until then keep reason outputs in Research Mode and prefer cry/non-cry detection as the product feature (see HOME_GENERALIZATION_RESEARCH.md).
- The 56 clips' provenance is unknown; they are kept untouched in `data/raw` and excluded only in the homogeneous analysis.

## Reproduction

```bash
PYTHONPATH=src .venv/bin/python scripts/cache_five_class_harmonized.py
PYTHONPATH=src .venv/bin/python scripts/grouped_cv_five_class.py --features native --output artifacts/NEW_DIR
PYTHONPATH=src .venv/bin/python scripts/grouped_cv_five_class.py --features harmonized --output artifacts/NEW_DIR
```

The format-homogeneous table and permutation null were computed from the same module functions in an interactive run (rows with `sample_rate == 44100` excluded); they are not yet a saved script output. pytest (109 passed) and Ruff pass; the new tests use synthetic fixtures only.
