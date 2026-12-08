# Aligned five-class dataset and training (v1)

Executed 2026-12-07. Labels: hungry, belly_pain, burping, discomfort, tired. Development evidence only; not clinical validity. Test partition not evaluated.

## License override

The user instructed "ignore licence" for this run. InfantCry-DBL was used for local research although its import receipt records `training_eligible: false`; that record is unchanged. The override is written into `data/processed/aligned_five_class_v1/provenance.json` and each DBL row's `license` field.

## Data alignment

`scripts/build_aligned_five_class.py` → `data/splits/aligned_five_class_v1.parquet` (SHA-256 `7460305c…be4a`), derived WAVs in `data/processed/aligned_five_class_v1/audio/`. Raw sources untouched.

- Sources: Donate a Cry + Kaggle (the 1,171 historical five-class rows) and InfantCry-DBL (1,551 clips; repository mapping neh→hungry, eairh→belly_pain, eh→burping, heh→discomfort, owh→tired; Dunstan classes are a weak reason mapping).
- Excluded: Enes (2 of 5 classes, ~0.5 s segments, 52k rows would dominate; context labels are a separate task), BABYCRY (no reason labels).
- Per clip: mono → band-limited through 8 kHz → 16 kHz → highest-energy 2.0 s window (looped if shorter; 55.5% of DBL, 0.4% of Donate a Cry) → RMS −20 dBFS.
- Deduplication on decoded PCM hash: 197 within-source copies dropped, 15 conflicting-label copies excluded.
- New family-grouped split (app installation, recording, PCM hash, file hash), stratified by source × label: train 1,795 / validation 357 / test 358; 0 families span partitions. The historical test was never evaluated, so it was redrawn; old membership is kept in `historical_partition`. DBL has no infant IDs: tier-1 clips from the same video may share infants across partitions.

## Frozen-embedding checks (`scripts/check_aligned_five_class.py`, validation)

Balanced logistic regression on frozen AST + WavLM-L9 embeddings of aligned audio.

| Trained on | All val | Donate a Cry val | DBL val | Kaggle val |
|---|---:|---:|---:|---:|
| All sources | 0.648 | 0.158 | 0.713 | 0.534 |
| DBL only | 0.466 | 0.101 | 0.770 | 0.206 |
| Donate a Cry + Kaggle only | 0.232 | 0.172 | 0.079 | 0.511 |
| Shuffled training labels (10×), mean / max | 0.195 / 0.226 | 0.146 / 0.187 | 0.178 / 0.232 | — |

Macro F1. Additional checks:

- DBL cross-tier: train tier 2 (in-the-wild) → tier 1 (instructional video) macro F1 0.738 (null max 0.226); tier 1 → tier 2 0.526.
- Source probes after alignment: DBL vs other AUC 0.93–0.97; the 56 Kaggle 44.1 kHz clips AUC 0.99–1.00. Alignment did not remove source identity.

## AST fine-tuning

Config `configs/experiments/aligned/ast_partial_wce_v1.yaml`: copy of `controlled/02_partial_control.yaml` with the aligned split, DBL included, 2.0 s windows, inverse-frequency weighted CE. RTX 3060, 7 epochs (early stop, best epoch 2), ~72 s/epoch. Output `artifacts/experiments/aligned_five_class_ast_partial_wce_v1/`. The best epoch was selected on this validation set, so these scores are optimistic.

| Validation subset | n | Macro F1 | Hungry | Belly pain | Burping | Discomfort | Tired |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 357 | 0.672 | 0.88 | 0.53 | 0.68 | 0.33 | 0.77 |
| InfantCry-DBL | 191 | 0.701 | 0.77 | 0.57 | 0.69 | 0.50 | 0.87 |
| Donate a Cry | 139 | 0.173 | 0.89 | 0 | 0 | 0 | 0 |
| Kaggle | 27 | 0.515 | 1.00 | 0.67 | 1.00 | 0 | 0 |

Recall per class. NLL 0.833, ECE 0.093 (uncalibrated). It overfits after epoch 2 (validation loss 0.86 → 1.72) and does not beat the frozen-embedding probe on DBL (0.701 vs 0.713–0.770).

## Conclusions

- DBL labels are learnable from audio, and that holds across its two tiers. This is the only source with a reproducible five-class signal.
- Donate a Cry reasons stay at chance with every training mix. DBL and Donate a Cry do not transfer to each other in either direction, so a combined "all data" score mostly reflects DBL.
- Kaggle belly_pain/burping performance still reflects the 44.1 kHz source shortcut.
- For a DBL-taxonomy model, prefer the frozen AST + WavLM probe trained on DBL (or all sources) over the fine-tuned AST. Present it as a Dunstan-class model, not a parent-reported-reason model. Infant-independent performance is unknown.
- The 358-row test partition is untouched and available for one final evaluation of a chosen model.

Verification: pytest and Ruff pass; new tests use synthetic fixtures only.
