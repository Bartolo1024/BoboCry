# BoboCry: results summary

Research prototype for infant cry detection and everyday cry-reason estimation. **Not a medical device and not clinically validated.** All numbers are validation results on public datasets. The reserved test partition has not been evaluated, and there are no measurements in a real home yet. Full write-ups are in [`reports/`](../reports); embedding visualizations and optimization targets are in [DOMAIN_GENERALIZATION.md](DOMAIN_GENERALIZATION.md).

## Task

Five reason classes: `hungry`, `belly_pain`, `burping`, `discomfort`, `tired`. Labels come from parent-suspected reasons (Donate a Cry, Kaggle) and from Dunstan-style categories (InfantCry-DBL: neh→hungry, eairh→belly_pain, eh→burping, heh→discomfort, owh→tired). None of these are confirmed causes of crying.

## Key findings

### 1. The earlier ~0.5 macro F1 was a data shortcut

([audit](../reports/FIVE_CLASS_SHORTCUT_AUDIT_V1.md))

- **What happened:** 56 Kaggle clips are the only 44.1 kHz, peak-normalized, exactly 5 s recordings, and they make up most of the `belly_pain` and `burping` examples. Every representation detects this format with AUC ≈ 1.0.
- **With those clips removed:** macro F1 is 0.219, inside the shuffled-label range (max 0.219).
- **Conclusion:** the parent-reported Donate a Cry reasons are not predictable from audio with these encoders.

### 2. Dunstan categories are learnable

([aligned split](../reports/ALIGNED_FIVE_CLASS_V1_REPORT.md))

- **Within DBL:** macro F1 is 0.73–0.77, and 0.74 from tier 2 to tier 1, against a shuffled-label maximum of 0.23.
- **No transfer** between DBL and Donate a Cry in either direction.
- **Split:** we rebuilt the aligned split (`aligned_five_class_v1`) with family-grouped folds, so related clips stay on one side, and with one shared preprocessing pipeline: band-limit through 8 kHz, resample to 16 kHz, keep the loudest 2 s, normalize RMS to −20 dBFS.

### 3. Robustness to home conditions

([representation alignment](../reports/REPRESENTATION_ALIGNMENT_V1_REPORT.md))

- **Model:** frozen AST encoder plus a logistic-regression probe. "House" means three held-out simulated rooms with microphone EQ, reverb and 5–15 dB SNR noise.

| Encoder | Probe training | Clean macro F1 | House macro F1 | House macro F1 (DBL) |
|---|---|---:|---:|---:|
| AST (AudioSet) | clean | 0.650 | 0.262 | 0.231 |
| AST (AudioSet) | + 4 simulated-house copies | 0.652 | 0.507 | 0.531 |
| AST aligned on BABYCRY (MoCo + acoustic descriptors) | clean | 0.665 | 0.366 | 0.333 |
| **AST aligned on BABYCRY** | **+ 4 simulated-house copies** | 0.655 | **0.522** | **0.556** |

- **Simulated-house augmentation** is the largest gain.
- **Label-free alignment** (77,560 BABYCRY clips from 700 newborns, no labels used) helps on its own and adds a little on top of augmentation. That extra gain is within single-split noise.

Per-class recall of the selected model (validation):

| Class | Clean | House |
|---|---:|---:|
| hungry | 0.71 | 0.59 |
| belly_pain | 0.77 | 0.58 |
| burping | 0.68 | 0.54 |
| discomfort | 0.52 | 0.36 |
| tired | 0.75 | 0.68 |

- **Calibration:** temperature scaling on validation gives T = 1.86 (NLL 1.18 → 1.02). This value is fitted and evaluated on the same validation set, so it is optimistic.

### 4. Cry detection

- **Detector:** the AudioSet AST "Baby cry, infant cry" output, maximum over 2 s windows.
- **Ranking:** AUC 0.935 for cry vs. laughter, noise and silence.
- **At threshold 0.2:** 68% of cry clips detected, 0.3% false alarms.
- **Not yet tested** against speech, TV or white-noise machines, so real false-alarm rates at home are unknown.

## Expected behaviour at home

There are no home measurements yet.

- **Dunstan-style categories:** expect roughly 35–55% macro F1, based on the simulated-house results.
- **Actual needs** (what the baby wanted): expect about chance level.

Treat the class percentages in the app as experimental model output. The app stores detected cry episodes locally and lets parents label them; these labels are meant to become a home evaluation set that never enters training.

## Next steps

1. Measure false alarms with the monitor running in the empty nursery. Train a cry/non-cry detector with hard negatives (speech, TV, white noise).
2. Record the real room and microphone response for augmentation.
3. Collect 50–100 parent-labeled home episodes, including what settled the baby. Compare audio against a context-only baseline (time since last feed or sleep).
4. Personalize a small head on the frozen encoder only if audio beats that baseline.
