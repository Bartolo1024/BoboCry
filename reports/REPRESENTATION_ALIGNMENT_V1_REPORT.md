# BABYCRY representation alignment and house-robust five-class model (v1)

Executed 2026-12-07 on an RTX 3060. Labels: hungry, belly_pain, burping, discomfort, tired (aligned split `aligned_five_class_v1`, see ALIGNED_FIVE_CLASS_V1_REPORT.md). Validation only; test partition untouched. Development evidence, not clinical validity. **No recordings from the target home exist yet**, so home performance is unmeasured; "simulated house" results below are proxies.

License: the user instructed "ignore licence" on 2026-12-07; BABYCRY and DBL were used for local research. Intake records (`training_eligible: false`) are unchanged.

## Label-free alignment on BABYCRY

- Data: `scripts/prepare_babycry_aligned.py`. 77,560 clips from the 700 local training-reservation infants (the 150 validation and 150 test infants were never read), read in place from the ZIP, with the same 2 s alignment as the five-class data. 0 exact overlaps with aligned validation/test.
- Pool: BABYCRY plus the 1,795 five-class training clips without labels (79,355 total).
- Proxy tasks (`scripts/align_babycry_ssl.py`, config `configs/representation_alignment/babycry_house_moco_v1.yaml`):
  1. MoCo: two views of a clip, each through an independent simulated house (mic EQ, 4/6/8 kHz bandwidth, reverb 0.05–0.5 s, home noise 5–30 dB SNR, gain, level). Same-infant/family clips are masked as negatives.
  2. Regression of 53 standardized soundgen descriptors (pitch, HNR, CPP, roughness, entropy, AM/FM, dominant frequency, voicing). Loudness, high-band and MFCC columns are excluded.
- No reason labels and no infant-identity prediction were used.
- Run: last 2 AST blocks trainable, 6,612 steps of 12 clips, one full pass, 71 min, peak GPU 2.8 GB. Output `artifacts/representation_alignment/babycry_house_moco_v1/encoder`.

## Evaluation protocol

`scripts/evaluate_alignment.py` and `scripts/train_final_five_class.py`:

- Frozen encoder + balanced logistic regression; C selected by family-grouped CV on training rows.
- Validation scored clean and under 3 fixed evaluation houses (seeds 1000–1002; always reverb 0.2–0.6 s, always noise at 5–15 dB SNR, mic EQ).
- House-augmented training uses 4 copies per training clip from the training simulator (seeds 50,000+), disjoint from the evaluation seeds.
- Caveat: training and evaluation houses come from the same simulator family.

## Results (validation macro F1; house = mean of 3 evaluation houses)

| Encoder | Probe training | Clean all | Clean DBL | Clean Donate a Cry | House all | House DBL |
|---|---|---:|---:|---:|---:|---:|
| Original AST | clean | 0.650 | 0.678 | 0.202 | 0.262 | 0.231 |
| Original AST | + 4 house copies | 0.652 | 0.693 | 0.215 | 0.507 | 0.531 |
| BABYCRY-aligned | clean | 0.665 | 0.695 | 0.206 | 0.366 | 0.333 |
| **BABYCRY-aligned** | **+ 4 house copies** | 0.655 | **0.707** | 0.203 | **0.522** | **0.556** |

Standard deviation across evaluation houses is ≤ 0.02. Single split, single seed: the +0.015 house gain of alignment over augmentation alone is within plausible split noise.

Per-class accuracy (recall) of the selected model, validation:

| Class | Clean all | Clean DBL | House all | House DBL |
|---|---:|---:|---:|---:|
| hungry | 0.71 | 0.58 | 0.59 | 0.44 |
| belly_pain | 0.77 | 0.86 | 0.58 | 0.63 |
| burping | 0.68 | 0.69 | 0.54 | 0.56 |
| discomfort | 0.52 | 0.61 | 0.36 | 0.46 |
| tired | 0.75 | 0.85 | 0.68 | 0.76 |

Other checks for the aligned encoder (clean probe):

- Source probe AUC (DBL vs other): 0.965 vs 0.957 for the original. Alignment did not hide the source.
- DBL→Donate a Cry transfer: 0.073 (original 0.092).
- Donate a Cry→DBL: 0.158 (original 0.092).
- Donate a Cry stays at chance (≈ 0.20) in every configuration.

## Conclusions

- Without robustness measures the model collapses in simulated houses (0.65 → 0.26).
- House augmentation of the classifier is the largest single gain (0.26 → 0.51).
- BABYCRY alignment helps alone (0.26 → 0.37) and adds a small gain on top of augmentation (0.507 → 0.522, DBL 0.531 → 0.556).
- Selected model: aligned encoder + house-augmented probe. Files: `artifacts/representation_alignment/babycry_house_moco_v1/encoder` and `artifacts/representation_alignment/final_probe_babycry_house_moco_v1_copies4/probe_weights.npz` (plain NumPy: standardizer mean/scale, coefficients, intercept). Not deployed.
- The model learned DBL's Dunstan categories. Parent-reported Donate a Cry reasons remain unpredictable. Probabilities are uncalibrated (validation NLL 1.06 clean, 1.22 house).
- Real home performance needs target-home recordings that never enter training: the intended microphone, later sessions, labeled episodes (protocol in HOME_GENERALIZATION_RESEARCH.md).

Verification: pytest (112 passed) and Ruff pass; new tests use synthetic fixtures only.
