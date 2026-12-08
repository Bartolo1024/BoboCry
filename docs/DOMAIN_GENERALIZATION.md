# Domain generalization: what the embeddings show

**Aim of the project:** a model that works in a *real home*: one baby, one microphone, one room, with household noise. That baby, microphone and room never appear in training. Scores on public datasets only matter to the extent that they predict performance in that unseen domain. We have no recordings from the target home yet, so this report uses the embedding space to show how far each data source is from the others and from a home-like condition.

Setup: 768-d pooled AST embeddings of 2 s aligned windows. Two encoders are compared:

- **original AST:** AudioSet pretraining.
- **BABYCRY-aligned AST:** label-free MoCo and acoustic-descriptor training on 77,560 newborn clips, with simulated-house augmentation.

The data covers the aligned five-class split (train + validation; 2,152 clips) plus 1,200 unlabeled BABYCRY clips (2 per infant). The test partition was not used. UMAP layouts are for orientation only. All numbers are computed in the full 768-d space with grouped cross-validation. Reproduce with `scripts/visualize_domain_embeddings.py`.

## 1. Every dataset is its own domain

![Embeddings coloured by source](figures/embeddings_sources.png)

A linear classifier identifies the source dataset with **balanced accuracy 0.78** (original) and **0.79** (aligned), against a chance level of 0.25. Hospital newborns (BABYCRY), app recordings (Donate a Cry), Dunstan recordings (DBL) and normalized Kaggle clips occupy different regions. Alignment did not remove this: the model can still tell where a recording came from. A home microphone will be a fifth domain that no training source covers.

## 2. Only Dunstan labels form class structure

![Embeddings coloured by class](figures/embeddings_classes.png)

- **DBL:** classes partly separate along the manifold. This matches the 0.70 validation macro F1 within DBL.
- **Donate a Cry and Kaggle:** classes overlap completely. This matches our shortcut audit: after removing the Kaggle 44.1 kHz shortcut, parent-labeled reasons score 0.219 macro F1, within the shuffled-label range.
- **Transfer between sources:** none in either direction (DBL→DaC 0.07, DaC→DBL 0.16 macro F1).

The label definitions differ between sources. A Dunstan "neh" is a defined sound pattern; a parent's "hungry" is a guess about the cause.

## 3. A room and a microphone are a large shift

![Clean vs simulated house](figures/embeddings_house_shift.png)

Each validation clip was passed through a simulated house: reverberation of 0.2–0.6 s, noise at 5–15 dB SNR, and microphone EQ. Grey lines connect the two versions of the same clip.

| Encoder | House version retrieves its own clean clip (1-NN, of 357) | Clean vs house linearly separable (AUC) | Five-class macro F1, clean → house |
|---|---:|---:|---:|
| Original AST | 59% | 1.00 | 0.650 → 0.262 |
| BABYCRY-aligned AST | **81%** | 1.00 | 0.665 → 0.366 |
| Aligned + house-augmented probe (deployed) | n/a | n/a | 0.655 → **0.522** |

- **Original encoder:** the house versions collapse into a separate cluster, and the classifier drops to near chance.
- **Aligned encoder:** keeps each house version close to its clean clip.
- **What remains:** the room is still perfectly detectable, and the class information that survives is weaker.

## Problems

1. **No target-domain data.** There are no labeled recordings from the home, the microphone or the baby, and model selection uses public validation sets.
2. **Labels are not the quantity we care about.** Dunstan categories are learnable but are not verified needs. Parent-reported reasons are not predictable from audio.
3. **Source confounds.** Format, sample rate, loudness normalization and recording app are linearly decodable and once drove the headline score (the Kaggle shortcut).
4. **Small, imbalanced, correlated data.** About 1,800 labeled training clips, with a few dozen per minority class in some sources. Clips from the same family are correlated, so splits must be family-grouped.
5. **Acoustic shift.** Reverberation, noise, the microphone and codecs move the embeddings more than the class differences do.
6. **The detector is untested on home negatives.** Speech, TV and white noise have not been measured.

## What we optimize

The **primary objective** is performance in the unseen home domain: episode-level macro F1 and calibration on parent-labeled home episodes that never enter training, plus the detector's false alarms per hour at a fixed recall. It cannot be measured yet, so we optimize proxies that should predict it and select models only on them:

| Proxy | Direction | Current (deployed) |
|---|---|---:|
| Macro F1 under held-out simulated houses (worst and mean) | ↑ | 0.522 mean |
| Same model on DBL under houses (where labels carry signal) | ↑ | 0.556 |
| Gap between clean and house macro F1 | ↓ | 0.13 |
| Leave-one-source-out macro F1 (DBL ↔ DaC) | ↑ | ≈ chance |
| Source predictability from embeddings (4-way balanced accuracy) | ↓ toward 0.25 | 0.79 |
| House→clean same-clip retrieval | ↑ | 81% |
| Calibration under houses (NLL, ECE) | ↓ | NLL 1.22 before temperature scaling |
| Detector false alarms per hour in a real empty nursery at ≥ 90% episode recall | ↓ | not yet measured |

Rules that follow from this:

- **Select models on house and leave-one-source-out metrics, never on clean validation accuracy alone.** Clean accuracy rewards learning the domain.
- **Penalize source information:** keep reporting source-probe and shuffled-label checks with every result.
- **Measure the real chain early:** record the nursery's room and microphone response, and record empty-room false alarms before the baby arrives.
- **Treat home labels as the test set:** they are used only to evaluate, never to train (personalization comes later and is evaluated on held-out episodes).
- **Next modelling levers** (see [RESULTS.md](RESULTS.md) → Next steps):
  - real room and microphone augmentation;
  - hard-negative detector training;
  - adversarial or invariance losses against source;
  - episode-level aggregation;
  - combining audio with context (time since the last feed or sleep).
