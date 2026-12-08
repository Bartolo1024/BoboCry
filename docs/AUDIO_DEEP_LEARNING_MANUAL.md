# Audio deep learning for BoboCry — a manual for computer vision engineers

Audience: you know CNNs/ViTs, pretraining, augmentation and evaluation from vision, and you know what a (mel) spectrogram and Griffin-Lim are. This manual fills the gaps between those and the decisions made in this repository. Everything here is engineering guidance; nothing in it establishes clinical validity of infant-cry "reasons".

---

## 0. Translation table

| Computer vision | Audio (this project) |
|---|---|
| Image H×W×C | Waveform: 1-D float array, e.g. 16,000 samples/s, mono |
| Resolution | Sample rate (8 / 16 / 22.05 / 44.1 / 48 kHz) → bandwidth |
| JPEG artifacts, sensor noise | Lossy codecs (3gp/AMR, AAC/caf), mic self-noise, clipping |
| Colour jitter, blur, downscale | Gain, EQ (mic colour), low-pass/band-limit, reverb |
| ImageNet pretraining | AudioSet pretraining (AST); speech SSL (WavLM, wav2vec2) |
| ViT on 16×16 patches | AST: ViT on 16×16 patches of a log-mel spectrogram |
| Global average pooling | Mean / mean+std pooling over time frames |
| Same patient in train & test | Same infant / family / phone-app install in train & test |
| Hospital-scanner or watermark shortcut | Sample-rate, loudness, duration or codec shortcut |
| Camera/domain shift | Microphone + room shift ("will it work in my house?") |
| Random crop | Time window (here: 2 s highest-energy window) |
| Multi-crop TTA | Averaging logits over several windows of one recording |
| Perceptual hash | Hash of *decoded* PCM (not of the file bytes) |

---

## 1. Signals beyond "spectrogram"

### 1.1 Sampling, Nyquist, bandwidth
- A sample rate `fs` represents frequencies only up to `fs/2`. 8 kHz audio has nothing above 4 kHz; 44.1 kHz audio reaches 22 kHz.
- Upsampling never restores missing high frequencies. An 8 kHz file upsampled to 16 kHz has an **empty upper half of the spectrogram** — a visible fingerprint of its origin. A model can learn "empty top band ⇒ source A ⇒ label X".
- This project therefore **band-limits every clip through 8 kHz** and resamples back to 16 kHz (`scripts/build_aligned_five_class.py`), so all sources share a 4 kHz bandwidth.
- Resampling must low-pass first (anti-aliasing). `scipy.signal.resample_poly` uses a polyphase FIR filter. Naive decimation folds high frequencies down (aliasing) — the audio equivalent of moiré when downscaling without blur.

### 1.2 Amplitude, loudness, dB
- Samples are floats in [-1, 1]. **RMS** = sqrt(mean(x²)); **dBFS** = 20·log10(RMS), relative to full scale. −20 dBFS is a comfortable level; −60 dBFS is near silence.
- **Peak normalisation** (scaling so max|x|≈1) is a processing fingerprint: the 56 suspicious Kaggle clips had median peak 0.99 vs 0.45–0.69 for Donate a Cry.
- **Clipping**: samples stuck at ±1 add harmonics; typical of overdriven phone mics.
- **SNR** in dB: 5 dB ≈ loud TV in the room; 30 dB ≈ quiet room.
- In log-mel space a gain change becomes an **additive offset** over all bins. Level normalisation (here RMS → −20 dBFS) removes that cue.

### 1.3 Channels, codecs, hashes
- Stereo is averaged to mono. Phone apps store lossy codecs (Donate a Cry: 3gp, caf) that remove inaudible content and leave codec-specific artifacts.
- Re-encoding changes file bytes; so the project also hashes **decoded PCM** (`pcm_sha256`). Exact hashing still misses crops, trims and transcodes — the data-centric audit additionally ran a correlation-based near-duplicate search (457 Donate a Cry ↔ Kaggle pairs).

### 1.4 Durations and silence
- Cry clips vary from 0.4 s (DBL) to 7 s (Donate a Cry) to 94 s (BABYCRY tail). Many have leading silence (app recording start).
- Fixed-length model inputs mean either cropping or padding; **padding length is itself a cue** (it reveals the original duration). The alignment uses a fixed 2 s highest-energy window and loops shorter clips.

---

## 2. Time–frequency representations in depth

### 2.1 STFT
Slide a window (e.g. 25 ms) every hop (e.g. 10 ms), apply a taper (Hann/Hamming), FFT each frame, keep magnitude (or power).
- Window length trades time vs frequency resolution. Infant cry fundamental (f0) is roughly 300–600 Hz with rich harmonics; 25 ms resolves it adequately.
- Hop sets the frame rate: 10 ms → 100 frames/s.
- The taper reduces spectral leakage (like apodisation in optics).

### 2.2 Mel filterbank and log
- The mel scale spaces filters densely at low frequency and sparsely at high frequency, approximating pitch perception. AST uses 128 mel bins; the project's hand-written MFCC path uses an HTK-mel SciPy implementation (not librosa defaults — parameter choices matter for reproducibility).
- `log(power + ε)` compresses dynamic range (comparable to gamma). Gain → additive offset.
- Feature normalisation: AST's extractor standardises with AudioSet mean/std (cf. ImageNet mean/std). Using the official extractor is required for the pretrained weights to behave.

### 2.3 MFCC
DCT of the log-mel spectrum; decorrelates bands; first coefficients ≈ spectral envelope ("timbre"). Cheap, but **very channel-sensitive**: in this project plain MFCC learned the Kaggle sample-rate shortcut as perfectly as AST did. Good as a baseline and a shortcut detector, poor as a robust representation.

### 2.4 Griffin-Lim — where it fits here
Classification uses magnitudes only; phase is discarded. Griffin-Lim (iterative phase estimation) matters for **listening**: inverting augmented or masked spectrograms to hear what the model sees, and sanity-checking mel parameters by round-trip. Waveform-domain augmentations used here (reverb, EQ, noise, band-limit) need no inversion because they are applied before the STFT. Neural vocoders (HiFi-GAN etc.) give better inversions if you ever need them.

### 2.5 Learned front ends
WavLM / wav2vec2 / HuBERT replace the STFT with a strided 1-D CNN on raw 16 kHz audio (one frame per 20 ms) followed by a Transformer — effectively a learned filterbank.

---

## 3. Models used in this repository

### 3.1 AST — Audio Spectrogram Transformer (`models/pretrained/ast`)
- Input: 128 mel × **1024 frames** (≈10.24 s at 10 ms hop). Shorter audio is padded; a 2 s window fills ≈1/5 of the grid.
- ViT backbone over overlapping 16×16 patches with learned positional embeddings; `pooler_output` (CLS + distillation token average) → 768-d embedding.
- Pretrained on AudioSet (≈2M YouTube clips, 527 classes including "baby cry, infant cry").
- Positional embeddings are tied to 1024 frames: changing input duration changes how much of the grid holds content, not the grid size. The project's duration experiments (5 s crop vs full recording, 10 s direct) ran into this train/inference mismatch.
- Partial fine-tuning = unfreeze last N blocks (`unfreeze_last_n_blocks: 2`), like fine-tuning only late ResNet stages.

### 3.2 WavLM base+ / wav2vec2 (speech SSL)
- Pretrained by masked prediction on speech (BERT/MAE-like on audio frames).
- Layers specialise: lower ≈ acoustics/speaker, middle ≈ phonetic structure, top ≈ pretext-specific. The project probed layers 6/9/12; **layer 9 mean+std pooling** was the strongest WavLM variant.
- Mean+std pooling concatenates per-dimension temporal mean and standard deviation (1536-d for base models) — "statistics pooling".

### 3.3 emotion2vec
Speech-emotion SSL encoder. Tried because distress prosody might transfer; performed similarly to WavLM.

### 3.4 Domain-adapted AST encoders
`cryceleb_ast` / `enes_ast`: AST continued with MoCo-style self-supervision on CryCeleb / Enes cries. On the five-class task they were indistinguishable from the original AST. The BABYCRY alignment (§7) is the next iteration of this idea with condition-specific views and descriptor targets.

### 3.5 Frozen probe vs fine-tuning
With ~1–2k labelled clips, **frozen embeddings + class-balanced logistic regression** matched or beat AST partial fine-tuning (DBL validation 0.71–0.77 vs 0.70); fine-tuning overfitted after epoch 2 (validation loss 0.86 → 1.72). Small data favours frozen features, exactly as in few-shot vision. Fine-tune only when you have more independent infants, not more clips.

---

## 4. Data: where audio projects actually fail

### 4.1 Shortcut learning — the central lesson
Models use whatever separates labels most cheaply. Audio's cheap cues:

| Cue | How it leaks | Mitigation here |
|---|---|---|
| Sample rate / bandwidth | Empty band above fs/2 | Band-limit all to 8 kHz |
| Loudness / normalisation | Log-mel offset, peak-normalised source | RMS → −20 dBFS |
| Duration / padding | Padding length visible | Fixed 2 s max-energy window, loop short clips |
| Leading silence | App-specific recording start | Max-energy window |
| Codec | Compression artifacts | Partly irreducible; measure with source probe |
| Device / room | Channel response, reverb | Augmentation + self-supervised alignment |
| Label ↔ source coupling | One source supplies only some classes | Per-source metrics; cannot be fixed by preprocessing |

Concrete case: 56 Kaggle clips (the only 44.1 kHz, 5.00 s, peak-normalised files, with no Donate a Cry counterpart) supplied 56 of 98 belly-pain/burping rows. Models scored ≈97% on them and ≈0–8% on Donate a Cry clips of the same classes. Earlier "≈0.5 macro F1" results were mostly this shortcut (`reports/FIVE_CLASS_SHORTCUT_AUDIT_V1.md`).

**Diagnostic: the source probe.** Fit a linear classifier predicting dataset/source from embeddings with grouped CV. AUC ≈ 1.0 means the representation encodes the source. Band-limiting alone left AUC at ≈1.0; full alignment brought DBL-vs-rest to ≈0.93–0.97 — still high. If labels correlate with source, assume the model uses it until per-source metrics prove otherwise.

### 4.2 Leakage and grouping
- The unit of independence is the **infant**. Without infant IDs, join proxies — app installation, recording ID, duplicate group, decoded-audio hash — into connected components ("families"; union–find in `family_groups`).
- Split with `StratifiedGroupKFold(groups=families)`. 120/180 validation clips of the historical split shared a family with training; earlier protocols grouped only recordings/duplicates.
- DBL has no infant IDs and its tier-1 clips are cut from the same instructional videos: within-DBL scores are probably optimistic. The cross-tier transfer (train in-the-wild tier 2 → test video tier 1: macro F1 0.738 vs shuffled max 0.226) is the more honest evidence.

### 4.3 Labels and taxonomies
- Donate a Cry reasons are parents' suspicions; DBL labels are expert annotations under the Dunstan "baby language" taxonomy, which is not clinically established. They share names, not necessarily meaning: DBL→Donate a Cry and Donate a Cry→DBL transfer were both ≈0.09 macro F1.
- Enes labels are recording **contexts** (hungry / discomfort / isolation), a separate task; `isolation` is never mapped to `tired`.
- Mappings live in reviewed config (`configs/labels.yaml`, `configs/annotation_mapping.yaml`, `DBL_MAPPING`). Do not invent mappings.
- Medical annotations stay separate from everyday reasons.

### 4.4 Imbalance
Donate a Cry is ≈80% hungry. Use macro F1, balanced accuracy and per-class recall; always show the always-majority baseline (macro F1 0.176) and a **shuffled-label null** for the exact pipeline. Class-weighted loss/sampling buys minority recall at the cost of calibration.

---

## 5. Evaluation done right

1. **Per class**: recall ("accuracy per class"), precision, F1, with support counts. With 2–8 examples a single clip moves recall by 12–50 points.
2. **Aggregate**: macro F1, balanced accuracy; accuracy only alongside the majority baseline.
3. **Calibration**: NLL, ECE (10 bins), Brier. Temperature scaling fits one scalar on held-out logits. A class-prior predictor can beat a classifier on NLL — check it.
4. **Nulls**: always-majority, class prior, shuffled labels (≥10 permutations). Real ≤ max(shuffled) ⇒ no detectable signal.
5. **Per source**: never trust a pooled score across heterogeneous sources.
6. **Grouped**: aggregate windows to recording/family level; windows of one recording are not independent.
7. **Selection bias**: best-epoch or hyperparameter choice on validation inflates validation; the test partition is used once, for the chosen model.
8. **Robustness**: evaluate under simulated houses (`scripts/evaluate_alignment.py`). Baseline AST probe: clean 0.633 → simulated houses 0.262 (DBL 0.679 → 0.221). This gap is the quantitative form of "will it work at home?".

---

## 6. Augmentation as invariance engineering

| Augmentation | Simulates | Notes |
|---|---|---|
| Gain ±6 dB | Distance, mic sensitivity | Additive in log-mel |
| Additive noise at target SNR | TV, fan, voices | White or pink (pink/brown closer to rooms) |
| Reverb (RIR convolution) | Room | Repo uses synthetic decaying echoes; measured RIRs of *your* room are better |
| First-order tilt / high-pass EQ | Mic colour, small phone mics | Cheap, effective |
| Band-limit (4/6/8 kHz) | Codecs, low-rate devices | Matches §1.1 |
| Small time shift | Window misalignment | ±0.2 s |
| SpecAugment (time/freq masks) | Occlusion | Spectrogram cutout |
| Mixup | Soft labels | Risky with noisy weak labels |

Avoid pitch shift and time stretch for cries — f0 and tempo may carry the very signal you want. Augment only training data; evaluation houses must use fixed seeds and never be used for selection.

---

## 7. Label-free representation alignment with BABYCRY

BABYCRY-UJM-AXA: 107k cry clips, 1,000 infants, **no reason labels**, plus 175 soundgen acoustic descriptors per clip. The repo reserves 700/150/150 infants; only the 700 training infants' clips are used (77,560 aligned 2 s windows, `data/processed/babycry_aligned_v1/`).

Goal: an embedding that ignores *where/how* a cry was recorded but keeps *what the cry is*.

Proxy tasks (`scripts/align_babycry_ssl.py`, config `configs/representation_alignment/babycry_house_moco_v1.yaml`):

1. **MoCo across simulated houses.** Two views of the same clip, each through an independent simulated chain (EQ, bandwidth, reverb, home noise, gain, level). The student embedding of view 1 must match a momentum-teacher embedding of view 2 against a 4,096-key queue of other clips. Same-infant/family keys are masked out of the negatives. This is SimCLR/MoCo from vision with "recording conditions" as the nuisance.
2. **Cry-descriptor regression.** A small head predicts standardised soundgen descriptors (pitch, HNR, CPP, roughness, entropy, AM/FM modulation, dominant frequency, voicing) from the *degraded* view; missing values are masked. Loudness, high-band and MFCC columns are excluded because they mostly encode the recording. This anchors the representation to physical cry properties and prevents collapse onto trivial invariances.
3. **Deliberately not used: infant-ID classification.** It would build voice-identity features that do not help a new baby in a new house.

Trainable: last 2 AST blocks + final layer norm. Unlabelled five-class training clips join the pool; validation/test clips never do.

Success criteria (compare with `artifacts/representation_alignment/eval_baseline_v1`):
- smaller clean → simulated-house drop,
- lower source-probe AUC,
- clean five-class probe not worse.

---

## 8. From model to "works in my house"

1. **Detection first.** Cry/non-cry with onset, offset, duration and abstention is the dependable feature; reason estimates belong in a labelled research mode until home evidence exists.
2. **Streaming.** Microphone → AudioWorklet frames (`app/static/audio-worklet.js`) → ring buffer → 2 s windows every 0.5–1 s → detector → reason head only on confident cry windows → temporal smoothing (`src/infant_cry/inference/smoothing.py`) → abstain below threshold (`reason_confidence_threshold` in `configs/inference.yaml`).
3. **Identical preprocessing at inference.** Band-limit, max-energy window, RMS normalisation, 16 kHz. A mismatch here is the audio version of forgetting ImageNet normalisation.
4. **Collect target-home data** — nothing replaces it:
   - Record with the actual device in the actual room over several days; keep later sessions untouched as the final test.
   - Earlier sessions may be used unlabelled for alignment or with few labels for adaptation; report that as *same-home temporal generalisation*, not unseen-infant generalisation.
   - Record the room impulse response (balloon pop or sine sweep) and background noise; use them as augmentation.
   - Label with the observed resolution ("fed → stopped crying"), which is stronger evidence than a guess made while the baby cries.
   - Never upload raw audio or infant identifiers to external services.

---

## 9. Checklist for a new experiment

- [ ] Plot spectrograms of each source side by side (empty bands, padding, silence, clipping).
- [ ] Tabulate per-source sample rate, duration, peak, RMS, leading silence, codec.
- [ ] Run a source probe on the embeddings; report AUC.
- [ ] Build family groups; verify no family spans partitions.
- [ ] Report per-class and per-source metrics with majority and shuffled-label baselines.
- [ ] Evaluate under simulated (and, when available, real) house conditions.
- [ ] New output directory, pinned split SHA-256, test partition untouched.
- [ ] Same preprocessing for training and inference.
- [ ] `make test` and `make lint`; synthetic test fixtures are never results.

---

## 10. Repository map

| Topic | Location |
|---|---|
| Shortcut / leakage audit | `scripts/grouped_cv_five_class.py`, `reports/FIVE_CLASS_SHORTCUT_AUDIT_V1.md` |
| Format alignment + family split | `scripts/build_aligned_five_class.py`, `data/splits/aligned_five_class_v1.parquet` |
| Aligned-data frozen checks | `scripts/check_aligned_five_class.py`, `reports/ALIGNED_FIVE_CLASS_V1_REPORT.md` |
| BABYCRY window extraction | `scripts/prepare_babycry_aligned.py` |
| Label-free alignment | `scripts/align_babycry_ssl.py`, `configs/representation_alignment/` |
| Robustness evaluation | `scripts/evaluate_alignment.py` |
| Home augmentation | `src/infant_cry/augmentation/home.py` |
| Supervised AST trainer | `src/infant_cry/train.py`, `configs/experiments/` |
| Streaming inference / app | `src/infant_cry/inference/`, `app/` |
| Home protocol | `reports/HOME_GENERALIZATION_RESEARCH.md`, `configs/evaluation/home_generalization.yaml` |

## 11. Further reading

- Gong, Chung, Glass — *AST: Audio Spectrogram Transformer* (Interspeech 2021)
- Chen et al. — *WavLM* (IEEE JSTSP 2022); Baevski et al. — *wav2vec 2.0* (NeurIPS 2020)
- Park et al. — *SpecAugment* (Interspeech 2019)
- He et al. — *MoCo* (CVPR 2020); Niizumi et al. — *BYOL for Audio* (IJCNN 2021)
- Geirhos et al. — *Shortcut Learning in Deep Neural Networks* (Nature MI 2020)
- Griffin & Lim — *Signal estimation from modified short-time Fourier transform* (1984)
- Anikin — *soundgen* R package documentation (the BABYCRY descriptors)
