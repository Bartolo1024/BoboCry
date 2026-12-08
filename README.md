# BoboCry

Research prototype for infant cry **detection** and everyday cry-**reason** estimation (`hungry`, `belly_pain`, `burping`, `discomfort`, `tired`), with a local home-monitor web app (camera + microphone, phone access over Wi-Fi).

> **Not a medical device.** Reason outputs are experimental model estimates based on parent-suspected and Dunstan-style labels, not confirmed causes of crying. Always check on the baby.

**Results:** see [docs/RESULTS.md](docs/RESULTS.md) (short summary), [docs/DOMAIN_GENERALIZATION.md](docs/DOMAIN_GENERALIZATION.md) (embedding visualizations, problems and optimization targets) and [`reports/`](reports) (full experiment write-ups). An introduction to the audio deep-learning background is in [docs/AUDIO_DEEP_LEARNING_MANUAL.md](docs/AUDIO_DEEP_LEARNING_MANUAL.md).

## Setup

Requirements: Linux or macOS, Python 3.11/3.12, FFmpeg and libsndfile; an NVIDIA GPU is recommended for training (experiments ran on an RTX 3060, 12 GB).

```bash
# system packages (Debian/Ubuntu; macOS: brew install ffmpeg libsndfile)
sudo apt-get install ffmpeg libsndfile1 git

git clone git@github.com:Bartolo1024/BoboCry.git
cd BoboCry
python3.12 scripts/setup_environment.py          # creates .venv; add --cpu for CPU-only PyTorch
.venv/bin/python scripts/setup_environment.py --check
make setup-app                                   # app dependencies + editable install
uv pip install --python .venv/bin/python -r requirements-research.txt   # optional research extras

cp .env.example .env                             # fill in only the credentials you need
make test lint
```

Data, models, checkpoints and experiment artifacts are **not** in the repository (`data/`, `models/`, `artifacts/` are git-ignored). Everything is rebuilt locally with the scripts below.

## Datasets

| Dataset | Used for | How to get it |
|---|---|---|
| [Donate a Cry](https://github.com/gveres/donateacry-corpus) | reasons (parent-suspected) | `scripts/download_datasets.py --dataset donateacry` |
| [Kaggle baby crying sounds](https://www.kaggle.com/datasets/mennaahmed23/baby-crying-sounds-dataset) | reasons | `--dataset kaggle_baby_cry` (Kaggle token) |
| [CryCeleb2023](https://huggingface.co/datasets/Ubenwa/CryCeleb2023) | representation learning | `--dataset cryceleb2023` (accept terms on HF, `hf auth login`) |
| [AxonData infant cry detection](https://huggingface.co/datasets/AxonData/infant-cry-detection-dataset) | detection | `--dataset axondata` |
| [BABYCRY-UJM-AXA](https://zenodo.org/records/19205929) (~81 GB, 1,000 newborns) | label-free representation alignment | `make download-babycry` (resumable; repeat until complete) |
| [InfantCry-DBL](https://data.mendeley.com/datasets/x493z8nmwc/2) | Dunstan categories | download the ZIP manually into `data/`, then `scripts/import_supplied_archives.py` |
| [ENES baby cries](https://osf.io/ru7na/) | auxiliary context task | download the OSF archive into `data/`, then `scripts/import_supplied_archives.py` |
| [Chillanto](https://ccc.inaoep.mx/~kargaxxi/) | medical research only | institutional access; `scripts/import_manual.py` |

```bash
.venv/bin/python scripts/download_datasets.py --list      # registry, status and access notes
.venv/bin/python scripts/download_datasets.py --all --resume
make download-babycry
make download-pretrained                                  # AudioSet AST, pinned revision
.venv/bin/python scripts/validate_datasets.py             # hashes, decode checks, manifests
```

Check each dataset's license and terms before use; `configs/datasets.yaml` records what is known per source. Downloads keep upstream names and metadata, verify checksums and never rewrite raw files. Credentials (`HF_TOKEN`, `KAGGLE_API_TOKEN`, `ROBOFLOW_API_KEY`, `WANDB_API_KEY`) are read from `.env` and must never be committed.

## Reproducing the five-class model

```bash
# family-grouped split of DaC + Kaggle + DBL with shared 2 s alignment
.venv/bin/python scripts/build_aligned_five_class.py
.venv/bin/python scripts/check_aligned_five_class.py        # source probe / shuffled-label checks
# label-free alignment on BABYCRY (MoCo + acoustic-descriptor regression, ~70 min on RTX 3060)
.venv/bin/python scripts/prepare_babycry_aligned.py
.venv/bin/python scripts/align_babycry_ssl.py --config configs/representation_alignment/babycry_house_moco_v1.yaml
# evaluation (clean + simulated houses), final house-augmented probe, deployable bundle
A=artifacts/representation_alignment
.venv/bin/python scripts/evaluate_alignment.py \
  --encoders babycry_house_moco_v1=$A/babycry_house_moco_v1/encoder --output $A/eval_babycry_house_moco_v1
.venv/bin/python scripts/train_final_five_class.py --encoder $A/babycry_house_moco_v1/encoder \
  --val-embeddings $A/eval_babycry_house_moco_v1/babycry_house_moco_v1_embeddings.npz \
  --copies 4 --output $A/final_probe_babycry_house_moco_v1_copies4
.venv/bin/python scripts/export_reason_bundle.py            # -> models/deploy/reason_aligned_v1
```

Run each script with `--help` for options. Validation only: the test partition is reserved.

## Home monitor app

```bash
make serve          # this computer only: http://localhost:8000/monitor
make serve-lan      # local network; prints the phone link with an access token
```

- Server-side capture with FFmpeg (PulseAudio/ALSA microphone, V4L2 webcam, or an RTSP camera via `CRY_STREAM_URL` in `.env`); configure in `configs/monitor.yaml`.
- Every second: AudioSet AST cry detection on the last 2 s, then the five-class model on detected cry windows; episode and last-10-minute class distributions; live camera view.
- Detected cry episodes are saved locally in `data/home_recordings/` (toggle `recording.enabled`) and can be played back and labeled on the phone; corrections are painted directly on the per-second chart. Labels are stored as the parent's judgement, with an append-only history.
- Devices other than localhost need the token (`MONITOR_TOKEN` in `.env`, or generated into `data/monitor_token`). Traffic is plain HTTP on the LAN; do not expose the port to the internet.
- Diagnose a single file through the same pipeline: `PYTHONPATH=src .venv/bin/python scripts/diagnose_clip.py clip.wav`.

## Processing and training

```bash
.venv/bin/python scripts/validate_datasets.py
.venv/bin/python scripts/prepare_splits.py
.venv/bin/python scripts/preprocess_audio.py
.venv/bin/python scripts/extract_features.py
.venv/bin/python scripts/train.py --task detection --output models/detection.npz
.venv/bin/python scripts/evaluate.py --task detection --model models/detection.npz
.venv/bin/python scripts/predict.py recording.wav --model models/detection.npz
```

For everyday reasons, use `--task reason` and a separate output model. Unknown targets are excluded, and at least two training classes are required. No model is trained on an empty corpus. Reason inference assumes a cry-positive recording; the current CLI does not implement a calibrated detection-to-reason cascade.

Validation reads every audio file, records byte and decoded-mono-PCM hashes, decode failures, duration, sample rate, clipping and near-silence measures. No SNR is invented without a noise reference. Original data is never rewritten. JSONL manifests preserve source labels, recording identities, partitions and metadata evidence.

Sources with uninspected annotation formats remain unlabeled. Add a reviewed JSONL overlay via `validate_datasets.py --overlay FILE`: each row has `path` relative to `data/raw`, `evidence`, and optional `original_label`, `detection`, `reason`, `medical_label`, `subject_group`, `source_recording`, `source_dataset`, `official_split`. Use canonical values from `configs/labels.yaml`. Preserve timestamps/events in original metadata; the prototype currently classifies whole recordings/windows, not ICSD temporal event boundaries.

Splitting joins duplicate hashes, recording IDs and subject/app IDs into connected groups. Official split conflicts fail closed. Unknown subjects are conservatively grouped by source dataset, which may leave too few groups to evaluate. App instances are imperfect infant proxies. Exact hashes cannot identify every crop or lossy transcode; unresolved ICSD provenance stays quarantined. Review source-level overlap before any cross-corpus claims.

Audio is decoded to mono 16 kHz, with five-second nonoverlapping windows and padded tails. Silence and gain are preserved. Tail padding is excluded from feature statistics. The default 48-dimensional feature vector includes 20 MFCC means/stds plus centroid, bandwidth, zero-crossing and RMS summaries. It uses an explicit SciPy/HTK-mel implementation, not Librosa's defaults. A balanced logistic regression fits its scaler on training data only and exports safe numerical NPZ weights. Evaluation reports per-class precision/recall/F1, macro/weighted summaries, balanced accuracy and confusion counts. Scores are uncalibrated.

Precomputed CSV experiments require reviewed column selection and provenance:

```bash
.venv/bin/python scripts/prepare_feature_table.py data/raw/donateacry_features/example.csv --label-column label --feature-columns mfcc1,mfcc2 --provenance data/manifests/feature_provenance.jsonl --output data/features/imported.npz
```

The example names must be replaced with actual observed columns. This prepares a separate table; it is not automatically mixed into the waveform feature manifest. Share recording groups with Donate a Cry and never treat derived rows as independent held-out samples.

## AST transfer learning and controlled research

The modular trainer supports frozen AST, partial/full fine-tuning, and optional PEFT LoRA. It saves local checkpoints, pinned splits, epoch metrics, validation logits, temperature calibration, reliability diagrams and coverage/accuracy curves. TensorBoard and optional W&B metrics logging are supported. Raw audio and infant identifiers are not uploaded to W&B.

```bash
.venv/bin/python -m infant_cry.train \
  --config configs/experiments/controlled/02_partial_control.yaml \
  --set experiment.name=my_new_control \
  --set training.max_seconds=300
```

Controlled configurations pin the original split checksum and disable independent test evaluation. Nonempty experiment directories are protected. Credentials are loaded from `.env` (`WANDB_API_KEY`); the controlled configs use online W&B tracking. See [controlled configurations](configs/experiments/controlled/README.md) and [additional balancing/LoRA configurations](configs/experiments/additional/README.md). Install optional research dependencies with `uv pip install --python .venv/bin/python -r requirements-research.txt`.

The executed bounded GPU experiments and calibration/minority findings are documented in [the controlled research report](reports/CONTROLLED_EXPERIMENTS_REPORT.md). Strict infant-independent evaluation is blocked for the selected reason data because verified infant identifiers are unavailable. These are development results, not clinical or independent generalization evidence.

The FastAPI application and AudioWorklet/WebSocket frontend are implemented. The inference engine loads the saved temperature automatically and exposes a configurable `reason_confidence_threshold` in `configs/inference.yaml`. To select a checkpoint, set `CRY_REASON_CHECKPOINT` to its model directory before starting the server. No checkpoint is deployed automatically by research scripts. Without a detector, use the explicitly labeled reason-only research mode. Local API/calibration behavior is tested; browser microphone behavior requires separate browser verification. Mobile conversion and clinical annotation models remain future work.

The earlier feature-table/logistic-regression scripts remain available as separate baseline experiments; their outputs are not interchangeable with AST model-directory checkpoints.

## Layout

`src/infant_cry/` contains acquisition, validation, audio preprocessing, acoustic/AST features, augmentation and baseline training. `scripts/` exposes the stages. `configs/` defines taxonomy and settings. `tests/` uses temporary synthetic signals strictly as software fixtures. `app/` contains the FastAPI web app and home monitor. `data/`, `models/`, `checkpoints/`, `artifacts/`, caches and credentials are ignored by Git.

Hugging Face authentication uses the same default token location as `hf auth login`. The project sets only `HF_HUB_CACHE` for downloaded repositories; it does not redirect `HF_HOME` or move login tokens.

## Data-centric investigation and annotation review

Fine-tuning is paused pending data-quality work. The [data-centric research report](reports/DATA_CENTRIC_RESEARCH_REPORT.md) records the complete 345-group conflict audit, full-inventory overlaps, 56 frozen-feature classical comparisons, representation analyses, and all 20 minority-class validation dossiers. These remain development results; the independent test set was not evaluated.

Open `http://localhost:8000/#datasets` after `make serve` for the local annotation workbench. It provides source/label/status filters, explicit audio playback, waveform/spectrogram views, duplicate provenance, nearest training recordings, and saved six-model probabilities for minority validation cases. Reviews append to `data/annotations/reviews.sqlite` and versioned JSON manifests; they never replace raw annotations or silently change the pinned split. Test recordings and known equivalent copies are excluded. Listening alone cannot establish the true crying cause.

Reusable cache extraction (choose a **new output directory**):

```bash
.venv/bin/python scripts/extract_frozen_embeddings.py \
  --manifest data/splits/controlled_ast_20261203.parquet \
  --encoder ast --checkpoint models/pretrained/ast --device cuda \
  --output artifacts/research/my_frozen_ast
```

Supported encoders: `ast`, `mfcc`, `acoustic` (MFCC + pitch/harmonic descriptors), and optional `wav2vec2`. Remote encoders require an immutable `--revision`. Test rows are always excluded. Cache namespaces include model/content/preprocessing fingerprints; existing arrays are reused after source checksum verification. AST/MFCC/acoustic were executed on real development recordings; the Wav2Vec2 adapter has a technical tiny-model test only. BEATs acquisition is blocked at the official weight-download endpoint and remains deferred.

The completed investigation scripts refuse to overwrite major output directories. `make research-report` rebuilds the report from saved results, without training or reselecting models. For a fresh investigation, explicitly version the output paths and freeze a new protocol before execution. Install `requirements-research.txt` for UMAP, then use `make test` and `make lint`.
