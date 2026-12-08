"""Render verified local investigation artifacts into a reproducible research report."""

import json
import pandas as pd
from infant_cry.common import ROOT, write_json


def table(frame):
    frame = frame.copy().fillna("N/A")

    def cell(x):
        return f"{x:.4f}" if isinstance(x, float) else str(x).replace("|", "/")

    return "\n".join(
        [
            "| " + " | ".join(map(str, frame.columns)) + " |",
            "| " + " | ".join(["---"] * len(frame.columns)) + " |",
        ]
        + [
            "| " + " | ".join(cell(v) for v in row) + " |"
            for row in frame.itertuples(index=False, name=None)
        ]
    )


def main():
    root = ROOT / "artifacts/data_centric/v1"

    def load(p):
        return json.loads((root / p).read_text())

    results = load("benchmark/results.json")
    comparison = pd.read_csv(root / "benchmark/comparison.csv")
    bestcv = max(results, key=lambda r: r["inner_cv_macro_f1"])
    bestval = max(results, key=lambda r: r["macro_f1"])
    full = load("provenance/full_inventory_conflict_summary.json")
    integrity = load("provenance/integrity_summary.json")
    rep = load("representations/metrics.json")
    perclass = [
        {
            "features": r["features"],
            "classifier": r["classifier"],
            "balanced": r["balanced"],
            "class": label,
            **values,
        }
        for r in results
        for label, values in r["per_class"].items()
    ]
    pd.DataFrame(perclass).to_csv(root / "benchmark/per_class_metrics.csv", index=False)
    counts = pd.read_csv(root / "provenance/development_counts.csv")
    sources = pd.read_csv(root / "representations/class_source_counts.csv")
    representation = pd.DataFrame(
        [
            {
                "features": k,
                "class silhouette": v["silhouette_train_class"],
                "source silhouette": v["silhouette_train_dataset"],
                "reason CV balanced accuracy": v["predictability"]["normalized_label"][
                    "training_group_cv_balanced_accuracy"
                ],
                "source CV balanced accuracy": v["predictability"]["dataset_name"][
                    "training_group_cv_balanced_accuracy"
                ],
                "reason above-chance score": v["predictability"]["normalized_label"][
                    "normalized_above_chance"
                ],
                "source above-chance score": v["predictability"]["dataset_name"][
                    "normalized_above_chance"
                ],
            }
            for k, v in rep.items()
        ]
    )
    perbest = pd.DataFrame([{"class": k, **v} for k, v in bestcv["per_class"].items()])
    highest = pd.DataFrame([{"class": k, **v} for k, v in bestval["per_class"].items()])
    overlap = pd.read_csv(root / "provenance/decoded_overlap.csv").rename(
        columns={"Unnamed: 0": "dataset"}
    )
    report = f"""# BoboCry: data quality and frozen representation investigation

Research date: 2026-12-03. No additional AST fine-tuning was launched. Existing checkpoints, raw sources, annotations, and the pinned split were preserved. Independent test predictions were neither generated nor used for selection.

## Findings and scope

- Audited all **345 conflicting duplicate groups**, expanded beyond the five-class discovery filter to **{full["member_rows"]} original files**. All 345 groups are identical at native decoded PCM level, before our resampling or preprocessing. File checksums and canonical decoded hashes were recomputed.
- The initial five-class audit contained 1,028 members and 338 Donate a Cry matches. The full-inventory audit adds eight out-of-task members: seven Donate a Cry `ch` files and one Kaggle `cold_hot` file. **All 345 groups now have a Donate a Cry member.** This establishes shared lineage, not temporal ownership or correct labels.
- All 990 development rows received deterministic frozen AST, MFCC, acoustic and combined features. Completed **56 classical comparisons** with training-only grouped inner CV and one validation evaluation per predeclared combination.
- All eight discomfort validation files correspond to only **four** recording groups; twelve tired files correspond to **eight**. No verified infant identifiers exist for these development rows.
- Minority-class problems persist. The training-CV-selected comparator recognizes **0/8 discomfort and 0/12 tired** validation files. The highest *observed* validation score comes from a different comparator and is not an independent model-selection result.
- Local annotation workbench implemented and browser-tested. Review histories are separate and append-only. No original annotation was corrected automatically.

## Provenance and conflicting annotations

Primary audit: [full-inventory conflict records](../artifacts/data_centric/v1/provenance/conflict_groups_full_inventory.jsonl). Each group includes original paths, dataset source, original and normalized labels, byte and native/canonical PCM hashes, original metadata, annotation evidence, source-field conflicts, potential original corpus, and an unresolved disposition. The [five-class audit](../artifacts/data_centric/v1/provenance/conflict_groups.jsonl) is retained, along with [member table](../artifacts/data_centric/v1/provenance/conflict_members.parquet) and [expanded summary](../artifacts/data_centric/v1/provenance/full_inventory_conflict_summary.json).

**Verified:** the five-class parser outputs agree with the documented source rules for all 1,028 initial members. Conflicts already exist in the downloaded sources. They are not produced by model predictions, resampling, or majority-vote normalization. There are seven filename-versus-folder disagreements in the initial audit. The expanded audit additionally exposes seven original Donate a Cry files tagged `ch` (temperature discomfort) inside its `discomfort` folder. Donate a Cry parsing follows the filename tag; Kaggle parsing follows its category folder. Consequently source-field selection contributes to disagreement where the upstream source itself supplies inconsistent fields. Neither field is proven correct.

**Unresolved:** why the repackager assigned contradictory folders, whether a source annotation was accidental, and the true crying context. Historical intent cannot be reconstructed from audio hashes. Proposed action is provenance review with dataset owners and quarantine of conflicts, not choosing the majority label or the model prediction. Raw files and both annotation fields remain intact. The original conflict exclusion remains in force for supervised development.

[Donate a Cry's official repository](https://github.com/gveres/donateacry-corpus) documents contributor-supplied suspected reasons and app installation identifiers; an installation UUID is not a verified infant identifier. The [Kaggle collection](https://www.kaggle.com/datasets/mennaahmed23/baby-crying-sounds-dataset) is substantially repackaged Donate a Cry audio: 457 canonical PCM hashes are shared. Its downloaded metadata does not establish independent annotation provenance or a verified redistribution license. Do not treat these sources as independent validation corpora.

## Exact and near overlap

Canonical decoded overlap below counts unique shared hashes, not all pair combinations. Diagonal entries are unique hashes within each inventory. N/A means no acquired audio; it does not mean independence.

{table(overlap)}

Separate [byte-exact matrix](../artifacts/data_centric/v1/provenance/exact_file_overlap.csv), [decoded matrix](../artifacts/data_centric/v1/provenance/decoded_overlap.csv), [near-match matrix](../artifacts/data_centric/v1/provenance/near_overlap_candidates.csv), and rendered heatmaps are saved in the provenance folder. Feature-only Donate a Cry CSVs and images are not audio inventories and cannot receive audio-overlap counts.

The full-recording near search confirmed **457 additional unequal-hash pairs**, all Donate a Cry↔Kaggle, with absolute waveform correlation ≥0.995 after ≤100 ms alignment at 8 kHz. These are pair counts, not 457 new unique recording identities, and must not be added directly to 457 exact hashes. Candidate retrieval uses both directions, three spectral/envelope neighbors, cosine distance ≤0.05, duration difference ≤5%, and a 10,000-pair cap (not reached). No near candidate was confirmed for other available source pairs.

Scope: 28,555 unique dataset/PCM entries were fingerprinted; one Donate a Cry CAF file failed decoding with empty/nonfinite audio and is recorded in [failures](../artifacts/data_centric/v1/provenance/near_decode_failures.json). It is outside development. Full-recording matching can miss cropped, subsequence, or heavily transformed reuse; zero detected overlap is not proof of independence.

## Splitting integrity

Pinned split SHA256: `{integrity["split_sha256"]}`. It remains unchanged. Model work uses train 810 / validation 180 only; the 181-row test partition remains unevaluated. Hash/recording duplication audits may inspect test-associated source metadata/audio solely to prevent leakage, without prediction or hyperparameter decisions.

No shared sample IDs, exact PCM groups, or connected recording groups cross development partitions. Of 457 near pairs, 112 have both equivalent PCM groups represented in the pinned split: **0 cross partitions**, and **0 cross training inner-CV folds**. See [integrity summary](../artifacts/data_centric/v1/provenance/integrity_summary.json) and [all near-pair partition assignments](../artifacts/data_centric/v1/provenance/near_partition_groups.json).

Strict infant mode excludes all 990 development rows, leaving zero eligible rows and zero verified infants. Relaxed recording-group mode retains 990 rows but cannot establish infant independence. The app excludes pinned test recordings plus known exact, recording-level, and detected near equivalents. Existing raw copies within a partition are retained to preserve the controlled comparison; they inflate row counts relative to independent recordings. A future deduplicated benchmark must use a separately versioned protocol.

{table(counts)}

Original source distribution:

{table(sources)}

## Frozen feature extraction and reuse

[Encoder implementation](../src/infant_cry/research/features.py) and [general CLI](../scripts/extract_frozen_embeddings.py) cache content-addressed NumPy vectors. The namespace includes model file hashes/revision, preprocessing configuration and source hashes, encoder source hash, library versions, and source-file SHA256. Source bytes are checked before using a cache hit. Metadata retains labels, datasets, sample IDs, recording/duplicate groups and pinned partition. Configurations or model versions cannot silently reuse the same namespace.

- **AST:** original AudioSet pretrained backbone, revision `f826b80d28226b62986cc218e5cec390b1096902`, eval mode, all parameters frozen, official feature extractor, mono 16 kHz, deterministic five-second windows and mean window embeddings, 768 dimensions. No cry-task fine-tuned encoder is substituted.
- **MFCC:** 48 whole-recording statistics from the existing versioned SciPy implementation (20 MFCC means/stds plus centroid, bandwidth, ZCR and RMS means/stds).
- **Acoustic:** MFCC plus eight autocorrelation-pitch/harmonicity/level descriptors, 56 dimensions. F0 is an exploratory 80–1500 Hz proxy, not a validated infant pitch measurement. Zero F0 with zero voiced fraction means no accepted voiced frames, not a physiological claim.
- **Combined:** frozen AST + acoustic descriptors, 824 dimensions.
- **Wav2Vec2:** implemented optional frozen adapter; local tiny-model deterministic technical test passed. A full pretrained Wav2Vec2 benchmark was not run. Its window pooling includes padded frames; compare preprocessing explicitly before future use.
- **BEATs:** deferred. The [official Microsoft code and weight share](https://github.com/microsoft/unilm/tree/master/beats) were investigated; the public share landing page loaded, but direct weight acquisition returned HTTP 401. No restrictions were bypassed, unofficial weights substituted, or unverified embeddings reported. An authenticated authorized download and reviewed adapter remain required.

Artifacts: [feature metadata](../artifacts/data_centric/v1/features/metadata.parquet), arrays, [cache specifications](../artifacts/data_centric/v1/features/cache_report.json), and [cache verification](../artifacts/data_centric/v1/cache_verification.json). Initial extraction reused 93 duplicate-byte entries per encoder. A separate actual-recording check obtained five cache hits for both AST/MFCC and exactly zero difference between freshly extracted and cached vectors for the checked recording. This is a deterministic check on that recording, not an exhaustive cross-device equivalence claim.

## Classical benchmark protocol and results

Predeclared 4 representations × 7 classifiers × weighted/unweighted = 56 combinations. Three-fold StratifiedGroupKFold on training rows only; groups connect recording IDs and decoded duplicates. Two candidate hyperparameters per model; choose mean inner-CV Macro F1. Scaler and optional PCA (64 components when input dimension >64) fit within each training fold, then refit only on all training data for final validation. Weighted variants use inverse-frequency training-fold sample weights; kNN uses training-fold-only replacement oversampling. MLP early stopping is disabled to avoid an ungrouped internal validation split. No augmentation or test optimization is performed.

[Protocol](../artifacts/data_centric/v1/benchmark/protocol.json), [all comparisons](../artifacts/data_centric/v1/benchmark/comparison.csv), [all 280 per-class reports](../artifacts/data_centric/v1/benchmark/per_class_metrics.csv), per-trial JSON with inner scores/warning counts, and prediction arrays are saved locally. Timing reports CV search and final fit separately. Prediction latency excludes audio extraction and transformation; these are cached-feature CPU classifier timings, not application end-to-end latency. Some fits emitted warnings; counts are retained but individual messages were not persisted, so their causes require inspection before future use. No grid was expanded in response to validation scores.

**Selection by training CV:** balanced acoustic RBF SVM, C=10, inner-CV Macro F1 **{bestcv["inner_cv_macro_f1"]:.4f}**. Validation Macro F1 **{bestcv["macro_f1"]:.4f}**, balanced accuracy **{bestcv["balanced_accuracy"]:.4f}**. This fails both minority classes:

{table(perbest)}

**Descriptive highest validation observation (not a validated winner):** balanced combined-feature Random Forest, depth 5, inner-CV F1 {bestval["inner_cv_macro_f1"]:.4f}, validation F1 **{bestval["macro_f1"]:.4f}**, balanced accuracy {bestval["balanced_accuracy"]:.4f}. Its 3/8 correct discomfort files are all versions of **one recording group**, while 2/12 tired files are two groups. This does not establish a general solution. Selecting this configuration because it tops 56 validation comparisons would introduce selection bias.

{table(highest)}

All predeclared comparisons (balanced = training weighting/oversampling as specified):

{table(comparison[["features", "classifier", "balanced", "inner_cv_macro_f1", "macro_f1", "balanced_accuracy", "selection_seconds", "fit_seconds", "inference_ms_per_recording"]])}

## Acoustic representation analysis

{table(representation)}

Reason/source chance balanced accuracies are 0.2/0.5. Above-chance score is `(balanced_accuracy − chance)/(1 − chance)`; raw two-class and five-class accuracies should not be equated. Frozen AST source score 0.509 exceeds reason score 0.298 under the same grouped training folds and fixed balanced linear probe. A label-only source probe already achieves balanced accuracy **0.6754**, versus AST **0.7545**; therefore label/source composition explains part of source predictability. These results suggest dataset effects, not a causal demonstration that source dominates all cry information.

Frozen AST class silhouette is **−0.0523** and source silhouette **0.0213** (training-standardized cosine geometry). Silhouette depends on scaling, imbalance and distribution shape; it is not a proof that no useful classifier exists. Mean five-neighbor label purity for validation discomfort is **0.0000**, tired **0.0167**, hungry **0.7986**. Neighbors are always training recordings, excluding the same connected recording/PCM component for training queries.

[PCA and UMAP plots](../artifacts/data_centric/v1/representations/) are colored separately by cry reason, source dataset, duration, and recording-condition metadata. PCA/UMAP fit training features only; validation points are transformed afterward. Recording conditions are unavailable in this development manifest, so that panel explicitly displays unavailable. No infant-colored plot is fabricated. Class centroid cosine matrices, sampled within/between-class distance CSVs/histograms excluding same recording groups, group-aware nearest-neighbor records, source-association controls and audio-level summaries are preserved. Visual clusters are exploratory, not proof of separability.

## Twenty minority validation recordings

[Per-recording dossier](../artifacts/data_centric/v1/minority/records.json) includes all eight discomfort and twelve tired rows, original source metadata and labels, waveform/spectrogram PNG, pitch/harmonic/RMS/MFCC/spectral statistics, five nearest training recordings and distances, plus raw logits, raw probabilities and calibrated probabilities from all six controlled AST best checkpoints. Saved validation logits were matched against each run's exact sample ordering and label vector; no inference was run on test. Temperature calibration was fitted/evaluated on the same validation partition and is reported as apparent calibration.

[Six-model confusion summary](../artifacts/data_centric/v1/minority/confusion_summary.csv): every controlled model sends all eight discomfort files and eleven of twelve tired files to hungry. Four-group/eight-group support and weak source provenance prevent broad inference about these categories. Some recordings are extremely quiet: one discomfort file has RMS about 0.000095 (−80.5 dBFS), another 0.00272; low-level tired recordings also occur. These measured conditions warrant listening and acquisition review, not automatic exclusion or relabeling. Waveform display may autoscale for visibility, with the factor shown; audio and model inputs are not amplified by the workbench.

## Independent evaluation and annotation strategy

| Source | Identity evidence | Compatible everyday reason labels | Independence / acquisition |
| --- | --- | --- | --- |
| Donate a Cry | Installation UUID, not verified infant | Five selected weak contributor labels; additional tags preserved | Original/reencoded variants; source-field discrepancies. ODbL/DbCL terms. |
| Kaggle baby crying | No verified infant IDs | Folder labels, weak/unclear provenance | 457 shared PCM hashes with Donate a Cry; substantial repackaging. License/provenance clarification needed. |
| CryCeleb2023 | Source-provided anonymous baby_id, birth/discharge and partitions | No everyday reason labels | 26,093 local segments; metadata has 946 ID strings (train 586/dev 40/test 320), but card reports 786 infants. Request clarification before interpreting unique-infant counts; preserve source grouping conservatively. Access gate and CC-BY-NC-ND terms. |
| AxonData public snapshot | No verified infant IDs locally | No cry-reason labels | 18 local audio examples, not the commercial full collection. No detected cross-source overlap under this audit. Obtain contextual/identity metadata and full access terms from owner. |
| ICSD | No verified infant identity in four downloaded demo clips | Event detection, not verified reason categories | Full collection remains access-restricted. Owner permission/access terms apply; no redistribution assumption. |
| Baby Chillanto | Not acquired; identity structure unverified | Clinical research labels must remain separate; everyday compatibility unverified | Request institutional permission and documentation from original owners. No independent benchmark can be asserted without authorized data. |
| Donate a Cry features | Derived-feature lineage suspected; no identity proof | CSV labels only | Do not treat as independent from original corpus or mix rows into a separate test source. |

Primary references: [CryCeleb card](https://huggingface.co/datasets/Ubenwa/CryCeleb2023), [ICSD official dataset](https://huggingface.co/datasets/QingyuLiu1/ICSD), [AxonData source](https://huggingface.co/datasets/AxonData/infant-cry-detection-dataset), [INAOE research group](https://ccc.inaoep.mx/~kargaxxi/). Local metadata discrepancies are detailed in [identity audit](../artifacts/data_centric/v1/provenance/identity_audit.json).

No acquired dataset provides both verified infant identity and genuinely independent, compatible everyday-reason annotations. Therefore no dataset-holdout experiment is presented as independent generalization. CryCeleb is potentially useful for identity-aware representation research, not a reason-label test set.

Recommended next data work: ask owners for annotation lineage and pseudonymous identity continuity; review all conflicting groups with access to recording context; distinguish uncertain acoustic labels from caregiver-observed circumstances. For new collection, require appropriate caregiver consent, pseudonymous infant IDs, access-controlled storage, deletion/withdrawal procedures, and contemporaneous contextual annotations. Predefine unknown/ambiguous states and collect different conditions per infant so devices/environments do not proxy labels. Reserve unseen infants/sites before model selection. Audio-only reviewers cannot confirm hunger, discomfort, tiredness or medical conditions from sound alone.

## Local Dataset Explorer and verification

Run `.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`, then open `http://localhost:8000/#datasets`. Stop/restart an older server to load the updated routes. The final default server is not exposed publicly. Optional `CRY_REVIEW_DB`, `CRY_RESEARCH_MANIFEST` and `CRY_DATA_ROOT` configure local paths.

Endpoints: `GET /api/explorer/samples`, `/sample/{{sample_id}}`, `/audio/{{sample_id}}`, `/visualization/{{sample_id}}`; `POST /api/explorer/review/{{sample_id}}`. Features include dataset/label/status/conflict filters, pagination, sample-ID lookup, manual playback, waveform/spectrogram, immutable source metadata, duplicate variants, nearest training audio, six-model minority probabilities and versioned notes/history. Statuses: unreviewed, reviewed, ambiguous, poor_audio_quality, conflicting_annotation, needs_independent_verification, excluded. Review status does **not** silently change the pinned split or training labels.

Reviews use append-only SQLite events and separate per-revision JSON manifests in `data/annotations/`; concurrent stale edits return 409. Audio routes accept catalog IDs, enforce the dataset root and local/same-origin access, and never accept arbitrary file paths. No recordings are sent to external services. QA review entries were written only to a temporary database, not the actual annotation manifest.

Automated tests cover cache reuse/content-change detection, preprocessing fingerprints, train-only scaling, Wav2Vec2 adapter eval/freeze/determinism, append-only history/concurrent edits, filters, audio/visualization, path/origin restrictions, and hiding test equivalents, alongside the existing training/inference suite. Exact final test/lint outcomes are in [verification](../artifacts/data_centric/v1/verification.json).

Chromium checks cover filtering/pagination, known-sample lookup, playback/pause, plots, neighbors, model probabilities, conflicting provenance, temporary review history, and mobile overflow. No browser JS errors were observed. [Desktop screenshot](../design/implementation/dataset-explorer-desktop.png), [mobile screenshot](../design/implementation/dataset-explorer-mobile.png). Human listening quality and substantive annotation review remain manual.

## Execution status and remaining limits

**Executed:** full 345-group provenance expansion, available-source exact/near scan, 990-row frozen extraction/cache verification, 56 classical comparisons, representation analyses, 20-case six-model dossiers, browser/API tests. **Preserved:** raw data, six controlled experiments/checkpoints, pinned partitions and original labels. **Implemented but not benchmarked:** full-size Wav2Vec2 adapter. **Blocked/deferred:** authorized BEATs weights/adapter, missing/restricted datasets, verified infant identity for reason data, independent reason evaluation, human contextual annotation review.

Do not resume expensive fine-tuning on the premise that a different optimizer will resolve annotation ambiguity. First obtain provenance clarification, use the local review workflow, and define a separate deduplicated, infant-aware collection/evaluation protocol. The highest validation score in this report is descriptive and is not a deployment recommendation.
"""
    path = ROOT / "reports/DATA_CENTRIC_RESEARCH_REPORT.md"
    path.write_text(report)
    write_json(
        root / "report_summary.json",
        {
            "conflict_groups": 345,
            "conflict_files": 1036,
            "classical_comparisons": 56,
            "training_cv_choice": {
                k: bestcv[k]
                for k in ["features", "classifier", "balanced", "inner_cv_macro_f1", "macro_f1"]
            },
            "descriptive_validation_max": {
                k: bestval[k] for k in ["features", "classifier", "balanced", "macro_f1"]
            },
            "independent_test_evaluated": False,
        },
    )
    print(path)


if __name__ == "__main__":
    main()
