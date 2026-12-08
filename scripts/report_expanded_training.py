"""Consolidate actual completed runs, eligibility evidence, and explicit blockers."""

import json
import pandas as pd
from infant_cry.common import ROOT, write_json


def table(columns, rows):
    return "\n".join(
        ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
        + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    )


def main():
    base = ROOT / "artifacts/expanded"
    dec = json.loads((base / "eligibility/decisions.json").read_text())
    runs = []
    for name in ["cryceleb_ssl_1k_v1", "cryceleb_ssl_5k_v1", "cryceleb_ssl_full_v1"]:
        folder = ROOT / "artifacts/domain_adaptation" / name
        s = json.loads((folder / "summary.json").read_text())
        h = pd.read_csv(folder / "history.csv")
        runs.append(
            {
                "name": name,
                **s,
                "loss_first50": float(h.loss.head(50).mean()),
                "loss_last50": float(h.loss.tail(50).mean()),
            }
        )
    comp = json.loads((base / "representation_comparison_v1/comparison.json").read_text())
    identity = json.loads((base / "identity_probe_v1/results.json").read_text())
    gpu = pd.read_csv(base / "gpu_telemetry.csv")
    training_seconds = sum(r["duration_seconds"] for r in runs)
    models = []
    for name, r in comp["results"].items():
        m = r["raw"]
        models.append(
            [
                name,
                f"{m['accuracy']:.4f}",
                f"{m['macro_f1']:.4f}",
                f"{m['balanced_accuracy']:.4f}",
                f"{m['per_class']['discomfort']['recall']:.4f}",
                f"{m['per_class']['tired']['recall']:.4f}",
                f"{m['nll']:.4f}",
                f"{m['ece_10_bins']:.4f}",
                f"{m['brier']:.4f}",
            ]
        )
    original = comp["results"]["original_ast"]
    adapted = comp["results"]["adapted_ast"]
    delta = adapted["raw"]["macro_f1"] - original["raw"]["macro_f1"]
    runrows = [
        [
            r["name"],
            r["processed_recordings"],
            r["processed_source_infants"],
            r["optimizer_updates"],
            f"{r['duration_seconds']:.1f}",
            f"{r['peak_gpu_bytes'] / 2**20:.1f}",
            f"[W&B]({r['wandb_url']})",
        ]
        for r in runs
    ]
    calibration = []
    for name, r in comp["results"].items():
        calibration.append(
            [
                name,
                *[
                    f"{r[phase][key]:.4f}"
                    for phase in ["raw", "calibrated"]
                    for key in ["nll", "ece_10_bins", "brier"]
                ],
            ]
        )
    perclass = []
    for name, r in comp["results"].items():
        for label in ["hungry", "belly_pain", "burping", "discomfort", "tired"]:
            v = r["raw"]["per_class"][label]
            perclass.append(
                [
                    name,
                    label,
                    f"{v['precision']:.4f}",
                    f"{v['recall']:.4f}",
                    f"{v['f1-score']:.4f}",
                    int(v["support"]),
                ]
            )
    pd.DataFrame(
        perclass, columns=["representation", "label", "precision", "recall", "f1", "support"]
    ).to_csv(base / "per_class_comparison.csv", index=False)
    representations = []
    for name, r in comp["results"].items():
        representations.append(
            [
                name,
                f"{r['neighbor_purity']['discomfort']:.4f}",
                f"{r['neighbor_purity']['tired']:.4f}",
                f"{r['source_train_group_cv_balanced_accuracy']:.4f}",
                f"{r['recording_group']['macro_f1']:.4f}",
            ]
        )
    text = f"""# Expanded dataset training — executed results

## What actually trained

Completed sequential **1k → 5k → full CryCeleb adaptation** on the RTX 3060. The final pool contains **13,417 unique clips from 441 source infants**. The three stages process 19,417 clip presentations in total; the smaller stages are subsets of the full pool, not additional unique recordings. The old 810-row training set then fits fixed frozen-feature linear classifiers. Thus 14,227 distinct manifest rows participate in adaptation or supervised fitting, with duplicates within the historical 810-row set retained for comparability.

No Enes or DBL supervised training occurred: their licensing gates remain unresolved. No multi-task training occurred because only one annotated task remains eligible. These are explicit blockers, not fabricated completed experiments.

{table(["Run", "Clips processed", "Source infants", "Optimizer updates", "Training/saving seconds", "Peak PyTorch MiB", "Tracking"], runrows)}

Total measured adaptation training/saving time: **{training_seconds:.1f} seconds ({training_seconds / 60:.2f} minutes)**, within the configured **7,200-second** budget. Downstream feature extraction/probes are separately timed in `artifacts/expanded/downstream_execution.json`. These are one-pass stages, not 20-epoch convergence claims. No reason-class performance is inferred from contrastive loss.

## Eligibility evidence and exclusions

- **Enes release resolved:** all five local nested ZIP SHA256 values match official OSF file records, including EnesBabyCries1A/1B. Source: [OSF metadata](https://api.osf.io/v2/nodes/ru7na/files/osfstorage/). This does not establish a different EnesBabyCries2 release.
- **Enes permission unresolved:** the [official node API](https://api.osf.io/v2/nodes/ru7na/) explicitly returns `node_license: null`; its wiki is empty. The bundled materials provide no explicit recording/model-training license. Public access and the associated article's license are not treated as blanket permission for separately hosted infant recordings. Obtain an owner permission statement or explicit dataset license covering these files and research training. E1–E4 remain blocked.
- **DBL blocked:** [Mendeley v2](https://data.mendeley.com/datasets/x493z8nmwc/2) declares CC BY 4.0, but its source description includes instructional-video, online-video, CryCeleb-derived and volunteer streams. The release-wide declaration does not resolve underlying rights or per-file lineage. Numeric clip IDs are not verified infant IDs. No DBL split/performance is presented as independent.
- **CryCeleb locally eligible:** authenticated official card and existing access agreement confirm noncommercial CC BY-NC-ND use. [License section 2(a)(1)(B)](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en) permits producing/reproducing adapted material for noncommercial purposes, not sharing it. This run keeps recordings and checkpoints local; it does not assert permission to redistribute learned artifacts or decide whether a particular weight file legally constitutes adapted material.

Evidence snapshots/checksums and decisions: [eligibility directory](../artifacts/expanded/eligibility/). No existing audio was downloaded again. No permissions were bypassed.

The previous 17,912-clip pool was conservatively reduced by **4,495 additional clips**: every source infant associated with any known DBL exact match is excluded, not just the matching file. The mapping finds 165 linked infants across official partitions; 145 occur in the prior training pool (586 → 441). Final manifests, exclusion reasons and hashes are at [expanded_v1](../data/domain_adaptation/expanded_v1/).

Official CryCeleb validation/test infants, original historical evaluation recordings, and known exact overlaps are excluded. Same-infant negatives are masked, conservatively covering overlapping source segments within an infant. Unknown cross-dataset infant identities and unrecognized cropped copies remain unresolved. **DBL evaluation is prohibited after this adaptation** until complete lineage can be verified; no DBL evaluation subset was used or declared independent.

## Recording groups and Enes reservations

CryCeleb `recording_id` currently identifies individual expiration clips. Counts of 1,000/5,000/13,417 are therefore **clip groups**, not verified original continuous recordings. Conservative source infant+birth/discharge period groups number **478/684/699**, respectively. Anonymous source IDs are grouping evidence, not an attempt to identify children.

The Enes 15,123/4,181/3,129 reservations remain unchanged. The reserved 22,433 clips map exactly to **504 source bouts**: train 327, validation 103, test 74. No parent file is missing; no parent or source infant crosses partitions. All 677 original bouts remain immutable. A separate bout manifest supports deterministic five-second window extraction and bout-level aggregation, rather than counting a bout and its children as independent observations. This preparation is not Enes training.

Hierarchical training sampling selects task/dataset → source infant (recording fallback) → parent recording → segment. Sampling/weight statistics use training rows only. Enes E1/E2/E4 cached runners include training-only infant-group CV and per-infant/bout evaluation; E3 reuses the AST Trainer with hierarchical sampling. With only four reserved validation infants, any future confidence interval will be unstable and must be described as exploratory.

## Model and adaptation implementation

AudioSet AST starts from `models/pretrained/ast`. Only the final two transformer blocks are unfrozen: **14,175,744 encoder parameters**. Physical batch 2, accumulation 8, backbone LR 5e-6, projection LR 1e-4, AdamW, CUDA AMP, clipping at 1.0, 1,024-key momentum queue, temperature 0.2, momentum 0.999. The queue supplies negatives; accumulation does not create simultaneous negatives. Same-infant negatives are excluded. Two independently augmented views use mild gain/noise and conservative windowing. Optional time shifting and spectrogram masks are implemented but were not enabled in these controlled runs. Official AST preprocessing/positional embeddings were preserved; no shorter sequence format was silently substituted.

Each next stage initializes its encoder from the preceding encoder but reinitializes projection/teacher/queue and optimizer. Saved `last.pt` contains model, optimizer, scaler, queue, processed cursor and RNG state for same-run resume. A short final accumulation is flushed; bitwise equivalence to an uninterrupted run is not claimed. OOM fallback is implemented in the stage launcher (batch 1, corresponding accumulation, new output directory), but was not needed.

The 5k pilot's training-only 24-recording check found finite losses and mean embedding standard deviation 0.8081; this justified a bounded full-pool pass as a technical stability check, not evidence of improved crying-context recognition. GPU telemetry covers the latter portion of the full stage: mean utilization **{gpu.utilization_percent.mean():.1f}%** across {len(gpu)} samples. Device-wide memory includes the desktop/browser; PyTorch peak memory above isolates this process's tensor allocator.

## Fixed downstream comparison

Exactly the historical 810 training / 180 validation rows, five original reason labels, fixed balanced Logistic Regression C=1, identical classifier/scaling procedures across representations. No validation hyperparameter search, no 56-classifier rerun, no final-test predictions. Scalers fit training only. Validation is historical comparison evidence, not an independent generalization benchmark. Raw probabilities are evaluated before apparent temperature calibration.

{table(["Representation", "Accuracy", "Macro F1", "Balanced accuracy", "Discomfort recall", "Tired recall", "NLL", "ECE", "Brier"], models)}

Adapted AST minus original AST Macro F1: **{delta:+.4f}**. This comparison alone does not establish statistically reliable improvement. Per-class metrics for all representations: [CSV](../artifacts/expanded/per_class_comparison.csv). Full counts/confusion matrices, majority baselines, recording-group metrics and raw logits are in [comparison artifacts](../artifacts/expanded/representation_comparison_v1/). The majority class is determined using training labels only.

{table(["Representation", "Discomfort 5-NN purity", "Tired 5-NN purity", "Source grouped-CV balanced accuracy", "Recording-group Macro F1"], representations)}

Source predictability is measured only within training using grouped CV. Increased source or infant-identity predictability is not evidence of better cry-reason generalization. The within-adaptation-pool identity diagnostic uses 100 source infants, three reference recordings and one distinct query each: original 1-NN accuracy **{identity["results"]["original_ast"]["identity_1nn_accuracy"]:.4f}**, adapted **{identity["results"]["adapted_ast"]["identity_1nn_accuracy"]:.4f}**. These queries were seen during self-supervised adaptation, so this is a descriptive identity-encoding check, not independent evaluation.

## Calibration and uncertainty

{table(["Representation", "Raw NLL", "Raw ECE", "Raw Brier", "Cal NLL", "Cal ECE", "Cal Brier"], calibration)}

Temperatures are fitted on the same historical validation partition: post-calibration metrics are **apparent**, not held-out calibration estimates. Each model folder includes reliability diagrams and coverage/accuracy CSV/plots. The research inference registry reads the saved temperature and uses a configurable default abstention threshold of 0.6. High confidence does not establish a true cause or infant health.

## Checkpoints, application and tracking

- `artifacts/domain_adaptation/cryceleb_ssl_1k_v1/encoder` and `last.pt`
- `artifacts/domain_adaptation/cryceleb_ssl_5k_v1/encoder` and `last.pt`
- `artifacts/domain_adaptation/cryceleb_ssl_full_v1/encoder` and `last.pt`
- `artifacts/expanded/representation_comparison_v1/adapted_ast/linear.npz` and `metadata.json` form the trained frozen-encoder reason classifier; metadata points to the full adapted encoder. [Downstream W&B run]({comp["wandb_url"]}).

The existing deployed model is unchanged. Research Mode has an explicit model selector with separate everyday/context/DBL/multi-task entries; untrained/blocked entries remain unavailable. Local routes: `GET /api/research/models`, `POST /api/research/predict?model_id=adapted_reason`. Trained models are cached after first explicit use. The updated CPU research server is available at `http://localhost:8002/#models`; standard launch remains `make serve` on localhost:8000. No microphone/audio persistence or external audio upload is added. Only aggregate experiment metrics go to W&B.

## Reproduction, continuation and blockers

The three adaptation stages are complete one-pass runs and need no resume. Existing output directories are protected. To repeat, copy a configuration under `configs/domain_adaptation/`, choose a **new output name**, and preserve its audited manifest checksum. The launcher enforces the aggregate 7,200-second budget. Exact same-run resume syntax is documented in that directory's README.

To repeat the fixed comparison into a fresh output directory:

```bash
.venv/bin/python scripts/compare_expanded_representations.py --encoder artifacts/domain_adaptation/cryceleb_ssl_full_v1/encoder --output artifacts/expanded/representation_comparison_v2
```

Do not repeatedly select hyperparameters against the historical validation set. Enes permission must be resolved before running the E1–E4 commands in [expanded configurations](../configs/experiments/expanded/README.md). DBL needs per-source rights and lineage clarification before supervised training or an evaluation split. Multi-task execution remains gated; see [multi-task report](MULTITASK_LEARNING_REPORT.md). Explicit compatible-label expansion is disabled; isolation is not tired, and DBL labels are not reasons.

Implemented but not yet verified by an eligible real-data run: Enes cached and partial trainers, multi-task runner, OOM retry, exact same-run resume, and future Enes/DBL task-specific inference. No Enes, DBL or multi-task metrics are fabricated. Final tests, lint, API/browser checks and source/split hashes are recorded in `artifacts/expanded/verification.json`.
"""
    (ROOT / "reports/EXPANDED_DATASET_TRAINING_REPORT.md").write_text(text)
    write_json(
        base / "completed_summary.json",
        {
            "runs": runs,
            "adaptation_unique_clips": 13417,
            "adaptation_source_infants": 441,
            "adaptation_seconds": training_seconds,
            "macro_f1_delta": delta,
            "test_evaluated": False,
            "eligibility": dec,
        },
    )
    old = ROOT / "reports/DOMAIN_ADAPTATION_REPORT.md"
    marker = "## Expanded execution follow-up"
    if marker not in old.read_text():
        with old.open("a") as f:
            f.write(
                "\n"
                + marker
                + "\n\nThe later GPU-accessible execution completed 1k, 5k and full 13,417-clip adaptation, with fixed downstream evaluation. The earlier CPU-smoke section above remains a historical record. See [expanded executed report](EXPANDED_DATASET_TRAINING_REPORT.md) for actual metrics, eligibility changes, checkpoint locations and limitations. Enes release checksums are now verified, but OSF licensing remains unset.\n"
            )
    print("Expanded report generated")


if __name__ == "__main__":
    main()
