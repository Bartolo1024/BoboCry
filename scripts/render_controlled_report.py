"""Render completed experiment evidence without modifying original results."""

from pathlib import Path
import pandas as pd


def table(headers, rows):
    return (
        "\n".join(
            ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
            + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
        )
        + "\n"
    )


def main():
    root = Path("artifacts/research")
    runs = pd.read_csv(root / "comparison_20261203/comparison.csv")
    counts = pd.read_csv(root / "minority_20261203/class_counts.csv")
    sources = pd.read_csv(root / "minority_20261203/class_dataset_counts.csv")
    text = """# Controlled AST experiments and minority-class research

## Execution and interpretation

Six existing controlled configurations were executed sequentially on the RTX 3060 (12 GB). Each had a 300-second training budget, 420-second hard process limit, 20-epoch ceiling and validation-Macro-F1 early stopping. The suite had a 42-minute cap. Setup, validation, calibration, checkpoint writing and W&B finalization add wall time beyond the training budget. An incomplete budget-ending epoch is discarded; the best completed-epoch checkpoint is evaluated. Actual durations and completed epochs appear below. This is an equal-time development pass, not an equal-optimizer-step or convergence comparison.

The original configs were reused with only the common budget override and explicit test-disable override. All runs used the identical SHA-256-pinned split, seed 42, pretrained AST revision, head architecture, batch size 2, gradient accumulation 4, two data-loader workers, and deterministic sliding-window validation. Loss/calibration reporting is identical across the six new runs. Original epoch-4 results are a historical reference, not a fully paired control: the original loader/crop RNG sequence and loss reporting differed. Use the new partial-control run for controlled comparisons.

Independent test evaluation stayed disabled. No original checkpoints or results were overwritten. Best-model updates within each new run are normal checkpoint selection. Outputs include config, training history, validation logits, weights, calibration metadata and W&B run URL.

## Experiment comparison (validation only)

"""
    text += table(
        [
            "Experiment",
            "Best/completed epoch",
            "Macro F1",
            "Balanced accuracy",
            "Discomfort recall",
            "Tired recall",
            "Raw NLL",
            "Calibrated NLL",
        ],
        [
            [
                r.experiment,
                f"{r.best_epoch}/{r.completed_epochs}",
                f"{r.macro_f1:.4f}",
                f"{r.balanced_accuracy:.4f}",
                f"{r.discomfort_recall:.3f}",
                f"{r.tired_recall:.3f}",
                f"{r.nll_raw:.4f}",
                f"{r.nll_calibrated:.4f}",
            ]
            for r in runs.itertuples()
        ],
    )
    text += "\nAll rows use AST and the random stratified grouping strategy (recording/duplicate groups indivisible). Initial learning rates are shown below; actual schedules are saved per epoch. Memory is peak PyTorch allocation, excluding desktop/driver memory.\n\n"
    text += table(
        [
            "Experiment",
            "Transfer",
            "Trainable parameters",
            "Backbone/head LR",
            "Balancing",
            "Peak MiB",
            "Duration sec",
            "Budget reached",
        ],
        [
            [
                r.experiment,
                r.transfer,
                r.trainable_parameters,
                f"{r.backbone_lr:g}/{r.head_lr:g}",
                r.class_balance,
                f"{r.peak_gpu_allocated_mib:.1f}",
                f"{r.training_seconds:.1f}",
                r.budget_exhausted,
            ]
            for r in runs.itertuples()
        ],
    )
    text += "\n[Complete comparison CSV](../artifacts/research/comparison_20261203/comparison.csv) includes per-class precision/recall/F1/support, seeds, split checksums, Brier scores and URLs.\n\n## Calibration and abstention\n\n"
    text += table(
        [
            "Experiment",
            "Temperature",
            "ECE before/after",
            "Brier before/after",
            "Incorrect ≥90% before/after",
        ],
        [
            [
                r.experiment,
                f"{r.temperature:.3f}",
                f"{r.ece_raw:.4f}/{r.ece_calibrated:.4f}",
                f"{r.brier_raw:.4f}/{r.brier_calibrated:.4f}",
                f"{r.incorrect_high_confidence_raw}/{r.incorrect_high_confidence_calibrated}",
            ]
            for r in runs.itertuples()
        ],
    )
    text += """
Scalar temperature is fitted by minimizing unweighted validation NLL (bounded to 0.1–10). The same validation set is used to report the before/after calibration metrics: these are **apparent calibration estimates**, not independent performance. Temperature preserves argmax labels and therefore F1/recall. ECE uses ten equal-width top-confidence bins; Brier sums squared errors across classes. Each new `best_model/metadata.json` stores temperature and calibrated status; the FastAPI engine divides logits by that temperature before softmax. A test verifies this behavior and configurable abstention.

The historical baseline was separately copied and calibrated at `artifacts/research/baseline_calibrated_20261203/model/`. Temperature 1.7247 changed NLL 0.7556 → 0.6178, ECE 0.1181 → 0.0714, Brier 0.2969 → 0.2875 and incorrect ≥90%-confidence predictions 19 → 2. The original model was unchanged.

Each run contains `reliability.png`, `calibration.json`, `coverage_accuracy.png` and `coverage_accuracy.csv`. Coverage is the fraction accepted above a threshold, and selective accuracy is measured only among accepted predictions. Class-specific coverage is included so higher overall accuracy cannot conceal abstaining on most minority recordings. Thresholds from 0 to 1 in steps of .05 are exploratory validation settings; no test threshold tuning occurred. The app setting `reason_confidence_threshold` remains configurable; no threshold or candidate was automatically deployed.

"""
    for r in runs.itertuples():
        path = f"../artifacts/experiments/{r.experiment}/split"
        text += f"### {r.experiment}\n\n![Reliability]({path}/reliability.png)\n\n![Coverage]({path}/coverage_accuracy.png)\n\n"
        coverage = pd.read_csv(
            Path("artifacts/experiments") / r.experiment / "split/coverage_accuracy.csv"
        )
        selected = coverage[
            (coverage.calibration == "after")
            & coverage.threshold.round(2).isin([0.5, 0.6, 0.7, 0.8, 0.9])
        ]
        text += table(
            ["Threshold", "Coverage", "Accepted accuracy", "Discomfort coverage", "Tired coverage"],
            [
                [
                    f"{v.threshold:.2f}",
                    f"{v.coverage:.3f}",
                    f"{v.accuracy:.3f}",
                    f"{v.discomfort_coverage:.3f}",
                    f"{v.tired_coverage:.3f}",
                ]
                for v in selected.itertuples()
            ],
        )
    text += "\n## Minority data and provenance\n\n"
    text += table(
        [
            "Partition",
            "Class",
            "Rows",
            "Unique PCM groups",
            "Verified infants",
            "Unknown infant rows",
        ],
        counts.values.tolist(),
    )
    text += "\nOriginal source distribution within the selected development data:\n\n"
    text += table(["Partition", "Class", "Dataset", "Rows"], sources.values.tolist())
    text += """
No verified infant identifiers exist for these reason samples. Unknown does not mean unique; infant independence cannot be established. Validation support is small, including only 6 unique discomfort recordings and 10 unique tired recordings. Row counts include same-partition copies, so their precision/recall estimates have high uncertainty and are not independent Bernoulli observations.

The pre-selection provenance audit found **345 exact-PCM groups with conflicting labels**, all present within the Kaggle source, of which 338 also overlap Donate a Cry. Their 1,028 conflicting rows were excluded by the existing selection pipeline; none remains in the pinned experiment split. This is direct evidence of source label inconsistency. It does not establish which conflicting label was correct. Remaining source labels are weak filename/folder annotations and are not verified causes of crying.

## Per-class validation metrics and confusions

"""
    labels = ["hungry", "belly_pain", "burping", "discomfort", "tired"]
    for _, r in runs.iterrows():
        text += f"### {r.experiment}\n\n"
        text += table(
            ["Class", "Precision", "Recall", "F1", "Support"],
            [
                [label]
                + [f"{r[label + '_' + k]:.4f}" for k in ["precision", "recall", "f1-score"]]
                + [int(r[label + "_support"])]
                for label in labels
            ],
        )
        cm = pd.read_csv(
            root / "comparison_20261203" / (r.experiment + "_confusion.csv"), index_col=0
        )
        text += "\n"
        for label in ["discomfort", "tired"]:
            total = int(cm.loc[label].sum())
            hungry = int(cm.loc[label, "hungry"])
            text += (
                f"- {label}: {hungry}/{total} ({hungry / total:.1%}) predicted hungry. Full predicted distribution: "
                + ", ".join(f"{name}={int(cm.loc[label, name])}" for name in labels)
                + ".\n"
            )
        text += "\n"
    text += """
## Exploratory embeddings

Pooled 768-dimensional embeddings were extracted from the historical best epoch-4 AST backbone for the original train+validation data only. Sliding-window embeddings are averaged per recording. PCA and UMAP are fitted on training embeddings, then validation is transformed; no labels are supplied to either reducer. UMAP uses cosine distance, 15 neighbors, min_dist .1 and seed 42. Metadata/embeddings remain local.

![PCA by class and source](../artifacts/research/embeddings_20261203/pca.png)

![UMAP by class and source](../artifacts/research/embeddings_20261203/umap.png)

Infant coloring is explicitly unavailable rather than fabricated. These projections are exploratory, not proof of separability, causality, or generalization. Same-partition duplicates can overlap; recording conditions and dataset provenance can produce apparent clusters. The backbone itself was trained with class labels, even though the projection algorithms are unsupervised.

## Split integrity and generalization limits

The pinned original split has no detected cross-partition sample-ID, recording-group, SHA-256 or exact-PCM overlap. It contains 112 groups shared by datasets, with all copies kept within a single partition. Near duplicates or undocumented recording relationships are not ruled out.

Strict infant-group feasibility was checked using only the 990-row original development pool: all 990 excluded, zero verified infants and zero eligible samples, so this mode is blocked. Relaxed grouping excluded zero, retained recording/duplicate grouping and explicitly reports infant independence unverified. Its feasibility manifests are separate and were not substituted into the controlled suite. Original test membership was not changed.

No dataset-holdout experiment was prepared: no genuinely independent label-compatible reason dataset is established. Donate a Cry and the Kaggle dataset are overlapping corpora; CryCeleb identities do not supply cry-reason labels. Further generalization claims require new independently sourced and reliably annotated data.

## Additional configurations and verification

`configs/experiments/additional/` contains balanced sampling, square-root inverse-frequency weighting, unweighted focal loss (gamma 2), reduced head LR only, and rank-8 LoRA. They were schema-validated and split-prepared, not trained. Weight calculation uses only training counts; augmentation is guarded by the training flag. Focal loss rejects simultaneous class balancing or label smoothing by default. LoRA targets inspected AST query/value projection modules; adapter backward and checkpoint save/load were verified with a tiny synthetic technical model. Synthetic tests are not research results.

Research dependencies are pinned in `requirements-research.txt`. Temperature persistence, inference application, abstention, train-only augmentation, class-weight formulas, focal-loss behavior and existing API/split tests pass. See `artifacts/research/execution_summary.json` for exact final test results. A full-size calibrated AST was also loaded in the actual inference engine on a real validation recording; the output matched softmax(logits / temperature).

## W&B runs

"""
    for r in runs.itertuples():
        text += f"- [{r.experiment}]({r.wandb_url})\n"
    text += """
## Recommended interpretation

Use validation Macro F1 and verified discomfort/tired recall together with calibration, not accuracy alone. The comparison is a small, single-seed, time-limited development pass; a marginal numerical lead is not evidence of superior generalization. If none substantially improves minority recall, prioritize reliable new minority annotations and independent subjects over repeatedly tuning this validation set. Repeated-seed, matched-update comparisons are needed before concluding that a training method is better. The test set remains reserved for a final selected method.
"""
    p = Path("reports/CONTROLLED_EXPERIMENTS_REPORT.md")
    with p.open("x") as f:
        f.write(text)
    print(p)


if __name__ == "__main__":
    main()
