"""Display saved validation predictions without running new inference or touching tests."""

import argparse
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
from infant_cry.common import write_json
from infant_cry.training.monitoring import prediction_examples
from infant_cry.training.tracking import configure_credentials


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    root = Path(a.experiment)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((root / "best_model/metadata.json").read_text())
    labels = meta["labels"]
    saved = np.load(root / "best_validation_logits.npz")
    frame = pd.read_parquet(root / "split_manifest.parquet")
    frame = frame[frame.partition.eq("validation")].reset_index(drop=True)
    assert np.array_equal(saved["y"], [labels.index(k) for k in frame.normalized_label])
    temperature = meta.get("temperature", 1.0)
    raw = prediction_examples(saved["y"], saved["logits"], labels, 12)
    calibrated = prediction_examples(saved["y"], saved["logits"], labels, 12, temperature)
    rows = []
    for r, c in zip(raw, calibrated):
        rows.append(
            {
                **r,
                "calibrated_confidence": c["confidence"],
                "calibrated_probabilities": c["probabilities"],
            }
        )
    write_json(
        out / "examples.json",
        {
            "selection": "Fixed first validation rows per class, independent of correctness/confidence",
            "calibration": "temperature fitted on this validation set; apparent, not independently assessed",
            "temperature": temperature,
            "examples": rows,
        },
    )
    local = []
    for row in rows:
        item = frame.iloc[row["source_index"]]
        local.append(
            {"case": row["case"], "sample_id": item.sample_id, "audio_path": item.audio_path}
        )
    write_json(out / "local_audio_index.json", local)
    history = pd.read_csv(root / "training_history.csv")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history.epoch, history.train_loss, "o-", label="Training objective")
    ax.plot(history.epoch, history.val_nll, "o-", label="Validation NLL")
    ax.set(
        xlabel="Completed epoch",
        ylabel="Loss",
        title="Recorded epoch metrics — no inferred intermediate points",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "loss_history.png", dpi=150)
    plt.close(fig)
    body = ""
    for row in rows:
        body += (
            "<tr>"
            + "".join(
                "<td>" + html.escape(str(v)) + "</td>"
                for v in [
                    row["case"],
                    row["true_label"],
                    row["predicted_label"],
                    row["correct"],
                    f"{row['confidence']:.1%}",
                    f"{row['calibrated_confidence']:.1%}",
                ]
            )
            + "</tr>"
        )
    (out / "index.html").write_text(
        """<!doctype html><meta charset="utf-8"><title>Enes validation examples</title><style>body{background:#09090b;color:#f4f4f5;font:16px system-ui;max-width:1100px;margin:40px auto;padding:24px}td,th{padding:12px;border-bottom:1px solid #27272a;text-align:left}img{max-width:100%}p{color:#a1a1aa}table{border-collapse:collapse}</style><h1>Validation prediction examples</h1><p>Context labels are annotations, not confirmed causes. Fixed first examples per class; not selected for correctness. No test data. Calibrated confidence uses temperature fitted on this same validation set.</p><img src="loss_history.png" alt="Epoch training and validation losses"><table><tr><th>Case</th><th>Annotation</th><th>Prediction</th><th>Correct</th><th>Raw confidence</th><th>Calibrated</th></tr>"""
        + body
        + "</table><p>Full probability distributions: examples.json. Private source mapping: local_audio_index.json. No audio or infant identifiers uploaded.</p>"
    )
    if a.wandb:
        configure_credentials()
        import wandb

        prior = json.loads((root / "tracking.json").read_text())
        parts = prior["url"].split("/")
        with wandb.init(
            entity=parts[-4],
            project=parts[-3],
            name=root.parent.name + "/saved-validation-examples",
            job_type="diagnostic-report",
            dir=str(out),
            config={
                "source_run_id": prior["run_id"],
                "new_training": False,
                "test_evaluated": False,
            },
            settings=wandb.Settings(
                console="off",
                disable_git=True,
                disable_code=True,
                save_code=False,
                x_disable_meta=True,
                x_disable_stats=True,
                x_disable_machine_info=True,
            ),
        ) as run:
            run.define_metric("epoch")
            run.define_metric("train_loss", step_metric="epoch")
            run.define_metric("val_nll", step_metric="epoch")
            run.define_metric("val_macro_f1", step_metric="epoch")
            for row in history.to_dict("records"):
                run.log(row, commit=True)
            cols = [
                "case",
                "true_label",
                "predicted_label",
                "correct",
                "confidence",
                "calibrated_confidence",
                "probabilities",
                "calibrated_probabilities",
            ]
            table = [
                [json.dumps(row[k]) if "probabilities" in k else row[k] for k in cols]
                for row in rows
            ]
            run.log({"validation_examples": wandb.Table(columns=cols, data=table)}, commit=True)
            write_json(out / "tracking.json", {"url": run.url})
    print(out)


if __name__ == "__main__":
    main()
