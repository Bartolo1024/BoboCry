"""Write a live, local results report for the durable campaign; no GPU or audio upload."""

import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from infant_cry.common import ROOT


def main():
    root = ROOT / "artifacts/metric_learning/campaign_12h_v1"
    target = ROOT / "reports/LONG_METRIC_CAMPAIGN_REPORT.md"
    while True:
        try:
            state = json.loads((root / "controller.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(10)
            continue
        status = state["status"]
        try:
            os.kill(state["pid"], 0)
        except ProcessLookupError:
            if status == "running":
                status = "interrupted; resume controller with --resume"
        deadline = datetime.fromtimestamp(
            state["deadline_unix"], ZoneInfo("Europe/Warsaw")
        ).isoformat()
        lines = [
            "# Twelve-hour metric learning campaign",
            "",
            f"Status: **{status}**. Current job: `{state.get('current')}`. Deadline: {deadline}.",
            "",
            "Seven predeclared task/objective combinations are queued sequentially. Every combination has an inner-only selection phase and a full-training refit. Selection rows come exclusively from original training: source-infant grouping for Enes, recording/duplicate grouping for the five-class task. Test evaluation and automatic deployment are disabled. The original source archives and prior checkpoints are preserved.",
            "",
            "Enes: hungry / discomfort / isolation, with 15,123 reserved training and 4,181 outer-validation segments. Historical five-class task: hungry / belly_pain / burping / discomfort / tired, 810 training and 180 outer-validation rows. Do not compare Macro F1 across these different label spaces as equivalent tasks.",
            "",
            "| Completed job | Phase | Macro F1 | Balanced accuracy | Discomfort recall | Tired recall | NLL | ECE | Peak GPU MiB | W&B |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for path in sorted(root.glob("*/results.json")):
            try:
                r = json.loads(path.read_text())
                tracking = json.loads((path.parent / "tracking.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            c = r["classification"]
            pc = c["per_class"]
            phase = (
                "training-only inner"
                if path.parent.name.endswith("_select")
                else "reserved outer validation"
            )
            tired = f"{pc['tired']['recall']:.4f}" if "tired" in pc else "N/A"
            lines.append(
                f"| {path.parent.name} | {phase} | {c['macro_f1']:.4f} | {c['balanced_accuracy']:.4f} | {pc['discomfort']['recall']:.4f} | {tired} | {c['nll']:.4f} | {c['ece_10_bins']:.4f} | {r['peak_vram_mb']:.1f} | [run]({tracking['url']}) |"
            )
        lines += ["", "## Active run", ""]
        if state.get("current"):
            run = root / state["current"]
            tracking = run / "tracking.json"
            if tracking.exists():
                try:
                    lines.append(
                        "[Open live W&B charts](" + json.loads(tracking.read_text())["url"] + ")"
                    )
                except json.JSONDecodeError:
                    pass
            selection = run / "selection.json"
            if selection.exists():
                try:
                    lines.append(
                        "Current inner selection: `"
                        + json.dumps(json.loads(selection.read_text()))
                        + "`"
                    )
                except json.JSONDecodeError:
                    pass
        lines += [
            "",
            "## Files and continuation",
            "",
            "Per-run folders contain YAML/config, provenance checksums, training_history/history.csv, checkpoints, metrics and plots. UMAP/PCA fit training rows only. Five-class infant independence remains unverified. Four Enes outer-validation infants give limited precision. Full validation results do not establish home-monitor performance.",
            "",
            "Logs and live controller state: `artifacts/metric_learning/campaign_12h_v1/`. Resume an interrupted controller with:",
            "",
            "```bash",
            ".venv/bin/python scripts/run_metric_12h.py --resume",
            "```",
            "",
            "The controller retains its original wall-clock deadline on resume. It never silently extends the authorized budget. Completed results are not overwritten. Epoch checkpoints retain optimizer, scaler, sampler, queue and RNG states.",
            "",
            "## BABYCRY",
            "",
            "The 81.0 GB archive passed its official checksum and ZIP CRC checks. Audio remains in-ZIP. Full audio validation continues independently on CPU; progress is in `artifacts/metric_learning/babycry_intake_v1/validation_progress.json`. No BABYCRY data enter this campaign before leakage eligibility is resolved. Source code identifies 175 supplied numeric acoustic targets (163 named summaries plus 12 MFCC means), while the source description advertises 176. No missing target or reason label is invented.",
            "",
            "## Failures or incomplete jobs",
            "",
            "```json",
            json.dumps(state.get("failed", []), indent=2),
            "```",
            "",
            "A completed campaign means its scheduled execution ended, not that generalization improved. Judge outer-validation minority recall, calibration and retrieval metrics, not training UMAP separation.",
        ]
        tmp = target.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(target)
        if status != "running":
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
