import json
from infant_cry.common import ROOT


def main():
    rows = [
        "# Experiment comparison",
        "",
        "Smoke results are technical checks, not research estimates. Compare only compatible tasks and label spaces.",
        "",
        "| Run | Model | Mode | Split | Train / val / test | Macro F1 | Balanced accuracy | Seconds | Trainable parameters | Leakage assessment |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for path in sorted((ROOT / "artifacts/experiments").glob("*/*/metrics.json")):
        m = json.loads(path.read_text())
        meta = json.loads((path.parent / "best_model/metadata.json").read_text())
        cfg = meta["config"]
        s = json.loads((path.parent / "split_report.json").read_text())
        test = m.get("test") or {}
        counts = " / ".join(
            str(s["partitions"][k]["recordings"]) for k in ("train", "validation", "test")
        )
        rows.append(
            f"| {path.parent.parent.name} | {cfg['model']['architecture']} | {cfg['model']['transfer_learning']['mode']} | {cfg['split']['strategy']} | {counts} | {test.get('macro_f1', 'not evaluated')} | {test.get('balanced_accuracy', 'not evaluated')} | {m['training_seconds']:.1f} | {m['parameters']['trainable']} | {'; '.join(s['risks'])} |"
        )
    (ROOT / "reports/experiment_comparison.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
