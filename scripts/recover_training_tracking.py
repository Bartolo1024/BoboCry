"""Read-only metric bridge for a live trainer whose W&B stream has stalled.

Creates a distinct run; never changes checkpoints, original tracking, or training.
"""

import argparse
import csv
import json
import math
import time
from infant_cry.common import ROOT, write_json
from infant_cry.training.tracking import configure_credentials


SAFE_FIELDS = {
    "epoch",
    "train_loss",
    "val_loss",
    "val_window_nll",
    "val_accuracy",
    "val_macro_f1",
    "val_weighted_f1",
    "val_balanced_accuracy",
    "epoch_seconds",
    "head_lr",
    "backbone_lr",
    "val_nll",
    "val_ece",
    "val_brier",
}


def read_epochs(path):
    if not path.exists():
        return []
    rows = []
    try:
        for row in csv.DictReader(path.read_text().splitlines()):
            values = {k: float(v) for k, v in row.items() if k in SAFE_FIELDS}
            if "epoch" not in values or not all(math.isfinite(v) for v in values.values()):
                continue
            rows.append(values)
    except (ValueError, TypeError):
        # The trainer may be in the middle of rewriting this CSV; retry next poll.
        return []
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--max-seconds", type=int, default=1200)
    args = parser.parse_args()
    source = (ROOT / args.experiment).resolve()
    original = json.loads((source / "tracking.json").read_text())
    output = source / "tracking_recovery_v1"
    output.mkdir(exist_ok=False)
    configure_credentials()
    import wandb

    parts = original["url"].split("/")
    with wandb.init(
        entity=parts[-4],
        project=parts[-3],
        name=source.parent.name + "/tracking-recovery",
        group=source.parent.name,
        job_type="metrics-recovery",
        mode="online",
        dir=str(output),
        config={
            "original_run_id": original["run_id"],
            "source": "saved_training_history",
            "training_restarted": False,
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
        for metric in SAFE_FIELDS - {"epoch"}:
            run.define_metric(metric, step_metric="epoch")
        write_json(
            output / "tracking.json",
            {"url": run.url, "run_id": run.id, "original_run_id": original["run_id"]},
        )
        print(run.url, flush=True)
        seen = set()
        start = time.monotonic()
        while True:
            for row in read_epochs(source / "training_history.csv"):
                epoch = int(row["epoch"])
                if epoch not in seen:
                    run.log(row, commit=True)
                    seen.add(epoch)
                    print("Recovered epoch", epoch, flush=True)
            campaign = json.loads(
                (ROOT / "artifacts/expanded/enes_permission_campaign_v1/status.json").read_text()
            )
            run.log(
                {
                    "tracking_bridge_elapsed_seconds": time.monotonic() - start,
                    "recovered_epoch_count": len(seen),
                },
                commit=True,
            )
            if campaign["status"] not in ["running", "waiting_for_frozen_baseline"]:
                run.summary["campaign_status"] = campaign["status"]
                break
            if time.monotonic() - start >= args.max_seconds:
                run.summary["bridge_stopped_reason"] = (
                    "bounded tracking window ended; not training status"
                )
                break
            time.sleep(15)
        run.summary["recovered_epochs"] = sorted(seen)


if __name__ == "__main__":
    main()
