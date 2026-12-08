"""Durable sequential 12-hour budget; inner-only selection, protected test partitions."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import yaml
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.splits.strategies import grouped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/experiments/metric_learning/campaign_12h_v1.yaml")
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    settings = yaml.safe_load((ROOT / args.config).read_text())
    args.hours = args.hours if args.hours is not None else settings["budget_hours"]
    if args.hours <= 0 or settings["test_enabled"] or settings["auto_deploy"]:
        raise ValueError("Invalid execution budget or unsafe evaluation/deployment setting")
    root = ROOT / "artifacts/metric_learning/campaign_12h_v1"
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "controller.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = root / "controller.json"
    if state_path.exists():
        if not args.resume:
            raise ValueError("Campaign exists; use --resume")
        state = json.loads(state_path.read_text())
    else:
        state = {
            "started_unix": time.time(),
            "deadline_unix": time.time() + args.hours * 3600,
            "budget_seconds": args.hours * 3600,
            "completed": [],
            "failed": [],
            "test_enabled": False,
            "deployed": False,
        }
    state["pid"] = os.getpid()

    def heartbeat(current, status="running"):
        state.update(
            current=current,
            status=status,
            updated_unix=time.time(),
            remaining_seconds=max(0, state["deadline_unix"] - time.time()),
        )
        write_json(state_path, state)

    heartbeat("waiting for full Enes cache")
    # The explicitly launched cache job is reused, not duplicated.
    full = ROOT / "artifacts/metric_learning/enes_full_v2"
    while not (full / "emotion2vec_execution.json").exists():
        if time.time() > state["deadline_unix"]:
            heartbeat("cache not ready", "budget_exhausted")
            return
        heartbeat("waiting for full Enes cache")
        time.sleep(10)
    defaults = yaml.safe_load(
        (ROOT / "configs/experiments/metric_learning/enes_partial_supcon_v1.yaml").read_text()
    )
    plan = settings["jobs"]
    write_json(
        root / "plan.json",
        {
            "jobs": plan,
            "selection": "Training-only inner holdout: source infants for Enes, recording equivalents for historical five classes",
            "maximum_epochs": settings["maximum_epochs"],
            "patience": settings["patience"],
            "budget_hours": args.hours,
            "outer_validation_evaluations": "Once per refit; no checkpoint selection from outer validation",
            "test_enabled": False,
        },
    )

    def run(config, job):
        config_path = root / (job + ".yaml")
        output = ROOT / config["output"]
        if (output / "results.json").exists():
            return True
        if time.time() + 120 > state["deadline_unix"]:
            return False
        if config_path.exists():
            config = yaml.safe_load(config_path.read_text())
        else:
            config["max_seconds"] = min(
                settings["max_fit_seconds"], int(state["deadline_unix"] - time.time() - 60)
            )
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        cmd = [sys.executable, "scripts/run_enes_partial_metric.py", "--config", str(config_path)]
        if (output / "last_checkpoint.pt").exists():
            cmd.append("--resume")
        elif output.exists():
            state["failed"].append(
                {
                    "job": job,
                    "reason": "Partial output without resumable checkpoint; preserved for investigation",
                }
            )
            return False
        heartbeat(job)
        env = dict(
            os.environ, OMP_NUM_THREADS="2", NUMBA_NUM_THREADS="1", MPLCONFIGDIR="/tmp/bobocry-mpl"
        )
        with (root / (job + ".log")).open("a") as log:
            child = subprocess.Popen(
                cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            state["child_pid"] = child.pid
            while child.poll() is None:
                heartbeat(job)
                if time.time() > state["deadline_unix"]:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait()
                    heartbeat(job, "budget_exhausted")
                    return False
                time.sleep(10)
        if child.returncode or not (output / "results.json").exists():
            state["failed"].append(
                {
                    "job": job,
                    "returncode": child.returncode,
                    "reason": "Inspect job log; existing epoch checkpoint retained",
                }
            )
            heartbeat(job)
            return False
        state["completed"].append(job)
        heartbeat(job)
        return True

    for name, task, objective, temporal, pooling, adapt in plan:
        if time.time() + 120 > state["deadline_unix"]:
            break
        if task == "enes":
            source = full
            manifest_file = "manifest.parquet"
            feature_file = "wavlm_layer12_mean_std.npy"
            strict = True
            labels = ["hungry", "discomfort", "isolation"]
            datasets = ["enes_baby_cries"]
        else:
            source = ROOT / "artifacts/five_class_metric_learning/caches/wavlm_base_plus"
            manifest_file = "metadata.parquet"
            feature_file = "layer12_mean_std.npy"
            strict = False
            labels = ["hungry", "belly_pain", "burping", "discomfort", "tired"]
            datasets = ["donateacry", "kaggle_baby_cry"]
        frame = pd.read_parquet(source / manifest_file)
        features = np.load(source / feature_file)
        train = frame[frame.partition.eq("train")].reset_index(drop=True)
        inner_train, inner_val = grouped(train, 0.2, 42, infant=strict)
        inner = train.copy()
        inner["official_partition"] = "train"
        inner["partition"] = np.where(
            inner.sample_id.isin(inner_val.sample_id), "validation", "train"
        )
        inner_dir = root / (task + "_inner_cache")
        if not inner_dir.exists():
            inner_dir.mkdir()
            inner.to_parquet(inner_dir / "manifest.parquet", index=False)
            np.save(inner_dir / "wavlm_layer12_mean_std.npy", features[frame.partition.eq("train")])
            write_json(
                inner_dir / "provenance.json",
                {
                    "source_manifest_sha256": checksum(source / manifest_file),
                    "inner_train_rows": len(inner_train),
                    "inner_validation_rows": len(inner_val),
                    "strict_infant": strict,
                    "outer_validation_used": False,
                },
            )
        cfg = {
            **defaults,
            "labels": labels,
            "strict_infant": strict,
            "task": "enes_context" if strict else "everyday_reason",
            "datasets": datasets,
            "objective": objective,
            "temporal": temporal,
            "pooling": pooling,
            "epochs": settings["maximum_epochs"],
            "steps_per_epoch": max(40, int(np.ceil(len(inner_train) / (2 * len(labels))))),
            "patience": settings["patience"],
            "min_delta": 0.001,
            "select_on_inner": True,
            "monitor_each_epoch": True,
            "cache": str(inner_dir.relative_to(ROOT)),
            "output": str((root / (name + "_select")).relative_to(ROOT)),
        }
        if adapt:
            init = root / (adapt + "_refit") / "checkpoint.pt"
            if not init.exists():
                state["failed"].append(
                    {"job": name, "reason": "Required adapted checkpoint unavailable"}
                )
                continue
            cfg["init_delta"] = str(init.relative_to(ROOT))
        if not run(cfg, name + "_select"):
            continue
        selection = json.loads((ROOT / cfg["output"] / "selection.json").read_text())
        cfg.update(
            cache=str(source.relative_to(ROOT)),
            manifest_file=manifest_file,
            feature_file=feature_file,
            select_on_inner=False,
            monitor_each_epoch=False,
            epochs=selection["best_epoch"],
            steps_per_epoch=max(40, int(np.ceil(len(train) / (2 * len(labels))))),
            output=str((root / (name + "_refit")).relative_to(ROOT)),
        )
        run(cfg, name + "_refit")
    heartbeat(None, "budget_exhausted" if time.time() > state["deadline_unix"] else "completed")
    records = {}
    for result in root.glob("*/results.json"):
        d = json.loads(result.read_text())
        tracking = result.parent / "tracking.json"
        records[result.parent.name] = {k: v for k, v in d.items() if k != "embedding"}
        if tracking.exists():
            records[result.parent.name]["wandb"] = json.loads(tracking.read_text())["url"]
    write_json(root / "comparison.json", records)


if __name__ == "__main__":
    main()
