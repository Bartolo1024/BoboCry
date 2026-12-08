"""Shared-backbone multi-task pilot, with explicit provenance gates and local checkpoints."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml
from infant_cry.common import ROOT, write_json
from infant_cry.models.transfer import ASTClassifier
from infant_cry.data.dataset import AudioDataset
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.settings import Audio
from infant_cry.adaptation.multitask import MaskedTaskHeads
from infant_cry.adaptation.sampling import HierarchicalSampler, masked_task_loss
from infant_cry.training.metrics import metrics


def eligible_tasks(cfg):
    decisions = json.loads((ROOT / "artifacts/expanded/eligibility/decisions.json").read_text())
    tasks = {}
    blocked = {}
    for name, task in cfg["tasks"].items():
        if not task["enabled"]:
            continue
        gate = task.get("gate")
        if gate and not decisions.get(gate, {}).get("eligible", False):
            blocked[name] = decisions.get(gate, {}).get("blocker", "Eligibility evidence absent")
            continue
        tasks[name] = task
    return tasks, blocked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    a = parser.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    tasks, blocked = eligible_tasks(cfg)
    if cfg.get("test_enabled"):
        raise ValueError("Test evaluation is disabled during development")
    if len(tasks) < 2:
        raise ValueError("Multi-task training requires two eligible tasks: " + json.dumps(blocked))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for bounded multi-task pilot")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    rng = np.random.default_rng(cfg["seed"])
    out = ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", cfg)
    base = ASTClassifier(
        {
            "checkpoint": str(ROOT / cfg["checkpoint"]),
            "head": {"hidden_dim": 0, "dropout": 0},
            "transfer_learning": {
                "mode": cfg["mode"],
                "unfreeze_last_n_blocks": cfg["unfreeze_blocks"],
            },
        },
        2,
    )
    processor = AudioProcessor(Audio().model_dump(), "ast", base.extractor)
    model = MaskedTaskHeads(
        base.backbone, base.dimension, {k: len(v["labels"]) for k, v in tasks.items()}
    ).cuda()
    loaders = {}
    validation = {}
    counts = {}
    for name, task in tasks.items():
        frame = pd.read_parquet(ROOT / task["manifest"])
        tr = frame[frame.partition == "train"].copy()
        va = frame[frame.partition == "validation"].copy()
        for key in ["sample_id", "recording_id", "duplicate_group_id"]:
            if set(tr[key]) & set(va[key]):
                raise ValueError("Partition leakage: " + key)
        if task.get("gate") == "enes_baby_cries" and set(tr.infant_id) & set(va.infant_id):
            raise ValueError("Infant leakage")
        labels = task["labels"]
        tr = tr[tr.normalized_label.isin(labels)]
        va = va[va.normalized_label.isin(labels)]
        ds = AudioDataset(tr, processor, labels, training=True)
        loaders[name] = DataLoader(
            ds,
            batch_size=cfg["batch_size"],
            sampler=HierarchicalSampler(tr, cfg["steps"] * cfg["batch_size"], cfg["seed"]),
            num_workers=0,
        )
        validation[name] = DataLoader(
            AudioDataset(va, processor, labels), batch_size=cfg["batch_size"]
        )
        counts[name] = {
            "train": len(tr),
            "validation": len(va),
            "recording_groups": int(tr.recording_id.nunique()),
            "source_infants": int(tr.infant_id.nunique()),
        }
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg["learning_rate"]
    )
    scaler = torch.amp.GradScaler("cuda")
    iters = {k: iter(v) for k, v in loaders.items()}
    names = list(tasks)
    weights = np.array([tasks[k].get("weight", 1) for k in names], float)
    weights /= weights.sum()
    history = []
    start = time.monotonic()
    run = None
    if cfg.get("wandb_mode") != "disabled":
        from infant_cry.training.tracking import configure_credentials

        configure_credentials()
        import wandb

        run = wandb.init(
            project="infant-cry-ai",
            name=out.name,
            dir=str(out),
            mode=cfg["wandb_mode"],
            config={"tasks": names, "counts": counts},
            settings=wandb.Settings(
                disable_git=True,
                disable_code=True,
                save_code=False,
                x_disable_meta=True,
                x_disable_stats=True,
                console="off",
            ),
        )
    try:
        model.train()
        if cfg["mode"] == "frozen_backbone":
            model.encoder.eval()
        for step in range(cfg["steps"]):
            if time.monotonic() - start >= cfg["max_seconds"]:
                break
            name = str(rng.choice(names, p=weights))
            x, y, _ = next(iters[name])
            optimizer.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                logits, _, _ = model(x.cuda(), {name: y.cuda()})
                loss, _ = masked_task_loss(logits, {name: y.cuda()})
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            scaler.step(optimizer)
            scaler.update()
            row = {
                "step": step + 1,
                "task": name,
                "loss": float(loss.detach()),
                "seconds": time.monotonic() - start,
            }
            history.append(row)
            if run:
                run.log({name + "/loss": row["loss"]}, step=step + 1)
        model.eval()
        reports = {}
        with torch.inference_mode():
            for name, loader in validation.items():
                logits = []
                ys = []
                for x, y, _ in loader:
                    z, _, _ = model(x.cuda(), {})
                    logits.extend(z[name].cpu().numpy())
                    ys.extend(y.numpy())
                reports[name] = metrics(ys, np.array(logits), tasks[name]["labels"])
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": cfg,
                "steps": len(history),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
            },
            out / "last.pt",
        )
        write_json(
            out / "metadata.json",
            {
                "kind": "multitask",
                "tasks": tasks,
                "labels": [],
                "audio": Audio().model_dump(),
                "calibrated": False,
                "annotation_type": "separate task heads; not clinical causes",
            },
        )
        model.encoder.save_pretrained(out / "encoder")
        base.extractor.save_pretrained(out / "encoder")
        write_json(out / "validation.json", reports)
        write_json(out / "counts.json", counts)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        write_json(
            out / "summary.json",
            {
                "steps": len(history),
                "seconds": time.monotonic() - start,
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                "test_evaluated": False,
                "wandb_url": run.url if run else None,
            },
        )
    finally:
        if run:
            run.finish()


if __name__ == "__main__":
    main()
