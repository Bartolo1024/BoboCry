"""Label-free representation alignment of AST on BABYCRY plus unlabeled five-class train audio.

Proxy tasks (no reason labels are used):
1. MoCo: two views of the same aligned clip, each passed through an independent simulated
   house (room reverb, home noise, microphone EQ, bandwidth, gain). Same-infant/family clips
   are masked as negatives.
2. Descriptor regression (BABYCRY only): predict standardized soundgen descriptors that
   describe the cry source and remain observable under 4 kHz bandwidth. Masked where missing.

Inputs are aligned 2 s windows (scripts/prepare_babycry_aligned.py and
scripts/build_aligned_five_class.py). Only training partitions are read.
"""

import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from scipy.signal import lfilter, resample_poly
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import ASTModel, AutoFeatureExtractor
from infant_cry.adaptation.contrastive import MomentumContrast
from infant_cry.augmentation.home import home_conditions
from infant_cry.common import ROOT, checksum, write_json

SR = 16000
# Cry-source descriptors observable below 4 kHz; loudness, high-band and MFCC columns excluded.
DESCRIPTOR_PREFIXES = (
    "pitch_", "HNR_", "CPP_", "roughness_", "entropy_", "entropySh_", "amEnvDep_",
    "amEnvFreq_", "amMsFreq_", "amMsPurity_", "fmDep_", "fmFreq_", "dom_", "flux_",
    "novelty_", "subDep_", "subRatio_",
)
DESCRIPTOR_EXTRA = ("voiced", "voiced_noSilence")


def descriptor_columns(frame):
    cols = [c for c in frame.columns if c.startswith(DESCRIPTOR_PREFIXES) or c in DESCRIPTOR_EXTRA]
    cols = [c for c in cols if "Voiced" not in c and frame[c].notna().mean() > 0.9]
    return sorted(cols)


def house(x, rng, cfg):
    """One simulated recording chain: mic EQ, bandwidth, room/noise/gain, level."""
    x = x.astype(np.float32)
    if rng.random() < cfg["eq_probability"]:
        # First-order tilt (cheap phone/laptop mic colour) plus random high-pass.
        a = float(rng.uniform(-0.6, 0.6))
        x = lfilter([1, -a], [1], x).astype(np.float32)
        if rng.random() < 0.5:
            hp = float(rng.uniform(0.9, 0.99))
            x = lfilter([1, -1], [1, -hp], x).astype(np.float32)
    if rng.random() < cfg["bandwidth_probability"]:
        low = int(rng.choice([4000, 6000, 8000]))
        x = resample_poly(resample_poly(x, low, SR), SR, low).astype(np.float32)[: len(x)]
    x = home_conditions(x, SR, cfg["home"], rng)
    shift = int(rng.uniform(-cfg["shift_seconds"], cfg["shift_seconds"]) * SR)
    x = np.roll(x, shift)
    rms = float(np.sqrt(np.mean(x * x)))
    if rms > 1e-6:
        x = x * (10 ** (float(rng.uniform(-26, -14)) / 20) / rms)
    return np.clip(x, -1, 1).astype(np.float32)


class Pairs(Dataset):
    def __init__(self, frame, targets, extractor, cfg):
        self.frame, self.targets, self.extractor, self.cfg = frame, targets, extractor, cfg

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        y, sr = sf.read(self.frame.audio_path.iat[i], dtype="float32")
        if sr != SR:
            raise ValueError("Aligned audio must be 16 kHz")
        rng = np.random.default_rng((self.cfg["seed"], i, int(time.time_ns() % 2**31)))
        views = [
            self.extractor(house(y, rng, self.cfg), sampling_rate=SR, return_tensors="pt")[
                "input_values"
            ][0]
            for _ in range(2)
        ]
        return views[0], views[1], int(self.frame.group.iat[i]), torch.from_numpy(self.targets[i]), i


def build_pool(cfg):
    baby = pd.read_parquet(ROOT / cfg["babycry_manifest"])
    if not baby.dataset_name.eq("babycry_ujm_axa").all():
        raise ValueError("Unexpected BABYCRY manifest")
    intake = pd.read_parquet(ROOT / "artifacts/metric_learning/babycry_intake_v1/manifest.parquet")
    if not baby.sample_id.isin(intake.sample_id[intake.partition.eq("train")]).all():
        raise ValueError("BABYCRY validation/test infants must not enter adaptation")
    acoustic = pd.read_parquet(
        ROOT / "artifacts/metric_learning/babycry_intake_v1/acoustic_targets_v2.parquet"
    )
    baby = baby.merge(acoustic, on="sample_id", how="left")
    cols = descriptor_columns(baby)
    split = pd.read_parquet(ROOT / cfg["five_class_split"])
    if checksum(ROOT / cfg["five_class_split"]) != cfg["five_class_split_sha256"]:
        raise ValueError("Aligned five-class split changed")
    labeled = split[split.partition.eq("train")][["sample_id", "audio_path", "family", "dataset_name"]]
    labeled = labeled.assign(group_key="family:" + labeled.family.astype(str))
    baby = baby.assign(group_key="infant:" + baby.infant_id.astype(str))
    frame = pd.concat(
        [baby[["sample_id", "audio_path", "group_key", "dataset_name"] + cols],
         labeled[["sample_id", "audio_path", "group_key", "dataset_name"]]],
        ignore_index=True,
    )
    frame["group"] = pd.factorize(frame.group_key, sort=True)[0]
    values = frame[cols].to_numpy(np.float64)
    is_baby = frame.dataset_name.eq("babycry_ujm_axa").to_numpy()
    mean = np.nanmean(values[is_baby], axis=0)
    std = np.nanstd(values[is_baby], axis=0) + 1e-6
    z = np.clip((values - mean) / std, -5, 5)
    return frame, z.astype(np.float32), cols, mean, std


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--smoke-test", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / cfg["output"]
    if a.smoke_test:
        out = out.with_name(out.name + "_smoke")
        cfg.update(max_steps=3, max_seconds=300, workers=0)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new output")
    out.mkdir(parents=True, exist_ok=True)
    frame, targets, cols, mean, std = build_pool(cfg)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    write_json(out / "descriptors.json", {"columns": cols, "mean": mean.tolist(), "std": std.tolist()})
    frame.drop(columns=cols).to_parquet(out / "pool.parquet", index=False)

    checkpoint = ROOT / cfg["checkpoint"]
    encoder = ASTModel.from_pretrained(checkpoint, local_files_only=True)
    extractor = AutoFeatureExtractor.from_pretrained(checkpoint, local_files_only=True)
    encoder.requires_grad_(False)
    for block in encoder.encoder.layer[-cfg["unfreeze_blocks"] :]:
        block.requires_grad_(True)
    encoder.layernorm.requires_grad_(True)
    dim = encoder.config.hidden_size
    model = MomentumContrast(encoder, dim, **cfg["contrastive"]).to(device).train()
    head = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, len(cols))).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": [q for q in model.encoder.parameters() if q.requires_grad], "lr": cfg["backbone_lr"]},
            {"params": list(model.projector.parameters()) + list(head.parameters()), "lr": cfg["head_lr"]},
        ],
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    loader = DataLoader(
        Pairs(frame, targets, extractor, cfg),
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["workers"],
        generator=torch.Generator().manual_seed(cfg["seed"]),
        pin_memory=device == "cuda",
        drop_last=True,
        persistent_workers=cfg["workers"] > 0,
    )
    history, seen = [], set()
    start, step, updates = time.monotonic(), 0, 0
    optimizer.zero_grad()
    done = False
    for epoch in range(cfg["epochs"]):
        for first, second, groups, target, idx in loader:
            if step >= cfg["max_steps"] or time.monotonic() - start > cfg["max_seconds"]:
                done = True
                break
            first, second = first.to(device), second.to(device)
            groups, target = groups.to(device), target.to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                contrast, keys, usable, _ = model(first, second, groups)
                emb = model.embed(model.encoder, first)
                pred = head(emb).float()
            mask = torch.isfinite(target)
            regress = (
                F.mse_loss(pred[mask], target[mask]) if mask.any() else pred.sum() * 0
            )
            loss = contrast + cfg["descriptor_weight"] * regress
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            scaler.scale(loss / cfg["accumulation"]).backward()
            model.enqueue(keys, groups)
            step += 1
            seen.update(map(int, idx))
            if step % cfg["accumulation"] == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1)
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if scaler.get_scale() >= before:
                    model.update_teacher()
                    updates += 1
            if step % 25 == 0 or step <= 3:
                row = {"epoch": epoch, "step": step, "loss": float(loss), "contrast": float(contrast),
                       "descriptor_mse": float(regress), "usable": usable,
                       "seconds": round(time.monotonic() - start, 1)}
                history.append(row)
                print(json.dumps(row), flush=True)
        if done:
            break
    model.encoder.save_pretrained(out / "encoder")
    extractor.save_pretrained(out / "encoder")
    torch.save(head.state_dict(), out / "descriptor_head.pt")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    write_json(
        out / "summary.json",
        {
            "status": "technical_smoke_only" if a.smoke_test else "completed",
            "steps": step,
            "optimizer_updates": updates,
            "clips_seen": len(seen),
            "pool_clips": len(frame),
            "pool_by_source": frame.dataset_name.value_counts().to_dict(),
            "descriptor_targets": len(cols),
            "seconds": time.monotonic() - start,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
            "reason_labels_used": False,
            "license_override": "User instructed 'ignore licence' on 2026-12-07 (local research).",
        },
    )
    print(out)


if __name__ == "__main__":
    main()
