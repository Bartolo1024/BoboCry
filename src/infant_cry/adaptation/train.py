"""Bounded MoCo-style AST pilot; all data stays local except aggregate W&B metrics."""

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import yaml

from infant_cry.common import ROOT, checksum
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.settings import Audio
from infant_cry.models.transfer import ASTClassifier
from infant_cry.adaptation.contrastive import MomentumContrast


class Views(Dataset):
    def __init__(self, frame, processor, cfg):
        self.frame, self.processor, self.cfg = frame.reset_index(drop=True), processor, cfg
        self.groups = pd.factorize(self.frame.infant_id, sort=True)[0]

    def __len__(self):
        return len(self.frame)

    def view(self, wave, rng):
        x = self.processor.waveform(wave, 16000, training=True, rng=rng)
        # Mild gain/noise only; no pitch shifts, time stretching or silence amplification.
        x = x * 10 ** (rng.uniform(-self.cfg["gain_db"], self.cfg["gain_db"]) / 20)
        rms = float(np.sqrt(np.mean(x * x)))
        if rms > 1e-4 and rng.random() < self.cfg["noise_probability"]:
            x += rng.normal(0, rms * self.cfg["noise_relative_rms"], size=len(x)).astype("float32")
        if self.cfg.get("time_shift_seconds", 0):
            x = np.roll(x, int(rng.uniform(-1, 1) * self.cfg["time_shift_seconds"] * 16000))
        tensor = self.processor.tensor(np.clip(x, -1, 1))
        if self.cfg.get("specaugment", False):
            tensor = tensor.clone()
            t = int(rng.integers(0, max(1, tensor.shape[0] - 10)))
            f = int(rng.integers(0, max(1, tensor.shape[1] - 8)))
            tensor[t : t + 10] = 0
            tensor[:, f : f + 8] = 0
        return tensor

    def __getitem__(self, index):
        from infant_cry.preprocessing.audio import load_audio

        row = self.frame.iloc[index]
        if checksum(Path(row.audio_path)) != row.sha256:
            raise ValueError("Audio changed since manifest creation")
        wave, _ = load_audio(row.audio_path)
        rng = np.random.default_rng(self.cfg.get("seed", 42) + index)
        return self.view(wave, rng), self.view(wave, rng), int(self.groups[index]), index


def seed_worker(worker_id):
    np.random.seed(torch.initial_seed() % 2**32)
    random.seed(torch.initial_seed())


def validate_pool(frame, dataset="cryceleb2023"):
    if frame.empty or frame.infant_id.isna().any():
        raise ValueError("Empty pool or missing infant identity")
    if (
        dataset not in ("cryceleb2023", "enes_baby_cries")
        or not frame.dataset_name.eq(dataset).all()
    ):
        raise ValueError("Unsupported or mixed adaptation source")
    if dataset == "cryceleb2023" and not frame.official_split.eq("train").all():
        raise ValueError("Only CryCeleb official training recordings permitted")
    if dataset == "enes_baby_cries" and not frame.partition.eq("train").all():
        raise ValueError("Only audited Enes training segments permitted")
    if frame.duplicate_group_id.duplicated().any():
        raise ValueError("Duplicate recordings in adaptation pool")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--resume", type=Path, help="Trusted local last.pt from this output directory")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if cfg["require_cuda"] and not torch.cuda.is_available() and not a.smoke_test:
        p.error(
            "CUDA is unavailable; pilot not launched. Use --smoke-test for bounded CPU verification."
        )
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = ROOT / cfg["manifest"]
    if checksum(manifest) != cfg["manifest_sha256"]:
        raise ValueError("Pinned adaptation manifest changed")
    audit_path = ROOT / cfg["audit_report"]
    if checksum(audit_path) != cfg["audit_sha256"]:
        raise ValueError("Pinned eligibility audit changed")
    audit = json.loads(audit_path.read_text())
    if audit["manifest_hashes"].get(manifest.name) != checksum(manifest):
        raise ValueError("Pool is not covered by eligibility audit")
    # Re-check all heldout infant identities on each launch.
    frame = pd.read_parquet(manifest)
    dataset = cfg.get("dataset", "cryceleb2023")
    validate_pool(frame, dataset)
    if dataset == "enes_baby_cries":
        decisions = json.loads((ROOT / "artifacts/expanded/eligibility/decisions.json").read_text())
        if not decisions[dataset]["eligible"]:
            raise ValueError("Enes training permission unavailable")
        reservation = ROOT / audit["reservation_path"]
        if checksum(reservation) != audit["reservation_sha256"]:
            raise ValueError("Enes reservation changed")
        reserved = pd.read_parquet(reservation)
        held = reserved[reserved.partition.ne("train")]
        if set(frame.infant_id) & set(held.infant_id) or set(frame.recording_id) & set(
            held.recording_id
        ):
            raise ValueError("Enes heldout infant or parent leakage")
        if set(frame.duplicate_group_id) & set(held.duplicate_group_id):
            raise ValueError("Enes heldout audio leakage")
    weights = None
    if cfg.get("group_balanced_loss"):
        sizes = frame.groupby("recording_id").sample_id.transform("size")
        parents = frame.groupby("infant_id").recording_id.transform("nunique")
        values = 1.0 / (sizes * parents)
        weights = torch.tensor(
            (values / values.mean()).to_numpy(), dtype=torch.float32, device=device
        )
    current = pd.read_parquet(ROOT / "data/manifests/unified.parquet")
    heldout = current[
        (current.dataset_name == "cryceleb2023")
        & current.official_split.isin(["test", "validation"])
    ]
    if set(frame.infant_id) & set(heldout.infant_id.dropna()):
        raise ValueError("Heldout infant leakage")
    original_split = ROOT / "data/splits/controlled_ast_20261203.parquet"
    if checksum(original_split) != audit["old_split_sha256"]:
        raise ValueError("Original supervised split changed; rerun eligibility audit")
    out = ROOT / cfg["output"]
    if a.smoke_test:
        out = out.with_name(out.name + "_smoke")
        cfg["max_steps"], cfg["max_seconds"], cfg["workers"] = 2, 120, 0
        cfg["accumulation"] = 1
    if a.resume:
        if a.resume.resolve() != (out / "last.pt").resolve():
            raise ValueError("Resume must reference this run's last.pt")
    out.mkdir(parents=True, exist_ok=bool(a.resume))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    frame.to_parquet(out / "adaptation_manifest.parquet", index=False)
    classifier = ASTClassifier(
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
    model = (
        MomentumContrast(classifier.backbone, classifier.dimension, **cfg["contrastive"])
        .to(device)
        .train()
    )
    audio = Audio().model_dump()
    processor = AudioProcessor(audio, "ast", classifier.extractor)
    loader = DataLoader(
        Views(frame, processor, cfg["augmentation"]),
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["workers"],
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=device == "cuda",
    )
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.encoder.parameters() if p.requires_grad],
                "lr": cfg["backbone_lr"],
            },
            {"params": model.projector.parameters(), "lr": cfg["projection_lr"]},
        ],
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    run = None
    if cfg["wandb_mode"] != "disabled" and not a.smoke_test:
        from infant_cry.training.tracking import configure_credentials

        configure_credentials()
        import wandb

        run = wandb.init(
            project="infant-cry-ai",
            name=out.name,
            dir=str(out),
            mode=cfg["wandb_mode"],
            config={
                k: cfg[k]
                for k in (
                    "seed",
                    "mode",
                    "contrastive",
                    "batch_size",
                    "accumulation",
                    "backbone_lr",
                    "projection_lr",
                )
            },
            settings=wandb.Settings(
                disable_git=True,
                disable_code=True,
                save_code=False,
                x_disable_meta=True,
                x_disable_stats=True,
                x_disable_machine_info=True,
                console="off",
            ),
        )
    history = []
    processed = []
    resume_step = 0
    resumed_updates = 0
    if a.resume:
        state = torch.load(a.resume, map_location=device, weights_only=False)
        for key in ("manifest_sha256", "checkpoint", "mode", "batch_size", "accumulation", "seed"):
            if state["config"][key] != cfg[key]:
                raise ValueError(f"Resume configuration mismatch: {key}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if device == "cuda" and state.get("cuda_rng"):
            torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng"]])
        history = state.get("history", [])
        processed = state.get("processed_indices", [])
        resume_step = len(history)
        resumed_updates = state["updates"]
    start = time.monotonic()
    optimizer.zero_grad()
    updates = resumed_updates
    pending = 0
    try:
        for step, (first, second, groups, indices) in enumerate(loader):
            if step < resume_step:
                continue
            if step >= cfg["max_steps"] or time.monotonic() - start >= cfg["max_seconds"]:
                break
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss, keys, usable, negatives = model(
                    first.to(device),
                    second.to(device),
                    groups.to(device),
                    weights[indices.to(device)] if weights is not None else None,
                )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite contrastive loss")
            scaler.scale(loss / cfg["accumulation"]).backward()
            pending += 1
            processed.extend(map(int, indices))
            model.enqueue(keys, groups.to(device))
            if pending == cfg["accumulation"]:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                pending = 0
                if scaler.get_scale() >= scale_before:
                    model.update_teacher()
                    updates += 1
            row = {
                "step": step + 1,
                "loss": float(loss.detach()),
                "usable_queries": usable,
                "mean_negatives": negatives,
                "seconds": time.monotonic() - start,
                "optimizer_updates": updates,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            if run:
                run.log(row, step=step + 1)
        # Flush a final short accumulation with the actual microbatch count.
        if pending:
            scaler.unscale_(optimizer)
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(cfg["accumulation"] / pending)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                model.update_teacher()
                updates += 1
        optimizer.zero_grad()
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": cfg,
                "updates": updates,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None,
                "history": history,
                "processed_indices": processed,
            },
            out / "last.pt",
        )
        model.encoder.save_pretrained(out / "encoder")
        classifier.extractor.save_pretrained(out / "encoder")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        summary = {
            "status": "technical_smoke_only" if a.smoke_test else "bounded_pilot",
            "device": device,
            "steps": len(history),
            "processed_recordings": len(set(processed)),
            "processed_recording_groups": int(
                frame.iloc[sorted(set(processed))].recording_id.nunique()
            ),
            "processed_source_infants": int(frame.iloc[sorted(set(processed))].infant_id.nunique()),
            "complete_manifest_pass": len(set(processed)) == len(frame),
            "learning_rates": [g["lr"] for g in optimizer.param_groups],
            "optimizer_updates": updates,
            "encoder_trainable_parameters": sum(
                p.numel() for p in model.encoder.parameters() if p.requires_grad
            ),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "duration_seconds": time.monotonic() - start,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
            "manifest_sha256": checksum(manifest),
            "audio": audio,
            "pretrained_weights_sha256": checksum(ROOT / cfg["checkpoint"] / "model.safetensors"),
            "test_evaluated": False,
            "minority_improvement": None,
            "evaluation_restriction": "No final tests; DBL evaluation prohibited: unresolved CryCeleb-derived overlap",
            "dataset": dataset,
            "group_balanced_loss": cfg.get("group_balanced_loss", False),
            "wandb_url": run.url if run and cfg["wandb_mode"] == "online" else None,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        if run:
            run.summary.update(
                {
                    k: summary[k]
                    for k in (
                        "processed_recordings",
                        "processed_recording_groups",
                        "processed_source_infants",
                        "complete_manifest_pass",
                        "optimizer_updates",
                        "encoder_trainable_parameters",
                        "duration_seconds",
                        "peak_gpu_bytes",
                        "test_evaluated",
                    )
                }
            )
    finally:
        if run:
            run.finish()


if __name__ == "__main__":
    main()
