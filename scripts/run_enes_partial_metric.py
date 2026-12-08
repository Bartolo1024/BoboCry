"""Bounded, resumable encoder adaptation; never select epochs on outer validation."""

import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import StandardScaler
from transformers import WavLMModel, AutoFeatureExtractor
from tqdm import trange
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.preprocessing.audio import load_audio
from infant_cry.metric_learning.encoder import WavLMMetric
from infant_cry.metric_learning.sampling import PKSampler
from infant_cry.metric_learning.losses import SupervisedQueue, supervised_contrastive, arcface_loss
from infant_cry.metric_learning.evaluation import evaluate_embedding
from infant_cry.training.metrics import metrics
from infant_cry.training.tracking import MetricTracker
from run_enes_metric import tracker_config
from plot_metric_experiments import make_plots, upload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    out = ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=args.resume)
    if args.resume and (out / "results.json").exists():
        raise ValueError("Already complete; refusing overwrite")
    if args.resume and json.loads((out / "config.json").read_text()) != cfg:
        raise ValueError("Resume configuration mismatch")
    write_json(out / "config.json", cfg)
    source = ROOT / cfg["cache"]
    manifest_path = source / cfg.get("manifest_file", "manifest.parquet")
    frame = pd.read_parquet(manifest_path)
    if not frame.partition.isin(["train", "validation"]).all():
        raise ValueError("Test forbidden")
    tr = frame.partition.eq("train").to_numpy()
    names = cfg["labels"]
    y = np.array([names.index(k) for k in frame.normalized_label])
    train_index = np.flatnonzero(tr)
    if cfg.get("strict_infant", True) and frame.infant_id.isna().any():
        raise ValueError("Missing identities in strict infant mode")
    if set(frame.infant_id[tr].dropna()) & set(frame.infant_id[~tr].dropna()):
        raise ValueError("Infant leakage")
    selecting = cfg.get("select_on_inner", False)
    if selecting and (
        "official_partition" not in frame or not frame.official_partition.eq("train").all()
    ):
        raise ValueError("Checkpoint selection requires training-only inner partitions")
    frame.to_parquet(out / "manifest.parquet", index=False)
    checkpoint = ROOT / "models/pretrained/wavlm-base-plus"
    sha = checksum(checkpoint / "pytorch_model.bin")
    spec = {"base_sha256": sha, "manifest_sha256": checksum(manifest_path)}
    if args.resume and json.loads((out / "provenance.json").read_text()) != spec:
        raise ValueError("Source changed")
    write_json(out / "provenance.json", spec)
    for r in frame.itertuples():
        if checksum(ROOT / r.audio_path) != r.sha256:
            raise ValueError("Audio changed")
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scale = StandardScaler().fit(
        np.load(source / cfg.get("feature_file", "wavlm_layer12_mean_std.npy"))[tr]
    )
    backbone = WavLMModel.from_pretrained(checkpoint, local_files_only=True)
    model = WavLMMetric(
        backbone,
        len(names),
        cfg["objective"],
        cfg["temporal"],
        cfg["pooling"],
        2,
        scale.mean_,
        scale.scale_,
    ).to(device)
    if cfg.get("init_delta"):
        initial = torch.load(ROOT / cfg["init_delta"], map_location="cpu", weights_only=False)
        if initial["base_sha256"] != sha:
            raise ValueError("Adapted encoder base revision differs")
        model.load_state_dict(
            {k: v for k, v in initial["model_delta"].items() if k.startswith("backbone.")},
            strict=False,
        )
    extractor = AutoFeatureExtractor.from_pretrained(checkpoint, local_files_only=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.backbone.parameters() if p.requires_grad],
                "lr": cfg["backbone_lr"],
            },
            {
                "params": list(model.head.parameters()) + list(model.pool.parameters()),
                "lr": cfg["head_lr"],
            },
        ],
        weight_decay=0.01,
    )
    amp = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    queue = SupervisedQueue(cfg["queue_size"])
    sampler = PKSampler(frame[tr].reset_index(drop=True), p=len(names), k=2, seed=cfg["seed"])
    start_epoch = 0
    step = 0
    history = []
    seen = set()
    best_score, best_epoch, bad_epochs = -1.0, 0, 0
    if args.resume:
        state = torch.load(out / "last_checkpoint.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_delta"], strict=False)
        opt.load_state_dict(state["optimizer"])
        amp.load_state_dict(state["amp"])
        queue.entries = state["queue"]
        sampler.rng.bit_generator.state = state["sampler_rng"]
        torch.set_rng_state(state["rng"])
        start_epoch = state["epoch"]
        step = state["step"]
        history = state["history"]
        seen = set(state["seen"])
        best_score, best_epoch, bad_epochs = state.get("selection_state", (-1.0, 0, 0))
        if device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    base = tracker_config(
        out.name, names, "wavlm_final12", {"lr": cfg["head_lr"], "sampling": {"k": 2}}
    )
    base["data"]["task"] = cfg.get("task", "enes_context")
    base["data"]["datasets"]["include"] = cfg.get("datasets", ["enes_baby_cries"])
    base["split"]["strategy"] = (
        "infant_group" if cfg.get("strict_infant", True) else "recording_group"
    )
    base["model"]["transfer_learning"] = {"mode": "partial_finetune", "unfreeze_last_n_blocks": 2}
    base["training"].update(
        epochs=cfg["epochs"],
        batch_size=2,
        gradient_accumulation_steps=len(names),
        learning_rate={"backbone": cfg["backbone_lr"], "head": cfg["head_lr"]},
    )
    if args.resume and (out / "tracking.json").exists():
        base["tracking"]["run_id"] = json.loads((out / "tracking.json").read_text())["run_id"]
    tracker = MetricTracker(base, out, cfg.get("task", "enes_context"))

    def inputs(indices):
        waves = []
        for i in indices:
            wave, sr = load_audio(frame.iloc[i].audio_path)
            n = 5 * sr
            begin = max(0, (len(wave) - n) // 2)
            waves.append(wave[begin : begin + n])
        return {
            k: v.to(device)
            for k, v in extractor(
                waves,
                sampling_rate=16000,
                padding=True,
                return_tensors="pt",
                return_attention_mask=True,
            ).items()
        }

    def evaluate(indices=None):
        model.eval()
        indices = np.arange(len(frame)) if indices is None else np.asarray(indices)
        logits = []
        emb = []
        with torch.inference_mode():
            for i in range(0, len(indices), 2):
                # FP32 evaluation shared across objectives.
                a, b = model(**inputs(indices[i : i + 2]))
                logits.append(a.cpu().numpy())
                emb.append(b.cpu().numpy())
        return np.concatenate(logits), np.concatenate(emb)

    began = time.monotonic()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(start_epoch, cfg["epochs"]):
            model.train()
            total = 0
            for _ in trange(cfg["steps_per_epoch"], desc=f"{out.name} epoch {epoch + 1}"):
                local = sampler.batch()
                ids = train_index[local]
                seen.update(ids.tolist())
                opt.zero_grad(set_to_none=True)
                for j in range(0, len(ids), 2):
                    ix = ids[j : j + 2]
                    g = torch.tensor(sampler.groups[local[j : j + 2]], device=device)
                    target = torch.tensor(y[ix], device=device)
                    with torch.autocast(
                        device_type=device, dtype=torch.float16, enabled=device == "cuda"
                    ):
                        logits, z = model(**inputs(ix))
                        loss = torch.nn.functional.cross_entropy(logits.float(), target)
                        if cfg["objective"] == "ce_supcon":
                            loss = loss + cfg["metric_weight"] * supervised_contrastive(
                                z, target, g, candidates=queue.candidates(z, target, g)
                            )
                        elif cfg["objective"] == "arcface":
                            loss = arcface_loss(z, target, model.head.classifier.weight, margin=0.2)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite loss")
                    amp.scale(loss / len(names)).backward()
                    total += float(loss.detach()) / len(names)
                    queue.enqueue(z, target, g)
                amp.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(parameters, 1)
                amp.step(opt)
                amp.update()
                step += 1
                if step % 5 == 0:
                    tracker.log(
                        {
                            "optimizer_step": step,
                            "train/loss": float(loss.detach()),
                            "learning_rate/backbone": cfg["backbone_lr"],
                            "learning_rate/head": cfg["head_lr"],
                        }
                    )
            row = {
                "epoch": epoch + 1,
                "optimizer_step": step,
                "train_loss": total / cfg["steps_per_epoch"],
            }
            if selecting or cfg.get("monitor_each_epoch", False):
                probe, _ = evaluate(np.flatnonzero(~tr))
                score = metrics(y[~tr], probe, names)
                row.update({"val_macro_f1": score["macro_f1"], "val_loss": score["nll"]})
                if selecting:
                    if score["macro_f1"] > best_score + cfg.get("min_delta", 0.001):
                        best_score, best_epoch, bad_epochs = score["macro_f1"], epoch + 1, 0
                        torch.save(
                            {
                                "model_delta": model.delta_state_dict(),
                                "base_sha256": sha,
                                "epoch": best_epoch,
                            },
                            out / "selected_checkpoint.pt",
                        )
                    else:
                        bad_epochs += 1
                    write_json(
                        out / "selection.json",
                        {
                            "best_epoch": best_epoch,
                            "inner_macro_f1": best_score,
                            "outer_validation_used": False,
                        },
                    )
            history.append(row)
            tracker.log(row)
            # Delta-only checkpoint avoids copying the immutable 380MB encoder for each run.
            state = {
                "model_delta": model.delta_state_dict(),
                "optimizer": opt.state_dict(),
                "amp": amp.state_dict(),
                "queue": queue.entries,
                "sampler_rng": sampler.rng.bit_generator.state,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                "epoch": epoch + 1,
                "step": step,
                "history": history,
                "seen": sorted(seen),
                "base_sha256": sha,
                "selection_state": (best_score, best_epoch, bad_epochs),
            }
            torch.save(state, out / "last_checkpoint.tmp")
            (out / "last_checkpoint.tmp").replace(out / "last_checkpoint.pt")
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)
            if selecting and (
                bad_epochs >= cfg.get("patience", 6)
                or time.monotonic() - began > cfg["max_seconds"]
            ):
                break
            if time.monotonic() - began > cfg["max_seconds"] and epoch + 1 < cfg["epochs"]:
                write_json(
                    out / "status.json",
                    {
                        "status": "budget_exhausted",
                        "completed_epochs": epoch + 1,
                        "resume_command": f".venv/bin/python scripts/run_enes_partial_metric.py --config {args.config} --resume",
                    },
                )
                return
        if selecting:
            selected = torch.load(
                out / "selected_checkpoint.pt", map_location="cpu", weights_only=False
            )
            model.load_state_dict(selected["model_delta"], strict=False)
        logits, embedding = evaluate()
        result = {
            "classification": metrics(y[~tr], logits[~tr], names),
            "seconds": time.monotonic() - began,
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0,
            "trainable_parameters": sum(p.numel() for p in parameters),
            "unique_training_samples_processed": len(seen),
            "source_infants_processed": int(frame.iloc[sorted(seen)].infant_id.nunique()),
            "recording_groups_processed": int(frame.iloc[sorted(seen)].recording_id.nunique()),
            "selection": "Training-only inner Macro F1"
            if selecting
            else "Fixed predeclared final epoch; no outer validation model selection",
            "embedding": evaluate_embedding(
                embedding, frame, labels=names, strict_infant=cfg.get("strict_infant", True)
            ),
        }
        write_json(out / "results.json", result)
        write_json(
            out / "per_infant_local.json",
            {
                infant: metrics(y[idx], logits[idx], names)
                for infant, idx in frame[~tr].groupby("infant_id").groups.items()
            },
        )
        torch.save(
            {"model_delta": model.delta_state_dict(), "base_sha256": sha, "config": cfg},
            out / "checkpoint.pt",
        )
        np.save(out / "embeddings.npy", embedding)
        np.savez(out / "validation_logits.npz", logits=logits[~tr], labels=y[~tr])
        tracker.log(
            {
                f"validation/{k}": result["classification"][k]
                for k in ["macro_f1", "balanced_accuracy", "nll", "ece_10_bins"]
            }
        )
        tracker.log({"peak_vram_mb": result["peak_vram_mb"]})
        write_json(
            out / "status.json", {"status": "complete", "test_enabled": False, "deployed": False}
        )
    finally:
        tracker.finish()
    make_plots(embedding, frame, out / "visualizations", out.name, labels=names)
    upload(out, sorted((out / "visualizations").glob("*.png")))


if __name__ == "__main__":
    main()
