import csv
import json
import platform
import random
import time
from contextlib import nullcontext
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler, get_worker_info
from tqdm.auto import tqdm
from infant_cry.common import device, write_json
from infant_cry.data.dataset import AudioDataset
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.models.transfer import create_model
from infant_cry.training.metrics import metrics
from infant_cry.training.calibration import calibration_report
from infant_cry.training.losses import training_class_weights, FocalLoss
from infant_cry.training.checkpointing import save_model, load_model


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    """Independent, repeatable augmentation RNGs in spawned CPU workers."""
    info = get_worker_info()
    random.seed(info.seed)
    np.random.seed(info.seed % 2**32)
    info.dataset.rng = np.random.default_rng(info.seed)
    torch.set_num_threads(1)


class Trainer:
    def __init__(self, config, fold, output, resume=None):
        self.cfg = config.model_dump()
        self.fold = fold
        self.output = output
        self.resume = resume
        self.labels = config.data.labels
        self.device = device()

    def loader(self, df, processor, train=False, sliding=False, workers_override=None):
        ds = AudioDataset(
            df,
            processor,
            self.labels,
            train,
            self.cfg["augmentation"],
            self.cfg["experiment"]["seed"],
            sliding,
        )
        sampler = None
        if train and self.cfg["training"].get("sampling") == "hierarchical":
            from infant_cry.adaptation.sampling import HierarchicalSampler

            if self.cfg["training"]["class_balance"]["strategy"] == "weighted_sampling":
                raise ValueError("Choose hierarchical or weighted sampling, not both")
            sampler = HierarchicalSampler(df, len(df), self.cfg["experiment"]["seed"])
        if train and self.cfg["training"]["class_balance"]["strategy"] == "weighted_sampling":
            counts = df.normalized_label.value_counts()
            sampler = WeightedRandomSampler(
                [1 / counts[x] for x in df.normalized_label], len(df), replacement=True
            )
        workers = (
            self.cfg["training"]["num_workers"] if workers_override is None else workers_override
        )
        options = {}
        if workers:
            options = {
                "multiprocessing_context": "spawn",
                "worker_init_fn": seed_worker,
                "prefetch_factor": self.cfg["training"]["prefetch_factor"],
            }
        return DataLoader(
            ds,
            batch_size=self.cfg["training"]["batch_size"],
            shuffle=train and sampler is None,
            sampler=sampler,
            num_workers=workers,
            pin_memory=self.device == "cuda",
            **options,
        )

    def evaluate_loader(self, model, loader, loss_fn, description="Evaluation"):
        model.eval()
        logits = []
        ys = []
        indices = []
        total = 0
        with (
            torch.inference_mode(),
            tqdm(
                loader, desc=description, unit="batch", dynamic_ncols=True, mininterval=1
            ) as progress,
        ):
            for x, y, idx in progress:
                z = model(x.to(self.device, non_blocking=self.device == "cuda"))
                total += float(
                    loss_fn(z, y.to(self.device, non_blocking=self.device == "cuda"))
                ) * len(y)
                logits.extend(z.cpu().numpy())
                ys.extend(y.numpy())
                indices.extend(idx.numpy())
        if not ys:
            return None
        # Aggregate all deterministic windows before calculating recording-level metrics.
        indices = np.array(indices)
        z = np.array(logits)
        y = np.array(ys)
        keys = sorted(set(indices))
        z = np.stack([z[indices == i].mean(0) for i in keys])
        y = np.array([y[indices == i][0] for i in keys])
        return total / len(indices), y, z, keys

    def run(self):
        c = self.cfg
        t = c["training"]
        seed_all(c["experiment"]["seed"])
        torch.set_num_threads(t["cpu_threads"])
        start = time.monotonic()
        self.output.mkdir(parents=True, exist_ok=True)
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = create_model(c["model"], len(self.labels), c["audio"]).to(self.device)
        processor = AudioProcessor(c["audio"], c["model"]["architecture"], model.extractor)
        train = self.loader(self.fold.partitions["train"], processor, True)
        val = self.loader(self.fold.partitions["validation"], processor, False, True)
        if not len(val.dataset):
            raise ValueError("Nonempty validation partition required for model selection")
        if c["model"]["architecture"] == "mfcc_mlp":
            # Estimate normalization exclusively from deterministic training features.
            clean = self.loader(self.fold.partitions["train"], processor)
            features = torch.cat([x for x, _, _ in clean])
            model.mean.copy_(features.mean(0).to(self.device))
            model.scale.copy_(features.std(0).clamp_min(1e-5).to(self.device))
        weights = training_class_weights(
            self.fold.partitions["train"], self.labels, t["class_balance"]["strategy"]
        )
        if weights is not None:
            weights = weights.to(self.device)
        write_json(
            self.output / "class_weights.json",
            {
                "source": "training partition only",
                "labels": self.labels,
                "weights": weights.detach().cpu().tolist() if weights is not None else None,
            },
        )
        loss_fn = (
            FocalLoss(t["focal_gamma"])
            if t["loss"] == "focal"
            else torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=t["label_smoothing"])
        )
        validation_loss_fn = torch.nn.CrossEntropyLoss()
        groups = [
            {
                "params": [p for p in model.backbone.parameters() if p.requires_grad],
                "lr": t["learning_rate"]["backbone"],
            },
            {"params": model.head.parameters(), "lr": t["learning_rate"]["head"]},
        ]
        optimizer = torch.optim.AdamW(groups, weight_decay=t["weight_decay"])
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, t["epochs"])
            if t["scheduler"] == "cosine"
            else None
        )
        amp = self.device == "cuda" and t["mixed_precision"] == "auto"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        writer = None
        if t["tensorboard"]:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(str(self.output / "tensorboard"))
        from infant_cry.training.tracking import MetricTracker

        tracker = MetricTracker(c, self.output, self.fold.name)
        epoch0 = 0
        best = -1.0
        stale = 0
        history = []
        if self.resume:
            state = torch.load(self.resume, map_location=self.device, weights_only=True)
            if state["labels"] != self.labels or state["fingerprint"] != self.fold.fingerprint:
                raise ValueError("Resume split/labels mismatch")
            if state["config"] != c:
                raise ValueError("Resume configuration mismatch")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            if scheduler:
                scheduler.load_state_dict(state["scheduler"])
            epoch0 = state["epoch"] + 1
            best = state["best"]
            stale = state["stale"]
            history = state["history"]
            torch.set_rng_state(state["rng"].cpu())
            train.dataset.rng.bit_generator.state = state["dataset_rng"]
        write_json(
            self.output / "environment.json",
            {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "device": self.device,
                "counts": model.counts(),
            },
        )
        import yaml

        (self.output / "config.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        write_json(self.output / "label_mapping.json", dict(enumerate(self.labels)))
        print(
            f"Training on {self.device}; loader workers={t['num_workers']}; "
            f"batches/epoch={len(train)}",
            flush=True,
        )
        from infant_cry.training.monitoring import DevelopmentMonitor

        monitor = DevelopmentMonitor(self, processor, tracker, writer)
        optimizer_steps = state.get("optimizer_steps", 0) if self.resume else 0
        budget_exhausted = False
        try:
            for epoch in range(epoch0, t["epochs"]):
                tick = time.monotonic()
                model.train()
                optimizer.zero_grad()
                total = 0
                loss_denominator = 0
                with tqdm(
                    train,
                    desc=f"Epoch {epoch + 1}/{t['epochs']} train",
                    unit="batch",
                    dynamic_ncols=True,
                    mininterval=1,
                ) as progress:
                    for step, (x, y, _) in enumerate(progress):
                        # Correctly scale the final shorter accumulation group.
                        group_start = (step // t["gradient_accumulation_steps"]) * t[
                            "gradient_accumulation_steps"
                        ]
                        denominator = min(
                            t["gradient_accumulation_steps"], len(train) - group_start
                        )
                        context = (
                            torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext()
                        )
                        with context:
                            loss = loss_fn(
                                model(x.to(self.device, non_blocking=self.device == "cuda")),
                                y.to(self.device, non_blocking=self.device == "cuda"),
                            )
                        batch_loss = float(loss.detach())
                        batch_weight = (
                            float(weights[y.to(self.device)].sum())
                            if weights is not None
                            else len(y)
                        )
                        monitor.observe_loss(batch_loss, batch_weight)
                        total += batch_loss * batch_weight
                        loss_denominator += batch_weight
                        progress.set_postfix(loss=f"{batch_loss:.4f}", refresh=False)
                        scaler.scale(loss / denominator).backward()
                        if (step + 1) % t["gradient_accumulation_steps"] == 0 or step + 1 == len(
                            train
                        ):
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), t["gradient_clip"])
                            scale_before = scaler.get_scale()
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad()
                            if scaler.get_scale() >= scale_before:
                                optimizer_steps += 1
                                fraction = epoch + (step + 1) / len(train)
                                settings = t["monitoring"]
                                if optimizer_steps % settings[
                                    "log_every_optimizer_steps"
                                ] == 0 or step + 1 == len(train):
                                    monitor.log_training(optimizer_steps, fraction, optimizer)
                                interval = settings["validation_every_optimizer_steps"]
                                if (
                                    interval
                                    and optimizer_steps % interval == 0
                                    and time.monotonic() - start < t["max_seconds"]
                                ):
                                    monitor.probe(
                                        model, validation_loss_fn, optimizer_steps, fraction
                                    )
                        if time.monotonic() - start > t["max_seconds"]:
                            budget_exhausted = True
                            break
                if budget_exhausted:
                    if not history:
                        raise TimeoutError(
                            "Budget ended before first epoch; no checkpoint selected"
                        )
                    break
                if scheduler:
                    scheduler.step()
                vl, y, z, _ = self.evaluate_loader(model, val, validation_loss_fn, "Validation")
                m = metrics(y, z, self.labels)
                row = {
                    "epoch": epoch + 1,
                    "train_loss": total / loss_denominator,
                    "val_loss": m["nll"],
                    "val_window_nll": vl,
                    **{
                        f"val_{k}": m[k]
                        for k in ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy")
                    },
                    "epoch_seconds": time.monotonic() - tick,
                    "head_lr": optimizer.param_groups[-1]["lr"],
                }
                row["backbone_lr"] = optimizer.param_groups[0]["lr"]
                # Record unweighted recording-level NLL, independent of loss weighting.
                row["val_nll"] = m["nll"]
                row["val_ece"] = m["ece_10_bins"]
                row["val_brier"] = m["brier"]
                np.savez_compressed(
                    self.output / f"validation_epoch_{epoch + 1:03d}.npz", y=y, logits=z
                )
                history.append(row)
                tracked = dict(row)
                for label in self.labels:
                    for metric in ("precision", "recall", "f1-score", "support"):
                        tracked[f"validation/{label}/{metric}"] = m["per_class"][label][metric]
                tracker.log(tracked, epoch + 1)
                if writer:
                    for k, v in row.items():
                        writer.add_scalar(k, v, epoch + 1)
                    for label in self.labels:
                        for metric in ("precision", "recall"):
                            writer.add_scalar(
                                f"{label}/{metric}", m["per_class"][label][metric], epoch + 1
                            )
                if m["macro_f1"] > best:
                    best = m["macro_f1"]
                    stale = 0
                    save_model(model, self.output / "best_model", c, self.labels)
                else:
                    stale += 1
                checkpoint = self.output / "last_checkpoint"
                checkpoint.mkdir(exist_ok=True)
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict() if scheduler else None,
                        "scaler": scaler.state_dict(),
                        "epoch": epoch,
                        "optimizer_steps": optimizer_steps,
                        "best": best,
                        "stale": stale,
                        "labels": self.labels,
                        "config": c,
                        "fingerprint": self.fold.fingerprint,
                        "history": history,
                        "rng": torch.get_rng_state(),
                        "dataset_rng": train.dataset.rng.bit_generator.state,
                    },
                    checkpoint / "state.pt",
                )
                with (self.output / "training_history.csv").open("w") as f:
                    w = csv.DictWriter(f, fieldnames=row)
                    w.writeheader()
                    w.writerows(history)
                print(f"epoch {epoch + 1}: val_macro_f1={m['macro_f1']:.4f}", flush=True)
                if (
                    epoch + 1 >= t["early_stopping_min_epochs"]
                    and stale >= t["early_stopping_patience"]
                ):
                    break
            model, meta = load_model(self.output / "best_model", self.device)
            _, y, z, _ = self.evaluate_loader(model, val, validation_loss_fn, "Validation")
            calibration = calibration_report(
                y, z, self.labels, self.output, t["calibrate_min_samples"]
            )
            temperature, calibrated = calibration["temperature"], calibration["fitted"]
            best_epoch = max(history, key=lambda row: row["val_macro_f1"])["epoch"]
            np.savez_compressed(self.output / "best_validation_logits.npz", y=y, logits=z)
            save_model(model, self.output / "best_model", c, self.labels, temperature, calibrated)
            result = {
                "validation": metrics(y, z, self.labels, temperature),
                "validation_raw": metrics(y, z, self.labels),
                "best_epoch": best_epoch,
                "budget_exhausted": budget_exhausted,
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated()
                if self.device == "cuda"
                else None,
                "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved()
                if self.device == "cuda"
                else None,
                "temperature": temperature,
                "calibrated": calibrated,
                "training_seconds": time.monotonic() - start,
                "parameters": model.counts(),
                "test": None,
            }
            testdf = self.fold.partitions["test"]
            if t["evaluate_test"] and len(testdf):
                test = self.loader(testdf, processor, False, True)
                _, y, z, idx = self.evaluate_loader(model, test, validation_loss_fn, "Test")
                result["test"] = metrics(y, z, self.labels, temperature)
                result["subgroups"] = {}
                for field in ("dataset_name", "infant_id", "recording_condition"):
                    subgroup = {}
                    values = testdf.iloc[idx][field].to_numpy()
                    for value in testdf[field].dropna().unique():
                        mask = values == value
                        # Keep anonymous per-infant analysis private in artifacts, never API responses.
                        if mask.any():
                            subgroup[str(value)] = metrics(
                                y[mask], z[mask], self.labels, temperature
                            )
                    result["subgroups"][field] = subgroup
                lengths = testdf.iloc[idx].duration_seconds.to_numpy()
                result["subgroups"]["duration"] = {}
                for name, mask in [("under_5s", lengths < 5), ("5s_plus", lengths >= 5)]:
                    if mask.any():
                        result["subgroups"]["duration"][name] = metrics(
                            y[mask], z[mask], self.labels, temperature
                        )
            final_metrics = {
                "best_epoch": best_epoch,
                "training_seconds": result["training_seconds"],
                "trainable_parameters": result["parameters"]["trainable"],
            }
            if result["peak_gpu_memory_bytes"] is not None:
                final_metrics["peak_gpu_memory_bytes"] = result["peak_gpu_memory_bytes"]
            for phase in ("before", "after"):
                for key in ("nll", "ece_10_bins", "brier", "incorrect_high_confidence"):
                    final_metrics[f"calibration/{phase}/{key}"] = calibration[phase][key]
            tracker.log(final_metrics, len(history) + 1)
            write_json(self.output / "metrics.json", result)
            self.plot(history, result)
            (self.output / "evaluation_report.md").write_text(
                "# Evaluation\n\n"
                + json.dumps({k: v for k, v in result.items() if k != "subgroups"}, indent=2)
                + "\n\nNo clinical validation. Consult metrics.test: null means test evaluation was disabled or unavailable.\n"
            )
            return result
        finally:
            tracker.finish()
            if writer:
                writer.close()

    def plot(self, history, result):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="train")
        ax.plot([r["epoch"] for r in history], [r["val_loss"] for r in history], label="validation")
        ax.legend()
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        fig.savefig(self.output / "learning_curves.png")
        plt.close(fig)
        m = result["test"] or result["validation"]
        fig, ax = plt.subplots()
        ax.imshow(m["confusion_matrix"])
        ax.set_xticks(range(len(self.labels)), self.labels, rotation=45, ha="right")
        ax.set_yticks(range(len(self.labels)), self.labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        fig.tight_layout()
        fig.savefig(self.output / "confusion_matrix.png")
        plt.close(fig)
