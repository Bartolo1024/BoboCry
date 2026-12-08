"""Fixed development probes and redacted prediction examples; never final-test data."""

import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from infant_cry.training.metrics import metrics


def diagnostic_subset(frame, count, seed):
    """Round-robin labels and infants/recordings; deliberately not prevalence representative."""
    if frame.empty or not count:
        return frame.iloc[:0].copy()
    if "partition" in frame and not frame.partition.isin(["train", "validation"]).all():
        raise ValueError("Diagnostic probes cannot use test recordings")
    shuffled = frame.sample(frac=1, random_state=seed).copy()
    group = shuffled.infant_id.fillna(shuffled.recording_id)
    shuffled["_group_rank"] = shuffled.groupby([shuffled.normalized_label, group]).cumcount()
    shuffled = shuffled.sort_values("_group_rank", kind="stable")
    queues = [list(g.index) for _, g in shuffled.groupby("normalized_label", sort=True)]
    chosen = []
    while len(chosen) < min(count, len(frame)):
        for queue in queues:
            if queue and len(chosen) < count:
                chosen.append(queue.pop(0))
    return frame.loc[chosen].reset_index(drop=True)


def prediction_examples(y, logits, labels, count=12, temperature=1.0):
    probabilities = softmax(np.asarray(logits) / temperature, axis=1)
    selected = []
    # Fixed first rows per true class, not selected for correctness or confidence.
    queues = [list(np.flatnonzero(np.asarray(y) == i)) for i in range(len(labels))]
    while len(selected) < min(count, len(y)):
        for queue in queues:
            if queue and len(selected) < count:
                selected.append(queue.pop(0))
    return [
        dict(
            case=f"validation_case_{i + 1:04d}",
            source_index=int(i),
            true_label=labels[int(y[i])],
            predicted_label=labels[int(probabilities[i].argmax())],
            correct=bool(probabilities[i].argmax() == y[i]),
            confidence=float(probabilities[i].max()),
            probabilities=dict(zip(labels, map(float, probabilities[i]))),
        )
        for i in selected
    ]


def append_json(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


class DevelopmentMonitor:
    def __init__(self, trainer, processor, tracker, writer):
        self.trainer, self.tracker, self.writer = trainer, tracker, writer
        self.cfg = trainer.cfg["training"]["monitoring"]
        self.output = trainer.output / "monitoring"
        self.output.mkdir(exist_ok=True)
        self.frames, self.loaders = {}, {}
        if self.cfg["validation_every_optimizer_steps"]:
            for name in ["train", "validation"]:
                self.frames[name] = diagnostic_subset(
                    trainer.fold.partitions[name].reset_index(drop=True),
                    self.cfg["probe_samples"],
                    trainer.cfg["experiment"]["seed"],
                )
                self.frames[name].to_parquet(self.output / (name + "_probe.parquet"), index=False)
                self.loaders[name] = trainer.loader(
                    self.frames[name], processor, False, True, workers_override=0
                )
        self.loss_sum = self.weight_sum = 0.0

    def observe_loss(self, loss, weight):
        self.loss_sum += loss * weight
        self.weight_sum += weight

    def log_training(self, step, epoch_fraction, optimizer):
        if not self.weight_sum:
            return
        values = {
            "optimizer_step": step,
            "epoch_fraction": epoch_fraction,
            "train/loss_interval": self.loss_sum / self.weight_sum,
            "learning_rate/backbone": optimizer.param_groups[0]["lr"],
            "learning_rate/head": optimizer.param_groups[1]["lr"],
        }
        self.emit(values)
        self.loss_sum = self.weight_sum = 0.0

    def emit(self, values):
        append_json(self.output / "events.jsonl", values)
        self.tracker.log(values)
        if self.writer:
            for key, value in values.items():
                if key != "optimizer_step":
                    self.writer.add_scalar(key, value, values["optimizer_step"])

    def probe(self, model, loss_fn, step, epoch_fraction):
        import torch

        if not self.loaders:
            return
        training = model.training
        values = {"optimizer_step": step, "epoch_fraction": epoch_fraction}
        # Diagnostic evaluation must not advance training dropout/loader RNGs.
        try:
            with torch.random.fork_rng(
                devices=[torch.cuda.current_device()] if self.trainer.device == "cuda" else []
            ):
                for name, loader in self.loaders.items():
                    _, y, z, _ = self.trainer.evaluate_loader(
                        model, loader, loss_fn, "Fixed " + name + " probe"
                    )
                    result = metrics(y, z, self.trainer.labels)
                    for key in ["nll", "macro_f1", "accuracy", "ece_10_bins"]:
                        values[f"probe/{name}_{key}"] = result[key]
                    if name == "validation":
                        examples = prediction_examples(
                            y, z, self.trainer.labels, self.cfg["prediction_examples"]
                        )
                        append_json(
                            self.output / "predictions.jsonl",
                            {
                                "optimizer_step": step,
                                "temperature": 1.0,
                                "calibration": "uncalibrated diagnostic",
                                "examples": examples,
                            },
                        )
                        self.tracker.examples(examples, step)
        finally:
            model.train(training)
        values["probe/nll_gap"] = values["probe/validation_nll"] - values["probe/train_nll"]
        self.emit(values)
