"""Training-only hierarchical sampling and immutable task masks."""

import numpy as np
import torch
from torch.utils.data import Sampler


class HierarchicalSampler(Sampler):
    """Uniform dataset -> source infant (or recording fallback) -> recording -> clip."""

    def __init__(self, frame, samples, seed=42):
        if "partition" in frame and not frame.partition.eq("train").all():
            raise ValueError("Sampling weights must use training rows only")
        self.samples, self.seed, self.epoch = samples, seed, 0
        self.tree = {}
        for i, row in enumerate(frame.itertuples()):
            group = (
                row.infant_id
                if isinstance(row.infant_id, str) and row.infant_id
                else row.recording_id
            )
            self.tree.setdefault(row.dataset_name, {}).setdefault(group, {}).setdefault(
                row.recording_id, []
            ).append(i)
        if not self.tree:
            raise ValueError("Empty training sampler")

    def __len__(self):
        return self.samples

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.samples):
            datasets = list(self.tree)
            infants = self.tree[datasets[int(rng.integers(len(datasets)))]]
            groups = list(infants)
            recordings = infants[groups[int(rng.integers(len(groups)))]]
            parents = list(recordings)
            clips = recordings[parents[int(rng.integers(len(parents)))]]
            yield int(rng.choice(clips))


def masked_task_loss(logits, targets, weights=None):
    weights = weights or {}
    losses = {}
    for task, labels in targets.items():
        valid = labels != -100
        if valid.any():
            losses[task] = torch.nn.functional.cross_entropy(logits[task][valid], labels[valid])
    denominator = sum(weights.get(k, 1.0) for k in losses)
    if not losses:
        return sum(x.sum() * 0 for x in logits.values()), losses
    return sum(weights.get(k, 1.0) * v for k, v in losses.items()) / denominator, losses


def balanced_recording_weights(frame):
    """Equal infant mass, equal parent mass within infants; training rows only."""
    if "partition" in frame and not frame.partition.eq("train").all():
        raise ValueError("Classifer weights require training rows only")
    counts = frame.groupby("recording_id").sample_id.transform("size")
    parents = frame.groupby("infant_id").recording_id.transform("nunique")
    weights = 1.0 / (counts * parents)
    return weights.to_numpy() / weights.mean()
