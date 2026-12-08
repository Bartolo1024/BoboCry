"""Class weights depend only on the supplied training partition."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def training_class_weights(train, labels, strategy):
    if strategy not in ("weighted_loss", "sqrt_weighted_loss"):
        return None
    counts = np.asarray([(train.normalized_label == label).sum() for label in labels])
    if (counts == 0).any():
        raise ValueError("Cannot weight a missing training class")
    weights = len(train) / (len(labels) * counts)
    if strategy == "sqrt_weighted_loss":
        weights = np.sqrt(weights)
        weights /= np.average(weights, weights=counts)
    return torch.tensor(weights, dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()
