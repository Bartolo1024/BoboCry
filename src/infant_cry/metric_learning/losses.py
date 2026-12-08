"""Metric losses exclude recording equivalents from positive AND negative pairs."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def supervised_contrastive(z, labels, groups, temperature=0.1, candidates=None):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    cz, cy, cg = (z, labels, groups) if candidates is None else candidates
    logits = F.normalize(z.float(), dim=1) @ F.normalize(cz.float(), dim=1).T / temperature
    allowed = groups[:, None] != cg[None, :]
    positive = allowed & (labels[:, None] == cy[None, :])
    valid = positive.any(1) & allowed.any(1)
    if not valid.any():
        return z.sum() * 0
    logits, allowed, positive = logits[valid], allowed[valid], positive[valid]
    logp = logits - logits.masked_fill(~allowed, -torch.inf).logsumexp(1, keepdim=True)
    return -(logp.masked_fill(~positive, 0).sum(1) / positive.sum(1)).mean()


def arcface_loss(z, labels, weights, margin=0.2, scale=16):
    cosine = F.linear(F.normalize(z.float(), dim=1), F.normalize(weights.float(), dim=1)).clamp(
        -1 + 1e-6, 1 - 1e-6
    )
    sine = (1 - cosine.square()).clamp_min(1e-8).sqrt()
    phi = cosine * math.cos(margin) - sine * math.sin(margin)
    phi = torch.where(
        cosine > math.cos(math.pi - margin), phi, cosine - math.sin(math.pi - margin) * margin
    )
    onehot = F.one_hot(labels, cosine.shape[1]).bool()
    return F.cross_entropy(scale * torch.where(onehot, phi, cosine), labels)


def triplet_loss(z, labels, groups, margin=0.2):
    distance = 1 - F.normalize(z.float(), dim=1) @ F.normalize(z.float(), dim=1).T
    allowed = groups[:, None] != groups[None, :]
    positive = allowed & (labels[:, None] == labels[None, :])
    negative = allowed & (labels[:, None] != labels[None, :])
    valid = positive.any(1) & negative.any(1)
    if not valid.any():
        return z.sum() * 0
    hardest_positive = distance.masked_fill(~positive, -torch.inf).max(1).values[valid]
    nearest_negative = distance.masked_fill(~negative, torch.inf).min(1).values[valid]
    return F.relu(hardest_positive - nearest_negative + margin).mean()


class ProxyAnchor(nn.Module):
    def __init__(self, dimension, classes=5, alpha=16.0, margin=0.1):
        super().__init__()
        self.proxies = nn.Parameter(torch.randn(classes, dimension) * 0.01)
        self.alpha, self.margin = alpha, margin

    def forward(self, z, labels):
        cosine = F.normalize(z.float(), dim=1) @ F.normalize(self.proxies.float(), dim=1).T
        pos = F.one_hot(labels, len(self.proxies)).bool()
        zero = torch.zeros(1, len(self.proxies), device=z.device)
        positive = torch.logsumexp(
            torch.cat([zero, (-self.alpha * (cosine - self.margin)).masked_fill(~pos, -torch.inf)]),
            dim=0,
        )
        negative = torch.logsumexp(
            torch.cat([zero, (self.alpha * (cosine + self.margin)).masked_fill(pos, -torch.inf)]),
            dim=0,
        )
        return positive[pos.any(0)].mean() + negative.mean()


class SupervisedQueue:
    def __init__(self, capacity=256):
        self.capacity = capacity
        self.entries = None

    def candidates(self, z, y, groups):
        if self.entries is None:
            return z, y, groups
        # A current view supersedes its older queued recording equivalent.
        keep = ~torch.isin(self.entries[2], groups.detach().cpu())
        return tuple(
            torch.cat([a, b[keep].to(a.device)], 0) for a, b in zip((z, y, groups), self.entries)
        )

    def enqueue(self, z, y, groups):
        values = (z.detach(), y.detach(), groups.detach())
        if self.entries is not None:
            keep = ~torch.isin(self.entries[2], groups.detach().cpu())
            values = tuple(
                torch.cat([b[keep].to(a.device), a], 0) for a, b in zip(values, self.entries)
            )
        # Keep the latest view when a batch itself contains recording equivalents.
        last = {int(group): i for i, group in enumerate(values[2].cpu())}
        indices = sorted(last.values())[-self.capacity :]
        self.entries = tuple(x[indices].cpu().clone() for x in values)
