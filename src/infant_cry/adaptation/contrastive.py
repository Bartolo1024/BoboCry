"""Momentum contrast with a bounded queue and same-infant negative masking."""

import copy
import torch
from torch import nn
from torch.nn import functional as F


class MomentumContrast(nn.Module):
    def __init__(
        self, encoder, dimension, projection=128, queue_size=1024, temperature=0.2, momentum=0.999
    ):
        super().__init__()
        if temperature <= 0 or queue_size < 1 or not 0 <= momentum < 1:
            raise ValueError("Invalid contrastive hyperparameters")
        self.encoder = encoder
        self.projector = nn.Sequential(
            nn.Linear(dimension, dimension),
            nn.LayerNorm(dimension),
            nn.GELU(),
            nn.Linear(dimension, projection),
        )
        self.teacher = copy.deepcopy(encoder).requires_grad_(False).eval()
        self.teacher_projector = copy.deepcopy(self.projector).requires_grad_(False).eval()
        self.temperature, self.momentum = temperature, momentum
        self.register_buffer("queue", torch.zeros(queue_size, projection))
        self.register_buffer("queue_groups", torch.full((queue_size,), -1, dtype=torch.long))
        self.register_buffer("position", torch.zeros((), dtype=torch.long))

    def train(self, mode=True):
        super().train(mode)
        # Eval mode disables stochastic backbone dropout, but permits gradients.
        self.encoder.eval()
        self.teacher.eval()
        self.teacher_projector.eval()
        return self

    @staticmethod
    def embed(encoder, x):
        return encoder(input_values=x).pooler_output

    def forward(self, first, second, groups, sample_weights=None):
        q = F.normalize(self.projector(self.embed(self.encoder, first)).float(), dim=1)
        with torch.no_grad():
            k = F.normalize(self.teacher_projector(self.embed(self.teacher, second)).float(), dim=1)
        valid = self.queue_groups >= 0
        bank = torch.cat([k, self.queue[valid].detach().clone()])
        bank_groups = torch.cat([groups, self.queue_groups[valid]])
        negative_mask = groups[:, None] != bank_groups[None, :]
        negative = (q @ bank.T).masked_fill(~negative_mask, float("-inf"))
        positive = (q * k).sum(1, keepdim=True)
        logits = torch.cat([positive, negative], dim=1) / self.temperature
        usable = negative_mask.any(1)
        loss = (
            F.cross_entropy(
                logits[usable],
                torch.zeros(int(usable.sum()), device=q.device, dtype=torch.long),
                reduction="none",
            )
            .mul(sample_weights[usable] if sample_weights is not None else 1)
            .mean()
            if usable.any()
            else q.sum() * 0
        )
        return loss, k, int(usable.sum()), float(negative_mask.sum(1).float().mean())

    @torch.no_grad()
    def enqueue(self, keys, groups):
        for key, group in zip(keys, groups):
            idx = int(self.position)
            self.queue[idx].copy_(key)
            self.queue_groups[idx].copy_(group)
            self.position.fill_((idx + 1) % len(self.queue))

    @torch.no_grad()
    def update_teacher(self):
        for target, source in (
            (self.teacher, self.encoder),
            (self.teacher_projector, self.projector),
        ):
            for k, q in zip(target.parameters(), source.parameters()):
                k.mul_(self.momentum).add_(q, alpha=1 - self.momentum)
