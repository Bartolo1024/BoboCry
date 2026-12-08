import torch
from torch import nn
from torch.nn import functional as F


class MaskedPooling(nn.Module):
    def __init__(self, dimension, mode="mean_std", temporal="none"):
        super().__init__()
        if mode not in {"mean", "mean_std", "attentive_std", "native"}:
            raise ValueError("Unsupported pooling")
        if temporal not in {"none", "conv", "transformer"}:
            raise ValueError("Unsupported temporal aggregation")
        self.mode, self.temporal = mode, temporal
        self.conv = nn.Conv1d(dimension, dimension, 3, padding=1) if temporal == "conv" else None
        self.transformer = (
            nn.TransformerEncoderLayer(dimension, 4, dimension * 2, dropout=0.1, batch_first=True)
            if temporal == "transformer"
            else None
        )
        self.attention = nn.Linear(dimension, 1) if mode == "attentive_std" else None
        self.output_dim = dimension * (2 if mode in {"mean_std", "attentive_std"} else 1)

    def forward(self, x, mask):
        mask = mask.bool()
        if x.ndim != 3 or mask.shape != x.shape[:2] or not mask.any(1).all():
            raise ValueError("Every sequence needs a nonempty valid-frame mask")
        x = x.masked_fill(~mask[..., None], 0)
        if self.conv is not None:
            x = F.gelu(self.conv(x.transpose(1, 2)).transpose(1, 2))
        if self.transformer is not None:
            x = self.transformer(x, src_key_padding_mask=~mask)
        x = x.masked_fill(~mask[..., None], 0)
        if self.mode == "native":
            raise ValueError("Native pooling must come from the encoder, not guessed from frames")
        if self.attention is not None:
            weights = self.attention(x).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(1)
        else:
            weights = mask.float() / mask.sum(1, keepdim=True)
        mean = (x * weights[..., None]).sum(1)
        if self.mode == "mean":
            return mean
        var = ((x - mean[:, None]) ** 2 * weights[..., None]).sum(1)
        return torch.cat([mean, var.clamp_min(1e-8).sqrt()], 1)


class MetricHead(nn.Module):
    def __init__(
        self, input_dim, embedding_dim=256, hidden_dim=256, dropout=0.2, objective="ce", classes=5
    ):
        super().__init__()
        if embedding_dim not in {128, 256, 512}:
            raise ValueError("Embedding dimension must be 128, 256 or 512")
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.classifier = nn.Linear(embedding_dim, classes, bias=False)
        self.objective = objective

    def forward(self, original):
        z = F.normalize(self.projection(original), dim=-1)
        logits = (
            self.classifier(z)
            if self.objective != "arcface"
            else 16 * F.linear(z, F.normalize(self.classifier.weight, dim=-1))
        )
        return logits, z


class SharedTaskModel(nn.Module):
    """Independent heads; primary head always has five classes."""

    def __init__(self, input_dim, embedding_dim=256, descriptors=176):
        super().__init__()
        self.primary = MetricHead(input_dim, embedding_dim)
        self.auxiliary = nn.ModuleDict(
            {
                "enes_context": nn.Linear(embedding_dim, 3),
                "dbl_vocalization": nn.Linear(embedding_dim, 5),
                "acoustic_descriptors": nn.Linear(embedding_dim, descriptors),
            }
        )

    def forward(self, original):
        primary, z = self.primary(original)
        return {"everyday_reason": primary, **{k: head(z) for k, head in self.auxiliary.items()}}, z


def masked_multitask_loss(outputs, targets, task_weights=None, sample_weights=None):
    task_weights, sample_weights = task_weights or {}, sample_weights or {}
    losses = {}
    for task, target in targets.items():
        if task == "acoustic_descriptors":
            valid = torch.isfinite(target)
            if valid.any():
                losses[task] = F.mse_loss(outputs[task][valid], target[valid])
        else:
            valid = target != -100
            if valid.any():
                loss = F.cross_entropy(outputs[task][valid], target[valid], reduction="none")
                w = sample_weights.get(task, torch.ones_like(target, dtype=torch.float))[valid]
                if (w < 0).any() or not torch.isfinite(w).all():
                    raise ValueError("Invalid supervision weights")
                if w.sum() > 0:
                    losses[task] = (loss * w).sum() / w.sum()
    active = {k: v for k, v in losses.items() if task_weights.get(k, 1) > 0}
    denom = sum(task_weights.get(k, 1) for k in active)
    total = (
        sum(v * task_weights.get(k, 1) for k, v in active.items()) / denom
        if denom
        else sum(v.sum() * 0 for v in outputs.values())
    )
    return total, losses
