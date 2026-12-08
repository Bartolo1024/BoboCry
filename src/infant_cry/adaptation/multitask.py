"""Optional masked task heads. No labels are inferred for unlabeled samples."""

from torch import nn
from torch.nn import functional as F


class MaskedTaskHeads(nn.Module):
    def __init__(self, encoder, dimension, class_counts):
        super().__init__()
        self.encoder = encoder
        self.heads = nn.ModuleDict(
            {task: nn.Linear(dimension, count) for task, count in class_counts.items()}
        )

    def forward(self, inputs, targets):
        embedding = self.encoder(input_values=inputs).pooler_output
        losses = {}
        logits = {task: head(embedding) for task, head in self.heads.items()}
        for task, labels in targets.items():
            valid = labels != -100
            if valid.any():
                losses[task] = F.cross_entropy(logits[task][valid], labels[valid])
        loss = sum(losses.values()) if losses else embedding.sum() * 0
        return logits, loss, losses
