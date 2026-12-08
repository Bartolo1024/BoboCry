"""WavLM final-block adaptation with correctly masked temporal pooling."""

import torch
from torch import nn
from infant_cry.metric_learning.model import MaskedPooling, MetricHead


class WavLMMetric(nn.Module):
    def __init__(
        self,
        backbone,
        classes,
        objective="ce",
        temporal="none",
        pooling="mean_std",
        unfreeze=2,
        mean=None,
        scale=None,
    ):
        super().__init__()
        self.backbone = backbone
        blocks = getattr(getattr(backbone, "encoder", None), "layers", None)
        if not isinstance(blocks, nn.ModuleList) or not 0 <= unfreeze <= len(blocks):
            raise ValueError("Cannot identify WavLM blocks or invalid unfreeze count")
        backbone.requires_grad_(False)
        self.unfreeze = unfreeze
        if unfreeze:
            for block in blocks[-unfreeze:]:
                block.requires_grad_(True)
        # Freeze the feature extractor and all lower layers; disable stochastic layer dropping.
        backbone.config.layerdrop = 0.0
        self.pool = MaskedPooling(backbone.config.hidden_size, pooling, temporal)
        self.head = MetricHead(self.pool.output_dim, objective=objective, classes=classes)
        self.register_buffer(
            "mean",
            torch.zeros(self.pool.output_dim)
            if mean is None
            else torch.as_tensor(mean, dtype=torch.float32),
        )
        self.register_buffer(
            "scale",
            torch.ones(self.pool.output_dim)
            if scale is None
            else torch.as_tensor(scale, dtype=torch.float32),
        )

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if self.unfreeze:
            for block in self.backbone.encoder.layers[-self.unfreeze :]:
                block.train(mode)
        return self

    def forward(self, input_values, attention_mask):
        output = self.backbone(
            input_values=input_values, attention_mask=attention_mask, output_hidden_states=True
        )
        # Match the frozen layer12 cache explicitly, rather than assuming output conventions.
        h = output.hidden_states[-1]
        mask = self.backbone._get_feature_vector_attention_mask(h.shape[1], attention_mask)
        original = self.pool(h, mask)
        logits, z = self.head((original - self.mean) / self.scale.clamp_min(1e-8))
        return logits, z

    def delta_state_dict(self):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {
            n: v.detach().cpu().clone()
            for n, v in self.state_dict().items()
            if n in names or n in {"mean", "scale"}
        }
