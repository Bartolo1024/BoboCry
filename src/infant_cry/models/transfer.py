"""Pretrained AST plus configurable supervised head. Tiny random AST exists only in tests."""

import torch
from torch import nn


class ClassificationHead(nn.Module):
    def __init__(self, dimension, classes, hidden_dim=0, dropout=0.2):
        super().__init__()
        self.layers = (
            nn.Sequential(
                nn.LayerNorm(dimension),
                nn.Linear(dimension, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, classes),
            )
            if hidden_dim
            else nn.Sequential(
                nn.LayerNorm(dimension), nn.Dropout(dropout), nn.Linear(dimension, classes)
            )
        )

    def forward(self, x):
        return self.layers(x)


class AudioClassifier(nn.Module):
    def forward(self, x):
        return self.head(self.extract_embeddings(x))

    def counts(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}


class ASTClassifier(AudioClassifier):
    def __init__(self, model_cfg, classes, backbone=None, extractor=None):
        super().__init__()
        from transformers import ASTModel, ASTFeatureExtractor

        if backbone is None:
            from huggingface_hub import HfApi

            revision = model_cfg.get("revision")
            from pathlib import Path

            local = Path(model_cfg["checkpoint"])
            if local.is_dir():
                metadata = local / ".cache/huggingface/download/config.json.metadata"
                if metadata.exists():
                    revision = metadata.read_text().splitlines()[0]
                else:
                    from infant_cry.common import checksum

                    revision = "local-sha256:" + checksum(local / "config.json")
            elif not revision:
                revision = HfApi().model_info(model_cfg["checkpoint"]).sha
            model_cfg["revision"] = revision
            backbone = ASTModel.from_pretrained(model_cfg["checkpoint"], revision=revision)
            extractor = ASTFeatureExtractor.from_pretrained(
                model_cfg["checkpoint"], revision=revision
            )
        self.backbone = backbone
        self.extractor = extractor
        self.dimension = backbone.config.hidden_size
        self.head = ClassificationHead(self.dimension, classes, **model_cfg["head"])
        self.configure_transfer(model_cfg["transfer_learning"])
        if model_cfg.get("gradient_checkpointing"):
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    def configure_transfer(self, cfg):
        self.mode = cfg["mode"]
        for p in self.backbone.parameters():
            p.requires_grad_(self.mode == "full_finetune")
        if self.mode == "lora":
            from peft import LoraConfig, get_peft_model

            targets = [
                name
                for name, module in self.backbone.named_modules()
                if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in ("query", "value")
            ]
            if not targets:
                raise ValueError("AST query/value projections were not found for LoRA")
            self.backbone = get_peft_model(
                self.backbone,
                LoraConfig(
                    r=cfg.get("lora_rank", 8),
                    lora_alpha=cfg.get("lora_alpha", 16),
                    lora_dropout=cfg.get("lora_dropout", 0.1),
                    target_modules=targets,
                    bias="none",
                ),
            )
        if self.mode == "partial_finetune":
            # Inspect the loaded architecture; fail explicitly if Transformers changes it.
            blocks = getattr(getattr(self.backbone, "encoder", None), "layer", None)
            if not isinstance(blocks, nn.ModuleList):
                raise ValueError("AST transformer blocks not found")
            n = cfg["unfreeze_last_n_blocks"]
            if n > len(blocks):
                raise ValueError("Requested more unfrozen blocks than available")
            for block in blocks[-n:]:
                for p in block.parameters():
                    p.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        if self.mode == "frozen_backbone":
            self.backbone.eval()
        elif self.mode == "partial_finetune":
            self.backbone.eval()
            for block in self.backbone.encoder.layer:
                if any(p.requires_grad for p in block.parameters()):
                    block.train(mode)
        return self

    def extract_embeddings(self, x):
        if self.mode == "frozen_backbone":
            with torch.no_grad():
                return self.backbone(input_values=x).pooler_output
        return self.backbone(input_values=x).pooler_output


class MFCCMLP(AudioClassifier):
    def __init__(self, model_cfg, classes, feature_dim=48):
        super().__init__()
        self.backbone = nn.Identity()
        self.dimension = feature_dim
        self.extractor = None
        self.register_buffer("mean", torch.zeros(feature_dim))
        self.register_buffer("scale", torch.ones(feature_dim))
        self.head = ClassificationHead(feature_dim, classes, **model_cfg["head"])

    def extract_embeddings(self, x):
        return (x - self.mean) / self.scale


MODEL_REGISTRY = {"ast": ASTClassifier, "mfcc_mlp": MFCCMLP}


def create_model(cfg, classes, audio, **kwargs):
    name = cfg["architecture"]
    if name not in MODEL_REGISTRY:
        raise NotImplementedError(f"{name} is reserved; use implemented ast or mfcc_mlp")
    if name == "mfcc_mlp":
        kwargs["feature_dim"] = 2 * audio["n_mfcc"] + 8
    return MODEL_REGISTRY[name](cfg, classes, **kwargs)
