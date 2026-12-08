"""Frozen AST embeddings; model revision must be pinned explicitly."""

from infant_cry.common import device


class ASTEmbedder:
    def __init__(self, model_id, revision):
        if not revision or len(revision) != 40:
            raise ValueError("Supply a 40-character HF model commit SHA for reproducibility")
        import torch
        from transformers import ASTFeatureExtractor, ASTModel

        self.torch = torch
        self.device = device()
        self.extractor = ASTFeatureExtractor.from_pretrained(model_id, revision=revision)
        self.model = ASTModel.from_pretrained(model_id, revision=revision).eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    def __call__(self, y, sr=16000):
        inputs = self.extractor(y, sampling_rate=sr, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            return self.model(**inputs).pooler_output[0].cpu().numpy()
