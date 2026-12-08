"""Local cached-feature head inference using the same frozen encoder/crop as training."""

import json
from pathlib import Path
import math
import numpy as np
import torch
from scipy.signal import resample_poly
from scipy.special import softmax
from infant_cry.common import ROOT
from infant_cry.metric_learning import LABELS
from infant_cry.metric_learning.model import MetricHead, MaskedPooling
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.settings import Audio


class MetricInference:
    def __init__(self, path):
        path = Path(path)
        self.meta = json.loads((path / "metadata.json").read_text())
        if self.meta["labels"] != LABELS:
            raise ValueError("Primary model must retain the five-class taxonomy")
        cfg = self.meta["config"]
        self.head = MetricHead(
            self.meta["input_dim"],
            cfg["embedding_dim"],
            cfg["hidden_dim"],
            cfg["dropout"],
            cfg["objective"],
        ).eval()
        state = torch.load(path / "checkpoint.pt", weights_only=True, map_location="cpu")
        self.head.load_state_dict(state["model"])
        self.scaler = dict(np.load(path / "scaler.npz"))
        self.name = self.meta["representation"]
        if self.name.startswith("wavlm_"):
            from transformers import WavLMModel, AutoFeatureExtractor

            source = ROOT / "models/pretrained/wavlm-base-plus"
            self.encoder = WavLMModel.from_pretrained(source, local_files_only=True).eval()
            self.extractor = AutoFeatureExtractor.from_pretrained(source, local_files_only=True)
            self.layer = int(self.name.split("_")[1].replace("layer", ""))
            self.pool = MaskedPooling(
                self.encoder.config.hidden_size,
                "mean_std" if self.name.endswith("mean_std") else "mean",
            ).eval()
        elif self.name in ["original_ast", "cryceleb_ast", "enes_ast"]:
            from transformers import ASTModel, AutoFeatureExtractor

            source = (
                ROOT
                / {
                    "original_ast": "models/pretrained/ast",
                    "cryceleb_ast": "artifacts/domain_adaptation/cryceleb_ssl_full_v1/encoder",
                    "enes_ast": "artifacts/domain_adaptation/enes_ssl_full_permission_v1/encoder",
                }[self.name]
            )
            self.encoder = ASTModel.from_pretrained(source, local_files_only=True).eval()
            self.extractor = AutoFeatureExtractor.from_pretrained(source, local_files_only=True)
            self.processor = AudioProcessor(Audio().model_dump(), "ast", self.extractor)
        else:
            raise ValueError("This backbone does not yet have a verified inference adapter")
        self.encoder.requires_grad_(False)
        self.head.requires_grad_(False)

    @torch.inference_mode()
    def predict(self, wave, sr, threshold=0.6):
        wave = np.asarray(wave, dtype=np.float32)
        if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all():
            raise ValueError("Invalid audio")
        if sr != 16000:
            g = math.gcd(sr, 16000)
            wave = resample_poly(wave, 16000 // g, sr // g).astype("float32")
        start = max(0, (len(wave) - 80000) // 2)
        wave = wave[start : start + 80000]
        if self.name.startswith("wavlm_"):
            inputs = self.extractor(
                wave, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
            )
            h = self.encoder(**inputs, output_hidden_states=True).hidden_states[self.layer]
            mask = self.encoder._get_feature_vector_attention_mask(
                h.shape[1], inputs["attention_mask"]
            )
            original = self.pool(h, mask).numpy()
        else:
            wave = self.processor.waveform(wave, 16000)
            original = self.encoder(
                input_values=self.processor.tensor(wave).unsqueeze(0)
            ).pooler_output.numpy()
        x = torch.tensor(
            (original - self.scaler["mean"]) / self.scaler["scale"], dtype=torch.float32
        )
        logits, z = self.head(x)
        probabilities = softmax(logits[0].numpy() / self.meta.get("temperature", 1))
        uncertain = float(probabilities.max()) < threshold
        return {
            "task": "cry_reason_classification",
            "labels": LABELS,
            "probabilities": dict(zip(LABELS, map(float, probabilities))),
            "predicted_reason": "unknown" if uncertain else LABELS[int(probabilities.argmax())],
            "confidence": float(probabilities.max()),
            "uncertain": uncertain,
            "calibrated": self.meta.get("calibrated", False),
            "is_medical_diagnosis": False,
            "embedding": z[0].tolist(),
            "embedding_dimension": z.shape[1],
            "original_embedding_dimension": original.shape[1],
            "architecture": self.name,
        }
