import os
import time
import threading
from pathlib import Path
import torch
import yaml
from pydantic import Field, model_validator
from typing import Literal
from infant_cry.settings import Strict, path_from_root
from infant_cry.common import ROOT, device, checksum
from infant_cry.training.checkpointing import load_model
from infant_cry.data.preprocessing import AudioProcessor


class SmoothingConfig(Strict):
    enabled: bool = True
    method: Literal["exponential_moving_average"] = "exponential_moving_average"
    alpha: float = Field(default=0.4, gt=0, le=1)


class InferenceConfig(Strict):
    mode: Literal["two_stage", "reason_only"] = "reason_only"
    reason_checkpoint: str | None = None
    detector_checkpoint: str | None = None
    window_seconds: float = Field(default=5, gt=0, le=30)
    hop_seconds: float = Field(default=1, gt=0)
    cry_threshold: float = Field(default=0.7, ge=0, le=1)
    reason_confidence_threshold: float = Field(default=0.6, ge=0, le=1)
    max_upload_bytes: int = Field(default=10485760, ge=1024)
    max_audio_seconds: float = Field(default=30, gt=0, le=120)
    max_connections: int = Field(default=4, ge=1)
    max_concurrent_inference: int = Field(default=1, ge=1)
    max_message_bytes: int = Field(default=262144, ge=1024)
    cpu_threads: int = Field(default=4, ge=1)
    smoothing: SmoothingConfig = Field(default_factory=SmoothingConfig)
    min_consecutive_predictions: int = Field(default=2, ge=1)
    allowed_origins: list[str] = ["http://localhost:8000", "http://127.0.0.1:8000"]

    @model_validator(mode="after")
    def hop(self):
        if self.hop_seconds > self.window_seconds:
            raise ValueError("Hop exceeds window")
        return self


def inference_config(path=None):
    cfg = yaml.safe_load(
        Path(
            path or os.environ.get("INFANT_CRY_CONFIG", ROOT / "configs/inference.yaml")
        ).read_text()
    )
    for key, env in [
        ("reason_checkpoint", "CRY_REASON_CHECKPOINT"),
        ("detector_checkpoint", "CRY_DETECTOR_CHECKPOINT"),
        ("mode", "CRY_MODE"),
    ]:
        if os.environ.get(env):
            cfg[key] = os.environ[env]
    return InferenceConfig.model_validate(cfg)


class InferenceEngine:
    def __init__(self, config):
        self.config = config
        self.device = device()
        if threading.current_thread() is threading.main_thread():
            torch.set_num_threads(config.cpu_threads)
        self.models = {}
        self.errors = {}
        for role, path in [
            ("reason", config.reason_checkpoint),
            ("detector", config.detector_checkpoint),
        ]:
            if not path:
                self.errors[role] = "No checkpoint configured"
                continue
            try:
                model, meta = load_model(path_from_root(path), self.device)
                expected = "cry_detection" if role == "detector" else "cry_reason_classification"
                if meta["config"]["data"]["task"] != expected:
                    raise ValueError("Checkpoint task mismatch")
                allowed = (
                    {"cry", "non_cry"}
                    if role == "detector"
                    else {
                        "hungry",
                        "belly_pain",
                        "burping",
                        "discomfort",
                        "tired",
                        "too_cold",
                        "too_hot",
                        "temperature_discomfort",
                        "fear",
                        "pain",
                        "other",
                        "unknown",
                    }
                )
                if not set(meta["labels"]) <= allowed:
                    raise ValueError("Unsupported consumer-facing labels")
                if role == "detector" and set(meta["labels"]) != {"cry", "non_cry"}:
                    raise ValueError("Invalid detector labels")
                processor = AudioProcessor(
                    meta["config"]["audio"],
                    meta["config"]["model"]["architecture"],
                    model.extractor,
                )
                self.models[role] = (
                    model,
                    meta,
                    processor,
                    checksum(path_from_root(path) / "weights.pt")[:12],
                )
            except Exception as e:
                self.errors[role] = f"Checkpoint unavailable ({type(e).__name__})"

    @property
    def ready(self):
        return "reason" in self.models and (
            self.config.mode == "reason_only" or "detector" in self.models
        )

    def info(self):
        return {
            "ready": self.ready,
            "mode": self.config.mode,
            "device": self.device,
            "errors": self.errors,
            "window_seconds": self.config.window_seconds,
            "hop_seconds": self.config.hop_seconds,
            "models": {
                role: {
                    "labels": meta["labels"],
                    "version": version,
                    "architecture": meta["config"]["model"]["architecture"],
                    "sample_rate": processor.sr,
                    "embedding_dimension": model.dimension,
                    "parameters": model.counts(),
                    "calibrated": meta["calibrated"],
                    "experiment": meta["config"]["experiment"]["name"],
                    "smoke_test": "smoke" in meta["config"]["experiment"]["name"],
                }
                for role, (model, meta, processor, version) in self.models.items()
            },
        }

    def predict_role(self, role, y, sr):
        model, meta, processor, version = self.models[role]
        start = time.perf_counter()
        xs = [processor.tensor(segment) for _, segment in processor.sliding(y, sr)]
        pre_ms = (time.perf_counter() - start) * 1000
        tick = time.perf_counter()
        with torch.inference_mode():
            logits = torch.stack([model(x.unsqueeze(0).to(self.device))[0].cpu() for x in xs]).mean(
                0
            )
            probs = torch.softmax(logits / float(meta["temperature"]), dim=0).numpy()
        model_ms = (time.perf_counter() - tick) * 1000
        debug = {
            "input_sample_rate": sr,
            "received_samples": len(y),
            "resampled_audio_shape": [processor.length],
            "input_tensor_shape": [1, *xs[0].shape],
            "architecture": meta["config"]["model"]["architecture"],
            "embedding_dimension": model.dimension,
            "raw_logits": logits.tolist(),
            "softmax_probabilities": torch.softmax(logits, dim=0).tolist(),
            "calibrated_probabilities": probs.tolist() if meta["calibrated"] else None,
            "device": self.device,
            "parameter_count": model.counts(),
            "preprocessing_ms": pre_ms,
            "model_execution_ms": model_ms,
        }
        if xs[0].ndim == 2:
            # Downsample only for visualization; actual model tensor is unchanged.
            debug["log_mel"] = xs[0][
                :: max(1, xs[0].shape[0] // 96), :: max(1, xs[0].shape[1] // 64)
            ].tolist()
        return dict(zip(meta["labels"], map(float, probs))), debug, version, meta["calibrated"]

    def predict(self, y, sr):
        if not self.ready:
            raise RuntimeError("Model unavailable")
        if len(y) / sr > self.config.max_audio_seconds:
            raise ValueError("Audio too long")
        start = time.perf_counter()
        cry = None
        detected = None
        debug = {}
        if self.config.mode == "two_stage":
            p, debug, _, _ = self.predict_role("detector", y, sr)
            cry = p["cry"]
            detected = cry >= self.config.cry_threshold
        result = {
            "status": "no_cry" if detected is False else "ok",
            "mode": self.config.mode,
            "cry_detected": detected,
            "cry_probability": cry,
            "predicted_reason": None,
            "confidence": None,
            "uncertain": False,
            "probabilities": {},
            "audio_duration_seconds": len(y) / sr,
            "model_version": self.models["reason"][3],
            "is_medical_diagnosis": False,
            "calibrated": False,
            "reason_only_warning": self.config.mode == "reason_only",
        }
        if detected is not False:
            probs, debug, version, calibrated = self.predict_role("reason", y, sr)
            label = max(probs, key=probs.get)
            conf = probs[label]
            uncertain = conf < self.config.reason_confidence_threshold
            result.update(
                status="uncertain" if uncertain else "ok",
                probabilities=probs,
                predicted_reason="unknown" if uncertain else label,
                confidence=conf,
                uncertain=uncertain,
                calibrated=calibrated,
            )
        result["debug"] = debug
        result["inference_latency_ms"] = (time.perf_counter() - start) * 1000
        return result

    def decode(self, data):
        if len(data) > self.config.max_upload_bytes:
            raise ValueError("File exceeds size limit")
        processor = (
            self.models["reason"][2]
            if "reason" in self.models
            else AudioProcessor({"sample_rate": 16000, "duration_seconds": 5}, "mfcc_mlp")
        )
        return processor.decode_bytes(data, self.config.max_audio_seconds)
