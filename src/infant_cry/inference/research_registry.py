"""Opt-in local research model selection; never replaces the deployed engine."""

import json
import threading
from pathlib import Path
import numpy as np
import torch
import yaml
from scipy.special import softmax
from infant_cry.common import ROOT, checksum
from infant_cry.training.checkpointing import load_model
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.research.features import FrozenEncoder


class ResearchRegistry:
    def __init__(self, path=None):
        self.path = Path(path or ROOT / "configs/research_models.yaml")
        self.entries = yaml.safe_load(self.path.read_text())["models"]
        self.loaded = {}
        self.lock = threading.Lock()

    def list(self):
        result = []
        for name, entry in self.entries.items():
            path = ROOT / entry["checkpoint"] if entry.get("checkpoint") else None
            ready = bool(path and (path / "metadata.json").exists())
            meta = json.loads((path / "metadata.json").read_text()) if ready else {}
            result.append(
                {
                    "id": name,
                    **entry,
                    "ready": ready,
                    "labels": meta.get("labels", entry.get("labels", [])),
                    "calibrated": meta.get("calibrated", False),
                    "version": meta.get("version")
                    or (
                        checksum(path / "weights.pt")[:16]
                        if ready and (path / "weights.pt").exists()
                        else None
                    ),
                    "training_datasets": meta.get(
                        "training_datasets",
                        meta.get("config", {})
                        .get("data", {})
                        .get("datasets", {})
                        .get("include", []),
                    ),
                    "validation_metrics": meta.get("validation_metrics"),
                    "architecture": meta.get("config", {})
                    .get("model", {})
                    .get("architecture", "AST"),
                }
            )
        return result

    def predict(self, name, wave, sr):
        if name not in self.entries:
            raise KeyError("Unknown research model")
        entry = self.entries[name]
        if not entry.get("checkpoint"):
            raise FileNotFoundError(entry.get("limitation", "No trained checkpoint"))
        path = ROOT / entry["checkpoint"]
        with self.lock:
            if name not in self.loaded:
                meta = json.loads((path / "metadata.json").read_text())
                if meta.get("kind") == "five_class_metric":
                    from infant_cry.metric_learning.inference import MetricInference

                    self.loaded[name] = (MetricInference(path), meta, None)
                elif meta.get("kind") == "multitask":
                    from infant_cry.models.transfer import ASTClassifier
                    from infant_cry.adaptation.multitask import MaskedTaskHeads

                    base = ASTClassifier(
                        {
                            "checkpoint": str(path / "encoder"),
                            "head": {"hidden_dim": 0, "dropout": 0},
                            "transfer_learning": {"mode": "frozen_backbone"},
                        },
                        2,
                    )
                    model = MaskedTaskHeads(
                        base.backbone,
                        base.dimension,
                        {k: len(v["labels"]) for k, v in meta["tasks"].items()},
                    )
                    state = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
                    model.load_state_dict(state["model"])
                    model.eval()
                    self.loaded[name] = (
                        model,
                        meta,
                        AudioProcessor(meta["audio"], "ast", base.extractor),
                    )
                elif meta.get("kind") == "frozen_linear":
                    if meta["features"] not in ["original_ast", "adapted_ast"]:
                        raise ValueError("This registry entry requires AST-only linear features")
                    enc = FrozenEncoder("ast", ROOT / meta["encoder"], device="cpu")
                    linear = dict(np.load(path / "linear.npz", allow_pickle=False))
                    self.loaded[name] = (enc, meta, linear)
                else:
                    model, meta = load_model(path, "cpu")
                    processor = AudioProcessor(
                        meta["config"]["audio"],
                        meta["config"]["model"]["architecture"],
                        model.extractor,
                    )
                    self.loaded[name] = (model, meta, processor)
            model, meta, processor = self.loaded[name]
            with torch.inference_mode():
                if meta.get("kind") == "five_class_metric":
                    return {
                        "model_id": name,
                        **model.predict(wave, sr, entry.get("confidence_threshold", 0.6)),
                    }
                if meta.get("kind") == "multitask":
                    outputs = {k: [] for k in meta["tasks"]}
                    for _, segment in processor.sliding(wave, sr):
                        logits, _, _ = model(processor.tensor(segment).unsqueeze(0), {})
                        for task, values in logits.items():
                            outputs[task].append(values[0].numpy())
                    return {
                        "task": "multitask",
                        "model_id": name,
                        "is_medical_diagnosis": False,
                        "calibrated": False,
                        "task_probabilities": {
                            task: dict(
                                zip(
                                    meta["tasks"][task]["labels"],
                                    map(float, softmax(np.mean(values, axis=0))),
                                )
                            )
                            for task, values in outputs.items()
                        },
                    }
                if meta.get("kind") == "frozen_linear":
                    embeddings = []
                    for _, segment in model.processor.sliding(wave, sr):
                        inputs = model.extractor(segment, sampling_rate=16000, return_tensors="pt")
                        embeddings.append(model.model(**inputs).pooler_output[0].numpy())
                    x = np.mean(embeddings, axis=0)
                    z = ((x - processor["mean"]) / processor["scale"]) @ processor[
                        "coef"
                    ].T + processor["intercept"]
                else:
                    z = np.mean(
                        [
                            model(processor.tensor(segment).unsqueeze(0))[0].numpy()
                            for _, segment in processor.sliding(wave, sr)
                        ],
                        axis=0,
                    )
            probs = softmax(z / meta.get("temperature", 1))
            confidence = float(probs.max())
            return {
                "task": entry["task"],
                "annotation_type": entry["annotation_type"],
                "predicted_category": meta["labels"][int(probs.argmax())]
                if confidence >= entry.get("threshold", 0.6)
                else "unknown",
                "probabilities": dict(zip(meta["labels"], map(float, probs))),
                "confidence": confidence,
                "calibrated": meta.get("calibrated", False),
                "model_id": name,
                "is_medical_diagnosis": False,
                "limitations": entry["limitation"],
            }
