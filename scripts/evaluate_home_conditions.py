"""Predeclared synthetic recording-condition diagnostics on validation only."""

import json
import time
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from infant_cry.common import ROOT, write_json
from infant_cry.training.monitoring import diagnostic_subset
from infant_cry.training.metrics import metrics
from infant_cry.training.checkpointing import load_model
from infant_cry.research.features import FrozenEncoder
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.preprocessing.audio import load_audio
from infant_cry.augmentation.home import home_conditions
from infant_cry.settings import Augmentation


def main():
    out = ROOT / "artifacts/expanded/home_robustness_v1"
    out.mkdir(parents=True, exist_ok=False)
    candidate = ROOT / "artifacts/experiments/enes_home_regularized_frozen_v1"
    if not (candidate / "metadata.json").exists():
        raise RuntimeError("Wait for classifier fitting first")
    frame = pd.read_parquet(
        ROOT / "data/domain_adaptation/enes_permission_v1/enes_supervised_reserved.parquet"
    )
    frame = diagnostic_subset(
        frame[frame.partition.eq("validation")].reset_index(drop=True), 96, 42
    )
    frame.to_parquet(out / "validation_probe.parquet", index=False)
    sources = {
        "partial_original_ast": ROOT
        / "artifacts/experiments/enes_ast_partial_permission_v1/split/best_model",
        "regularized_frozen_ast": candidate,
    }
    cfg = Augmentation().model_dump()
    conditions = {
        "clean": None,
        "noise_10db": dict(
            home_noise_probability=1,
            snr_db_min=10,
            snr_db_max=10,
            reverb_probability=0,
            home_gain_db_min=0,
            home_gain_db_max=0,
        ),
        "quiet_minus12db": dict(
            home_noise_probability=0,
            reverb_probability=0,
            home_gain_db_min=-12,
            home_gain_db_max=-12,
        ),
        "room_and_noise": dict(
            home_noise_probability=1,
            snr_db_min=15,
            snr_db_max=15,
            reverb_probability=1,
            reverb_seconds_min=0.2,
            reverb_seconds_max=0.2,
            home_gain_db_min=-6,
            home_gain_db_max=-6,
        ),
    }
    write_json(
        out / "protocol.json",
        {
            "conditions": conditions,
            "validation_samples": len(frame),
            "source_infants": int(frame.infant_id.nunique()),
            "selection": "Fixed class/group-balanced development probe",
            "test_evaluated": False,
            "scope": "Simulated transformations, not recordings from the target home; no hyperparameter tuning on this probe",
        },
    )
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}
    start = time.monotonic()
    for name, path in sources.items():
        meta = json.loads((path / "metadata.json").read_text())
        labels = meta["labels"]
        linear = meta.get("kind") == "frozen_linear"
        if linear:
            encoder = FrozenEncoder("ast", ROOT / meta["encoder"], device=device)
            model = encoder.model
            processor = encoder.processor
            head = np.load(path / "linear.npz")
        else:
            model, meta = load_model(path, device)
            processor = AudioProcessor(meta["config"]["audio"], "ast", model.extractor)
        model.eval()
        results[name] = {}
        for condition, override in conditions.items():
            outputs = []
            for i, row in enumerate(frame.itertuples()):
                wave, sr = load_audio(row.audio_path)
                if override is not None:
                    wave = home_conditions(
                        wave, sr, {**cfg, **override}, np.random.default_rng(2026 + i)
                    )
                vectors = []
                with torch.inference_mode():
                    for _, segment in processor.sliding(wave, sr):
                        tensor = processor.tensor(segment).unsqueeze(0).to(device)
                        vectors.append(
                            (model(input_values=tensor).pooler_output if linear else model(tensor))[
                                0
                            ]
                            .cpu()
                            .numpy()
                        )
                value = np.mean(vectors, axis=0)
                if linear:
                    value = ((value - head["mean"]) / head["scale"]) @ head["coef"].T + head[
                        "intercept"
                    ]
                outputs.append(value)
            z = np.asarray(outputs)
            y = np.array([labels.index(k) for k in frame.normalized_label])
            temperature = meta.get("temperature", 1.0)
            probs = softmax(z / temperature, axis=1)
            conf = probs.max(1)
            correct = probs.argmax(1) == y
            coverage = [
                {
                    "threshold": t,
                    "coverage": float((conf >= t).mean()),
                    "accuracy_when_accepted": float(correct[conf >= t].mean())
                    if (conf >= t).any()
                    else None,
                }
                for t in [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            ]
            results[name][condition] = {
                "raw": metrics(y, z, labels),
                "apparent_calibrated": metrics(y, z, labels, temperature),
                "coverage": coverage,
            }
            print(name, condition, results[name][condition]["raw"]["macro_f1"], flush=True)
        del model
        if linear:
            del encoder
        if device == "cuda":
            torch.cuda.empty_cache()
    write_json(
        out / "results.json",
        {
            "models": results,
            "seconds": time.monotonic() - start,
            "device": device,
            "test_enabled": False,
        },
    )
    print("Completed", out)


if __name__ == "__main__":
    main()
