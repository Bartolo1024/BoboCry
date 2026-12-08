"""Frozen WavLM intermediate/final statistics using the pinned development manifest."""

import json
import time
import numpy as np
import pandas as pd
import torch
from transformers import WavLMModel, AutoFeatureExtractor
from tqdm import tqdm
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.preprocessing.audio import load_audio
from infant_cry.metric_learning.model import MaskedPooling


def main():
    out = ROOT / "artifacts/five_class_metric_learning/caches/wavlm_base_plus"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = ROOT / "models/pretrained/wavlm-base-plus"
    rows = pd.read_parquet(ROOT / "artifacts/data_centric/v1/features/metadata.parquet")
    if not rows.partition.isin(["train", "validation"]).all():
        raise ValueError("Test data forbidden")
    spec = {
        "checkpoint_sha256": checksum(checkpoint / "pytorch_model.bin"),
        "metadata_sha256": checksum(ROOT / "artifacts/data_centric/v1/features/metadata.parquet"),
        "crop": "center 5 seconds; no silence concatenation",
        "layers": [6, 9, 12],
        "pooling": ["mean", "mean_std"],
        "sampling_rate": 16000,
    }
    if (out / "spec.json").exists() and json.loads((out / "spec.json").read_text()) != spec:
        raise ValueError("Cache namespace collision")
    write_json(out / "spec.json", spec)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    model = WavLMModel.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
    model.requires_grad_(False)
    extractor = AutoFeatureExtractor.from_pretrained(checkpoint, local_files_only=True)
    pool = MaskedPooling(model.config.hidden_size, "mean_std").to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for r in tqdm(rows.itertuples(), total=len(rows), desc="WavLM development cache"):
        path = out / (r.sample_id + ".npz")
        if checksum(ROOT / r.audio_path) != r.sha256:
            raise ValueError("Source audio changed")
        if path.exists():
            continue
        y, sr = load_audio(r.audio_path)
        n = 5 * sr
        begin = max(0, (len(y) - n) // 2)
        y = y[begin : begin + n]
        inputs = extractor(y, sampling_rate=sr, return_tensors="pt", return_attention_mask=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            result = model(**inputs, output_hidden_states=True)
            arrays = {}
            for layer in spec["layers"]:
                h = result.hidden_states[layer]
                mask = model._get_feature_vector_attention_mask(
                    h.shape[1], inputs["attention_mask"]
                )
                values = pool(h, mask)[0].float().cpu().numpy()
                arrays[f"layer{layer}_mean_std"] = values
                arrays[f"layer{layer}_mean"] = values[: model.config.hidden_size]
            np.savez(path, **arrays)
    for layer in spec["layers"]:
        for mode in spec["pooling"]:
            key = f"layer{layer}_{mode}"
            np.save(
                out / (key + ".npy"),
                np.stack([np.load(out / (sid + ".npz"))[key] for sid in rows.sample_id]),
            )
    rows.to_parquet(out / "metadata.parquet", index=False)
    write_json(
        out / "execution.json",
        {
            "device": device,
            "seconds": time.monotonic() - start,
            "samples": len(rows),
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0,
        },
    )


if __name__ == "__main__":
    main()
