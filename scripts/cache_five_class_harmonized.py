"""Format-harmonized frozen caches for the five-class development rows.

Every clip is band-limited through 8 kHz (the lowest source rate) and resampled back to 16 kHz
before the same center five-second crop. This removes the 44.1 kHz bandwidth cue that marks the
Kaggle belly_pain/burping copies. Test rows are never read. Output goes to a new namespace.
"""

import argparse
import math
import time
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from tqdm import tqdm
from transformers import ASTModel, AutoFeatureExtractor, WavLMModel
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.metric_learning.model import MaskedPooling
from infant_cry.preprocessing.audio import load_audio

SR, BAND_SR, SECONDS = 16000, 8000, 5


def harmonize(y, sr):
    """Downsample to BAND_SR, resample to SR, center crop/pad to SECONDS."""
    y = np.asarray(y, dtype=np.float32)
    if sr != BAND_SR:
        g = math.gcd(sr, BAND_SR)
        y = resample_poly(y, BAND_SR // g, sr // g)
    y = resample_poly(y, SR // BAND_SR, 1).astype(np.float32)
    n = SR * SECONDS
    if len(y) > n:
        start = (len(y) - n) // 2
        y = y[start : start + n]
    return np.pad(y, (0, max(0, n - len(y)))).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="artifacts/five_class_metric_learning/caches_harmonized8k_v1")
    a = p.parse_args()
    out = ROOT / a.output
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new --output")
    out.mkdir(parents=True)
    meta_path = ROOT / "artifacts/data_centric/v1/features/metadata.parquet"
    rows = pd.read_parquet(meta_path)
    if not rows.partition.isin(["train", "validation"]).all():
        raise ValueError("Test data forbidden")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.monotonic()
    waves = []
    for r in tqdm(rows.itertuples(), total=len(rows), desc="decode"):
        if checksum(ROOT / r.audio_path) != r.sha256:
            raise ValueError("Source audio changed")
        y, sr = load_audio(ROOT / r.audio_path, SR)
        waves.append(harmonize(y, sr))

    ast_sources = {
        "original_ast": "models/pretrained/ast",
        "cryceleb_ast": "artifacts/domain_adaptation/cryceleb_ssl_full_v1/encoder",
    }
    for name, path in ast_sources.items():
        model = ASTModel.from_pretrained(ROOT / path, local_files_only=True).to(device).eval()
        extractor = AutoFeatureExtractor.from_pretrained(ROOT / path, local_files_only=True)
        values = []
        for y in tqdm(waves, desc=name):
            x = extractor(y, sampling_rate=SR, return_tensors="pt")["input_values"].to(device)
            with torch.inference_mode():
                values.append(model(input_values=x).pooler_output[0].float().cpu().numpy())
        np.save(out / f"{name}.npy", np.stack(values))
        del model

    wavlm_path = ROOT / "models/pretrained/wavlm-base-plus"
    model = WavLMModel.from_pretrained(wavlm_path, local_files_only=True).to(device).eval()
    extractor = AutoFeatureExtractor.from_pretrained(wavlm_path, local_files_only=True)
    pool = MaskedPooling(model.config.hidden_size, "mean_std").to(device)
    values = []
    for y in tqdm(waves, desc="wavlm"):
        inputs = extractor(y, sampling_rate=SR, return_tensors="pt", return_attention_mask=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            h = model(**inputs, output_hidden_states=True).hidden_states[9]
            mask = model._get_feature_vector_attention_mask(h.shape[1], inputs["attention_mask"])
            values.append(pool(h, mask)[0].float().cpu().numpy())
    np.save(out / "wavlm_l9_mean_std.npy", np.stack(values))

    rows.to_parquet(out / "metadata.parquet", index=False)
    write_json(
        out / "spec.json",
        {
            "harmonization": f"resample to {BAND_SR} Hz then {SR} Hz; center {SECONDS} s crop/pad",
            "encoders": {**ast_sources, "wavlm_l9_mean_std": "models/pretrained/wavlm-base-plus"},
            "metadata_sha256": checksum(meta_path),
            "device": device,
            "seconds": time.monotonic() - start,
        },
    )


if __name__ == "__main__":
    main()
