"""Official local emotion2vec frame extraction; no emotion labels used as cry reasons."""

import time
import numpy as np
import pandas as pd
import torch
from funasr import AutoModel
from tqdm import tqdm
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.preprocessing.audio import load_audio


def main():
    out = ROOT / "artifacts/five_class_metric_learning/caches/emotion2vec"
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / "models/pretrained/emotion2vec-base"
    rows = pd.read_parquet(ROOT / "artifacts/data_centric/v1/features/metadata.parquet")
    assert rows.partition.isin(["train", "validation"]).all()
    model = AutoModel(
        model=str(source),
        hub="hf",
        device="cuda",
        ncpu=2,
        disable_update=True,
        disable_pbar=True,
        trust_remote_code=False,
    )
    model.model.eval().requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    for r in tqdm(rows.itertuples(), total=len(rows), desc="emotion2vec frames"):
        assert checksum(ROOT / r.audio_path) == r.sha256
        target = out / (r.sha256 + ".npz")
        if target.exists():
            continue
        y, sr = load_audio(r.audio_path)
        n = 5 * sr
        begin = max(0, (len(y) - n) // 2)
        y = y[begin : begin + n]
        with torch.inference_mode():
            result = model.generate(input=y, granularity="frame", extract_embedding=True)
        frames = np.asarray(result[0]["feats"])
        if frames.ndim != 2 or not np.isfinite(frames).all():
            raise ValueError("Invalid emotion2vec features")
        np.savez(target, mean=frames.mean(0), mean_std=np.r_[frames.mean(0), frames.std(0)])
    for mode in ["mean", "mean_std"]:
        np.save(
            out / (mode + ".npy"),
            np.stack([np.load(out / (r.sha256 + ".npz"))[mode] for r in rows.itertuples()]),
        )
    rows.to_parquet(out / "metadata.parquet", index=False)
    write_json(
        out / "spec.json",
        {
            "checkpoint": "models/pretrained/emotion2vec-base",
            "checkpoint_sha256": checksum(source / "emotion2vec_base.pt"),
            "crop": "center 5 seconds",
            "padding": "none, one recording per forward; all returned frames valid",
            "model_labels_used": False,
        },
    )
    write_json(
        out / "execution.json",
        {
            "device": "cuda",
            "seconds": time.monotonic() - started,
            "samples": len(rows),
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
        },
    )


if __name__ == "__main__":
    main()
