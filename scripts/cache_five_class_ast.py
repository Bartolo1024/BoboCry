"""Matched center-five-second AST caches; original and completed SSL encoders."""

import time
import numpy as np
import pandas as pd
import torch
from transformers import ASTModel, AutoFeatureExtractor
from tqdm import tqdm
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.settings import Audio


def main():
    rows = pd.read_parquet(ROOT / "artifacts/data_centric/v1/features/metadata.parquet")
    assert rows.partition.isin(["train", "validation"]).all()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, path in {
        "original_ast": "models/pretrained/ast",
        "cryceleb_ast": "artifacts/domain_adaptation/cryceleb_ssl_full_v1/encoder",
        "enes_ast": "artifacts/domain_adaptation/enes_ssl_full_permission_v1/encoder",
    }.items():
        source = ROOT / path
        out = ROOT / "artifacts/five_class_metric_learning/caches" / name
        out.mkdir(parents=True, exist_ok=True)
        if (out / "execution.json").exists():
            continue
        start = time.monotonic()
        model = ASTModel.from_pretrained(source, local_files_only=True).to(device).eval()
        model.requires_grad_(False)
        extractor = AutoFeatureExtractor.from_pretrained(source, local_files_only=True)
        processor = AudioProcessor(Audio().model_dump(), "ast", extractor)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        values = []
        for r in tqdm(rows.itertuples(), total=len(rows), desc=name):
            assert checksum(ROOT / r.audio_path) == r.sha256
            target = out / (r.sha256 + ".npy")
            if not target.exists():
                wave = processor.file(r.audio_path)
                with torch.inference_mode():
                    vector = (
                        model(input_values=processor.tensor(wave).unsqueeze(0).to(device))
                        .pooler_output[0]
                        .cpu()
                        .numpy()
                    )
                np.save(target, vector)
            values.append(np.load(target))
        np.save(out / "native.npy", np.stack(values))
        rows.to_parquet(out / "metadata.parquet", index=False)
        write_json(
            out / "spec.json",
            {
                "checkpoint": path,
                "model_files": {p.name: checksum(p) for p in source.glob("*.safetensors")},
                "crop": "center 5 seconds",
                "pooling": "official AST pooler_output",
                "metadata_sha256": checksum(
                    ROOT / "artifacts/data_centric/v1/features/metadata.parquet"
                ),
            },
        )
        write_json(
            out / "execution.json",
            {
                "device": device,
                "seconds": time.monotonic() - start,
                "samples": len(rows),
                "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20
                if device == "cuda"
                else 0,
            },
        )
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
