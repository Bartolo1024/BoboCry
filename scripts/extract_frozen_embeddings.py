"""Reusable development-only embedding cache CLI; raw sources remain immutable."""

import argparse
import numpy as np
import pandas as pd
import torch
from infant_cry.common import write_json
from infant_cry.research.features import FrozenEncoder, cached_features
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--encoder", choices=["ast", "mfcc", "acoustic", "wav2vec2"], required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--revision", help="Immutable revision required for remote encoders")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, default=Path("data/features/frozen_cache"))
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--window-seconds", type=float, default=5)
    args = p.parse_args()
    if args.window_seconds <= 0:
        p.error("Window must be positive")
    rows = pd.read_parquet(args.manifest)
    if "partition" not in rows:
        p.error("Pinned partition assignments are required")
    rows = rows[rows.partition.isin(["train", "validation"])].reset_index(drop=True)
    if rows.empty:
        p.error("No development recordings")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    encoder = FrozenEncoder(
        args.encoder, args.checkpoint, args.revision, args.device, args.window_seconds
    )
    vectors, report = cached_features(rows, encoder, args.cache_root)
    rows["encoder_fingerprint"] = encoder.key
    rows["encoder_revision"] = encoder.spec.get("revision")
    rows.to_parquet(args.output / "metadata.parquet", index=False)
    np.save(args.output / "embeddings.npy", vectors)
    write_json(args.output / "cache_report.json", report)
    print(
        f"{len(rows)} development recordings; {report['cache_hits']} cache hits; {vectors.shape[1]} dimensions"
    )


if __name__ == "__main__":
    main()
