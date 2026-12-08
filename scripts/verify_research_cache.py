"""Verify cached features against deterministic fresh inference on actual development audio."""

import json
import numpy as np
import pandas as pd
import torch
from infant_cry.common import ROOT, write_json
from infant_cry.research.features import FrozenEncoder, cached_features


def main():
    root = ROOT / "artifacts/data_centric/v1"
    rows = pd.read_parquet(root / "features/metadata.parquet")
    torch.set_num_threads(2)
    results = {}
    for kind in ["mfcc", "ast"]:
        encoder = FrozenEncoder(
            kind,
            ROOT / "models/pretrained/ast" if kind == "ast" else None,
            device="cuda" if kind == "ast" else "cpu",
        )
        cached, info = cached_features(rows.iloc[:5], encoder, ROOT / "data/features/frozen_cache")
        assert info["cache_hits"] == 5
        fresh = encoder.encode(rows.iloc[0].audio_path)
        np.testing.assert_allclose(fresh, cached[0], rtol=1e-5, atol=1e-6)
        results[kind] = {
            "cache_hits": 5,
            "fresh_vs_cached_max_abs_difference": float(np.max(np.abs(fresh - cached[0]))),
            "frozen_eval": encoder.model is None
            or (
                not encoder.model.training
                and all(not p.requires_grad for p in encoder.model.parameters())
            ),
        }
    write_json(root / "cache_verification.json", results)
    print(json.dumps(results))


if __name__ == "__main__":
    main()
