"""Training-only numerical stability check; not a downstream performance claim."""

import json
import pandas as pd
import numpy as np
import torch
from infant_cry.common import ROOT, write_json
from infant_cry.research.features import FrozenEncoder


def main():
    out = ROOT / "artifacts/domain_adaptation/cryceleb_ssl_5k_v1"
    s = json.loads((out / "summary.json").read_text())
    h = pd.read_csv(out / "history.csv")
    assert s["complete_manifest_pass"] and s["optimizer_updates"] > 0 and np.isfinite(h.loss).all()
    torch.set_num_threads(2)
    enc = FrozenEncoder("ast", out / "encoder", device="cuda")
    f = pd.read_parquet(out / "adaptation_manifest.parquet").head(24)
    x = np.stack([enc.encode(p) for p in f.audio_path])
    std = float(x.std(0).mean())
    assert std > 1e-5
    write_json(
        ROOT / "artifacts/expanded/pilot_stability.json",
        {
            "training_only_samples": 24,
            "embedding_std_mean": std,
            "finite_losses": True,
            "steps": s["steps"],
            "full_pass": True,
            "interpretation": "Technical stability permits a bounded full-pool pass; no context or minority improvement established.",
        },
    )


if __name__ == "__main__":
    main()
