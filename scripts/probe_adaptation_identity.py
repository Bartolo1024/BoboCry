"""Within-adaptation-pool identity diagnostic, not independent generalization."""

import argparse
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_distances
from infant_cry.common import ROOT, write_json
from infant_cry.research.features import FrozenEncoder, cached_features


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    out = ROOT / a.output
    out.mkdir(parents=True, exist_ok=False)
    f = pd.read_parquet(ROOT / "data/domain_adaptation/expanded_v1/cryceleb_eligible.parquet")
    f = f.groupby("infant_id").filter(lambda g: len(g) >= 4)
    ids = sorted(f.infant_id.unique())[:100]
    f = (
        f[f.infant_id.isin(ids)]
        .sort_values("sample_id")
        .groupby("infant_id", sort=True)
        .head(4)
        .reset_index(drop=True)
    )
    f["diagnostic_reference"] = f.groupby("infant_id").cumcount() < 3
    mask = f.diagnostic_reference.to_numpy()
    torch.set_num_threads(2)
    result = {}
    for name, path in [("original_ast", "models/pretrained/ast"), ("adapted_ast", a.encoder)]:
        enc = FrozenEncoder("ast", ROOT / path, device="cuda")
        x, cache = cached_features(f, enc, ROOT / "data/features/expanded_identity")
        ss = StandardScaler().fit(x[mask])
        dist = cosine_distances(ss.transform(x[~mask]), ss.transform(x[mask]))
        pred = f.infant_id.to_numpy()[mask][dist.argmin(1)]
        result[name] = {
            "identity_1nn_accuracy": float((pred == f.infant_id.to_numpy()[~mask]).mean()),
            "embedding_std_mean": float(x.std(0).mean()),
            "cache_fingerprint": cache["encoder_fingerprint"],
        }
        del enc
    write_json(
        out / "results.json",
        {
            "source_infants": len(ids),
            "reference_recordings": int(mask.sum()),
            "query_recordings": int((~mask).sum()),
            "results": result,
            "scope": "Queries are distinct recordings of known source infants from the adaptation training pool; NOT independent evaluation. Diagnostic only; no hyperparameter selection.",
        },
    )


if __name__ == "__main__":
    main()
