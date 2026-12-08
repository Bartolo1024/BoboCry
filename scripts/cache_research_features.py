import json
import pandas as pd
import numpy as np
import torch
import yaml
from infant_cry.common import ROOT, write_json
from infant_cry.research.features import FrozenEncoder, cached_features


def main():
    cfg = yaml.safe_load((ROOT / "configs/research/data_centric.yaml").read_text())
    out = ROOT / cfg["output"] / "features"
    out.mkdir(parents=True, exist_ok=False)
    rows = pd.read_parquet(ROOT / cfg["split_manifest"])
    rows = rows[rows.partition.isin(["train", "validation"])].reset_index(drop=True)
    rows.to_parquet(out / "metadata.parquet", index=False)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for bounded AST extraction")
    torch.set_num_threads(2)
    stats = {}
    for kind in ["mfcc", "acoustic", "ast"]:
        encoder = FrozenEncoder(
            kind,
            ROOT / cfg["ast_checkpoint"] if kind == "ast" else None,
            device="cuda" if kind == "ast" else "cpu",
        )
        vectors, info = cached_features(rows, encoder, ROOT / cfg["cache_root"])
        np.save(out / (kind + ".npy"), vectors)
        stats[kind] = info
        if encoder.model is not None:
            assert not encoder.model.training and not any(
                p.requires_grad for p in encoder.model.parameters()
            )
        del encoder
    np.save(
        out / "combined.npy",
        np.concatenate([np.load(out / "ast.npy"), np.load(out / "acoustic.npy")], axis=1),
    )
    write_json(out / "cache_report.json", stats)
    print(json.dumps({k: {"hits": v["cache_hits"], "rows": v["total"]} for k, v in stats.items()}))


if __name__ == "__main__":
    main()
