"""Summarize overlap scope and source identity inconsistencies without editing manifests."""

import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from infant_cry.common import ROOT, write_json, checksum
from infant_cry.splits.strategies import components


def main():
    root = ROOT / "artifacts/data_centric/v1"
    out = root / "provenance"
    split_path = ROOT / "data/splits/controlled_ast_20261203.parquet"
    split = pd.read_parquet(split_path)
    mapping = (
        split.groupby("duplicate_group_id").partition.apply(lambda s: sorted(set(s))).to_dict()
    )
    pairs = []
    for line in (out / "near_matches.jsonl").read_text().splitlines():
        x = json.loads(line)
        a = mapping.get(x["a"]["pcm_sha256"], [])
        b = mapping.get(x["b"]["pcm_sha256"], [])
        pairs.append(
            {
                "a": x["a"]["path"],
                "b": x["b"]["path"],
                "a_partitions": a,
                "b_partitions": b,
                "cross_partition": bool(a and b and a != b),
                "correlation": x["absolute_correlation"],
            }
        )
    write_json(out / "near_partition_groups.json", pairs)
    dev = split[split.partition.isin(["train", "validation"])].copy()
    dev["component"] = components(dev)
    counts = dev.groupby(["partition", "normalized_label"]).agg(
        samples=("sample_id", "size"),
        recording_groups=("component", "nunique"),
        decoded_groups=("duplicate_group_id", "nunique"),
        verified_infants=("infant_id", "nunique"),
    )
    counts.to_csv(out / "development_counts.csv")
    # Near pairs should also remain grouped inside classical inner CV.
    inner = (
        pd.read_csv(root / "benchmark/inner_folds.csv").set_index("sample_id").inner_fold.to_dict()
    )
    hash_folds = {
        h: set(g.sample_id.map(inner).dropna().astype(int))
        for h, g in dev[dev.partition == "train"].groupby("duplicate_group_id")
    }
    near_inner = []
    for line in (out / "near_matches.jsonl").read_text().splitlines():
        x = json.loads(line)
        a = hash_folds.get(x["a"]["pcm_sha256"], set())
        b = hash_folds.get(x["b"]["pcm_sha256"], set())
        if a and b and a != b:
            near_inner.append({"a": x["a"]["path"], "b": x["b"]["path"]})
    meta = pd.read_csv(ROOT / "data/raw/cryceleb2023/snapshot/metadata.csv", dtype=str)
    identities = {
        "card_reported_infants": 786,
        "metadata_unique_baby_id_strings": int(meta.baby_id.nunique()),
        "metadata_by_split": meta.groupby("split").baby_id.nunique().to_dict(),
        "interpretation": "Source-provided anonymous identifiers are usable as conservative grouping keys; 946 identifier strings are NOT independently verified to mean 946 unique infants. The card/metadata count mismatch needs owner clarification.",
    }
    write_json(out / "identity_audit.json", identities)
    summary = {
        "split_sha256": checksum(split_path),
        "near_pairs": len(pairs),
        "near_pairs_with_both_groups_in_pinned_split": sum(
            bool(x["a_partitions"] and x["b_partitions"]) for x in pairs
        ),
        "near_cross_partition_pairs": sum(x["cross_partition"] for x in pairs),
        "near_inner_cv_cross_fold_pairs": len(near_inner),
        "strict_infant_mode": {"eligible": 0, "excluded": len(dev), "verified_infants": 0},
        "relaxed_recording_mode": {
            "eligible": len(dev),
            "excluded": 0,
            "verified_infants": 0,
            "claim": "Infant independence unverified",
        },
        "test_model_evaluation": False,
    }
    write_json(out / "integrity_summary.json", summary)
    for name in ["exact_file_overlap", "decoded_overlap", "near_overlap_candidates"]:
        m = pd.read_csv(out / (name + ".csv"), index_col=0)
        fig, ax = plt.subplots(figsize=(9, 7))
        v = m.to_numpy(float)
        image = ax.imshow(np.ma.masked_invalid(v), cmap="Blues")
        fig.colorbar(
            image,
            ax=ax,
            label="Unique shared hashes"
            if name != "near_overlap_candidates"
            else "Confirmed near-match pairs",
        )
        ax.set_xticks(range(len(m)), m.columns, rotation=55, ha="right")
        ax.set_yticks(range(len(m)), m.index)
        for i in range(len(m)):
            for j in range(len(m)):
                ax.text(
                    j,
                    i,
                    "N/A" if np.isnan(v[i, j]) else str(int(v[i, j])),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v[i, j] > 5000 else "black",
                )
        ax.set_title(name.replace("_", " ") + "\nN/A = unavailable audio or unmeasured diagonal")
        fig.tight_layout()
        fig.savefig(out / (name + ".png"), dpi=140)
        plt.close(fig)
    print(json.dumps(summary, indent=2))
    print(json.dumps(identities, indent=2))


if __name__ == "__main__":
    main()
