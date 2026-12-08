"""Prepare numeric CSV features using a reviewed provenance map; no guessed columns."""

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from infant_cry.common import checksum, jsonl, write_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--label-column", required=True)
    p.add_argument(
        "--feature-columns",
        required=True,
        help="Comma-separated numeric columns, never IDs/targets",
    )
    p.add_argument(
        "--provenance",
        type=Path,
        required=True,
        help="JSONL: row_index, original_label, canonical_label, recording_id, group, split, evidence",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    df = pd.read_csv(a.csv)
    cols = a.feature_columns.split(",")
    if a.label_column in cols:
        p.error("Target column cannot be a feature")
    mapping = {r["row_index"]: r for r in jsonl(a.provenance)}
    if set(mapping) != set(range(len(df))):
        p.error("Every CSV row needs reviewed recording provenance")
    X = df[cols].to_numpy(dtype="float32")
    if not np.isfinite(X).all():
        p.error("Features contain missing/nonfinite values")
    rows = []
    for i, r in mapping.items():
        if not all(
            r.get(k) for k in ("recording_id", "group", "split", "evidence", "canonical_label")
        ):
            p.error("Incomplete provenance")
        if str(df.iloc[i][a.label_column]) != str(r["original_label"]):
            p.error("Original label does not match provenance")
        rows.append(dict(r, source_csv_sha256=checksum(a.csv), leakage_family="donateacry"))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.output,
        X=X,
        y=np.array([mapping[i]["canonical_label"] for i in range(len(df))]),
        columns=np.array(cols),
        groups=np.array([mapping[i]["group"] for i in range(len(df))]),
    )
    write_jsonl(a.output.with_suffix(".jsonl"), rows)
    print("Prepared table; retain recording groups shared with raw Donate a Cry during evaluation.")


if __name__ == "__main__":
    main()
