"""Training-only label/source association control and descriptive audio levels."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from infant_cry.common import ROOT, write_json
from infant_cry.splits.strategies import components


def main():
    root = ROOT / "artifacts/data_centric/v1"
    df = pd.read_parquet(root / "features/metadata.parquet")
    t = df[df.partition == "train"].reset_index(drop=True)
    groups = components(t)
    folds = list(
        StratifiedGroupKFold(3, shuffle=True, random_state=42).split(t, t.normalized_label, groups)
    )
    results = {}
    for feature, target in [
        ("normalized_label", "dataset_name"),
        ("dataset_name", "normalized_label"),
    ]:
        y = t[target].to_numpy()
        pred = np.empty(len(t), dtype=object)
        for a, b in folds:
            encoder = OneHotEncoder(handle_unknown="ignore").fit(t.iloc[a][[feature]])
            model = LogisticRegression(
                C=1, class_weight="balanced", max_iter=1000, random_state=42
            ).fit(encoder.transform(t.iloc[a][[feature]]), y[a])
            pred[b] = model.predict(encoder.transform(t.iloc[b][[feature]]))
        results[feature + "_predicts_" + target] = {
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
        }
    write_json(root / "representations/source_association_control.json", results)
    a = np.load(root / "features/acoustic.npy")
    levels = df[["sample_id", "partition", "dataset_name", "normalized_label"]].copy()
    levels["rms"] = a[:, -3]
    levels["peak"] = a[:, -2]
    levels["rms_dbfs"] = 20 * np.log10(np.maximum(a[:, -3], 1e-12))
    levels.to_csv(root / "representations/audio_levels.csv", index=False)
    levels.groupby(["partition", "normalized_label"]).rms_dbfs.agg(["min", "median", "max"]).to_csv(
        root / "representations/audio_level_summary.csv"
    )
    print(results)


if __name__ == "__main__":
    main()
