import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from infant_cry.splits.base import BaseSplitStrategy, SplitFold


def components(df, infant=False):
    parent = list(range(len(df)))
    seen = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    fields = ["recording_id", "duplicate_group_id"] + (["infant_id"] if infant else [])
    for i, (_, r) in enumerate(df.iterrows()):
        for f in fields:
            if pd.isna(r[f]):
                continue
            key = (f, (r["dataset_name"], r[f]) if f == "infant_id" else r[f])
            if key in seen:
                parent[root(i)] = root(seen[key])
            seen[key] = i
    return np.array([root(i) for i in range(len(df))])


def grouped(df, ratio, seed, infant=False):
    if not ratio:
        return df.copy(), df.iloc[:0].copy()
    groups = components(df, infant)
    if len(set(groups)) < 2:
        raise ValueError("Fewer than two indivisible groups")
    targets = df.normalized_label.value_counts(normalize=True)
    best = None
    for tr, va in GroupShuffleSplit(n_splits=64, test_size=ratio, random_state=seed).split(
        df, groups=groups
    ):
        train, valid = df.iloc[tr], df.iloc[va]
        missing = len(set(targets.index) - set(train.normalized_label)) * 100
        missing += len(set(targets.index) - set(valid.normalized_label)) * 10
        score = missing + abs(len(valid) / len(df) - ratio)
        score += sum(
            abs(valid.normalized_label.value_counts(normalize=True).get(k, 0) - v)
            for k, v in targets.items()
        )
        if best is None or score < best[0]:
            best = (score, train.copy(), valid.copy())
    return best[1:]


def random_parts(df, c, infant=False):
    dev, test = grouped(df, c["test_ratio"], c["seed"], infant)
    train, val = grouped(dev, c["val_ratio"] / (1 - c["test_ratio"]), c["seed"] + 1, infant)
    return {"train": train, "validation": val, "test": test}


def identity_policy(df, c):
    missing = df[c["group_column"]].isna()
    policy = c["missing_group_policy"]
    risks = []
    if missing.any() and policy == "error":
        raise ValueError("Missing infant identifiers")
    excluded = df.iloc[:0].copy()
    if policy == "exclude":
        excluded = df[missing]
        df = df[~missing]
    elif missing.any():
        risks = ["Recording-group fallback used; NOT fully infant-independent."]
    if df.empty:
        raise ValueError(
            "No recordings with verified infant IDs; select an explicit fallback or another strategy"
        )
    return df, excluded, risks


class RandomStratifiedSplit(BaseSplitStrategy):
    def split(self, manifest, config):
        return [
            SplitFold(
                "split",
                random_parts(manifest, config),
                manifest.iloc[:0],
                ["Unknown/shared infant identities can inflate random-split results."],
            )
        ]


class InfantGroupSplit(BaseSplitStrategy):
    def split(self, manifest, config):
        df, excluded, risks = identity_policy(manifest, config)
        return [
            SplitFold("split", random_parts(df, config, True), excluded, risks, strict_infant=True)
        ]


class DatasetHoldoutSplit(BaseSplitStrategy):
    def split(self, manifest, config):
        val = set(config["val_datasets"])
        test = set(config["test_datasets"])
        train = (
            set(manifest.dataset_name) - val - test
            if config["train_datasets"] == "all_remaining"
            else set(config["train_datasets"])
        )
        if train & val or train & test or val & test:
            raise ValueError("Dataset assignments overlap")
        if (train | val | test) - set(manifest.dataset_name):
            raise ValueError("Requested holdout dataset is unavailable or incompatible")
        parts = {
            k: manifest[manifest.dataset_name.isin(names)].copy()
            for k, names in [("train", train), ("validation", val), ("test", test)]
        }
        grouped_ids = components(manifest)
        lookup = dict(zip(manifest.sample_id, grouped_ids))
        held = set(parts["validation"].sample_id.map(lookup)) | set(
            parts["test"].sample_id.map(lookup)
        )
        overlap = parts["train"].sample_id.map(lookup).isin(held)
        excluded = parts["train"][overlap]
        parts["train"] = parts["train"][~overlap]
        # Cross-validation/test overlaps cannot be resolved by deleting only training examples.
        if set(parts["validation"].sample_id.map(lookup)) & set(
            parts["test"].sample_id.map(lookup)
        ):
            raise ValueError("Validation/test duplicate overlap")
        if parts["train"].empty:
            raise ValueError(
                "Holdout removes all training groups; repackaged corpus is not independent"
            )
        risks = [
            f"Excluded {len(excluded)} training rows overlapping held-out recordings; lossy/cropped overlap still requires review."
        ]
        return [SplitFold("holdout", parts, excluded, risks, dataset_holdout=True)]


class LeaveOneDatasetOutSplit(BaseSplitStrategy):
    def split(self, manifest, config):
        if manifest.dataset_name.nunique() < 2:
            raise ValueError("LODO requires at least two datasets")
        folds = []
        for ds in sorted(manifest.dataset_name.unique()):
            cfg = dict(config, train_datasets="all_remaining", val_datasets=[], test_datasets=[ds])
            fold = DatasetHoldoutSplit().split(manifest, cfg)[0]
            train, val = grouped(
                fold.partitions["train"], config["inner_validation_ratio"], config["seed"]
            )
            fold.partitions.update(train=train, validation=val)
            fold.name = "heldout_" + ds
            fold.dataset_holdout = (
                False  # Inner validation shares development datasets; outer test does not.
            )
            fold.risks.append("Outer test dataset never used for inner model selection.")
            folds.append(fold)
        return folds


class StratifiedGroupKFoldSplit(BaseSplitStrategy):
    def split(self, manifest, config):
        df, excluded, risks = identity_policy(manifest, config)
        groups = components(df, config["group_column"] == "infant_id")
        if len(set(groups)) < config["n_splits"]:
            raise ValueError("Too few groups for n_splits")
        folds = []
        cv = StratifiedGroupKFold(
            n_splits=config["n_splits"], shuffle=True, random_state=config["seed"]
        )
        for i, (tr, te) in enumerate(cv.split(df, df.normalized_label, groups)):
            train, val = grouped(
                df.iloc[tr], config["inner_validation_ratio"], config["seed"] + i, True
            )
            folds.append(
                SplitFold(
                    f"fold_{i}",
                    dict(train=train, validation=val, test=df.iloc[te]),
                    excluded,
                    risks + ["Nested split: model selection on inner validation only."],
                    strict_infant=True,
                )
            )
        return folds


class OfficialDatasetSplit(BaseSplitStrategy):
    def split(self, manifest, config):
        known = manifest.official_split.isin(["train", "validation", "test"])
        parts = {
            k: manifest[manifest.official_split == k].copy()
            for k in ("train", "validation", "test")
        }
        return [
            SplitFold(
                "official",
                parts,
                manifest[~known],
                ["Unassigned recordings excluded; official split conflicts fail closed."],
            )
        ]
