"""Training-only P-K sampling of distinct connected recording groups."""

import numpy as np
import pandas as pd
from infant_cry.splits.strategies import components


class PKSampler:
    def __init__(self, frame, p=5, k=4, seed=42):
        if not frame.partition.eq("train").all():
            raise ValueError("P-K sampler accepts training rows only")
        self.frame = frame.reset_index(drop=True)
        self.groups = components(self.frame)
        self.p, self.k = p, k
        self.rng = np.random.default_rng(seed)
        self.table = {}
        for group in np.unique(self.groups):
            ids = np.flatnonzero(self.groups == group)
            labels = self.frame.iloc[ids].normalized_label.unique()
            if len(labels) != 1:
                raise ValueError("Conflicting labels inside recording equivalents")
            self.table.setdefault(labels[0], {})[int(group)] = ids
        if len(self.table) < p or any(len(g) < k for g in self.table.values()) or k < 2:
            raise ValueError("Insufficient distinct groups per class for requested P-K")

    def batch(self):
        result = []
        for label in self.rng.choice(sorted(self.table), self.p, replace=False):
            groups = list(self.table[label])
            self.rng.shuffle(groups)
            selected, seen_infants = [], set()
            # Prefer different dataset-namespaced verified infant IDs when supplied.
            for group in groups:
                row = self.frame.iloc[self.table[label][group][0]]
                infant = (
                    (row.dataset_name, row.infant_id)
                    if "infant_id" in row and pd.notna(row.infant_id)
                    else None
                )
                if infant is not None and infant not in seen_infants:
                    selected.append(group)
                    seen_infants.add(infant)
                if len(selected) == self.k:
                    break
            selected += [g for g in groups if g not in selected][: self.k - len(selected)]
            result.extend(int(self.rng.choice(self.table[label][g])) for g in selected)
        return np.asarray(result)
