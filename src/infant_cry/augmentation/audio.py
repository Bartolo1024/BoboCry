"""Optional training-only perturbation; deterministic caller-supplied RNG."""

import numpy as np


def augment(y, rng, split, gain_db=3.0, noise_std=0.001):
    if split != "train":
        raise ValueError("Augmentation is restricted to training data")
    gain = 10 ** (rng.uniform(-gain_db, gain_db) / 20)
    return np.clip(y * gain + rng.normal(0, noise_std, len(y)), -1, 1).astype("float32")
