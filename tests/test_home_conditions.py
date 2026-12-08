"""Synthetic technical fixtures, never evidence of home generalization."""

import numpy as np
import pandas as pd
import torch
from infant_cry.settings import Augmentation
from infant_cry.augmentation.home import home_conditions
from infant_cry.data.dataset import AudioDataset


def test_noise_snr_and_silence():
    cfg = Augmentation().model_dump() | {
        "home_noise_probability": 1,
        "snr_db_min": 10,
        "snr_db_max": 10,
        "reverb_probability": 0,
        "home_gain_db_min": 0,
        "home_gain_db_max": 0,
    }
    x = (0.05 * np.sin(np.arange(16000) / 10)).astype("float32")
    y = home_conditions(x, 16000, cfg, np.random.default_rng(42))
    snr = 10 * np.log10(np.mean(x * x) / np.mean((y - x) ** 2))
    assert abs(snr - 10) < 0.01
    np.testing.assert_array_equal(
        home_conditions(np.zeros(16000), 16000, cfg, np.random.default_rng(42)), np.zeros(16000)
    )
    assert np.isfinite(y).all() and len(y) == len(x)


def test_augmentation_is_training_only():
    x = (0.05 * np.sin(np.arange(16000) / 10)).astype("float32")

    class Processor:
        sr = 16000

        def file(self, *args):
            return x.copy()

        def tensor(self, y):
            return torch.from_numpy(y)

    frame = pd.DataFrame([{"audio_path": "synthetic", "normalized_label": "cry"}])
    cfg = Augmentation(
        enabled=True,
        home_enabled=True,
        noise_probability=0,
        gain_probability=0,
        time_shift_probability=0,
        home_noise_probability=1,
    ).model_dump()
    validation = AudioDataset(frame, Processor(), ["cry"], training=False, augmentation=cfg)
    np.testing.assert_array_equal(validation[0][0], x)
    train = AudioDataset(frame, Processor(), ["cry"], training=True, augmentation=cfg)
    assert not np.array_equal(train[0][0], x)


def test_room_effect_is_reproducible():
    cfg = Augmentation(reverb_probability=1).model_dump()
    x = np.full(16000, 0.01, dtype="float32")
    a = home_conditions(x, 16000, cfg, np.random.default_rng(7))
    b = home_conditions(x, 16000, cfg, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)
    assert np.max(np.abs(a)) <= 1
