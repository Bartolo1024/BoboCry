"""Synthetic software fixtures only; not dataset samples or research results."""

import importlib.util
import numpy as np
import pandas as pd
from infant_cry.common import ROOT


def _module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_family_groups_join_app_duplicate_and_hash_links():
    groups = _module("grouped_cv_five_class").family_groups(
        pd.DataFrame(
            {
                "app_instance": ["app:a", "app:a", None, None, "app:b"],
                "recording_id": ["r1", "r2", "r3", "r4", "r5"],
                "duplicate_group_id": ["d1", "d2", "d2", "d4", "d5"],
                "sha256": ["h1", "h2", "h3", "h4", "h4"],
            }
        )
    )
    # Rows 0-2 share app or duplicate links; rows 3-4 share an audio hash.
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] == groups[4]
    assert groups[0] != groups[3]


def test_harmonize_band_limits_and_fixes_length():
    harmonize = _module("cache_five_class_harmonized").harmonize
    sr = 44100
    t = np.arange(sr * 7) / sr
    tone = np.sin(2 * np.pi * 6000 * t).astype(np.float32)  # above the 4 kHz band edge
    y = harmonize(tone, sr)
    assert y.shape == (16000 * 5,)
    assert np.sqrt(np.mean(y**2)) < 0.05 * np.sqrt(np.mean(tone**2))


def test_align_window_loop_and_loudness():
    align = _module("build_aligned_five_class").align
    sr = 22050
    t = np.arange(int(sr * 0.5)) / sr
    short = (0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    y, digest, seconds, looped = align(short, sr)
    assert looped and y.shape == (32000,) and abs(seconds - 0.5) < 1e-6
    assert abs(20 * np.log10(np.sqrt(np.mean(y**2))) + 20) < 0.5
    long = np.zeros(sr * 6, dtype=np.float32)
    long[sr * 3 : sr * 4] = 0.5  # loudest second must be inside the selected window
    y, _, _, looped = align(long, sr)
    assert not looped and np.count_nonzero(np.abs(y) > 0.05) > 16000 * 0.8
    assert align(short, sr)[1] == digest


def test_house_simulator_keeps_shape_level_and_is_seeded():
    ssl = _module("align_babycry_ssl")
    cfg = {"eq_probability": 1.0, "bandwidth_probability": 1.0, "shift_seconds": 0.1,
           "home": {"reverb_probability": 1.0, "reverb_seconds_min": 0.05,
                    "reverb_seconds_max": 0.2, "home_noise_probability": 1.0, "snr_db_min": 10,
                    "snr_db_max": 20, "home_gain_db_min": -3, "home_gain_db_max": 3}}
    t = np.arange(32000) / 16000
    x = (0.1 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)
    a = ssl.house(x, np.random.default_rng(3), cfg)
    b = ssl.house(x, np.random.default_rng(3), cfg)
    assert a.shape == x.shape and np.isfinite(a).all() and np.array_equal(a, b)
    level = 20 * np.log10(np.sqrt(np.mean(a**2)))
    assert -27 < level < -13


def test_descriptor_columns_exclude_loudness_and_high_band():
    ssl = _module("align_babycry_ssl")
    frame = pd.DataFrame({c: [1.0, 2.0] for c in
                          ["pitch_mean", "HNR_mean", "ampl_mean", "harmHeight_mean", "V1",
                           "pitchVoiced_mean", "voiced"]})
    assert ssl.descriptor_columns(frame) == ["HNR_mean", "pitch_mean", "voiced"]
