"""Conservative synthetic recording-condition augmentation, not measured home acoustics."""

import numpy as np
from scipy.signal import fftconvolve, lfilter


def home_conditions(wave, sr, cfg, rng):
    x = np.asarray(wave, dtype=np.float32).copy()
    rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
    if rms < 1e-5:
        return x
    if rng.random() < cfg.get("reverb_probability", 0):
        seconds = float(rng.uniform(cfg["reverb_seconds_min"], cfg["reverb_seconds_max"]))
        n = max(2, int(seconds * sr))
        ir = np.zeros(n, dtype=np.float32)
        ir[0] = 1
        delays = rng.integers(min(n - 1, max(1, int(0.008 * sr))), n, size=12)
        ir[delays] += rng.uniform(-0.25, 0.25, 12) * np.exp(-3 * delays / n)
        x = fftconvolve(x, ir, mode="full")[: len(x)].astype(np.float32)
    if rng.random() < cfg.get("home_noise_probability", 0):
        noise = rng.standard_normal(len(x)).astype(np.float32)
        if rng.random() < 0.5:
            noise = lfilter([1], [1, -0.95], noise).astype(np.float32)
        snr = float(rng.uniform(cfg["snr_db_min"], cfg["snr_db_max"]))
        noise_rms = float(np.sqrt(np.mean(noise * noise)))
        x += noise * (rms / (max(noise_rms, 1e-8) * 10 ** (snr / 20)))
    x *= 10 ** (float(rng.uniform(cfg["home_gain_db_min"], cfg["home_gain_db_max"])) / 20)
    return np.clip(x, -1, 1).astype(np.float32)
