"""Format alignment shared by training data preparation and live inference.

Mono -> band-limit through 8 kHz -> 16 kHz -> highest-energy 2 s window (looped if shorter)
-> RMS -20 dBFS. Removes bandwidth, length and loudness differences between sources.
"""

import hashlib
import math
import numpy as np
from scipy.signal import resample_poly

SR, BAND_SR, WINDOW, TARGET_DBFS = 16000, 8000, 2.0, -20.0


def resample(y, sr, target):
    if sr == target:
        return y
    g = math.gcd(int(sr), int(target))
    return resample_poly(y, target // g, int(sr) // g)


def align(y, sr):
    """Return (aligned window, decoded-PCM hash, original seconds, looped flag)."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2:
        y = y.mean(axis=1)
    pcm16 = resample(y, sr, SR).astype(np.float32)
    digest = hashlib.sha256(np.round(pcm16 * 32767).astype(np.int16).tobytes()).hexdigest()
    z = resample(resample(y, sr, BAND_SR), BAND_SR, SR)
    n = int(SR * WINDOW)
    looped = len(z) < n
    if looped:
        z = np.tile(z, int(np.ceil(n / max(len(z), 1))))[:n]
    else:
        energy = np.convolve(z * z, np.ones(n), mode="valid")
        start = int(np.argmax(energy))
        z = z[start : start + n]
    rms = np.sqrt(np.mean(z * z))
    if rms > 1e-6:
        z = z * (10 ** (TARGET_DBFS / 20) / rms)
    z = np.clip(z, -0.99, 0.99).astype(np.float32)
    return z, digest, len(y) / sr, looped
