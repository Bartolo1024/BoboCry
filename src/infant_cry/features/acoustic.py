"""HTK mel triangles, log-power DCT-II MFCCs plus spectral statistics.

This explicit SciPy implementation is versioned independently of Librosa defaults.
"""

import numpy as np
from scipy.fft import dct

FEATURE_VERSION = "htk-mfcc-scipy-v1"


def extract(y, sr=16000, n_mfcc=20, n_fft=512, hop_length=160, n_mels=64):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Expected finite nonempty mono audio")
    y = np.pad(y, (0, max(0, n_fft - len(y))))
    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop_length]
    power = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1)) ** 2 / n_fft
    freq = np.fft.rfftfreq(n_fft, 1 / sr)
    mel = np.linspace(0, 2595 * np.log10(1 + (sr / 2) / 700), n_mels + 2)
    edges = 700 * (10 ** (mel / 2595) - 1)
    filters = np.maximum(
        0,
        np.minimum(
            (freq[None, :] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None],
            (edges[2:, None] - freq[None, :]) / (edges[2:] - edges[1:-1])[:, None],
        ),
    )
    logmel = np.log(np.maximum(power @ filters.T, 1e-10))
    mfcc = dct(logmel, type=2, axis=1, norm="ortho")[:, :n_mfcc]
    total = np.maximum(power.sum(axis=1), 1e-10)
    centroid = (power @ freq) / total
    bandwidth = np.sqrt((power * (freq[None, :] - centroid[:, None]) ** 2).sum(axis=1) / total)
    zcr = (np.diff(np.signbit(frames), axis=1)).mean(axis=1)
    rms = np.sqrt((frames**2).mean(axis=1))
    stats = np.column_stack([centroid, bandwidth, zcr, rms])
    result = np.r_[mfcc.mean(axis=0), mfcc.std(axis=0), stats.mean(axis=0), stats.std(axis=0)]
    return result.astype("float32")
