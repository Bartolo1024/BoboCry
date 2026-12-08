"""Deterministic decoding and windowing; silence is retained."""

import math
import shutil
import subprocess
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".ogg",
    ".mp3",
    ".m4a",
    ".aac",
    ".caf",
    ".3gp",
    ".aiff",
    ".aif",
}


def load_audio(path, sample_rate=16000):
    try:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
    except (RuntimeError, sf.LibsndfileError):
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("This audio codec requires FFmpeg on PATH") from None
        result = subprocess.run(
            [
                exe,
                "-v",
                "error",
                "-i",
                str(path),
                "-f",
                "f32le",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "pipe:1",
            ],
            capture_output=True,
            check=True,
            timeout=300,
        )
        y, sr = np.frombuffer(result.stdout, dtype="<f4").copy(), sample_rate
    if not len(y) or not np.isfinite(y).all():
        raise ValueError("Empty or nonfinite audio")
    if sr != sample_rate:
        gcd = math.gcd(int(sr), sample_rate)
        y = resample_poly(y, sample_rate // gcd, int(sr) // gcd).astype("float32")
    return y, sample_rate


def windows(y, sr, seconds=5.0, hop_seconds=5.0):
    length, hop = round(seconds * sr), round(hop_seconds * sr)
    if length <= 0 or hop <= 0 or hop > length:
        raise ValueError("Require 0 < hop <= window length")
    for start in range(0, len(y), hop):
        segment = y[start : start + length]
        yield start, len(segment), np.pad(segment, (0, length - len(segment)))
        if start + length >= len(y):
            break


def quality(y):
    return {
        "rms": float(np.sqrt(np.mean(y.astype("float64") ** 2))),
        "peak": float(np.max(np.abs(y))),
        "clipped_fraction": float(np.mean(np.abs(y) >= 0.999)),
        "near_silent_fraction": float(np.mean(np.abs(y) < 1e-4)),
        "noise_level": None,
        "noise_note": "No clean reference; SNR is not inferred.",
    }
