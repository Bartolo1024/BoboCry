"""One waveform path for training, uploaded files and microphone PCM."""

import io
import math
import subprocess
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from infant_cry.preprocessing.audio import load_audio, windows
from infant_cry.features.acoustic import extract


class AudioProcessor:
    def __init__(self, config, architecture="ast", extractor=None):
        self.config = dict(config)
        self.architecture = architecture
        self.extractor = extractor
        self.sr = config["sample_rate"]
        self.length = round(self.sr * config["duration_seconds"])

    def waveform(self, y, sr, training=False, rng=None):
        y = np.asarray(y, dtype=np.float32)
        if y.ndim == 2:
            y = y.mean(axis=1)
        if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
            raise ValueError("Invalid audio samples")
        if sr != self.sr:
            g = math.gcd(sr, self.sr)
            y = resample_poly(y, self.sr // g, sr // g).astype("float32")
        if len(y) > self.length:
            start = (len(y) - self.length) // 2
            if training and self.config["train_crop"] == "random":
                start = int(rng.integers(0, len(y) - self.length + 1))
            y = y[start : start + self.length]
        if self.config["normalize"] and np.sqrt(np.mean(y * y)) > self.config["silence_rms"]:
            y = y / max(float(np.max(np.abs(y))), 1e-8) * 0.95
        return np.pad(y, (0, max(0, self.length - len(y)))).astype("float32")

    def tensor(self, y):
        if self.architecture == "ast":
            if self.extractor is None:
                raise ValueError("AST requires its official feature extractor")
            return self.extractor(y, sampling_rate=self.sr, return_tensors="pt")["input_values"][0]
        if self.architecture == "mfcc_mlp":
            return torch.from_numpy(
                extract(
                    y,
                    self.sr,
                    **{k: self.config[k] for k in ("n_mfcc", "n_fft", "hop_length", "n_mels")},
                )
            )
        return torch.from_numpy(y)

    def file(self, path, training=False, rng=None):
        y, sr = load_audio(path, self.sr)
        return self.waveform(y, sr, training, rng)

    def sliding(self, y, sr):
        if sr != self.sr:
            g = math.gcd(sr, self.sr)
            y = resample_poly(y, self.sr // g, sr // g).astype("float32")
        for start, n, segment in windows(
            y, self.sr, self.config["duration_seconds"], self.config["hop_seconds"]
        ):
            yield start / self.sr, self.waveform(segment, self.sr)

    def decode_bytes(self, data, max_seconds=30):
        try:
            with sf.SoundFile(io.BytesIO(data)) as f:
                if f.frames / f.samplerate > max_seconds:
                    raise ValueError("Audio exceeds maximum duration")
                sr = f.samplerate
                y = f.read(dtype="float32", always_2d=True).mean(axis=1)
        except sf.LibsndfileError:
            try:
                result = subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        "pipe:0",
                        "-t",
                        str(max_seconds + 1),
                        "-f",
                        "f32le",
                        "-ac",
                        "1",
                        "-ar",
                        str(self.sr),
                        "pipe:1",
                    ],
                    input=data,
                    capture_output=True,
                    timeout=15,
                    check=True,
                )
            except (OSError, subprocess.SubprocessError):
                raise ValueError("Unsupported or invalid audio") from None
            sr = self.sr
            y = np.frombuffer(result.stdout, dtype="<f4").copy()
        if not len(y) or len(y) / sr > max_seconds or not np.isfinite(y).all():
            raise ValueError("Invalid or overlong audio")
        return y, sr
