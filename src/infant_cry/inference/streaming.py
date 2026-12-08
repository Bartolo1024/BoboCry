import numpy as np


class RollingAudioBuffer:
    def __init__(self, sample_rate, window_seconds, hop_seconds):
        if sample_rate not in (8000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000):
            raise ValueError("Unsupported sample rate")
        self.sr = sample_rate
        self.window = round(sample_rate * window_seconds)
        self.hop = round(sample_rate * hop_seconds)
        self.samples = np.empty(0, dtype=np.float32)
        self.received = 0
        self.last_prediction = 0

    def append(self, data):
        if len(data) % 4:
            raise ValueError("PCM payload must contain float32 samples")
        x = np.frombuffer(data, dtype="<f4")
        if not len(x) or not np.isfinite(x).all() or np.max(np.abs(x)) > 1.1:
            raise ValueError("Invalid PCM")
        if len(x) > self.sr:
            raise ValueError("Send at most one second per message")
        self.received += len(x)
        self.samples = np.concatenate([self.samples, x])[-self.window :]
        if len(self.samples) == self.window and (
            self.last_prediction == 0 or self.received - self.last_prediction >= self.hop
        ):
            self.last_prediction = self.received
            return self.samples.copy()
        return None

    def clear(self):
        self.samples = np.empty(0, dtype=np.float32)
        self.received = 0
        self.last_prediction = 0
