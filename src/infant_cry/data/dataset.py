import numpy as np
import torch
from torch.utils.data import Dataset


class AudioDataset(Dataset):
    def __init__(
        self, df, processor, labels, training=False, augmentation=None, seed=42, sliding=False
    ):
        self.rows = df.to_dict("records")
        self.processor = processor
        self.labels = labels
        self.training = training
        self.augmentation = augmentation or {}
        self.rng = np.random.default_rng(seed)
        self.index = []
        for i, r in enumerate(self.rows):
            starts = [0.0]
            if sliding:
                hop = processor.config["hop_seconds"]
                duration = r["duration_seconds"]
                window = processor.config["duration_seconds"]
                starts = list(np.arange(0, max(duration - window, 0) + hop, hop))
            self.index.extend((i, s) for s in starts)
        self.sliding = sliding

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        i, start = self.index[idx]
        r = self.rows[i]
        if self.sliding:
            from infant_cry.preprocessing.audio import load_audio

            y, sr = load_audio(r["audio_path"], self.processor.sr)
            y = y[
                round(start * sr) : round((start + self.processor.config["duration_seconds"]) * sr)
            ]
            y = self.processor.waveform(y, sr)
        else:
            y = self.processor.file(r["audio_path"], self.training, self.rng)
        a = self.augmentation
        if self.training and a.get("enabled"):
            if self.rng.random() < a["gain_probability"]:
                y = y * 10 ** (self.rng.uniform(-3, 3) / 20)
            if self.rng.random() < a["noise_probability"]:
                y = y + self.rng.normal(0, 0.001, len(y))
            if self.rng.random() < a["time_shift_probability"]:
                y = np.roll(y, int(self.rng.uniform(-0.1, 0.1) * len(y)))
            y = np.clip(y, -1, 1).astype("float32")
        if self.training and a.get("enabled") and a.get("home_enabled"):
            from infant_cry.augmentation.home import home_conditions

            y = home_conditions(y, self.processor.sr, a, self.rng)
        x = self.processor.tensor(y)
        if self.training and a.get("enabled") and a.get("specaugment") and x.ndim == 2:
            x = x.clone()
            t = int(self.rng.integers(0, max(1, x.shape[0] - 10)))
            f = int(self.rng.integers(0, max(1, x.shape[1] - 8)))
            x[t : t + 10, :] = 0
            x[:, f : f + 8] = 0
        return x, torch.tensor(self.labels.index(r["normalized_label"])), i
