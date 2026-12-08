"""Deterministic, content-addressed frozen encoders; no task fine-tuned weights."""

import hashlib
import json
from pathlib import Path
import importlib.metadata
import numpy as np
import torch
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.features.acoustic import extract, FEATURE_VERSION
from infant_cry.preprocessing.audio import load_audio
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.settings import Audio

VERSION = "frozen-research-v1"
PITCH_NAMES = [
    "f0_median_hz",
    "f0_iqr_hz",
    "voiced_fraction",
    "harmonicity_mean",
    "harmonicity_std",
    "rms",
    "peak",
    "spectral_flatness",
]


def pitch_harmonic(y, sr=16000):
    """Autocorrelation pitch proxy (80–1500 Hz); not a clinical voice measure."""
    y = np.asarray(y, dtype=np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, (0, max(0, 1024 - len(y)))), 1024)[
        ::512
    ].copy()
    rms = np.sqrt(np.mean(frames**2, axis=1))
    frames -= frames.mean(1, keepdims=True)
    frames *= np.hanning(1024)
    spec = np.abs(np.fft.rfft(frames, 2048)) ** 2
    ac = np.fft.irfft(spec, 2048)[:, :1024]
    lo, hi = int(sr / 1500), int(sr / 80)
    lag = ac[:, lo:hi].argmax(1) + lo
    strength = ac[np.arange(len(ac)), lag] / np.maximum(ac[:, 0], 1e-12)
    voiced = (strength > 0.3) & (rms > 1e-4)
    f0 = sr / lag[voiced]
    power = np.abs(np.fft.rfft(frames)) ** 2 + 1e-12
    flatness = np.exp(np.log(power).mean(1)) / power.mean(1)
    return np.array(
        [
            np.median(f0) if len(f0) else 0,
            np.subtract(*np.percentile(f0, [75, 25])) if len(f0) else 0,
            voiced.mean(),
            strength.mean(),
            strength.std(),
            np.sqrt(np.mean(y * y)),
            np.max(np.abs(y)),
            flatness.mean(),
        ],
        dtype="float32",
    )


def fingerprint(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


class FrozenEncoder:
    def __init__(self, kind, checkpoint=None, revision=None, device="cpu", seconds=5.0):
        self.kind = kind
        self.device = device
        self.model = None
        self.extractor = None
        self.audio = Audio(duration_seconds=seconds, hop_seconds=seconds).model_dump()
        self.spec = {
            "kind": kind,
            "version": VERSION,
            "source_code_sha256": checksum(Path(__file__)),
            "preprocessing_sources": {
                str(p.relative_to(ROOT)): checksum(p)
                for p in [
                    ROOT / "src/infant_cry/preprocessing/audio.py",
                    ROOT / "src/infant_cry/data/preprocessing.py",
                    ROOT / "src/infant_cry/features/acoustic.py",
                ]
            },
            "mfcc_version": FEATURE_VERSION,
            "audio": self.audio,
            "pooling": "mean nonoverlapping window embeddings",
            "versions": {
                x: importlib.metadata.version(x)
                for x in ["numpy", "scipy", "torch", "transformers"]
            },
        }
        if kind in ("ast", "wav2vec2"):
            if not checkpoint:
                raise ValueError("Explicit pretrained checkpoint required")
            from transformers import AutoFeatureExtractor, ASTModel, Wav2Vec2Model

            p = Path(checkpoint)
            if p.is_dir():
                files = sorted(
                    list(p.glob("*.safetensors"))
                    + list(p.glob("*.bin"))
                    + list(p.glob("*config.json"))
                )
                if not files:
                    raise ValueError("Checkpoint files unavailable")
                self.spec["model_files"] = {f.name: checksum(f) for f in files}
                provenance = p / ".cache/huggingface/download/config.json.metadata"
                if provenance.exists():
                    revision = provenance.read_text().splitlines()[0]
            elif not revision:
                raise ValueError("Remote encoders require an immutable model revision")
            self.spec.update(checkpoint=str(checkpoint), revision=revision)
            self.extractor = AutoFeatureExtractor.from_pretrained(checkpoint, revision=revision)
            model_class = ASTModel if kind == "ast" else Wav2Vec2Model
            self.model = (
                model_class.from_pretrained(checkpoint, revision=revision).to(device).eval()
            )
            self.model.requires_grad_(False)
            if self.extractor.sampling_rate != 16000:
                raise ValueError("Encoder requires unsupported sample rate")
        elif kind not in ("mfcc", "acoustic"):
            raise ValueError(
                "Supported: ast, mfcc, acoustic, wav2vec2; BEATs requires reviewed official adapter"
            )
        self.key = fingerprint(self.spec)
        self.processor = AudioProcessor(self.audio, "ast", self.extractor)

    def encode(self, path):
        y, sr = load_audio(path, self.audio["sample_rate"])
        if self.kind == "mfcc":
            return extract(y, sr)
        if self.kind == "acoustic":
            return np.r_[extract(y, sr), pitch_harmonic(y, sr)].astype("float32")
        vectors = []
        with torch.inference_mode():
            for _, segment in self.processor.sliding(y, sr):
                inputs = self.extractor(segment, sampling_rate=sr, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                result = self.model(**inputs)
                vectors.append(
                    (
                        result.pooler_output
                        if self.kind == "ast"
                        else result.last_hidden_state.mean(1)
                    )[0]
                    .cpu()
                    .numpy()
                )
        return np.mean(vectors, axis=0).astype("float32")


def cached_features(frame, encoder, cache_root):
    root = Path(cache_root) / encoder.key
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "encoder.json"
    if manifest.exists() and json.loads(manifest.read_text()) != encoder.spec:
        raise ValueError("Cache namespace collision")
    write_json(manifest, encoder.spec)
    vectors = []
    hits = 0
    from tqdm import tqdm

    for row in tqdm(frame.itertuples(), total=len(frame), desc=encoder.kind):
        # Verify source bytes before trusting a cached vector.
        observed = checksum(Path(row.audio_path))
        if observed != row.sha256:
            raise ValueError("Source file changed since pinned manifest")
        key = fingerprint({"file_sha256": observed, "encoder": encoder.key})
        path = root / (key + ".npy")
        if path.exists():
            vector = np.load(path, allow_pickle=False)
            hits += 1
            if vector.ndim != 1 or not np.isfinite(vector).all():
                raise ValueError("Invalid cached embedding")
        else:
            vector = encoder.encode(row.audio_path)
            if not np.isfinite(vector).all():
                raise ValueError("Nonfinite embedding")
            temporary = root / (key + ".tmp.npy")
            np.save(temporary, vector)
            temporary.replace(path)
        vectors.append(vector)
    return np.stack(vectors), {
        "cache_hits": hits,
        "total": len(frame),
        "encoder_fingerprint": encoder.key,
        "spec": encoder.spec,
    }
