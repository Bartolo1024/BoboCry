"""Continuous home monitoring: cry detection, reason estimation, episode-level class distribution.

Stage 1 uses the pretrained AudioSet AST "Baby cry, infant cry" output (index 23).
Stage 2 uses the aligned frozen-linear reason bundle (models/deploy/...), with the same
alignment as training. Windows are aggregated into crying episodes; the distribution is the
mean of temperature-scaled class probabilities over the cry windows of an episode or period.
No audio is stored.
"""

import json
import threading
import time
from collections import deque
from pathlib import Path
import numpy as np
import torch
import yaml
from pydantic import Field
from infant_cry.common import ROOT, device as best_device
from infant_cry.preprocessing.alignment import SR, align
from infant_cry.settings import Strict

AUDIOSET_BABY_CRY = 23


class MonitorConfig(Strict):
    detector_checkpoint: str = "models/pretrained/ast"
    reason_bundle: str = "models/deploy/reason_aligned_v1"
    window_seconds: float = Field(default=2.0, gt=0)
    hop_seconds: float = Field(default=1.0, gt=0)
    cry_threshold: float = Field(default=0.2, ge=0, le=1)
    episode_gap_seconds: float = Field(default=15.0, gt=0)
    min_episode_windows: int = Field(default=2, ge=1)
    recent_seconds: float = Field(default=600.0, gt=0)
    max_episodes: int = Field(default=20, ge=1)
    device: str | None = None


def monitor_config(path=None):
    path = Path(path or ROOT / "configs/monitor.yaml")
    return MonitorConfig(**(yaml.safe_load(path.read_text()) if path.exists() else {}))


class CryDetector:
    def __init__(self, checkpoint, device):
        from transformers import ASTForAudioClassification, AutoFeatureExtractor

        self.model = ASTForAudioClassification.from_pretrained(checkpoint, local_files_only=True)
        label = self.model.config.id2label.get(AUDIOSET_BABY_CRY) or self.model.config.id2label.get(
            str(AUDIOSET_BABY_CRY)
        )
        if label != "Baby cry, infant cry":
            raise ValueError("Detector checkpoint lacks the AudioSet baby-cry output")
        self.model = self.model.to(device).eval()
        self.extractor = AutoFeatureExtractor.from_pretrained(checkpoint, local_files_only=True)
        self.device = device

    def __call__(self, wave):
        x = self.extractor(wave, sampling_rate=SR, return_tensors="pt")["input_values"].to(self.device)
        with torch.inference_mode():
            return float(torch.sigmoid(self.model(input_values=x).logits[0, AUDIOSET_BABY_CRY]))


class ReasonModel:
    def __init__(self, bundle, device):
        from transformers import ASTModel, AutoFeatureExtractor

        bundle = ROOT / bundle
        self.meta = json.loads((bundle / "metadata.json").read_text())
        if self.meta.get("kind") != "aligned_frozen_linear":
            raise ValueError("Unsupported reason bundle")
        self.labels = self.meta["labels"]
        self.temperature = float(self.meta.get("temperature", 1.0))
        w = np.load(bundle / "linear.npz", allow_pickle=False)
        self.mean, self.scale = w["mean"], w["scale"]
        self.coef, self.intercept = w["coef"], w["intercept"]
        encoder = ROOT / self.meta["encoder"]
        self.model = ASTModel.from_pretrained(encoder, local_files_only=True).to(device).eval()
        self.extractor = AutoFeatureExtractor.from_pretrained(encoder, local_files_only=True)
        self.device = device

    def __call__(self, wave):
        aligned = align(wave, SR)[0]
        x = self.extractor(aligned, sampling_rate=SR, return_tensors="pt")["input_values"].to(self.device)
        with torch.inference_mode():
            emb = self.model(input_values=x).pooler_output[0].float().cpu().numpy()
        z = ((emb - self.mean) / self.scale) @ self.coef.T + self.intercept
        z = z / self.temperature
        p = np.exp(z - z.max())
        return dict(zip(self.labels, (p / p.sum()).tolist()))


class EpisodeAggregator:
    """Groups cry windows into episodes and summarizes mean class probabilities."""

    def __init__(self, labels, gap_seconds=15.0, min_windows=2, recent_seconds=600.0, max_episodes=20,
                 on_open=None, on_close=None):
        self.labels = list(labels)
        self.gap, self.min_windows = gap_seconds, min_windows
        self.recent_seconds = recent_seconds
        self.windows = deque()  # (t, probs) for cry windows within recent horizon
        self.episodes = deque(maxlen=max_episodes)
        self.current = None
        self.session = {"cry_windows": 0, "sum": np.zeros(len(self.labels)), "windows": 0}
        self.on_open, self.on_close = on_open, on_close

    def add(self, t, cry_probability, probs=None):
        self.session["windows"] += 1
        if self.current and t - self.current["end"] > self.gap:
            self._close()
        if self.current is not None:  # keep the whole episode trace, cry or not, for the chart
            self.current["trace"].append([round(t, 2), round(cry_probability, 4), None])
        if probs is None:
            return
        v = np.array([probs[k] for k in self.labels], dtype=float)
        self.session["cry_windows"] += 1
        self.session["sum"] += v
        self.windows.append((t, v))
        while self.windows and t - self.windows[0][0] > self.recent_seconds:
            self.windows.popleft()
        if self.current is None:
            self.current = {"id": time.strftime("%Y%m%d-%H%M%S", time.localtime(t)) + f"-{int(t * 1000) % 1000:03d}",
                            "start": t, "end": t, "sum": np.zeros(len(self.labels)), "n": 0, "peak": 0.0,
                            "trace": [[round(t, 2), round(cry_probability, 4), None]]}
            if self.on_open:
                self.on_open(self.current)
        self.current["trace"][-1][2] = [round(float(x), 4) for x in v]
        self.current["end"] = t
        self.current["sum"] += v
        self.current["n"] += 1
        self.current["peak"] = max(self.current["peak"], cry_probability)

    def finish(self):
        """Close the open episode (e.g. when monitoring stops)."""
        self._close()

    def _close(self):
        if self.current is None:
            return
        kept = self.current["n"] >= self.min_windows
        episode = self._episode(self.current, trace=True) if kept else None
        if kept:
            self.episodes.appendleft(self._episode(self.current))
        self.current = None
        if self.on_close:
            self.on_close(episode)

    def _distribution(self, total, n):
        return dict(zip(self.labels, (total / n).tolist())) if n else None

    def _episode(self, e, trace=False):
        out = {
            "id": e["id"],
            "start": e["start"],
            "end": e["end"],
            "duration_seconds": e["end"] - e["start"],
            "cry_windows": e["n"],
            "peak_cry_probability": e["peak"],
            "distribution": self._distribution(e["sum"], e["n"]),
        }
        if trace:  # [t, cry probability, class probabilities or None]; trailing non-cry windows dropped
            out["trace"] = [w for w in e["trace"] if w[0] <= round(e["end"], 2)]
        return out

    def summary(self, now):
        if self.current and now - self.current["end"] > self.gap:
            self._close()
        recent = [v for t, v in self.windows if now - t <= self.recent_seconds]
        return {
            "labels": self.labels,
            "current_episode": self._episode(self.current, trace=True) if self.current else None,
            "recent": {
                "seconds": self.recent_seconds,
                "cry_windows": len(recent),
                "distribution": self._distribution(np.sum(recent, axis=0), len(recent)) if recent else None,
            },
            "session": {
                "windows": self.session["windows"],
                "cry_windows": self.session["cry_windows"],
                "distribution": self._distribution(self.session["sum"], self.session["cry_windows"]),
            },
            "episodes": list(self.episodes),
        }


class MonitorPipeline:
    """Thread-safe two-stage window analysis shared by all monitor connections."""

    def __init__(self, config=None, detector=None, reason=None):
        self.config = config or monitor_config()
        dev = self.config.device or best_device()
        if dev == "mps":
            dev = "cpu"
        self.device = dev
        self.detector = detector or CryDetector(ROOT / self.config.detector_checkpoint, dev)
        self.reason = reason or ReasonModel(self.config.reason_bundle, dev)
        self.lock = threading.Lock()

    @property
    def labels(self):
        return self.reason.labels

    def analyze(self, wave):
        start = time.perf_counter()
        with self.lock:
            cry = self.detector(wave)
            probs = self.reason(wave) if cry >= self.config.cry_threshold else None
        return {
            "cry_probability": cry,
            "cry_detected": probs is not None,
            "probabilities": probs,
            "rms_dbfs": float(20 * np.log10(max(np.sqrt(np.mean(np.square(wave))), 1e-8))),
            "latency_ms": (time.perf_counter() - start) * 1000,
        }

    def aggregator(self, **callbacks):
        c = self.config
        return EpisodeAggregator(self.labels, c.episode_gap_seconds, c.min_episode_windows,
                                 c.recent_seconds, c.max_episodes, **callbacks)

    def info(self):
        return {
            "device": self.device,
            "labels": self.labels,
            "cry_threshold": self.config.cry_threshold,
            "window_seconds": self.config.window_seconds,
            "hop_seconds": self.config.hop_seconds,
            "reason_version": self.reason.meta.get("version"),
            "calibrated": self.reason.meta.get("calibrated", False),
            "annotation_type": self.reason.meta.get("annotation_type"),
            "detector": "AudioSet AST · Baby cry, infant cry",
        }


# --------------------------------------------------------------------------- continuous service
import shutil  # noqa: E402
import subprocess  # noqa: E402
from infant_cry.inference.home_recordings import RecordingConfig, RecordingStore  # noqa: E402


class SourceConfig(Strict):
    kind: str = Field(pattern="^(pulse|alsa|rtsp|file|v4l2|none)$")
    device: str | None = None  # pulse/alsa source name, v4l2 device, file path
    url_env: str | None = None  # environment variable holding an RTSP URL (credentials stay in .env)
    loop: bool = False  # file sources: loop forever (testing)


def _input_args(src):
    if src.kind == "pulse":
        return ["-f", "pulse", "-i", src.device or "default"]
    if src.kind == "alsa":
        return ["-f", "alsa", "-i", src.device or "default"]
    if src.kind == "v4l2":
        return ["-f", "v4l2", "-i", src.device or "/dev/video0"]
    if src.kind == "file":
        return (["-stream_loop", "-1"] if src.loop else []) + ["-re", "-i", str(ROOT / src.device)]
    if src.kind == "rtsp":
        import os

        url = os.environ.get(src.url_env or "CRY_STREAM_URL")
        if not url:
            raise ValueError(f"Set {src.url_env or 'CRY_STREAM_URL'} in the environment or .env")
        return ["-rtsp_transport", "tcp", "-i", url]
    raise ValueError("Unsupported source")


def audio_command(src):
    return ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", *_input_args(src),
            "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]


def video_command(src, fps=5, width=640):
    return ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", *_input_args(src),
            "-an", "-vf", f"fps={fps},scale={width}:-2", "-f", "mjpeg", "-q:v", "7", "pipe:1"]


def split_jpegs(buffer):
    """Return (complete JPEG frames, remaining bytes) from an MJPEG byte stream."""
    frames = []
    while True:
        start = buffer.find(b"\xff\xd8")
        end = buffer.find(b"\xff\xd9", start + 2) if start >= 0 else -1
        if start < 0 or end < 0:
            return frames, buffer[start:] if start >= 0 else b""
        frames.append(buffer[start : end + 2])
        buffer = buffer[end + 2 :]


class MonitorServiceConfig(MonitorConfig):
    audio_source: SourceConfig = Field(default_factory=lambda: SourceConfig(kind="pulse"))
    video_source: SourceConfig = Field(default_factory=lambda: SourceConfig(kind="none"))
    autostart: bool = False
    timeline_points: int = Field(default=300, ge=10)
    recording: RecordingConfig = Field(default_factory=RecordingConfig)


def service_config(path=None):
    path = Path(path or ROOT / "configs/monitor.yaml")
    return MonitorServiceConfig(**(yaml.safe_load(path.read_text()) if path.exists() else {}))


class MonitorService:
    """Background capture -> analysis loop. Audio is held only in a rolling RAM buffer."""

    def __init__(self, config=None, pipeline_factory=MonitorPipeline, popen=subprocess.Popen):
        self.config = config or service_config()
        self.pipeline_factory, self.popen = pipeline_factory, popen
        self.pipeline = None
        self.lock = threading.Lock()
        self.running = False
        self.threads = []
        self.procs = {}
        self.status = "stopped"
        self.error = None
        self.last = None
        self.timeline = deque(maxlen=self.config.timeline_points)
        self.aggregator = None
        self.frame = None
        self.frame_time = None
        self.frame_event = threading.Condition()
        self.store = RecordingStore(self.config.recording.directory)
        self.preroll = deque()  # recent audio chunks (RAM only) so a recording starts before the first cry
        self.preroll_samples = 0
        self.recording = None  # {"chunks", "samples", "start_time"} while an episode is open
        self.chunk_end_time = None
        self.writers = []

    # lifecycle -------------------------------------------------------------------------------
    def start(self):
        with self.lock:
            if self.running:
                return
            if shutil.which("ffmpeg") is None:
                raise RuntimeError("ffmpeg is required for continuous monitoring")
            if self.pipeline is None:
                self.status = "loading models"
                self.pipeline = self.pipeline_factory(self.config)
            self.aggregator = self.pipeline.aggregator(on_open=self._episode_open, on_close=self._episode_close)
            self.timeline.clear()
            self.running = True
            self.error = None
            self.threads = [threading.Thread(target=self._audio_loop, daemon=True, name="monitor-audio")]
            if self.config.video_source.kind != "none":
                self.threads.append(threading.Thread(target=self._video_loop, daemon=True, name="monitor-video"))
            for t in self.threads:
                t.start()

    def stop(self):
        with self.lock:
            self.running = False
            if self.aggregator:
                self.aggregator.finish()
            for p in list(self.procs.values()):
                if p and p.poll() is None:
                    p.terminate()
            self.status = "stopped"
        for t in self.threads:
            t.join(timeout=5)
        self.threads, self.procs = [], {}
        for w in self.writers:
            w.join(timeout=30)
        self.writers = []
        with self.frame_event:
            self.frame = None
            self.frame_event.notify_all()

    # loops -----------------------------------------------------------------------------------
    def _run(self, name, cmd, consume):
        backoff = 2
        while self.running:
            try:
                proc = self.popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                self.procs[name] = proc
                if name == "audio":
                    self.status = "listening"
                consume(proc.stdout)
                proc.wait(timeout=2)
            except Exception as e:  # noqa: BLE001 - keep monitoring alive; report state
                self.error = f"{name}: {type(e).__name__}"
            if not self.running:
                break
            if name == "audio":
                self.status = "reconnecting"
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)

    def _audio_loop(self):
        self._run("audio", audio_command(self.config.audio_source), self._consume_audio)

    def _video_loop(self):
        self._run("video", video_command(self.config.video_source), self._consume_video)

    def _consume_audio(self, stream):
        window = int(SR * self.config.window_seconds)
        hop = int(SR * self.config.hop_seconds)
        buf = np.zeros(0, dtype=np.float32)
        since = 0
        chunk_bytes = (SR // 10) * 4
        while self.running:
            data = stream.read(chunk_bytes)
            if not data:
                return
            x = np.frombuffer(data[: len(data) - len(data) % 4], dtype="<f4")
            with self.lock:
                self._feed(x, time.time())
            buf = np.concatenate([buf, x])[-window:]
            since += len(x)
            if len(buf) == window and since >= hop:
                since = 0
                self.process(buf.copy(), time.time())

    def _consume_video(self, stream):
        pending = b""
        while self.running:
            data = stream.read1(65536) if hasattr(stream, "read1") else stream.read(65536)
            if not data:
                return
            frames, pending = split_jpegs(pending + data)
            if len(pending) > 5_000_000:
                pending = b""
            if frames:
                with self.frame_event:
                    self.frame, self.frame_time = frames[-1], time.time()
                    self.frame_event.notify_all()

    # recording ----------------------------------------------------------------------------------
    def _feed(self, x, now):
        """Called under self.lock for each captured chunk."""
        self.chunk_end_time = now
        rc = self.config.recording
        if not rc.enabled:
            return
        if self.recording is not None:
            if self.recording["samples"] < rc.max_episode_seconds * SR:
                self.recording["chunks"].append(x)
                self.recording["samples"] += len(x)
            return
        self.preroll.append(x)
        self.preroll_samples += len(x)
        while self.preroll and self.preroll_samples - len(self.preroll[0]) >= rc.pre_roll_seconds * SR:
            self.preroll_samples -= len(self.preroll.popleft())

    def _episode_open(self, episode):
        if not self.config.recording.enabled:
            return
        end = self.chunk_end_time or episode["start"]
        self.recording = {"chunks": list(self.preroll), "samples": self.preroll_samples,
                          "start_time": end - self.preroll_samples / SR}
        self.preroll.clear()
        self.preroll_samples = 0

    def _episode_close(self, episode):
        rec, self.recording = self.recording, None
        if rec is None or episode is None or not rec["chunks"]:
            return
        audio = np.concatenate(rec["chunks"])
        keep = int((episode["end"] + self.config.recording.post_roll_seconds - rec["start_time"]) * SR)
        audio = audio[: max(keep, SR)]
        info = self.pipeline.info() if self.pipeline else {}
        writer = threading.Thread(target=self._write, args=(episode, audio, rec["start_time"], info), daemon=True)
        self.writers = [w for w in self.writers if w.is_alive()] + [writer]
        writer.start()

    def _write(self, episode, audio, start_time, info):
        try:
            self.store.save(episode, audio, start_time, SR, info)
        except Exception as e:  # noqa: BLE001 - recording failure must not stop monitoring
            self.error = f"recording: {type(e).__name__}"

    # analysis/state --------------------------------------------------------------------------
    def process(self, wave, t):
        result = self.pipeline.analyze(wave)
        with self.lock:
            self.aggregator.add(t, result["cry_probability"], result["probabilities"])
            self.last = {"time": t, **result}
            probs = result["probabilities"]
            self.timeline.append([round(t, 1), round(result["cry_probability"], 4),
                                  max(probs, key=probs.get) if probs else None])
        return result

    def state(self):
        now = time.time()
        with self.lock:
            return {
                "status": self.status,
                "running": self.running,
                "error": self.error,
                "server_time": now,
                "audio_source": self.config.audio_source.kind,
                "recording_enabled": self.config.recording.enabled,
                "recording_active": self.recording is not None,
                "video_available": self.frame is not None,
                "info": self.pipeline.info() if self.pipeline else None,
                "last": self.last,
                "timeline": list(self.timeline),
                "summary": self.aggregator.summary(now) if self.aggregator else None,
            }

    def frames(self, timeout=10):
        """Yield new JPEG frames as they arrive (for MJPEG viewers)."""
        last = None
        while self.running:
            with self.frame_event:
                self.frame_event.wait_for(lambda: self.frame is not last or not self.running, timeout)
                frame = self.frame
            if frame is None or frame is last:
                if not self.running:
                    return
                continue
            last = frame
            yield frame
