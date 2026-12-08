"""Local storage of home cry episodes and parent labels.

Layout per episode (data/home_recordings/<id>/, never committed):
  audio.wav            16 kHz mono PCM16, written once and never modified
  metadata.json        timing, model versions and per-window model output, written once
  labels.json          the parent's current labels (episode reason + time segments)
  labels_history.jsonl every saved label version, append-only (provenance)

Parent labels are the parent's own judgement (e.g. what settled the baby), not confirmed causes.
"""

import json
import re
import shutil
import time
from pathlib import Path
from typing import Literal
import numpy as np
import soundfile as sf
from pydantic import Field, model_validator
from infant_cry.common import ROOT
from infant_cry.settings import Strict

REASONS = ("hungry", "belly_pain", "burping", "discomfort", "tired")
LABEL_CHOICES = (*REASONS, "other", "not_cry")
ANNOTATION_TYPE = "parent-reported reason at home; parent's judgement, not a confirmed cause"
ID_PATTERN = re.compile(r"^\d{8}-\d{6}-\d{3}$")

Label = Literal["hungry", "belly_pain", "burping", "discomfort", "tired", "other", "not_cry"]


class Segment(Strict):
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    label: Label

    @model_validator(mode="after")
    def ordered(self):
        if self.end <= self.start:
            raise ValueError("segment end must be after start")
        return self


class EpisodeLabels(Strict):
    episode_label: Label | None = None
    segments: list[Segment] = Field(default_factory=list, max_length=2000)
    note: str = Field(default="", max_length=1000)


class RecordingConfig(Strict):
    enabled: bool = False
    directory: str = "data/home_recordings"
    pre_roll_seconds: float = Field(default=5.0, ge=0, le=30)
    post_roll_seconds: float = Field(default=3.0, ge=0, le=30)
    max_episode_seconds: float = Field(default=900.0, gt=0)


def to_pcm16(y):
    return (np.clip(y, -1.0, 1.0) * 32767).astype("<i2")


class RecordingStore:
    def __init__(self, root):
        self.root = Path(root)
        if not self.root.is_absolute():
            self.root = ROOT / self.root

    def _dir(self, episode_id):
        if not ID_PATTERN.match(episode_id or ""):
            raise KeyError(episode_id)
        d = self.root / episode_id
        if not (d / "metadata.json").exists():
            raise KeyError(episode_id)
        return d

    def save(self, episode, audio, audio_start_time, sample_rate, info):
        """Write one finished episode. Returns its directory. Never overwrites."""
        d = self.root / episode["id"]
        d.mkdir(parents=True, exist_ok=False)
        sf.write(d / "audio.wav", to_pcm16(audio), sample_rate, subtype="PCM_16")
        trace = [[round(t - audio_start_time, 2), cry, probs] for t, cry, probs in episode.get("trace", [])]
        meta = {
            "id": episode["id"],
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "audio_start_time": audio_start_time,
            "sample_rate": sample_rate,
            "audio_seconds": round(len(audio) / sample_rate, 3),
            "episode_start_offset": round(episode["start"] - audio_start_time, 2),
            "episode_end_offset": round(episode["end"] - audio_start_time, 2),
            "cry_windows": episode["cry_windows"],
            "peak_cry_probability": episode["peak_cry_probability"],
            "predicted_distribution": episode["distribution"],
            "trace_format": "[window end offset seconds, cry probability, class probabilities or null]",
            "trace": trace,
            "labels_order": list(REASONS),
            "model": info,
            "annotation_type_for_labels": ANNOTATION_TYPE,
        }
        (d / "metadata.json").write_text(json.dumps(meta, indent=1))
        return d

    def list(self):
        out = []
        for d in sorted(self.root.glob("*/metadata.json"), reverse=True):
            meta = json.loads(d.read_text())
            labels = self._labels(d.parent)
            dist = meta["predicted_distribution"] or {}
            out.append({
                "id": meta["id"],
                "start": meta["audio_start_time"] + meta["episode_start_offset"],
                "audio_seconds": meta["audio_seconds"],
                "cry_seconds": meta["episode_end_offset"] - meta["episode_start_offset"],
                "predicted": max(dist, key=dist.get) if dist else None,
                "predicted_distribution": dist,
                "episode_label": labels["episode_label"] if labels else None,
                "labeled_seconds": sum(s["end"] - s["start"] for s in labels["segments"]) if labels else 0,
            })
        return out

    def _labels(self, d):
        p = d / "labels.json"
        return json.loads(p.read_text()) if p.exists() else None

    def get(self, episode_id):
        d = self._dir(episode_id)
        meta = json.loads((d / "metadata.json").read_text())
        meta["labels"] = self._labels(d) or EpisodeLabels().model_dump()
        return meta

    def audio_path(self, episode_id):
        return self._dir(episode_id) / "audio.wav"

    def save_labels(self, episode_id, labels: EpisodeLabels):
        d = self._dir(episode_id)
        meta = json.loads((d / "metadata.json").read_text())
        for s in labels.segments:
            if s.end > meta["audio_seconds"] + 0.5:
                raise ValueError("segment extends beyond the recording")
        record = {**labels.model_dump(), "annotator": "parent", "annotation_type": ANNOTATION_TYPE,
                  "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        tmp = d / "labels.json.tmp"
        tmp.write_text(json.dumps(record, indent=1))
        tmp.replace(d / "labels.json")
        with (d / "labels_history.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        return record

    def delete(self, episode_id):
        shutil.rmtree(self._dir(episode_id))
