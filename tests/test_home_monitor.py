"""Synthetic software fixtures only; no dataset samples or research results."""

import asyncio
import io
import time
import numpy as np
import pytest
import soundfile as sf
from app.monitor import LanAccessMiddleware, is_local
from infant_cry.inference.home_recordings import RecordingConfig, RecordingStore, Segment
from infant_cry.inference.home_monitor import (
    EpisodeAggregator,
    MonitorService,
    MonitorServiceConfig,
    SourceConfig,
    audio_command,
    split_jpegs,
    video_command,
)

LABELS = ["hungry", "belly_pain", "burping", "discomfort", "tired"]


def probs(**kw):
    p = {k: 0.0 for k in LABELS}
    p.update(kw)
    return p


def test_episode_distribution_and_gap_split():
    agg = EpisodeAggregator(LABELS, gap_seconds=10, min_windows=2, recent_seconds=600)
    agg.add(0, 0.9, probs(hungry=1.0))
    agg.add(1, 0.9, probs(hungry=0.5, tired=0.5))
    agg.add(2, 0.05, None)
    s = agg.summary(3)
    assert s["current_episode"]["distribution"]["hungry"] == pytest.approx(0.75)
    assert s["current_episode"]["distribution"]["tired"] == pytest.approx(0.25)
    agg.add(30, 0.8, probs(belly_pain=1.0))  # beyond the gap -> new episode
    s = agg.summary(30)
    assert len(s["episodes"]) == 1 and s["episodes"][0]["cry_windows"] == 2
    assert s["current_episode"]["distribution"]["belly_pain"] == 1.0
    assert s["session"]["cry_windows"] == 3 and s["session"]["windows"] == 4
    assert s["recent"]["distribution"]["hungry"] == pytest.approx(0.5)


def test_single_window_blip_is_not_an_episode_and_recent_expires():
    agg = EpisodeAggregator(LABELS, gap_seconds=5, min_windows=2, recent_seconds=60)
    agg.add(0, 0.9, probs(tired=1.0))
    s = agg.summary(100)
    assert s["episodes"] == [] and s["current_episode"] is None
    assert s["recent"]["distribution"] is None


def test_split_jpegs_handles_partial_frames():
    a, b = b"\xff\xd8AAA\xff\xd9", b"\xff\xd8BBBB\xff\xd9"
    frames, rest = split_jpegs(b"junk" + a + b[:4])
    assert frames == [a] and rest == b[:4]
    frames, rest = split_jpegs(rest + b[4:])
    assert frames == [b] and rest == b""


def test_ffmpeg_commands(monkeypatch):
    cmd = audio_command(SourceConfig(kind="pulse", device="mic"))
    assert cmd[cmd.index("-i") + 1] == "mic" and cmd[-3:] == ["-f", "f32le", "pipe:1"]
    assert "-ar" in cmd and cmd[cmd.index("-ar") + 1] == "16000"
    monkeypatch.setenv("TEST_RTSP", "rtsp://user:pass@cam/stream")
    v = video_command(SourceConfig(kind="rtsp", url_env="TEST_RTSP"))
    assert "rtsp://user:pass@cam/stream" in v and "mjpeg" in v
    monkeypatch.delenv("TEST_RTSP")
    with pytest.raises(ValueError):
        audio_command(SourceConfig(kind="rtsp", url_env="TEST_RTSP"))


def _call(middleware, client, path, query=b"", headers=()):
    sent = []

    async def app(scope, receive, send):
        sent.append({"status": 200})

    async def send(message):
        if message["type"] == "http.response.start":
            sent.append({"status": message["status"]})

    scope = {"type": "http", "client": (client, 5000), "path": path, "query_string": query,
             "headers": list(headers)}
    asyncio.run(LanAccessMiddleware(app, token="secret-token")(scope, None, send))
    return sent[0]["status"]


def test_lan_clients_need_token_localhost_exempt():
    assert is_local("127.0.0.1") and is_local("::1") and not is_local("192.168.0.20")
    assert _call(None, "127.0.0.1", "/api/monitor/state") == 200
    assert _call(None, "192.168.0.20", "/api/monitor/state") == 401
    assert _call(None, "192.168.0.20", "/api/monitor/state", b"token=wrong") == 401
    assert _call(None, "192.168.0.20", "/api/monitor/state", b"token=secret-token") == 200
    assert _call(None, "192.168.0.20", "/api/predict",
                 headers=[(b"x-monitor-token", b"secret-token")]) == 200
    assert _call(None, "192.168.0.20", "/monitor") == 200  # static page carries no data
    assert _call(None, "192.168.0.20", "/static/monitor.js") == 200
    assert _call(None, "192.168.0.20", "/api/research") == 401


class FakePipeline:
    labels = LABELS

    def __init__(self, config):
        self.config = config

    def analyze(self, wave):
        loud = float(np.sqrt(np.mean(wave**2))) > 0.05
        return {"cry_probability": 0.9 if loud else 0.01, "cry_detected": loud,
                "probabilities": probs(hungry=0.6, tired=0.4) if loud else None,
                "rms_dbfs": 0.0, "latency_ms": 1.0}

    def aggregator(self, **callbacks):
        return EpisodeAggregator(LABELS, 15, 2, 600, 20, **callbacks)

    def info(self):
        return {"cry_threshold": 0.2, "labels": LABELS}


class FakeProc:
    def __init__(self, data):
        self.stdout = io.BytesIO(data)

    def wait(self, timeout=None):
        return 0

    def poll(self):
        return 0

    def terminate(self):
        pass


def test_service_streams_audio_into_episode(monkeypatch):
    sr = 16000
    quiet = np.zeros(sr * 3, dtype="<f4")
    loud = (0.3 * np.sin(2 * np.pi * 450 * np.arange(sr * 4) / sr)).astype("<f4")
    data = np.concatenate([quiet, loud]).tobytes()
    monkeypatch.setattr("infant_cry.inference.home_monitor.shutil.which", lambda name: "/usr/bin/ffmpeg")
    cfg = MonitorServiceConfig(audio_source=SourceConfig(kind="pulse"), video_source=SourceConfig(kind="none"))
    svc = MonitorService(cfg, pipeline_factory=FakePipeline, popen=lambda *a, **k: FakeProc(data))
    svc.start()
    deadline = time.time() + 5
    while time.time() < deadline and not (svc.state()["summary"] or {}).get("session", {}).get("cry_windows"):
        time.sleep(0.05)
    svc.stop()
    s = svc.state()["summary"]
    assert s["session"]["cry_windows"] >= 2
    assert s["session"]["distribution"]["hungry"] == pytest.approx(0.6)
    assert svc.state()["status"] == "stopped"


def _record_service(tmp_path, monkeypatch, data):
    monkeypatch.setattr("infant_cry.inference.home_monitor.shutil.which", lambda name: "/usr/bin/ffmpeg")
    cfg = MonitorServiceConfig(audio_source=SourceConfig(kind="pulse"), video_source=SourceConfig(kind="none"),
                               recording=RecordingConfig(enabled=True, directory=str(tmp_path / "rec"),
                                                         pre_roll_seconds=2, post_roll_seconds=1))
    return MonitorService(cfg, pipeline_factory=FakePipeline, popen=lambda *a, **k: FakeProc(data))


def test_service_records_episode_with_preroll_and_trace(tmp_path, monkeypatch):
    sr = 16000
    quiet = np.zeros(sr * 4, dtype="<f4")
    loud = (0.3 * np.sin(2 * np.pi * 450 * np.arange(sr * 4) / sr)).astype("<f4")
    svc = _record_service(tmp_path, monkeypatch, np.concatenate([quiet, loud, quiet]).tobytes())
    svc.start()
    deadline = time.time() + 5
    while time.time() < deadline and svc.running and svc.state()["summary"]["session"]["windows"] < 9:
        time.sleep(0.05)
    svc.stop()  # closes the open episode and flushes the recording
    recs = svc.store.list()
    assert len(recs) == 1 and recs[0]["predicted"] == "hungry" and recs[0]["episode_label"] is None
    meta = svc.store.get(recs[0]["id"])
    audio, rate = sf.read(svc.store.audio_path(recs[0]["id"]))
    assert rate == 16000 and len(audio) / rate == pytest.approx(meta["audio_seconds"], abs=0.01)
    assert np.abs(audio[: sr // 2]).max() < 1e-3  # pre-roll captured quiet audio before the cry
    assert np.abs(audio).max() > 0.2
    assert any(w[2] is not None for w in meta["trace"]) and meta["trace"][0][0] >= 0


def test_labels_validation_history_and_api(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.monitor import router

    store = RecordingStore(tmp_path)
    ep = {"id": "20261207-120000-000", "start": 102.0, "end": 106.0, "cry_windows": 4,
          "peak_cry_probability": 0.9, "distribution": probs(tired=1.0),
          "trace": [[103.0 + i, 0.9, [0, 0, 0, 0, 1.0]] for i in range(4)]}
    store.save(ep, np.zeros(16000 * 8, dtype=np.float32), 100.0, 16000, {"reason_version": "synthetic"})
    with pytest.raises(FileExistsError):
        store.save(ep, np.zeros(16000, dtype=np.float32), 100.0, 16000, {})
    with pytest.raises(KeyError):
        store.get("../etc")
    with pytest.raises(ValueError):
        Segment(start=3, end=2, label="hungry")

    app = FastAPI()
    app.include_router(router)
    app.state.monitor = type("S", (), {"store": store})()
    c = TestClient(app)
    listed = c.get("/api/monitor/recordings").json()
    assert listed["recordings"][0]["predicted"] == "tired" and "not_cry" in listed["labels"]
    assert c.get(f"/api/monitor/recordings/{ep['id']}/audio.wav").headers["content-type"] == "audio/wav"
    body = {"episode_label": "hungry", "segments": [{"start": 2, "end": 5.5, "label": "hungry"}], "note": "fed"}
    assert c.put(f"/api/monitor/recordings/{ep['id']}/labels", json=body).status_code == 200
    assert c.put(f"/api/monitor/recordings/{ep['id']}/labels",
                 json={"segments": [{"start": 0, "end": 60, "label": "tired"}]}).status_code == 422
    assert c.put(f"/api/monitor/recordings/{ep['id']}/labels", json={"episode_label": "sleepy"}).status_code == 422
    got = c.get(f"/api/monitor/recordings/{ep['id']}").json()
    assert got["labels"]["episode_label"] == "hungry" and got["labels"]["annotator"] == "parent"
    assert got["episode_start_offset"] == 2.0 and got["trace"][0][0] == 3.0
    history = (tmp_path / ep["id"] / "labels_history.jsonl").read_text().splitlines()
    assert len(history) == 1
    assert c.get("/api/monitor/recordings").json()["recordings"][0]["labeled_seconds"] == 3.5
    assert c.delete(f"/api/monitor/recordings/{ep['id']}").status_code == 200
    assert c.get(f"/api/monitor/recordings/{ep['id']}").status_code == 404
