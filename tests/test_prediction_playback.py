"""Synthetic audio fixtures only; verify local validation-only playback."""

import hashlib
import json
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient
from app import prediction_examples as module


@pytest.fixture
def playback(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    audio = raw / "fixture.wav"
    sf.write(audio, np.zeros(1600), 16000)
    examples = tmp_path / "examples"
    examples.mkdir()
    (examples / "examples.json").write_text(
        json.dumps(
            {
                "examples": [{"case": "one", "source_index": 0, "true_label": "hungry"}],
                "calibration": "fixture",
                "selection": "fixture",
            }
        )
    )
    (examples / "local_audio_index.json").write_text(
        json.dumps(
            [
                {"case": "one", "sample_id": "validation", "audio_path": str(audio)},
                {"case": "test", "sample_id": "test", "audio_path": str(audio)},
            ]
        )
    )
    manifest = tmp_path / "manifest.parquet"
    pd.DataFrame(
        [
            {
                "sample_id": "validation",
                "partition": "validation",
                "audio_path": str(audio),
                "sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
            },
            {
                "sample_id": "test",
                "partition": "test",
                "audio_path": str(audio),
                "sha256": "unused",
            },
        ]
    ).to_parquet(manifest)
    monkeypatch.setattr(module, "EXAMPLES", examples)
    monkeypatch.setattr(module, "MANIFEST", manifest)
    monkeypatch.setattr(module, "DATA_ROOT", raw)
    module.catalog.cache_clear()
    app = FastAPI()
    app.include_router(module.router)
    with TestClient(app) as client:
        yield client, audio
    module.catalog.cache_clear()


def test_local_playback_and_ranges(playback):
    client, audio = playback
    data = client.get("/api/research/examples").json()
    assert "source_index" not in data["examples"][0]
    result = client.get("/api/research/examples/one/audio")
    assert result.status_code == 200 and result.content == audio.read_bytes()
    assert result.headers["cache-control"] == "no-store"
    ranged = client.get("/api/research/examples/one/audio", headers={"Range": "bytes=0-43"})
    assert ranged.status_code == 206 and len(ranged.content) == 44
    assert client.get("/api/research/examples/test/audio").status_code == 404
    assert client.get("/api/research/examples/unknown/audio").status_code == 404


def test_reject_remote_origin_and_changed_source(playback):
    client, audio = playback
    assert (
        client.get(
            "/api/research/examples", headers={"Origin": "https://external.example"}
        ).status_code
        == 403
    )
    client.get("/api/research/examples")
    audio.write_bytes(b"changed")
    assert client.get("/api/research/examples/one/audio").status_code == 409
