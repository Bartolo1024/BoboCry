"""Synthetic technical fixtures only; no research results are estimated here."""

import json
import sqlite3
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from infant_cry.common import checksum
from infant_cry.research.features import FrozenEncoder, cached_features, fingerprint
from infant_cry.research.explorer import ReviewStore, Explorer
from infant_cry.inference.engine import InferenceConfig
from app.main import create_app
from app.explorer import catalog


def test_cache_reuses_bytes_and_rejects_changed_source(tmp_path):
    p = tmp_path / "fixture.wav"
    sf.write(p, np.sin(np.arange(16000) * 0.05) * 0.1, 16000)
    rows = pd.DataFrame([{"audio_path": str(p), "sha256": checksum(p)}])
    encoder = FrozenEncoder("mfcc")
    x, first = cached_features(rows, encoder, tmp_path / "cache")
    y, second = cached_features(rows, encoder, tmp_path / "cache")
    assert first["cache_hits"] == 0 and second["cache_hits"] == 1
    np.testing.assert_array_equal(x, y)
    assert encoder.key != FrozenEncoder("mfcc", seconds=3).key
    assert fingerprint({"revision": "a"}) != fingerprint({"revision": "b"})
    sf.write(p, np.zeros(16000), 16000)
    with pytest.raises(ValueError, match="Source file changed"):
        cached_features(rows, encoder, tmp_path / "cache")


def test_review_append_only_optimistic_version(tmp_path):
    store = ReviewStore(tmp_path / "reviews.sqlite")
    first = store.append("fixture", "ambiguous", "Synthetic test", 0)
    with pytest.raises(ValueError, match="changed"):
        store.append("fixture", "reviewed", "stale", 0)
    second = store.append(
        "fixture", "needs_independent_verification", "Follow-up", first["revision"]
    )
    assert len(store.history("fixture")) == 2
    assert store.latest()["fixture"] == second
    assert len(list((tmp_path / "reviews_revisions").glob("*.json"))) == 2
    with store.connect() as db, pytest.raises(sqlite3.IntegrityError, match="immutable"):
        db.execute("DELETE FROM events")
    with pytest.raises(ValueError, match="Unknown"):
        store.append("fixture", "hungry", "Do not relabel", second["revision"])


@pytest.fixture
def explorer_client(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    p = raw / "fixture.wav"
    sf.write(p, np.sin(np.arange(16000) * 0.05) * 0.1, 16000)
    original = checksum(p)
    rows = pd.DataFrame(
        [
            {
                "sample_id": "synthetic",
                "audio_path": str(p),
                "task_type": "cry_reason_classification",
                "dataset_name": "fixture",
                "original_label": "synthetic",
                "normalized_label": "unknown",
                "duration_seconds": 1.0,
                "duplicate_group_id": "fixture",
                "recording_id": "fixture",
                "infant_id": None,
            }
        ]
    )
    path = tmp_path / "manifest.parquet"
    rows.to_parquet(path)
    monkeypatch.setenv("CRY_RESEARCH_MANIFEST", str(path))
    monkeypatch.setenv("CRY_DATA_ROOT", str(raw))
    monkeypatch.setenv("CRY_REVIEW_DB", str(tmp_path / "review.sqlite"))
    catalog.cache_clear()
    with TestClient(create_app(InferenceConfig())) as client:
        yield client
    assert checksum(p) == original
    catalog.cache_clear()


def test_explorer_filter_audio_visualization_review(explorer_client):
    c = explorer_client
    assert c.get("/api/explorer/samples").json()["total"] == 1
    assert c.get("/api/explorer/samples?label=hungry").json()["total"] == 0
    assert c.get("/api/explorer/samples?limit=101").status_code == 422
    assert c.get("/api/explorer/audio/synthetic").status_code == 200
    viz = c.get("/api/explorer/visualization/synthetic").json()
    assert len(viz["waveform"]) == 800 and viz["sample_rate"] == 16000
    assert np.isfinite(viz["spectrogram"]).all()
    review = {"status": "ambiguous", "notes": "Fixture", "expected_revision": 0}
    assert c.post("/api/explorer/review/synthetic", json=review).status_code == 200
    assert c.post("/api/explorer/review/synthetic", json=review).status_code == 409
    assert c.get("/api/explorer/sample/synthetic").json()["review_history"][0]["notes"] == "Fixture"
    assert c.get("/api/explorer/samples?status=ambiguous").json()["total"] == 1
    assert c.get("/api/explorer/sample/missing").status_code == 404
    assert (
        c.get("/api/explorer/samples", headers={"Origin": "https://evil.example"}).status_code
        == 403
    )
    assert c.get("/api/explorer/samples", headers={"Host": "evil.example"}).status_code == 403


def test_path_escape_rejected(tmp_path):
    p = tmp_path / "outside.wav"
    sf.write(p, np.zeros(160), 16000)
    frame = pd.DataFrame(
        [
            {
                "sample_id": "x",
                "audio_path": str(p),
                "task_type": "cry_detection",
                "recording_id": "x",
                "duplicate_group_id": "x",
            }
        ]
    )
    m = tmp_path / "m.parquet"
    frame.to_parquet(m)
    explorer = Explorer(m, tmp_path / "reviews.sqlite", tmp_path / "raw")
    with pytest.raises(ValueError, match="outside"):
        explorer.audio_path("x")


def test_research_preprocessor_train_only():
    from scripts.benchmark_frozen_features import preprocessing

    train = np.array([[0.0, 2.0], [2.0, 4.0], [4.0, 6.0]])
    _, validation, scaler, _ = preprocessing(train, np.array([[1000.0, 2000.0]]))
    np.testing.assert_array_equal(scaler.mean_, [2.0, 4.0])
    assert validation.min() > 100


def test_actual_audit_invariants_if_available():
    from infant_cry.common import ROOT

    path = ROOT / "artifacts/data_centric/v1/provenance/summary.json"
    if not path.exists():
        pytest.skip("Local audit artifacts unavailable")
    report = json.loads(path.read_text())
    assert report["groups"] == report["all_native_pcm_identical"] == 345
    assert report["corrections_applied"] == 0
    frame = pd.read_parquet(ROOT / "artifacts/data_centric/v1/features/metadata.parquet")
    assert set(frame.partition) == {"train", "validation"}
    a = frame[frame.partition == "train"]
    b = frame[frame.partition == "validation"]
    for key in ["sample_id", "recording_id", "duplicate_group_id"]:
        assert not set(a[key]) & set(b[key])


def test_wav2vec_adapter_local_tiny_checkpoint(tmp_path):
    from transformers import Wav2Vec2Config, Wav2Vec2Model, Wav2Vec2FeatureExtractor

    config = Wav2Vec2Config(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8, 8, 8),
        conv_stride=(5, 2, 2),
        conv_kernel=(10, 3, 3),
        num_conv_pos_embedding_groups=2,
    )
    checkpoint = tmp_path / "model"
    Wav2Vec2Model(config).save_pretrained(checkpoint)
    Wav2Vec2FeatureExtractor(sampling_rate=16000).save_pretrained(checkpoint)
    encoder = FrozenEncoder("wav2vec2", checkpoint, seconds=0.1)
    p = tmp_path / "fixture.wav"
    sf.write(p, np.zeros(1600), 16000)
    result = encoder.encode(p)
    assert result.shape == (16,) and np.isfinite(result).all()
    assert not encoder.model.training and not any(
        p.requires_grad for p in encoder.model.parameters()
    )
    np.testing.assert_array_equal(result, encoder.encode(p))


def test_explorer_hides_test_equivalents(tmp_path):
    rows = pd.DataFrame(
        [
            {
                "sample_id": "held",
                "audio_path": "held.wav",
                "task_type": "cry_detection",
                "recording_id": "r",
                "duplicate_group_id": "h",
            },
            {
                "sample_id": "copy",
                "audio_path": "copy.wav",
                "task_type": "cry_detection",
                "recording_id": "other",
                "duplicate_group_id": "h",
            },
            {
                "sample_id": "variant",
                "audio_path": "variant.wav",
                "task_type": "cry_detection",
                "recording_id": "r",
                "duplicate_group_id": "other",
            },
            {
                "sample_id": "allowed",
                "audio_path": "allowed.wav",
                "task_type": "cry_detection",
                "recording_id": "a",
                "duplicate_group_id": "a",
            },
        ]
    )
    m = tmp_path / "manifest.parquet"
    rows.to_parquet(m)
    pinned = rows.iloc[:1].copy()
    pinned["partition"] = "test"
    p = tmp_path / "pinned.parquet"
    pinned.to_parquet(p)
    explorer = Explorer(m, tmp_path / "reviews.sqlite", tmp_path, p)
    assert list(explorer.frame.index) == ["allowed"]
