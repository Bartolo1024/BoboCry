"""Synthetic signals below test software only; never research accuracy or infant data."""

import argparse
from pathlib import Path
import zipfile
import numpy as np
import pytest
import soundfile as sf
from infant_cry.common import write_jsonl, jsonl
from infant_cry.datasets.acquire import safe_extract
from infant_cry.datasets.validate import labels, validate
from infant_cry.datasets.splits import prepare
from infant_cry.preprocessing.audio import load_audio, windows, quality
from infant_cry.features.acoustic import extract
from infant_cry.training.baseline import fit, probabilities
from infant_cry.augmentation.audio import augment
from infant_cry import pipeline
from infant_cry.common import config


def test_resampling_and_silence(tmp_path):
    p = tmp_path / "silence.wav"
    sf.write(p, np.zeros((4410, 2)), 44100)
    y, sr = load_audio(p)
    assert sr == 16000 and len(y) == 1600 and np.all(y == 0)
    assert quality(y)["near_silent_fraction"] == 1
    assert np.isfinite(extract(y)).all()


def test_window_tail():
    segments = list(windows(np.ones(17000), 16000, 1, 1))
    assert [(s, n) for s, n, _ in segments] == [(0, 16000), (16000, 1000)]
    assert not segments[-1][2][1000:].any()


@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:/escape", "..\\escape"])
def test_archive_traversal(tmp_path, name):
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(name, b"x")
    with pytest.raises(ValueError):
        safe_extract(z, tmp_path / "out")
    assert not (tmp_path / "escape").exists()


def test_archive_symlink(tmp_path):
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as f:
        item = zipfile.ZipInfo("link")
        item.external_attr = 0o120777 << 16
        f.writestr(item, "../x")
    with pytest.raises(ValueError):
        safe_extract(z, tmp_path / "out")


def row(i, **kwargs):
    return dict(
        id=str(i),
        sha256=f"hash{i}",
        pcm_sha256=f"pcm{i}",
        dataset="test",
        valid=True,
        subject_group=f"baby{i}",
        official_split=None,
        **kwargs,
    )


def test_duplicate_components():
    rows = [row(i) for i in range(4)]
    rows[1]["sha256"] = rows[0]["sha256"]
    rows[2]["subject_group"] = rows[1]["subject_group"]
    out = prepare(rows)
    assert len({r["group"] for r in out[:3]}) == 1
    assert len({r["split"] for r in out[:3]}) == 1


def test_official_conflict_rejected():
    rows = [row(0), row(1)]
    rows[0].update(sha256="same", official_split="train")
    rows[1].update(sha256="same", official_split="test")
    with pytest.raises(ValueError, match="official"):
        prepare(rows)


def test_unknown_subjects_conservative():
    rows = [row(i) for i in range(3)]
    for r in rows:
        r["subject_group"] = None
    assert len({r["group"] for r in prepare(rows)}) == 1


def test_label_semantics():
    p = Path("raw/00000000-0000-0000-0000-000000000001-123-1.0-m-04-ch.wav")
    result = labels("donateacry", p, config("labels"))
    assert result["reason"] == "temperature_discomfort"
    assert result["subject_group"].startswith("app:")
    assert labels("kaggle_baby_cry", Path("hungry/x.wav"), config("labels"))["detection"] is None
    assert labels("chillanto", Path("asphyxia/x.wav"), config("labels"))["reason"] == "unknown"


def test_training_only_augmentation():
    with pytest.raises(ValueError):
        augment(np.zeros(50), np.random.default_rng(42), "test")


def test_safe_model_export_matches_sklearn(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 5))
    y = np.array(["cry", "non_cry"] * 15)
    path = tmp_path / "model.npz"
    model = fit(X, y, path, "detection", "test")
    cls, p = probabilities(path, X)
    assert cls.tolist() == model.classes_.tolist()
    np.testing.assert_allclose(p, model.predict_proba(X), atol=1e-8)


def test_end_to_end_synthetic(tmp_path):
    raw = tmp_path / "raw" / "fixture"
    raw.mkdir(parents=True)
    overlay = []
    for i in range(18):
        sr = 16000
        t = np.arange(sr // 2) / sr
        rng = np.random.default_rng(i)
        y = 0.2 * np.sin(2 * np.pi * (200 + 10 * i) * t) if i % 2 else rng.normal(0, 0.01, len(t))
        sf.write(raw / f"{i}.wav", y, sr)
        overlay.append(
            {
                "path": f"fixture/{i}.wav",
                "detection": "cry" if i % 2 else "non_cry",
                "original_label": "synthetic_test_only",
                "subject_group": f"fixture-{i}",
                "official_split": ["train", "validation", "test"][i // 6],
                "evidence": "Synthetic software test fixture; not infant audio",
            }
        )
    overlay_path = tmp_path / "overlay.jsonl"
    write_jsonl(overlay_path, overlay)
    manifest = tmp_path / "audio.jsonl"
    summary = validate(raw.parent, manifest, overlay_path)
    assert summary["valid_audio"] == 18
    splitfile = tmp_path / "splits.jsonl"
    pipeline.splits(argparse.Namespace(manifest=manifest, output=splitfile))
    processed = tmp_path / "processed"
    pipeline.preprocess(argparse.Namespace(manifest=manifest, output=processed))
    features = tmp_path / "features.npz"
    pipeline.features(
        argparse.Namespace(manifest=processed / "manifest.jsonl", output=features, kind="acoustic")
    )
    model = tmp_path / "model.npz"
    args = argparse.Namespace(features=features, splits=splitfile, task="detection", output=model)
    pipeline.train(args)
    args.model = model
    args.partition = "test"
    args.output = tmp_path / "evaluation.json"
    pipeline.evaluate(args)
    pipeline.predict(
        argparse.Namespace(audio=raw / "0.wav", model=model, output=tmp_path / "prediction.json")
    )
    assert args.output.exists() and (tmp_path / "prediction.json").exists()
    # Tampered group assignment must be rejected.
    rows = jsonl(splitfile)
    rows[0]["group"] = rows[-1]["group"]
    write_jsonl(splitfile, rows)
    with pytest.raises(ValueError, match="Leakage"):
        pipeline.evaluate(args)


def test_corrupt_audio_reported(tmp_path):
    p = tmp_path / "raw" / "example"
    p.mkdir(parents=True)
    (p / "bad.wav").write_bytes(b"not wave data")
    result = validate(p.parent, tmp_path / "m.jsonl")
    assert result["valid_audio"] == 0 and len(result["errors"]) == 1


def test_http_resume_with_validator(tmp_path, monkeypatch):
    import io
    from infant_cry.datasets.acquire import download
    from infant_cry.common import write_json

    target = tmp_path / "download.bin"
    target.with_suffix(".bin.part").write_bytes(b"abc")
    write_json(target.with_suffix(".bin.http.json"), {"validator": '"v1"'})
    seen = {}

    class Response(io.BytesIO):
        status = 206
        headers = {"Content-Length": "3", "Content-Range": "bytes 3-5/6", "ETag": '"v1"'}

    def urlopen(request, timeout):
        seen.update(dict(request.header_items()))
        return Response(b"def")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    download("https://example.test/data", target, attempts=1)
    assert target.read_bytes() == b"abcdef"
    assert seen["Range"] == "bytes=3-" and seen["If-range"] == '"v1"'


def test_http_ignored_range_restarts(tmp_path, monkeypatch):
    import io
    from infant_cry.datasets.acquire import download
    from infant_cry.common import write_json

    target = tmp_path / "file.bin"
    target.with_suffix(".bin.part").write_bytes(b"old")
    write_json(target.with_suffix(".bin.http.json"), {"validator": "old"})

    class Response(io.BytesIO):
        status = 200
        headers = {"Content-Length": "3", "ETag": "new"}

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Response(b"new"))
    download("https://example.test/file", target, attempts=1)
    assert target.read_bytes() == b"new"


def test_http_incomplete_never_published(tmp_path, monkeypatch):
    import io
    from infant_cry.datasets.acquire import download

    target = tmp_path / "file.bin"

    class Response(io.BytesIO):
        status = 200
        headers = {"Content-Length": "10"}

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Response(b"bad"))
    with pytest.raises(OSError):
        download("https://example.test/file", target, attempts=1)
    assert not target.exists()


def test_download_idempotent_checksum(tmp_path, monkeypatch):
    import hashlib
    from infant_cry.datasets.acquire import download

    target = tmp_path / "file.bin"
    target.write_bytes(b"complete")

    def forbidden(*a, **k):
        raise AssertionError("No network needed")

    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    download("https://example.test/file", target, hashlib.sha256(b"complete").hexdigest())


def test_acquisition_dns_failure_and_manual(monkeypatch, tmp_path):
    import socket
    from infant_cry.datasets.acquire import attempt

    def no_dns(*a, **k):
        raise socket.gaierror("offline")

    monkeypatch.setattr("socket.getaddrinfo", no_dns)
    state, msg = attempt(
        "test",
        {"path": str(tmp_path), "provider": "hf", "source": "https://huggingface.co/example"},
    )
    assert state == "failed" and "DNS" in msg
    state, _ = attempt("test", {"path": str(tmp_path), "provider": "manual"})
    assert state == "manual_access_required"


def test_common_preserves_huggingface_login_location(monkeypatch, tmp_path):
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    env.pop("HF_HOME", None)
    env.pop("HF_TOKEN_PATH", None)
    env.pop("HF_HUB_CACHE", None)
    env["XDG_CACHE_HOME"] = str(tmp_path)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os; import infant_cry.common; "
            "from huggingface_hub import constants; "
            "from pathlib import Path; "
            'assert "HF_HOME" not in os.environ; '
            'assert Path(constants.HF_TOKEN_PATH) == Path(os.environ["XDG_CACHE_HOME"]) / "huggingface/token"',
        ],
        env=env,
        check=True,
        capture_output=True,
    )
