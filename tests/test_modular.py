"""Synthetic technical fixtures only; real experiment metrics live in artifacts."""

import io
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient as StarletteTestClient
from infant_cry.settings import ExperimentConfig, load_config
from infant_cry.data.manifest import validate_manifest
from infant_cry.splits.registry import create_strategy, SPLIT_STRATEGIES
from infant_cry.splits.validation import validate_fold
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.models.transfer import ASTClassifier, create_model
from infant_cry.training.checkpointing import save_model, load_model
from infant_cry.inference.engine import InferenceConfig, InferenceEngine
from infant_cry.inference.streaming import RollingAudioBuffer
from infant_cry.inference.smoothing import PredictionSmoother
from app.main import create_app


# The restricted execution environment cannot reliably wake an asyncio loop from
# another thread. A periodic test-only timer keeps in-process ASGI tests responsive.
# This does not open a socket, alter application behavior, or mock predictions.
class TestClient(StarletteTestClient):
    __test__ = False

    def __init__(self, app):
        import asyncio

        def loop_factory():
            loop = asyncio.new_event_loop()

            def tick():
                loop.call_later(0.01, tick)

            tick()
            return loop

        super().__init__(app, backend_options={"loop_factory": loop_factory})


torch.set_num_threads(2)


def manifest():
    rows = []
    for ds in ["a", "b", "c"]:
        for i in range(60):
            rows.append(
                dict(
                    sample_id=f"{ds}{i}",
                    audio_path="fixture.wav",
                    dataset_name=ds,
                    original_label=str(i % 2),
                    normalized_label=["hungry", "tired"][i % 2],
                    infant_id=f"{ds}:infant{i // 2}",
                    recording_id=f"{ds}:recording{i}",
                    duplicate_group_id=f"{ds}:pcm{i}",
                    duration_seconds=1.0,
                    sample_rate=16000,
                    task_type="cry_reason_classification",
                    official_split=["train", "validation", "test"][i // 20],
                    sha256=f"{ds}{i}",
                    recording_condition=None,
                )
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("name", list(SPLIT_STRATEGIES))
def test_every_strategy(name):
    cfg = ExperimentConfig().split.model_dump()
    cfg.update(strategy=name, n_splits=3, val_datasets=["b"], test_datasets=["c"])
    folds = create_strategy(name).split(manifest(), cfg)
    assert folds
    for fold in folds:
        report = validate_fold(fold, ["hungry", "tired"], cfg)
        assert report["partitions"]["train"]["recordings"] > 0
        if name == "leave_one_dataset_out":
            assert not set(fold.partitions["test"].dataset_name) & set(
                fold.partitions["train"].dataset_name
            )


def test_missing_infants_policies():
    df = manifest()
    df["infant_id"] = None
    c = ExperimentConfig().split.model_dump()
    for policy in ["exclude", "error"]:
        with pytest.raises(ValueError):
            create_strategy("infant_group").split(df, dict(c, missing_group_policy=policy))
    fold = create_strategy("infant_group").split(
        df, dict(c, missing_group_policy="recording_group_fallback")
    )[0]
    assert "NOT fully infant-independent" in fold.risks[0]


def test_holdout_removes_cross_corpus_duplicates():
    df = manifest()
    df.loc[df.sample_id == "a0", "duplicate_group_id"] = "b:pcm0"
    c = ExperimentConfig().split.model_dump()
    c.update(train_datasets=["a"], val_datasets=["b"], test_datasets=["c"])
    fold = create_strategy("dataset_holdout").split(df, c)[0]
    assert "a0" in set(fold.excluded.sample_id)
    validate_fold(fold, ["hungry", "tired"], c)


def test_official_duplicate_leakage_fails():
    df = manifest()
    df.loc[df.sample_id == "a20", "duplicate_group_id"] = "a:pcm0"
    c = ExperimentConfig().split.model_dump()
    fold = create_strategy("official").split(df, c)[0]
    with pytest.raises(ValueError, match="leakage"):
        validate_fold(fold, ["hungry", "tired"], c)


def test_critical_class_and_manifest_errors():
    df = manifest()
    df.loc[1, "sample_id"] = df.loc[0, "sample_id"]
    with pytest.raises(ValueError):
        validate_manifest(df)
    c = ExperimentConfig().split.model_dump()
    fold = create_strategy("official").split(manifest(), c)[0]
    fold.partitions["train"] = fold.partitions["train"].query('normalized_label == "hungry"')
    with pytest.raises(ValueError, match="missing classes"):
        validate_fold(fold, ["hungry", "tired"], c)


def test_invalid_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("{}")
    with pytest.raises(ValueError):
        load_config(p, ["model.nonexistent=3"])
    with pytest.raises(ValueError):
        load_config(p, ["training.epochs=-1"])
    with pytest.raises(ValueError):
        load_config(p, ["split.train_ratio=.1"])


def test_audio_parity_and_silence():
    cfg = ExperimentConfig().audio.model_dump()
    cfg["normalize"] = True
    cfg["train_crop"] = "center"
    p = AudioProcessor(cfg, "mfcc_mlp")
    y = np.zeros(44100, dtype="float32")
    a = p.waveform(y, 44100, True, np.random.default_rng(42))
    b = p.waveform(y, 44100)
    assert np.array_equal(a, b) and not a.any()
    np.testing.assert_array_equal(p.tensor(a), p.tensor(b))
    bio = io.BytesIO()
    sf.write(bio, y, 44100, format="WAV")
    decoded, sr = p.decode_bytes(bio.getvalue())
    assert sr == 44100 and len(decoded) == 44100
    with pytest.raises(ValueError):
        p.decode_bytes(b"bad")
    with pytest.raises(ValueError):
        p.waveform(np.array([np.nan]), 16000)


def tiny_ast(mode="frozen_backbone"):
    from transformers import ASTConfig, ASTModel, ASTFeatureExtractor

    cfg = ExperimentConfig().model.model_dump()
    cfg["transfer_learning"]["mode"] = mode
    cfg["transfer_learning"]["unfreeze_last_n_blocks"] = 1
    backbone = ASTModel(
        ASTConfig(
            hidden_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=48,
            max_length=64,
            num_mel_bins=32,
        )
    )
    extractor = ASTFeatureExtractor(max_length=64, num_mel_bins=32)
    return ASTClassifier(cfg, 2, backbone, extractor), cfg


@pytest.mark.parametrize("mode", ["frozen_backbone", "partial_finetune", "full_finetune"])
def test_ast_shapes_freezing(mode):
    model, cfg = tiny_ast(mode)
    x = model.extractor(np.zeros(16000, dtype="float32"), sampling_rate=16000, return_tensors="pt")[
        "input_values"
    ]
    assert x.shape == (1, 64, 32)
    model.train()
    out = model(x)
    assert out.shape == (1, 2)
    out.sum().backward()
    if mode == "frozen_backbone":
        assert not any(p.grad is not None for p in model.backbone.parameters())
    if mode == "partial_finetune":
        assert not any(p.requires_grad for p in model.backbone.encoder.layer[0].parameters())
        assert all(p.requires_grad for p in model.backbone.encoder.layer[-1].parameters())
    assert any(p.grad is not None for p in model.head.parameters())


def test_ast_save_load_no_remote(tmp_path):
    model, m = tiny_ast()
    cfg = ExperimentConfig().model_dump()
    cfg["model"] = m
    save_model(model, tmp_path, cfg, ["hungry", "tired"])
    restored, meta = load_model(tmp_path)
    model.eval()
    x = torch.zeros(1, 64, 32)
    with torch.inference_mode():
        torch.testing.assert_close(model(x), restored(x))


@pytest.fixture
def checkpoint(tmp_path):
    cfg = ExperimentConfig().model_dump()
    cfg["model"]["architecture"] = "mfcc_mlp"
    cfg["data"]["labels"] = ["hungry", "tired"]
    model = create_model(cfg["model"], 2, cfg["audio"])
    save_model(model, tmp_path / "model", cfg, ["hungry", "tired"])
    return str(tmp_path / "model")


def test_inference_and_smoothing(checkpoint):
    cfg = InferenceConfig(reason_checkpoint=checkpoint, reason_confidence_threshold=0)
    engine = InferenceEngine(cfg)
    result = engine.predict(np.zeros(16000, dtype="float32"), 16000)
    assert result["cry_detected"] is None and result["mode"] == "reason_only"
    assert not result["is_medical_diagnosis"]
    smoother = PredictionSmoother(cfg)
    assert smoother.apply(result)["uncertain"]
    assert not smoother.apply(result)["uncertain"]
    smoother.apply(dict(result, cry_detected=False, probabilities={}))
    assert smoother.ema is None


def test_api_and_upload(checkpoint):
    cfg = InferenceConfig(reason_checkpoint=checkpoint)
    with TestClient(create_app(cfg)) as client:
        assert client.get("/health").json()["model_ready"]
        assert client.get("/").status_code == 200
        assert client.get("/static/audio-worklet.js").status_code == 200
        assert client.get("/api/models").json()["models"]["reason"]["labels"] == ["hungry", "tired"]
        assert client.post("/api/predict", content=b"bad").status_code == 400
        assert (
            client.post("/api/predict", content=b"x" * (cfg.max_upload_bytes + 1)).status_code
            == 413
        )
        f = io.BytesIO()
        sf.write(f, np.zeros(16000), 16000, format="WAV")
        response = client.post(
            "/api/predict", content=f.getvalue(), headers={"Content-Type": "audio/wav"}
        )
        assert response.status_code == 200 and response.json()["probabilities"]
        assert (
            client.post(
                "/api/predict", content=f.getvalue(), headers={"Origin": "https://untrusted.test"}
            ).status_code
            == 403
        )


def test_missing_model_state():
    with TestClient(create_app(InferenceConfig())) as client:
        assert not client.get("/health").json()["model_ready"]
        assert client.post("/api/predict", content=b"anything").status_code == 503


def test_multiple_streams_independent_and_cleanup(checkpoint):
    cfg = InferenceConfig(reason_checkpoint=checkpoint, window_seconds=1, hop_seconds=1)
    app = create_app(cfg)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/audio") as a, client.websocket_connect("/ws/audio") as b:
            init = {"type": "init", "format": "float32le", "sample_rate": 16000, "channels": 1}
            a.send_json(init)
            b.send_json(init)
            assert a.receive_json()["type"] == "ready"
            b.receive_json()
            a.send_bytes(np.zeros(16000, dtype="<f4").tobytes())
            assert a.receive_json()["type"] == "prediction"
            b.send_bytes(np.zeros(8000, dtype="<f4").tobytes())
            msg = b.receive_json()
            assert msg["type"] == "collecting" and msg["received_samples"] == 8000
        assert app.state.clients == 0


def test_stream_invalid_and_missing_model():
    with TestClient(create_app(InferenceConfig(window_seconds=1, hop_seconds=1))) as client:
        with client.websocket_connect("/ws/audio") as ws:
            ws.send_json(
                {"type": "init", "format": "float32le", "sample_rate": 16000, "channels": 1}
            )
            ws.receive_json()
            ws.send_bytes(np.zeros(16000, dtype="<f4").tobytes())
            assert ws.receive_json()["type"] == "model_unavailable"
        with client.websocket_connect("/ws/audio") as ws:
            ws.send_json({"type": "init", "format": "webm", "sample_rate": 16000, "channels": 1})
            assert ws.receive_json()["type"] == "error"


def test_buffer_limit():
    b = RollingAudioBuffer(16000, 5, 1)
    for i in range(30):
        b.append(np.zeros(16000, dtype="<f4").tobytes())
    assert len(b.samples) == 80000
    with pytest.raises(ValueError):
        b.append(b"bad")
    with pytest.raises(ValueError):
        b.append(np.array([np.nan], dtype="<f4").tobytes())
    b.clear()
    assert not len(b.samples)


def test_lora_backward_and_checkpoint(tmp_path):
    pytest.importorskip("peft")
    model, model_cfg = tiny_ast("lora")
    x = torch.randn(2, 64, 32)
    model.train()
    model(x).sum().backward()
    trainable = [name for name, p in model.backbone.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)
    assert any(p.grad is not None for p in model.backbone.parameters() if p.requires_grad)
    model.eval()
    expected = model(x).detach()
    cfg = ExperimentConfig().model_dump()
    cfg["model"] = model_cfg
    save_model(model, tmp_path, cfg, ["hungry", "tired"], temperature=2.0, calibrated=True)
    restored, meta = load_model(tmp_path)
    torch.testing.assert_close(restored(x), expected)
    assert meta["temperature"] == 2.0


def test_inference_applies_temperature_and_abstention(checkpoint):
    import json
    from pathlib import Path
    from scipy.special import softmax

    metadata = Path(checkpoint) / "metadata.json"
    data = json.loads(metadata.read_text())
    data.update(temperature=3.0, calibrated=True)
    metadata.write_text(json.dumps(data))
    engine = InferenceEngine(
        InferenceConfig(reason_checkpoint=checkpoint, reason_confidence_threshold=1.0)
    )
    result = engine.predict(np.zeros(16000, dtype="float32"), 16000)
    expected = softmax(np.array(result["debug"]["raw_logits"]) / 3.0)
    np.testing.assert_allclose(list(result["probabilities"].values()), expected, rtol=1e-5)
    assert result["calibrated"] and result["predicted_reason"] == "unknown"
