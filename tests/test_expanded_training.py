"""Synthetic technical fixtures; not performance or annotation evidence."""

import numpy as np
import pandas as pd
import pytest
import torch
from infant_cry.adaptation.sampling import HierarchicalSampler, masked_task_loss
from infant_cry.adaptation.multitask_train import eligible_tasks
from infant_cry.settings import ExperimentConfig


def test_hierarchical_sampler_limits_large_infants():
    frame = pd.DataFrame(
        [
            {
                "dataset_name": "fixture",
                "infant_id": "a" if i < 100 else "b",
                "recording_id": str(i),
                "partition": "train",
            }
            for i in range(101)
        ]
    )
    draws = list(HierarchicalSampler(frame, 2000, 42))
    b = sum(i == 100 for i in draws)
    assert 800 < b < 1200
    assert draws == list(HierarchicalSampler(frame, 2000, 42))
    frame.loc[0, "partition"] = "validation"
    with pytest.raises(ValueError):
        HierarchicalSampler(frame, 10)


def test_task_mask_normalization_and_absent_gradients():
    a = torch.randn(3, 3, requires_grad=True)
    b = torch.randn(3, 5, requires_grad=True)
    loss, parts = masked_task_loss(
        {"a": a, "b": b}, {"a": torch.tensor([1, 2, -100]), "b": torch.full((3,), -100)}
    )
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(a[:2], torch.tensor([1, 2])))
    loss.backward()
    assert b.grad is None and set(parts) == {"a"}


def test_context_schema_and_checkpointing():
    cfg = ExperimentConfig()
    cfg.data.task = "context_cry_classification"
    cfg.training.sampling = "hierarchical"
    cfg.model.gradient_checkpointing = True
    assert ExperimentConfig.model_validate(cfg.model_dump()).model.gradient_checkpointing


def test_ineligible_tasks_are_not_used(monkeypatch, tmp_path):
    import json
    import infant_cry.adaptation.multitask_train as module

    folder = tmp_path / "artifacts/expanded/eligibility"
    folder.mkdir(parents=True)
    (folder / "decisions.json").write_text(
        json.dumps({"enes_baby_cries": {"eligible": False, "blocker": "fixture"}})
    )
    monkeypatch.setattr(module, "ROOT", tmp_path)
    tasks, blocked = eligible_tasks(
        {
            "tasks": {
                "context": {"enabled": True, "gate": "enes_baby_cries"},
                "reason": {"enabled": True},
            }
        }
    )
    assert set(tasks) == {"reason"} and "context" in blocked


def test_research_registry_empty_entries():
    from infant_cry.inference.research_registry import ResearchRegistry

    registry = ResearchRegistry()
    entries = {r["id"]: r for r in registry.list()}
    assert entries["enes_context"]["ready"] is False
    assert entries["dbl_vocalization"]["ready"] is False
    with pytest.raises(FileNotFoundError):
        registry.predict("enes_context", np.zeros(16000), 16000)
    with pytest.raises(KeyError):
        registry.predict("not-a-model", np.zeros(16000), 16000)


def test_research_api_missing_model_and_invalid_audio():
    import io
    import soundfile as sf
    from fastapi.testclient import TestClient
    from app.main import create_app
    from infant_cry.inference.engine import InferenceConfig

    data = io.BytesIO()
    sf.write(data, np.zeros(16000), 16000, format="WAV")
    with TestClient(create_app(InferenceConfig())) as client:
        response = client.get("/api/research/models")
        assert response.status_code == 200
        assert response.json()["default_model_unchanged"]
        assert (
            client.post(
                "/api/research/predict?model_id=enes_context", content=data.getvalue()
            ).status_code
            == 503
        )
        assert (
            client.post(
                "/api/research/predict?model_id=original_reason", content=b"not audio"
            ).status_code
            == 400
        )
        assert (
            client.get(
                "/api/research/models", headers={"Origin": "https://external.example"}
            ).status_code
            == 403
        )
