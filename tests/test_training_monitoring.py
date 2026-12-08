"""Synthetic technical monitoring tests; no research results."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from infant_cry.settings import Training
from infant_cry.training.monitoring import (
    diagnostic_subset,
    prediction_examples,
    DevelopmentMonitor,
)
from infant_cry.training.tracking import MetricTracker


def fixture_frame():
    return pd.DataFrame(
        [
            {
                "sample_id": str(i),
                "normalized_label": "a" if i < 8 else "b",
                "infant_id": str(i % 3),
                "recording_id": str(i),
                "partition": "validation",
            }
            for i in range(12)
        ]
    )


def test_probe_fixed_balanced_and_no_test_data():
    frame = fixture_frame()
    probe = diagnostic_subset(frame, 6, 42)
    assert probe.normalized_label.value_counts().to_dict() == {"a": 3, "b": 3}
    pd.testing.assert_frame_equal(probe, diagnostic_subset(frame, 6, 42))
    frame.loc[0, "partition"] = "test"
    with pytest.raises(ValueError):
        diagnostic_subset(frame, 6, 42)


def test_examples_use_truth_not_cherry_picked_confidence():
    result = prediction_examples(
        np.array([0, 0, 1]), np.array([[0, 2], [4, 0], [2, 0]]), ["a", "b"], 2
    )
    assert [r["source_index"] for r in result] == [0, 2]
    assert all(not r["correct"] for r in result)
    assert all(abs(sum(r["probabilities"].values()) - 1) < 1e-6 for r in result)
    assert not {"infant_id", "audio_path", "sample_id"} & set(result[0])


def test_tracker_does_not_mix_epoch_with_internal_wandb_step():
    calls = []
    tracker = MetricTracker.__new__(MetricTracker)
    tracker.run = SimpleNamespace(log=lambda values, **kwargs: calls.append((values, kwargs)))
    tracker.log({"optimizer_step": 250, "train/loss_interval": 1})
    tracker.log({"epoch": 1, "val_loss": 2}, 1)
    assert [kw for _, kw in calls] == [{"commit": True}, {"commit": True}]


def test_probe_preserves_rng_and_training_mode(tmp_path):
    frame = fixture_frame()
    model = torch.nn.Linear(2, 2).train()

    def evaluate(model, loader, loss, description):
        model.eval()
        torch.rand(5)
        return 0.0, np.array([0, 1]), np.array([[2.0, 0.0], [0.0, 2.0]]), [0, 1]

    trainer = SimpleNamespace(
        cfg={
            "training": {
                "monitoring": Training().monitoring.model_dump()
                | {"validation_every_optimizer_steps": 2, "probe_samples": 6}
            },
            "experiment": {"seed": 42},
        },
        output=tmp_path,
        fold=SimpleNamespace(
            partitions={"train": frame.assign(partition="train"), "validation": frame}
        ),
        loader=lambda *a, **kw: None,
        device="cpu",
        labels=["a", "b"],
        evaluate_loader=evaluate,
    )
    tracker = SimpleNamespace(log=lambda *a: None, examples=lambda *a: None)
    monitor = DevelopmentMonitor(trainer, None, tracker, None)
    before = torch.get_rng_state().clone()
    monitor.probe(model, None, 2, 0.5)
    assert model.training and torch.equal(before, torch.get_rng_state())
    assert (tmp_path / "monitoring/events.jsonl").exists()


def test_monitor_configuration_validation():
    with pytest.raises(ValueError):
        Training(monitoring={"log_every_optimizer_steps": 0})
