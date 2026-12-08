"""Synthetic technical fixtures; not cry-classification performance estimates."""

import numpy as np
import pandas as pd
import torch
from infant_cry.training.losses import training_class_weights, FocalLoss
from infant_cry.training.calibration import calibration_report


def test_train_only_weights():
    train = pd.DataFrame({"normalized_label": ["a"] * 9 + ["b"]})
    weights = training_class_weights(train, ["a", "b"], "weighted_loss")
    torch.testing.assert_close(weights, torch.tensor([10 / 18, 5.0]))
    sqrt_weights = training_class_weights(train, ["a", "b"], "sqrt_weighted_loss")
    assert np.isclose(float(sqrt_weights[1] / sqrt_weights[0]), 3)
    assert training_class_weights(train, ["a", "b"], "weighted_sampling") is None


def test_focal_zero_is_ce():
    x = torch.tensor([[3.0, -1.0], [-3.0, 2.0]], requires_grad=True)
    y = torch.tensor([1, 1])
    torch.testing.assert_close(FocalLoss(0)(x, y), torch.nn.functional.cross_entropy(x, y))
    FocalLoss(2)(x, y).backward()
    assert torch.isfinite(x.grad).all()


def test_temperature_and_coverage(tmp_path):
    y = np.array([0, 1] * 30)
    z = np.tile([8.0, -8.0], (60, 1))
    report = calibration_report(y, z, ["a", "b"], tmp_path)
    assert report["after"]["nll"] <= report["before"]["nll"]
    frame = pd.read_csv(tmp_path / "coverage_accuracy.csv")
    assert frame.groupby("calibration").coverage.apply(lambda x: x.is_monotonic_decreasing).all()
    assert (tmp_path / "reliability.png").exists()


def test_augmentation_never_changes_validation(tmp_path):
    import soundfile as sf
    from infant_cry.settings import ExperimentConfig
    from infant_cry.data.dataset import AudioDataset
    from infant_cry.data.preprocessing import AudioProcessor

    cfg = ExperimentConfig()
    audio = tmp_path / "synthetic.wav"
    sf.write(audio, np.random.default_rng(42).normal(0, 0.01, 16000), 16000)
    rows = pd.DataFrame(
        [{"audio_path": str(audio), "normalized_label": "hungry", "duration_seconds": 1}]
    )
    processor = AudioProcessor(cfg.audio.model_dump(), "mfcc_mlp")
    augmentation = cfg.augmentation.model_dump()
    augmentation.update(
        enabled=True, noise_probability=1.0, gain_probability=1.0, time_shift_probability=1.0
    )
    clean = AudioDataset(
        rows, processor, ["hungry"], training=False, augmentation={"enabled": False}
    )
    configured = AudioDataset(
        rows, processor, ["hungry"], training=False, augmentation=augmentation
    )
    torch.testing.assert_close(clean[0][0], configured[0][0])
