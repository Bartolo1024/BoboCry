"""Controlled experiments preserve the holdout and isolate one treatment."""

from pathlib import Path
import hashlib
import pytest
from infant_cry.settings import load_config


def test_controlled_configs_share_split_and_seed():
    paths = sorted(Path("configs/experiments/controlled").glob("*.yaml"))
    assert len(paths) == 6
    configs = [load_config(p, []) for p in paths]
    assert len({c.split.manifest_sha256 for c in configs}) == 1
    assert len({c.experiment.seed for c in configs}) == 1
    for c in configs:
        assert not c.training.evaluate_test
        assert c.tracking.backend == "wandb"
        assert c.tracking.mode == "online"
        assert c.tracking.run_id is None
        if Path(c.split.manifest_path).exists():
            assert (
                hashlib.sha256(Path(c.split.manifest_path).read_bytes()).hexdigest()
                == c.split.manifest_sha256
            )
    control = configs[1].model_dump()
    expected = [
        ("model", "transfer_learning"),
        None,
        ("training", "learning_rate"),
        ("training", "class_balance"),
        ("training", "label_smoothing"),
        ("augmentation", "enabled"),
    ]
    for config, difference in zip(configs, expected):
        value = config.model_dump()
        value["experiment"]["name"] = control["experiment"]["name"]
        if difference:
            section, key = difference
            value[section][key] = control[section][key]
        assert value == control


def test_label_smoothing_rejects_invalid():
    with pytest.raises(ValueError):
        load_config(
            "configs/experiments/controlled/05_label_smoothing.yaml",
            ["training.label_smoothing=1.1"],
        )


def test_training_smoothing_keeps_test_audio_unopened(tmp_path):
    """Synthetic technical fixture only; never a performance experiment."""
    import numpy as np
    import pandas as pd
    import soundfile as sf
    from infant_cry.settings import ExperimentConfig
    from infant_cry.splits.base import SplitFold
    from infant_cry.training.trainer import Trainer

    rows = []
    for i in range(8):
        path = tmp_path / f"fixture{i}.wav"
        sf.write(path, np.random.default_rng(i).normal(0, 0.03, 16000), 16000)
        rows.append(
            dict(
                audio_path=str(path),
                normalized_label=["hungry", "tired"][i % 2],
                duration_seconds=1,
            )
        )
    frame = pd.DataFrame(rows)
    holdout = frame.iloc[:1].copy()
    holdout["audio_path"] = str(tmp_path / "MUST_NOT_OPEN.wav")
    fold = SplitFold(
        "technical_fixture",
        {"train": frame.iloc[:6], "validation": frame.iloc[6:], "test": holdout},
        pd.DataFrame(),
    )
    fold.fingerprint = "synthetic-technical-only"
    cfg = ExperimentConfig.model_validate(
        {
            "data": {"labels": ["hungry", "tired"]},
            "model": {"architecture": "mfcc_mlp"},
            "audio": {"duration_seconds": 1, "hop_seconds": 1},
            "training": {
                "epochs": 1,
                "batch_size": 2,
                "label_smoothing": 0.1,
                "evaluate_test": False,
                "tensorboard": False,
            },
        }
    )
    trainer = Trainer(cfg, fold, tmp_path / "output")
    trainer.device = "cpu"
    result = trainer.run()
    assert result["test"] is None
    history = pd.read_csv(tmp_path / "output/training_history.csv")
    assert {"backbone_lr", "head_lr", "val_nll", "val_brier", "val_ece"} <= set(history.columns)
    assert (tmp_path / "output/validation_epoch_001.npz").exists()
