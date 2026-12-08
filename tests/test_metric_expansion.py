"""Synthetic technical fixtures only; not research evidence."""

import io
import zipfile
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from transformers import WavLMConfig, WavLMModel
from infant_cry.metric_learning.archive_audio import read_zip_audio
from infant_cry.metric_learning.encoder import WavLMMetric
from infant_cry.metric_learning.losses import SupervisedQueue
from infant_cry.metric_learning.train_cached import fit


def test_zip_reader_and_invalid_paths(tmp_path):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(1600), 16000, format="WAV")
    archive = tmp_path / "synthetic.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("audio/test.WAV", buffer.getvalue())
    a, sr = read_zip_audio(archive, "audio/test.WAV")
    assert len(a) == 1600 and sr == 16000
    with pytest.raises(ValueError):
        read_zip_audio(archive, "../bad.wav")
    with pytest.raises(ValueError):
        read_zip_audio(archive, "audio/test.WAV", max_bytes=10)


def test_queue_removes_stale_equivalent_views():
    q = SupervisedQueue(4)
    q.enqueue(torch.ones(3, 8), torch.tensor([0, 0, 1]), torch.tensor([1, 1, 2]))
    assert q.entries[2].tolist() == [1, 2]
    q.enqueue(torch.zeros(1, 8), torch.tensor([0]), torch.tensor([1]))
    assert q.entries[2].tolist() == [2, 1]
    values, _, groups = q.candidates(torch.ones(1, 8), torch.tensor([0]), torch.tensor([1]))
    assert groups.tolist() == [1, 2] and len(values) == 2


def test_wavlm_last_blocks_and_delta_roundtrip():
    cfg = WavLMConfig(
        hidden_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8, 8, 8),
        conv_stride=(5, 2, 2),
        conv_kernel=(10, 3, 3),
        num_conv_pos_embedding_groups=2,
        num_conv_pos_embeddings=16,
        mask_time_prob=0,
        mask_feature_prob=0,
    )
    base = WavLMModel(cfg)
    model = WavLMMetric(base, 3, unfreeze=2)
    assert not any(p.requires_grad for p in base.encoder.layers[0].parameters())
    assert all(p.requires_grad for p in base.encoder.layers[-1].parameters())
    model.train()
    assert not base.training and base.encoder.layers[-1].training
    logits, z = model(torch.randn(2, 1600), torch.ones(2, 1600, dtype=torch.long))
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert z.shape == (2, 256)
    assert any(p.grad is not None for p in base.encoder.layers[-1].parameters())
    assert all(p.grad is None for p in base.encoder.layers[0].parameters())
    delta = model.delta_state_dict()
    assert not any("encoder.layers.0." in k for k in delta)
    model.load_state_dict(delta, strict=False)


def test_cached_three_class_head_does_not_change_five_class_default():
    names = ["hungry", "discomfort", "isolation"]
    rows = []
    for c in names:
        for g in range(3):
            rows.append(
                dict(
                    normalized_label=c,
                    recording_id=c + str(g),
                    duplicate_group_id=c + str(g),
                    dataset_name="synthetic",
                    infant_id=None,
                    partition="train",
                )
            )
    frame = pd.DataFrame(rows)
    cfg = dict(
        labels=names,
        seed=42,
        sampling={"k": 2},
        embedding_dim=128,
        hidden_dim=16,
        dropout=0,
        objective="ce_supcon",
        lr=0.001,
        weight_decay=0.01,
        steps_per_epoch=1,
        metric_weight=0.1,
        temperature=0.1,
        max_fit_seconds=10,
    )
    model, *_ = fit(np.random.default_rng(42).normal(size=(9, 8)), frame, cfg, 1)
    assert model.classifier.out_features == 3
    from infant_cry.metric_learning.model import MetricHead

    assert MetricHead(8).classifier.out_features == 5
