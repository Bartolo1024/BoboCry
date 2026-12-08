"""Synthetic technical tests; never performance estimates."""

import numpy as np
import pandas as pd
import pytest
import torch
from infant_cry.metric_learning.model import (
    MaskedPooling,
    MetricHead,
    SharedTaskModel,
    masked_multitask_loss,
)
from infant_cry.metric_learning.losses import (
    supervised_contrastive,
    arcface_loss,
    triplet_loss,
    ProxyAnchor,
    SupervisedQueue,
)
from infant_cry.metric_learning.sampling import PKSampler


def test_padding_is_masked_in_all_poolers():
    torch.manual_seed(1)
    x = torch.randn(2, 4, 8)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]]).bool()
    modified = x.clone()
    modified[~mask] = 100000
    for mode in ["mean", "mean_std", "attentive_std"]:
        for temporal in ["none", "conv", "transformer"]:
            pool = MaskedPooling(8, mode, temporal).eval()
            torch.testing.assert_close(pool(x, mask), pool(modified, mask))
    with pytest.raises(ValueError):
        MaskedPooling(8)(x, torch.zeros_like(mask))


def test_duplicate_groups_are_not_positive_pairs():
    z = torch.randn(4, 16, requires_grad=True)
    y = torch.tensor([0, 0, 1, 1])
    group = torch.tensor([0, 0, 1, 1])
    loss = supervised_contrastive(z, y, group)
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(z.grad).all()
    z.grad = None
    loss = supervised_contrastive(z, y, torch.arange(4))
    loss.backward()
    assert loss.item() > 0 and z.grad.abs().sum() > 0


def test_stable_losses_and_gradient_flow():
    z = torch.randn(10, 128, requires_grad=True)
    y = torch.arange(5).repeat_interleave(2)
    weights = torch.randn(5, 128, requires_grad=True)
    loss = (
        arcface_loss(z, y, weights) + triplet_loss(z, y, torch.arange(10)) + ProxyAnchor(128)(z, y)
    )
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all() and weights.grad.abs().sum() > 0
    assert triplet_loss(z, y, torch.zeros(10)).item() == 0


def test_queue_detaches_and_limits_size():
    queue = SupervisedQueue(3)
    z = torch.randn(5, 8, requires_grad=True)
    queue.enqueue(z, torch.arange(5), torch.arange(5))
    assert len(queue.entries[0]) == 3 and not queue.entries[0].requires_grad
    a, _, _ = queue.candidates(z, torch.arange(5), torch.arange(5))
    # Current views replace their queued equivalents; no duplicated references.
    assert len(a) == 5


def test_pk_groups_and_partition_guard():
    rows = []
    for label in ["hungry", "belly_pain", "burping", "discomfort", "tired"]:
        for group in range(4):
            for duplicate in range(2):
                rows.append(
                    dict(
                        normalized_label=label,
                        recording_id=f"{label}{group}",
                        duplicate_group_id=f"{label}{group}",
                        dataset_name="synthetic",
                        infant_id=None,
                        partition="train",
                    )
                )
    frame = pd.DataFrame(rows)
    sampler = PKSampler(frame, k=3)
    selected = sampler.batch()
    assert len(selected) == 15 and len(np.unique(sampler.groups[selected])) == 15
    frame.loc[0, "partition"] = "validation"
    with pytest.raises(ValueError):
        PKSampler(frame)


def test_primary_head_and_masked_auxiliary_targets():
    model = SharedTaskModel(16)
    outputs, z = model(torch.randn(4, 16))
    assert outputs["everyday_reason"].shape == (4, 5)
    torch.testing.assert_close(z.norm(dim=1), torch.ones(4))
    targets = {
        "everyday_reason": torch.tensor([0, 1, -100, -100]),
        "enes_context": torch.tensor([-100, -100, 1, 2]),
        "acoustic_descriptors": torch.full((4, 176), float("nan")),
    }
    loss, parts = masked_multitask_loss(outputs, targets)
    assert set(parts) == {"everyday_reason", "enes_context"}
    loss.backward()
    assert model.primary.classifier.weight.grad.abs().sum() > 0


def test_checkpoint_roundtrip(tmp_path):
    model = MetricHead(16).eval()
    x = torch.randn(3, 16)
    torch.save(model.state_dict(), tmp_path / "head.pt")
    other = MetricHead(16).eval()
    other.load_state_dict(torch.load(tmp_path / "head.pt", weights_only=True))
    torch.testing.assert_close(model(x)[1], other(x)[1])
