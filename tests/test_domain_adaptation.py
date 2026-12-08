"""Synthetic technical fixtures only; no research performance estimates."""

from types import SimpleNamespace
import pandas as pd
import pytest
import torch
from torch import nn
from infant_cry.adaptation.contrastive import MomentumContrast
from infant_cry.adaptation.train import validate_pool
from scripts.prepare_domain_adaptation import strict_partitions


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 4)

    def forward(self, input_values):
        return SimpleNamespace(pooler_output=self.layer(input_values))


def test_queue_gradient_and_masking():
    torch.manual_seed(42)
    model = MomentumContrast(Tiny(), 4, projection=3, queue_size=3)
    x = torch.randn(2, 4)
    loss, keys, usable, n = model(x, x, torch.tensor([1, 1]))
    assert usable == 0 and n == 0
    model.enqueue(keys, torch.tensor([1, 1]))
    loss, keys, usable, n = model(x, x, torch.tensor([2, 3]))
    assert usable == 2 and n == 3 and torch.isfinite(loss)
    loss.backward()
    assert model.encoder.layer.weight.grad is not None
    assert all(p.grad is None for p in model.teacher.parameters())
    model.enqueue(keys, torch.tensor([2, 3]))
    assert int(model.position) == 1
    assert torch.allclose(model.queue.norm(dim=1), torch.ones(3), atol=1e-5)


def test_source_infants_reserved():
    frame = pd.DataFrame(
        {
            "infant_id": [f"fixture:{i}" for i in range(10) for _ in range(2)],
            "duplicate_group_id": [str(i) for i in range(20)],
        }
    )
    result = strict_partitions(frame)
    assert result.groupby("infant_id").partition.nunique().max() == 1
    pd.testing.assert_frame_equal(result, strict_partitions(frame))
    frame.loc[0, "infant_id"] = None
    with pytest.raises(ValueError):
        strict_partitions(frame)


def test_pool_rejects_heldout_and_duplicates():
    frame = pd.DataFrame(
        {
            "infant_id": ["fixture:1"],
            "dataset_name": ["cryceleb2023"],
            "official_split": ["test"],
            "duplicate_group_id": ["abc"],
        }
    )
    with pytest.raises(ValueError):
        validate_pool(frame)
    frame["official_split"] = "train"
    validate_pool(frame)
    with pytest.raises(ValueError):
        validate_pool(pd.concat([frame, frame]))


def test_multitask_ignores_absent_labels():
    from infant_cry.adaptation.multitask import MaskedTaskHeads

    model = MaskedTaskHeads(Tiny(), 4, {"context": 3, "dbl": 5})
    _, loss, parts = model(
        torch.randn(2, 4), {"context": torch.tensor([1, -100]), "dbl": torch.tensor([-100, -100])}
    )
    assert set(parts) == {"context"}
    loss.backward()
    assert model.heads["dbl"].weight.grad is None


def test_enes_pool_requires_training_partition():
    frame = pd.DataFrame(
        {
            "dataset_name": ["enes_baby_cries"],
            "infant_id": ["fixture:a"],
            "partition": ["validation"],
            "duplicate_group_id": ["a"],
        }
    )
    with pytest.raises(ValueError):
        validate_pool(frame, "enes_baby_cries")
    frame["partition"] = "train"
    validate_pool(frame, "enes_baby_cries")


def test_contrastive_group_weights_scale_only_query_loss():
    torch.manual_seed(42)
    model = MomentumContrast(Tiny(), 4, projection=3, queue_size=3).eval()
    x = torch.randn(2, 4)
    groups = torch.tensor([1, 2])
    unweighted = model(x, x, groups)[0]
    weighted = model(x, x, groups, torch.full((2,), 2.0))[0]
    torch.testing.assert_close(weighted, 2 * unweighted)
