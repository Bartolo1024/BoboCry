"""Synthetic timing fixtures only; not research recordings."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    'long_windows', Path(__file__).parents[1] / 'scripts/evaluate_long_windows.py'
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_natural_window_bounds():
    assert module.bounds(2, 20, 100) == (0, 20)
    assert module.bounds(98, 20, 100) == (80, 100)
    assert module.bounds(50, 20, 100) == (40, 60)
    with pytest.raises(ValueError):
        module.bounds(2, 20, 10)


def test_annotation_union_not_double_counted():
    assert module.coverage([(0, 3), (2, 5), (8, 12)], 0, 10) == 0.7
    assert module.coverage([(0, 3), (2, 5)], 6, 10) == 0


def test_alignment_corrects_rounding_and_gain():
    rng = np.random.default_rng(42)
    parent = rng.normal(size=10000).astype('float32')
    child = parent[4032:5032] * 0.5 + 0.01
    score, onset = module.alignment(parent, child, 1000, 4.0)
    assert score > 0.99999
    assert onset == 4.032
    score, _ = module.alignment(parent, rng.normal(size=1000), 1000, 4.0)
    assert score < 0.95
