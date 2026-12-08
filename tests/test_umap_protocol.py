"""Synthetic cache checks; fixtures are not real recordings or performance evidence."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('five_umap', Path(__file__).parents[1] / 'scripts/visualize_five_class_umap.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    return pd.DataFrame([{'sample_id': str(i), 'partition': 'train', 'normalized_label': label, 'dataset_name': 'synthetic', 'duplicate_group_id': str(i)} for i, label in enumerate(module.LABELS)])


def test_cache_matches_pinned_task():
    frame = fixture()
    module.validate(frame, np.zeros((5, 768)), frame)
    changed = frame.copy()
    changed.loc[0, 'dataset_name'] = 'mismatched'
    with pytest.raises(ValueError, match='metadata mismatch'):
        module.validate(changed, np.zeros((5, 768)), frame)


def test_excludes_test_and_invalid_embeddings():
    frame = fixture()
    bad = frame.copy()
    bad.loc[0, 'partition'] = 'test'
    with pytest.raises(ValueError, match='forbidden'):
        module.validate(bad, np.zeros((5, 768)), frame)
    with pytest.raises(ValueError, match='dimensions'):
        module.validate(frame, np.zeros((5, 5)), frame)
