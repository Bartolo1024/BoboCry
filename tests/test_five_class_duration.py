"""Protocol guards, not model-performance tests."""

import importlib.util
from pathlib import Path

import pytest
import yaml

root = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location('five_duration', root / 'scripts/evaluate_five_class_duration.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def config():
    return yaml.safe_load((root / 'configs/evaluation/five_class_duration.yaml').read_text())


def test_exact_five_class_task():
    module.validate_config(config())
    cfg = config()
    cfg['labels'] = ['hungry', 'discomfort', 'isolation']
    with pytest.raises(ValueError, match='all five'):
        module.validate_config(cfg)


def test_no_test_partition_or_unsupported_duration():
    for key, value in [('partition', 'test'), ('test_enabled', True), ('maximum_source_seconds', 20), ('crop_seconds', 1)]:
        cfg = config()
        cfg[key] = value
        with pytest.raises(ValueError):
            module.validate_config(cfg)
