"""Synthetic metric fixtures; no training or remote services."""

from scripts.recover_training_tracking import read_epochs


def test_bridge_reads_only_finite_aggregate_metrics(tmp_path):
    p = tmp_path / "history.csv"
    p.write_text("epoch,val_macro_f1,infant_id\n1,0.5,sensitive_fixture\n2,nan,other\n")
    assert read_epochs(p) == [{"epoch": 1.0, "val_macro_f1": 0.5}]


def test_bridge_retries_partial_writes(tmp_path):
    p = tmp_path / "history.csv"
    assert read_epochs(p) == []
    p.write_text("epoch,val_macro_f1\n2,")
    assert read_epochs(p) == []
