"""Credential handling tests use dummy values, never real account secrets."""

import os
from infant_cry.training.tracking import configure_credentials


def test_dotenv_alias(monkeypatch, tmp_path):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WB_TOKEN", raising=False)
    path = tmp_path / ".env"
    path.write_text("WB_TOKEN=dummy-test-token\nUNRELATED_SECRET=not-loaded\n")
    configure_credentials(path)
    assert os.environ["WANDB_API_KEY"] == "dummy-test-token"
    assert "UNRELATED_SECRET" not in os.environ


def test_process_key_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_API_KEY", "explicit-test-key")
    path = tmp_path / ".env"
    path.write_text("WB_TOKEN=different-test-key\n")
    configure_credentials(path)
    assert os.environ["WANDB_API_KEY"] == "explicit-test-key"
