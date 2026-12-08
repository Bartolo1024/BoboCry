"""Synthetic technical audit fixtures; no model-based annotation decisions."""

from types import SimpleNamespace
import numpy as np
import soundfile as sf
from infant_cry.common import checksum
from scripts.audit_home_training_quality import inspect


def test_quiet_recording_flag_does_not_remove_it(tmp_path):
    p = tmp_path / "quiet.wav"
    sf.write(p, np.full(1600, 1e-5), 16000, subtype="FLOAT")
    result = inspect(SimpleNamespace(sample_id="fixture", audio_path=str(p), sha256=checksum(p)))
    assert result["near_silence_review"] and result["technical_exclusion"] is None


def test_digital_silence_and_changed_bytes_are_excluded(tmp_path):
    p = tmp_path / "zero.wav"
    sf.write(p, np.zeros(1600), 16000)
    row = SimpleNamespace(sample_id="fixture", audio_path=str(p), sha256=checksum(p))
    assert inspect(row)["technical_exclusion"] == "digital_silence"
    row.sha256 = "incorrect"
    assert inspect(row)["technical_exclusion"] == "source_checksum_changed"
