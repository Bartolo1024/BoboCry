"""Synthetic import receipts; no actual dataset samples."""

import json
from infant_cry.datasets.acquire import attempt
from infant_cry.common import checksum


def test_local_import_status(tmp_path):
    entry = {"provider": "local", "path": str(tmp_path)}
    assert attempt("fixture", entry)[0] == "manual_access_required"
    manifest = tmp_path / "checksums.jsonl"
    manifest.write_text("{}\n")
    (tmp_path / "import_receipt.json").write_text(
        json.dumps({"checksums_sha256": checksum(manifest)})
    )
    assert attempt("fixture", entry)[0] == "downloaded"
    manifest.write_text("changed")
    assert attempt("fixture", entry)[0] == "failed"
