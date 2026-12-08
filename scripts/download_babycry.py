"""Resumable BABYCRY intake with official checksum validation; no automatic training."""

import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from infant_cry.common import ROOT, write_json


RECORD_URL = "https://zenodo.org/api/records/19205929"
LEGACY_RECORD = ROOT / "artifacts/five_class_metric_learning/intake/babycry_record.json"


def zenodo_record(root):
    """Official Zenodo record (file sizes and checksums), cached next to the download."""
    cached = root / "zenodo_record.json"
    for path in (cached, LEGACY_RECORD):
        if path.exists():
            return json.loads(path.read_text())
    result = subprocess.run(["curl", "--fail", "--location", "--silent", "--max-time", "60", RECORD_URL],
                            check=True, capture_output=True)
    info = json.loads(result.stdout)
    cached.write_bytes(result.stdout)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=int, default=600)
    args = p.parse_args()
    root = ROOT / "data/raw/babycry_ujm_axa"
    root.mkdir(parents=True, exist_ok=True)
    info = zenodo_record(root)
    record = next(f for f in info["files"] if f["key"] == "BABYCRY-UJM-AXA.zip")
    part = root / "BABYCRY-UJM-AXA.zip.part"
    final = root / "BABYCRY-UJM-AXA.zip"
    remaining = record["size"] - (part.stat().st_size if part.exists() else 0)
    if not final.exists():
        if shutil.disk_usage(root).free < remaining + 10 * 2**30:
            raise RuntimeError("Insufficient download space plus 10 GiB reserve")
        result = subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "0",
                "--connect-timeout",
                "30",
                "--max-time",
                str(args.seconds),
                "--continue-at",
                "-",
                "https://zenodo.org/records/19205929/files/BABYCRY-UJM-AXA.zip?download=1",
                "--output",
                str(part),
            ],
            check=False,
        )
        if result.returncode or part.stat().st_size != record["size"]:
            write_json(
                root / "acquisition.json",
                {
                    "status": "partially_downloaded",
                    "bytes": part.stat().st_size if part.exists() else 0,
                    "expected_bytes": record["size"],
                    "training_eligible": False,
                },
            )
            return
        source = part
    else:
        source = final
    md5, sha = hashlib.md5(), hashlib.sha256()
    with source.open("rb") as f:
        for block in iter(lambda: f.read(8 * 2**20), b""):
            md5.update(block)
            sha.update(block)
    if "md5:" + md5.hexdigest() != record["checksum"]:
        raise ValueError("Official checksum mismatch; do not extract")
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        for entry in members:
            path = Path(entry.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or ((entry.external_attr >> 16) & 0o170000) == 0o120000
            ):
                raise ValueError("Unsafe archive entry")
        unpacked = sum(x.file_size for x in members)
        if archive.testzip() is not None:
            raise ValueError("Archive CRC failed")
        (root / "archive_inventory.json").write_text(
            json.dumps([{"name": x.filename, "bytes": x.file_size} for x in members])
        )
    if source == part:
        source.rename(final)
    write_json(
        root / "acquisition.json",
        {
            "status": "downloaded",
            "sha256": sha.hexdigest(),
            "md5": md5.hexdigest(),
            "uncompressed_bytes": unpacked,
            "archive_members": len(members),
            "training_eligible": False,
            "next": "Validate metadata/descriptors and infant reservations, check evaluation overlaps before training; extraction not yet performed",
        },
    )


if __name__ == "__main__":
    main()
