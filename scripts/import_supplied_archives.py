"""Import user-supplied ZIPs without changing existing manifests or training splits."""

import argparse
import json

from infant_cry.common import ROOT, checksum, write_json
from infant_cry.datasets.acquire import safe_extract

SOURCES = {
    "infantcry_dbl": "InfantCry-DBL A Two-Tier Annotated Corpus of Infan.zip",
    "enes_baby_cries": "ru7na-osfstorage-archive.zip",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SOURCES, required=True)
    args = parser.parse_args()
    name = args.dataset
    archive = ROOT / "data" / SOURCES[name]
    destination = ROOT / "data/raw" / name
    receipt_path = destination / "import_receipt.json"
    digest = checksum(archive)
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt["archive_sha256"] != digest:
            raise ValueError("Archive changed; use a new version instead of overwriting")
        print(name + ": already imported; originals preserved")
        return
    staging = destination.with_name(destination.name + ".incoming")
    if staging.exists() or destination.exists():
        raise ValueError("Incomplete/existing destination: inspect before retrying")
    staging.mkdir(parents=True)
    print(name + ": extracting outer archive", flush=True)
    safe_extract(archive, staging / "original")
    nested = list((staging / "original").glob("*.zip"))
    for child in nested:
        print("Extracting " + child.name, flush=True)
        safe_extract(child, staging / "expanded" / child.stem)
    # safe_extract checked ZIP paths and every member's CRC. Preserve all nested archives.
    files = [p for p in staging.rglob("*") if p.is_file()]
    manifest_path = staging / "checksums.jsonl"
    with manifest_path.open("w") as stream:
        for p in sorted(files):
            stream.write(
                json.dumps(
                    {
                        "path": str(p.relative_to(staging)),
                        "bytes": p.stat().st_size,
                        "sha256": checksum(p),
                    }
                )
                + "\n"
            )
    write_json(
        staging / "import_receipt.json",
        {
            "dataset": name,
            "source_archive": str(archive.relative_to(ROOT)),
            "archive_sha256": digest,
            "nested_archives": [p.name for p in nested],
            "file_count": len(files),
            "expanded_and_retained_bytes": sum(p.stat().st_size for p in files),
            "checksums_sha256": checksum(manifest_path),
            "training_eligible": False,
            "authorization": "User requested local import; this is not a license or annotation verification.",
            "validation": "ZIP CRC/path checks complete; audio validation is recorded separately.",
        },
    )
    staging.rename(destination)
    print(name + ": imported into " + str(destination.relative_to(ROOT)), flush=True)


if __name__ == "__main__":
    main()
