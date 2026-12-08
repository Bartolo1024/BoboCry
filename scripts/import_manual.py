"""Import an authorized local dataset directory or ZIP with provenance receipt."""

from pathlib import Path
import argparse
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.datasets.acquire import registry, safe_extract, inventory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=list(registry()["datasets"]), required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument(
        "--permission-record",
        type=Path,
        required=True,
        help="Local written permission/license record; kept private",
    )
    args = p.parse_args()
    source = args.source.resolve()
    if not args.permission_record.is_file() or not source.exists():
        p.error("Both source and written permission/license record must exist")
    dest = ROOT / "data/raw" / args.dataset / "manual_import"
    if dest.exists():
        p.error("Import already exists; preserve originals and review before replacing")
    if source.is_dir():
        if dest.is_relative_to(source):
            p.error("Source cannot contain destination")
        if any(f.is_symlink() for f in source.rglob("*")):
            p.error("Symlinks not allowed in imports")
        shutil.copytree(source, dest)
    elif source.suffix.lower() == ".zip":
        safe_extract(source, dest)
    else:
        p.error("Use a directory or ZIP")
    receipt = {
        "source_name": source.name,
        "permission_sha256": checksum(args.permission_record),
        "files": inventory(dest),
        "note": "User supplied authorized local import; verify metadata before training.",
    }
    shutil.copyfile(args.permission_record, dest.parent / "permission_record.txt")
    write_json(dest.parent / "import_receipt.json", receipt)
    print(
        "Imported; run download_datasets.py --dataset " + args.dataset + " and validate_datasets.py"
    )


if __name__ == "__main__":
    main()
