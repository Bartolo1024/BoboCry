"""Wait for the single adaptation stage, then run fixed sequential diagnostics."""

import json
import subprocess
import sys
import time
from infant_cry.common import ROOT, write_json


def main():
    stage = ROOT / "artifacts/domain_adaptation/cryceleb_ssl_full_v1"
    until = time.monotonic() + 2100
    while not (stage / "summary.json").exists():
        if time.monotonic() > until:
            raise RuntimeError("Adaptation did not finish within bounded wait")
        time.sleep(5)
    summary = json.loads((stage / "summary.json").read_text())
    if not summary["complete_manifest_pass"]:
        raise RuntimeError("Full pass incomplete; resume explicitly before comparison")
    # Wait until stage launcher finishes W&B cleanup; training is already complete.
    marker = ROOT / "artifacts/expanded/cryceleb_ssl_full_v1_execution.json"
    while not marker.exists():
        if time.monotonic() > until:
            raise RuntimeError("Stage cleanup did not finish")
        time.sleep(2)
    start = time.monotonic()
    with (ROOT / "artifacts/expanded/downstream.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "scripts/compare_expanded_representations.py",
                "--encoder",
                str(stage.relative_to(ROOT) / "encoder"),
                "--output",
                "artifacts/expanded/representation_comparison_v1",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=1200,
        )
        subprocess.run(
            [
                sys.executable,
                "scripts/probe_adaptation_identity.py",
                "--encoder",
                str(stage.relative_to(ROOT) / "encoder"),
                "--output",
                "artifacts/expanded/identity_probe_v1",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=600,
        )
    write_json(
        ROOT / "artifacts/expanded/downstream_execution.json",
        {"duration_seconds": time.monotonic() - start, "test_enabled": False},
    )


if __name__ == "__main__":
    main()
