"""Post-suite GPU embedding analysis and validation-only comparison, sequentially."""

import subprocess
import sys
import time
from pathlib import Path


def main():
    marker = Path("artifacts/suites/controlled_20261203/finished.json")
    deadline = time.monotonic() + 42 * 60
    while not marker.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Suite did not finish in time; no additional GPU work launched")
        time.sleep(10)
    subprocess.run(
        [
            sys.executable,
            "scripts/plot_research_embeddings.py",
            "--checkpoint",
            "artifacts/diagnostics/ast_rtx3060_validation_audit01/best_snapshot",
            "--output",
            "artifacts/research/embeddings_20261203",
        ],
        check=True,
        timeout=300,
    )
    subprocess.run(
        [
            sys.executable,
            "scripts/compare_controlled.py",
            "--output",
            "artifacts/research/comparison_20261203",
        ],
        check=True,
        timeout=120,
    )


if __name__ == "__main__":
    main()
