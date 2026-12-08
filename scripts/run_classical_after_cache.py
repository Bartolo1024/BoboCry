import subprocess
import sys
import time
from pathlib import Path

start = time.monotonic()
while not Path("artifacts/data_centric/v1/features/cache_report.json").exists():
    if time.monotonic() - start > 1200:
        raise TimeoutError("Feature extraction did not finish")
    time.sleep(5)
subprocess.run([sys.executable, "scripts/benchmark_frozen_features.py"], check=True, timeout=1200)
