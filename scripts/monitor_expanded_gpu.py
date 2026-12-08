"""Read-only GPU telemetry for the remaining full-pool stage; no infant data."""

import csv
import subprocess
import time
from infant_cry.common import ROOT


def main():
    out = ROOT / "artifacts/expanded/gpu_telemetry.csv"
    with out.open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "unix_time",
                "utilization_percent",
                "device_memory_used_mib",
                "device_memory_total_mib",
                "power_watts",
            ]
        )
        deadline = time.monotonic() + 1200
        while (
            time.monotonic() < deadline
            and not (
                ROOT / "artifacts/domain_adaptation/cryceleb_ssl_full_v1/summary.json"
            ).exists()
        ):
            value = (
                subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                .stdout.strip()
                .split(",")
            )
            writer.writerow([time.time(), *[v.strip() for v in value]])
            stream.flush()
            time.sleep(10)


if __name__ == "__main__":
    main()
