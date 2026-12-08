"""Sequential home-condition comparison with a user-authorized six-hour wall budget."""

import json
import subprocess
import sys
import time
from infant_cry.common import ROOT, write_json


def main():
    out = ROOT / "artifacts/expanded/home_campaign_v1"
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    record = {
        "budget_seconds": 21600,
        "authorization": "User permits long convergence experiments; agent chose up to three hours per model and six hours total",
        "status": "running",
        "test_enabled": False,
        "stages": [],
    }
    for name in ["enes_home_original_augmented_v1", "enes_home_adapted_augmented_v1"]:
        remaining = 21600 - (time.monotonic() - start)
        if remaining < 10800:
            record["status"] = "remaining_budget_insufficient_for_full_stage"
            break
        record["active_stage"] = name
        write_json(out / "status.json", record)
        command = [
            sys.executable,
            "-m",
            "infant_cry.train",
            "--config",
            f"configs/experiments/expanded/{name}.yaml",
        ]
        tick = time.monotonic()
        try:
            with (out / (name + ".log")).open("x") as stream:
                result = subprocess.run(
                    command,
                    cwd=ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=min(10800, remaining),
                )
                rc = result.returncode
        except subprocess.TimeoutExpired:
            rc = "stage_wall_budget_exhausted"
        record["stages"].append(
            {"name": name, "returncode": rc, "seconds": time.monotonic() - tick}
        )
        write_json(out / "status.json", record)
        if rc != 0:
            record["status"] = "stage_failed_or_timed_out"
            break
    else:
        record["status"] = "completed"
    record["seconds"] = time.monotonic() - start
    record.pop("active_stage", None)
    write_json(out / "status.json", record)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
