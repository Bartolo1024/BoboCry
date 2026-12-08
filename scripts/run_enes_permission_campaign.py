"""Sequential continuation after the running frozen baseline, within the original GPU budget."""

import json
import subprocess
import sys
import time
import yaml
from infant_cry.common import ROOT, write_json


def main():
    out = ROOT / "artifacts/expanded/enes_permission_campaign_v1"
    out.mkdir(parents=True, exist_ok=False)
    previous = json.loads((ROOT / "artifacts/expanded/verification.json").read_text())
    prior_seconds = previous["adaptation_training_seconds"] + previous["downstream_seconds"]
    # Account conservatively for all time elapsed since the first supervised run began.
    frozen = ROOT / "artifacts/experiments/enes_ast_frozen_permission_v1"
    start = frozen.stat().st_mtime
    deadline = start + 7200 - prior_seconds
    record = {
        "budget_seconds": 7200,
        "previous_seconds": prior_seconds,
        "test_enabled": False,
        "permission": "user-attested local research permission",
        "status": "waiting_for_frozen_baseline",
        "stages": [],
    }
    write_json(out / "status.json", record)
    while not (frozen / "tracking.json").exists():
        if time.time() > min(start + 1800, deadline):
            record["status"] = "frozen_baseline_not_completed_within_budget"
            write_json(out / "status.json", record)
            return
        time.sleep(10)
    time.sleep(5)
    stages = [
        (
            "enes_ssl_full_permission_v1",
            "configs/domain_adaptation/enes_ssl_full_permission_v1.yaml",
            True,
        ),
        (
            "enes_ast_partial_permission_v1",
            "configs/experiments/expanded/enes_ast_partial_permission_v1.yaml",
            False,
        ),
    ]
    for name, path, adaptation in stages:
        remaining = deadline - time.time() - 120
        if remaining < 120:
            record["status"] = "budget_exhausted"
            break
        cfg = yaml.safe_load((ROOT / path).read_text())
        if adaptation:
            cfg["max_seconds"] = min(cfg["max_seconds"], int(remaining))
        else:
            cfg["training_config"]["training"]["max_seconds"] = min(1800, int(remaining))
        runtime = out / (name + ".yaml")
        runtime.write_text(yaml.safe_dump(cfg))
        command = (
            [sys.executable, "-m", "infant_cry.adaptation.train"]
            if adaptation
            else [sys.executable, "scripts/run_eligible_expanded.py"]
        ) + ["--config", str(runtime)]
        record["status"] = "running"
        record["active_stage"] = name
        write_json(out / "status.json", record)
        tick = time.time()
        try:
            with (out / (name + ".log")).open("x") as stream:
                result = subprocess.run(
                    command,
                    cwd=ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=max(1, deadline - time.time()),
                )
            rc = result.returncode
        except subprocess.TimeoutExpired:
            rc = "campaign_deadline"
        record["stages"].append({"name": name, "returncode": rc, "seconds": time.time() - tick})
        write_json(out / "status.json", record)
        if rc != 0:
            record["status"] = "stage_failed"
            break
    else:
        record["status"] = "completed"
    record["campaign_wall_seconds"] = time.time() - start
    record.pop("active_stage", None)
    write_json(out / "status.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
