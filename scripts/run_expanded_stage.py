"""Sequential bounded stage launcher with conservative aggregate budget and OOM fallback."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import yaml
from infant_cry.common import ROOT, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    dec = json.loads((ROOT / "artifacts/expanded/eligibility/decisions.json").read_text())
    if not dec["cryceleb2023"]["eligible"]:
        raise RuntimeError("CryCeleb eligibility blocked")
    budget = json.loads((ROOT / "configs/domain_adaptation/execution_budget.json").read_text())[
        "total_gpu_seconds"
    ]
    elapsed = sum(
        json.loads(s.read_text())["duration_seconds"]
        for s in (ROOT / "artifacts/domain_adaptation").glob("cryceleb_ssl_*_v1/summary.json")
    )
    remaining = budget - elapsed
    if remaining < 30:
        raise RuntimeError("Training budget exhausted")
    out = ROOT / "artifacts/expanded"
    start = time.monotonic()
    attempts = []
    for attempt in range(2):
        cfg["max_seconds"] = min(
            cfg["max_seconds"], max(1, int(remaining - (time.monotonic() - start)))
        )
        runtime = out / f"{Path(cfg['output']).name}_runtime.yaml"
        if runtime.exists():
            raise RuntimeError("Runtime configuration already exists; preserve previous attempt")
        runtime.write_text(yaml.safe_dump(cfg))
        log = out / (runtime.stem + ".log")
        with log.open("x") as stream:
            result = subprocess.run(
                [sys.executable, "-m", "infant_cry.adaptation.train", "--config", str(runtime)],
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=max(1, int(remaining - (time.monotonic() - start))) + 120,
            )
        attempts.append(
            {
                "output": cfg["output"],
                "returncode": result.returncode,
                "log": str(log),
                "seconds": time.monotonic() - start,
            }
        )
        if result.returncode == 0:
            break
        if attempt or "out of memory" not in log.read_text().lower() or cfg["batch_size"] == 1:
            raise RuntimeError("Stage failed; inspect " + str(log))
        cfg["output"] += "_bs1"
        cfg["accumulation"] *= cfg["batch_size"]
        cfg["max_steps"] *= cfg["batch_size"]
        cfg["batch_size"] = 1
    write_json(
        out / (Path(cfg["output"]).name + "_execution.json"),
        {
            "budget_seconds": budget,
            "previous_training_seconds": elapsed,
            "attempts": attempts,
            "test_enabled": False,
        },
    )


if __name__ == "__main__":
    main()
