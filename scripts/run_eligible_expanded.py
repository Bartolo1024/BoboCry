"""Fail-closed supervised entry point; no implicit permission or label conversion."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
import yaml
from infant_cry.common import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    dec = json.loads((ROOT / "artifacts/expanded/eligibility/decisions.json").read_text())[
        cfg["dataset_gate"]
    ]
    if not dec["eligible"]:
        raise RuntimeError("Dataset ineligible: " + dec["blocker"])
    if (
        cfg["features"] != "ast"
        or cfg["training_config"]["model"]["transfer_learning"]["mode"] == "frozen_backbone"
    ):
        subprocess.run(
            [sys.executable, "scripts/train_enes_cached.py", "--config", a.config], check=True
        )
        return
    out = ROOT / "artifacts/expanded/runtime"
    out.mkdir(exist_ok=True)
    runtime = out / (cfg["training_config"]["experiment"]["name"] + ".yaml")
    if runtime.exists():
        raise RuntimeError("Runtime config exists; choose a new experiment name")
    runtime.write_text(yaml.safe_dump(cfg["training_config"]))
    subprocess.run([sys.executable, "-m", "infant_cry.train", "--config", str(runtime)], check=True)


if __name__ == "__main__":
    main()
