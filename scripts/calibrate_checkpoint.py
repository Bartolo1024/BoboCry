"""Calibrate a COPY of a checkpoint from saved validation logits."""

import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from infant_cry.training.calibration import calibration_report
from infant_cry.common import write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--logits", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    meta = json.loads((a.checkpoint / "metadata.json").read_text())
    arrays = np.load(a.logits, allow_pickle=False)
    report = calibration_report(arrays["y"], arrays["logits"], meta["labels"], a.output)
    shutil.copytree(a.checkpoint, a.output / "model")
    meta.update(
        temperature=report["temperature"],
        calibrated=report["fitted"],
        calibration_partition="validation",
        calibration_evaluation="same validation; apparent",
    )
    write_json(a.output / "model/metadata.json", meta)
    print("Temperature:", report["temperature"])
    print("NLL before / after:", report["before"]["nll"], report["after"]["nll"])


if __name__ == "__main__":
    main()
