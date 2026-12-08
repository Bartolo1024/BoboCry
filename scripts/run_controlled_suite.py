"""Sequential bounded GPU development runs; no test evaluation or artifact reuse."""

import json
import os
import subprocess
import sys
import time

from infant_cry.common import ROOT, write_json


def main():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this bounded suite; refusing silent CPU fallback")
    directory = ROOT / "artifacts/suites/controlled_20261203"
    directory.mkdir(parents=True, exist_ok=False)
    order = [
        "01_frozen",
        "03_reduced_lr",
        "04_weighted_ce",
        "05_label_smoothing",
        "06_audio_augmentation",
        "02_partial_control",
    ]
    env = dict(
        os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    started = time.monotonic()
    results = []
    for name in order:
        if time.monotonic() - started > 42 * 60:
            break
        command = [
            sys.executable,
            "-m",
            "infant_cry.train",
            "--config",
            f"configs/experiments/controlled/{name}.yaml",
            "--set",
            "training.max_seconds=300",
            "--set",
            "training.evaluate_test=false",
        ]
        tick = time.monotonic()
        print("Starting", name, flush=True)
        with (directory / f"{name}.log").open("w") as log:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=420)
                status = "completed" if code == 0 else "failed"
            except subprocess.TimeoutExpired:
                import signal

                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=20)
                code = None
                status = "wall_timeout"
        results.append(
            {
                "configuration": name,
                "status": status,
                "exit_code": code,
                "wall_seconds": time.monotonic() - tick,
            }
        )
        write_json(directory / "status.json", results)
        print(json.dumps(results[-1]), flush=True)
    write_json(
        directory / "finished.json",
        {"wall_seconds": time.monotonic() - started, "results": results},
    )


if __name__ == "__main__":
    main()
