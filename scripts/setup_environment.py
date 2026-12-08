"""Create an isolated Python 3.11/3.12 environment and install pinned requirements."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--cpu", action="store_true", help="Install matched CPU torch wheels first (Linux/Windows)"
    )
    args = p.parse_args()
    if not (3, 11) <= sys.version_info[:2] < (3, 13):
        p.exit(2, "Use Python 3.11 or 3.12 for this dependency set.\n")
    env = ROOT / ".venv"
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not args.check:
        if not python.exists():
            venv.EnvBuilder(with_pip=True).create(env)
        uv = shutil.which("uv")
        prefix = (
            [uv, "--cache-dir", str(ROOT / ".cache/uv"), "pip", "install", "--python", str(python)]
            if uv
            else [str(python), "-m", "pip", "install"]
        )
        if args.cpu and sys.platform != "darwin":
            subprocess.run(
                prefix
                + [
                    "--index-url",
                    "https://download.pytorch.org/whl/cpu",
                    "torch==2.9.1",
                    "torchaudio==2.9.1",
                ],
                check=True,
            )
        subprocess.run(prefix + ["-r", str(ROOT / "requirements.txt")], check=True)
    script = """import importlib.metadata as m, importlib.util, json, shutil, platform
packages = %r
versions={}
for p in packages:
 try: versions[p]=m.version(p)
 except m.PackageNotFoundError: versions[p]=None
hardware={"selected":"cpu", "torch_available":False}
try:
 import torch
 hardware={"torch_available":True,"cuda":torch.cuda.is_available(),"mps":torch.backends.mps.is_available(),"selected":"cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"}
except (ImportError,OSError) as e: hardware["error"]=type(e).__name__
print(json.dumps({"python":platform.python_version(),"platform":platform.platform(),"versions":versions,"hardware":hardware,"ffmpeg":shutil.which("ffmpeg")},indent=2))
""" % [
        line.split("==")[0]
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if "==" in line
    ]
    result = subprocess.run([str(python), "-c", script], capture_output=True, text=True, check=True)
    report = ROOT / "reports/environment.json"
    report.write_text(result.stdout)
    data = json.loads(result.stdout)
    missing = [k for k, v in data["versions"].items() if v is None]
    print(
        f"Python {data['python']}; device {data['hardware']['selected']}; missing packages: {', '.join(missing) or 'none'}"
    )
    print("FFmpeg: " + (data["ffmpeg"] or "not installed; see README system prerequisites"))
    return 2 if missing or not data["ffmpeg"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
