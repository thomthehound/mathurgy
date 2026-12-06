"""Capture raw accelerator capability reports for physical experiments."""
import argparse
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def capture(command):
    if not shutil.which(command[0]):
        raise RuntimeError("required executable not on PATH: "+command[0])
    completed = subprocess.run(command,capture_output=True,text=True,
                               encoding="utf-8",errors="replace",timeout=120)
    return {"command":command,"returncode":completed.returncode,
            "stdout":completed.stdout,"stderr":completed.stderr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",choices=["vulkan","aie","both"],default="both")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    commands = []
    if args.target in ("vulkan","both"):
        commands.append(["vulkaninfo"])
    if args.target in ("aie","both"):
        commands.append(["xrt-smi","examine"])
    reports = []
    for command in commands:
        try:
            reports.append(capture(command))
        except (RuntimeError,OSError,subprocess.TimeoutExpired) as exc:
            reports.append({"command":command,"error":str(exc)})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({
        "captured_utc":datetime.now(timezone.utc).isoformat(),
        "host":platform.platform(),"machine":platform.machine(),
        "python":sys.version,"reports":reports},indent=2),encoding="utf-8")
    if any(r.get("returncode") != 0 for r in reports):
        raise SystemExit("Capability collection failed; inspect "+str(args.output))


if __name__ == "__main__":
    main()
