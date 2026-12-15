"""Collect independent physical experiment results with persistent diagnostics."""
import argparse
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def write_json(path,value):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    temporary.replace(path)


def run_stage(name,command,directory,timeout,environment,report=None):
    stdout = directory/(name+".stdout.log")
    stderr = directory/(name+".stderr.log")
    start = perf_counter()
    status = {"name":name,"command":command,"stdout":stdout.name,"stderr":stderr.name,
              "started_utc":datetime.now(timezone.utc).isoformat()}
    with stdout.open("wb") as out,stderr.open("wb") as err:
        try:
            process = subprocess.run(command,cwd=ROOT,env=environment,
                                     stdout=out,stderr=err,timeout=timeout)
            status["returncode"] = process.returncode
        except (OSError,subprocess.TimeoutExpired) as exc:
            status["error"] = str(exc)
    status["wall_s"] = perf_counter()-start
    status["ended_utc"] = datetime.now(timezone.utc).isoformat()
    status["passed"] = status.get("returncode") == 0
    if report:
        status["report"] = report.name
        if status["passed"]:
            try:
                value = json.loads(report.read_text(encoding="utf-8"))
                if name != "platform":
                    records = value.get("results",[value])
                    if not records or not all(r.get("qualified") is True for r in records):
                        raise ValueError("missing successful physical qualification")
            except (OSError,ValueError,TypeError,AttributeError) as exc:
                status["passed"] = False
                status["error"] = str(exc)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",choices=["aie","vulkan","both"],default="both")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--iterations",type=int,default=20)
    parser.add_argument("--blocks",type=int,nargs="+",default=[1,16,64,256])
    parser.add_argument("--timeout",type=int,default=1800,help="seconds per experiment")
    args = parser.parse_args()
    if args.iterations < 1 or args.timeout < 1 or any(b<1 for b in args.blocks):
        parser.error("iterations, blocks and timeout must be positive")
    if len(set(args.blocks)) != len(args.blocks):
        parser.error("block counts must be distinct")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = (args.output or ROOT/"build-evidence"/stamp).resolve()
    directory.mkdir(parents=True,exist_ok=False)
    environment = os.environ.copy()
    environment["NPU_CACHE_HOME"] = str(directory/"aie-cache")
    environment["PYTHONUNBUFFERED"] = "1"
    environment.pop("PYTHONOPTIMIZE",None)
    packages = {d.metadata["Name"]:d.version for d in importlib.metadata.distributions()
                if d.metadata.get("Name") and any(s in d.metadata["Name"].lower()
                for s in ("aie","xrt","numpy","scipy","mpmath"))}
    revision = subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,
                              capture_output=True,text=True,check=True).stdout.strip()
    dirty = subprocess.run(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT,
                           capture_output=True,text=True,check=True).stdout
    manifest = {"started_utc":stamp,"target":args.target,"revision":revision,
                "tracked_worktree_changes":dirty,"host":platform.platform(),
                "python":sys.version,"python_executable":sys.executable,
                "packages":packages,"stages":[],"complete":False}
    manifest_path = directory/"manifest.json"
    write_json(manifest_path,manifest)
    print("Evidence:",directory,flush=True)

    def stage(name,script,arguments,physical_report=True):
        report = directory/(name+".json") if physical_report else None
        command = [sys.executable,str(ROOT/script),*arguments]
        if report:
            command += ["--output",str(report)]
        print(name,flush=True)
        result = run_stage(name,command,directory,args.timeout,environment,report)
        manifest["stages"].append(result)
        write_json(manifest_path,manifest)
        print("  PASS" if result["passed"] else "  FAIL (see logs)",flush=True)

    stage("platform","tools/collect_platform.py",["--target",args.target])
    if args.target in ("aie","both"):
        stage("gemm8","backends/aie/qualify.py",["--iterations",str(args.iterations)])
        for blocks in args.blocks:
            options = ["--blocks",str(blocks),"--iterations",str(args.iterations)]
            for mode in ("copy","mul16"):
                stage(f"aie-{mode}-{blocks}","backends/aie/characterize.py",options+["--mode",mode])
            stage(f"aie-gemm16-{blocks}","backends/aie/gemm16.py",options)
    stage("host-crt","research/experiments/crt.py",["--samples","1000","--iterations","3"],False)
    manifest["complete"] = True
    manifest["passed"] = all(s["passed"] for s in manifest["stages"])
    write_json(manifest_path,manifest)
    if not manifest["passed"]:
        raise SystemExit("One or more experiments failed; see "+str(manifest_path))


if __name__ == "__main__":
    main()
