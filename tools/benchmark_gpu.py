"""Build and measure resident GPU dot products; retain raw and summarized evidence."""
import argparse
import csv
import itertools
import math
import os
import platform
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from qualify_hardware import ROOT, run_stage, write_json

FIELDS = "operation,format,count,distribution,method,sample,gpu_ms,wall_ms,abs_error,reference,abs_product_sum".split(",")
CASES = set(itertools.product(
    ("fp16", "bf16", "fp32"), (1024, 65536, 1048576, 8388608),
    ("concentrated", "spread"), ("ordinary", "exact", "exact_round", "round_only")))
SAMPLES = 3


def summarize(stdout, directory, backend):
    lines = stdout.read_text(encoding="utf-8").splitlines()
    header = ",".join(FIELDS)
    start = lines.index(header)
    if lines.count(header) != 1:
        raise ValueError("duplicate benchmark header")
    reader = csv.DictReader(lines[start:])
    groups = {}
    for row in reader:
        if None in row or None in row.values() or row["operation"] != "dot":
            raise ValueError("malformed benchmark row")
        key = (row["format"], int(row["count"]), row["distribution"], row["method"])
        sample = int(row["sample"])
        values = [float(row[field]) for field in FIELDS[6:]]
        if key not in CASES or not 0 <= sample < SAMPLES or not all(map(math.isfinite, values)):
            raise ValueError("invalid benchmark sample")
        gpu, wall, error, reference, magnitude = values
        if gpu <= 0 or wall <= 0 or error < 0 or magnitude < 0 or (key[-1] == "exact" and error != 0):
            raise ValueError("invalid benchmark measurement")
        samples = groups.setdefault(key, {})
        if sample in samples:
            raise ValueError("duplicate benchmark sample")
        samples[sample] = values
    if set(groups) != CASES or any(len(samples) != SAMPLES for samples in groups.values()):
        raise ValueError("incomplete benchmark matrix")

    (directory / (backend + ".csv")).write_text("\n".join(lines[start:]) + "\n", encoding="utf-8")
    summarize_runs(directory, backend, [groups])
    return groups


def summarize_runs(directory, backend, runs):
    with (directory / (backend + ".summary.csv")).open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("format", "count", "distribution", "method", "runs", "samples",
                         "gpu_median_ms", "gpu_run_median_min_ms", "gpu_run_median_max_ms",
                         "gpu_sample_min_ms", "gpu_sample_max_ms", "wall_median_ms",
                         "gproducts_per_s", "max_abs_error"))
        for key in sorted(CASES):
            groups = [list(run[key].values()) for run in runs]
            gpu = [statistics.median(v[0] for v in group) for group in groups]
            wall = [statistics.median(v[1] for v in group) for group in groups]
            median = statistics.median(gpu)
            samples = [v for group in groups for v in group]
            writer.writerow((*key, len(runs), len(samples), median, min(gpu), max(gpu),
                             min(v[0] for v in samples), max(v[0] for v in samples),
                             statistics.median(wall),
                             "" if key[-1] == "round_only" else key[1] / (median * 1e6),
                             max(v[2] for v in samples)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build-gpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backend", choices=("d3d12", "vk", "both"), default="both")
    parser.add_argument("--adapter", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.adapter < 0 or args.timeout < 1 or args.runs < 1:
        parser.error("adapter must be nonnegative; timeout and runs must be positive")
    build = args.build_dir.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = (args.output or ROOT / "build-evidence" / ("dot-" + stamp)).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout
    manifest = {"started_utc": stamp, "revision": revision, "worktree_changes": dirty,
                "host": platform.platform(), "build_directory": str(build), "configuration": "Release",
                "adapter": args.adapter, "backend": args.backend, "runs": args.runs,
                "warmup_submissions_per_case": 1, "measured_submissions_per_case": SAMPLES,
                "stages": [], "complete": False}
    manifest_path = directory / "manifest.json"
    write_json(manifest_path, manifest)
    print("Evidence:", directory, flush=True)

    def stage(name, command, benchmark=False):
        groups = None
        result = run_stage(name, command, directory, args.timeout, os.environ.copy())
        if benchmark and result["passed"]:
            try:
                groups = summarize(directory / result["stdout"], directory, name)
                result["samples"] = name + ".csv"
                result["summary"] = name + ".summary.csv"
            except (OSError, ValueError, KeyError) as exc:
                result["passed"] = False
                result["error"] = str(exc)
        manifest["stages"].append(result)
        write_json(manifest_path, manifest)
        print(name + (": PASS" if result["passed"] else ": FAIL (see logs)"), flush=True)
        return result["passed"], groups

    if stage("build", ["cmake", "--build", str(build), "--config", "Release", "--parallel"])[0]:
        backends = ("d3d12", "vk") if args.backend == "both" else (args.backend,)
        executables = {b: str(build / "Release" / ("mathurgy-qualify-" + b + ".exe"))
                       for b in backends}
        results = {b: [] for b in backends}
        for backend in backends:
            stage(backend + "-capabilities", [executables[backend], "--capabilities", str(args.adapter)])
        for run in range(args.runs):
            order = backends if run % 2 == 0 else backends[::-1]
            for backend in order:
                passed, groups = stage(f"{backend}-run-{run + 1}",
                    [executables[backend], "--bench-dot", str(build / "shaders"), str(args.adapter)], True)
                if passed:
                    results[backend].append(groups)
        for backend, runs in results.items():
            if len(runs) == args.runs:
                summarize_runs(directory, backend, runs)
    manifest["complete"] = True
    manifest["passed"] = all(s["passed"] for s in manifest["stages"])
    write_json(manifest_path, manifest)
    if not manifest["passed"]:
        raise SystemExit("Benchmark failed; see " + str(manifest_path))


if __name__ == "__main__":
    main()
