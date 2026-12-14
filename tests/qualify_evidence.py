from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from qualify_hardware import run_stage
from benchmark_gpu import FOUNDATION_FIELDS, foundation_cases, read_foundation, compare_foundation

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    report = root/"probe.json"
    def stage(name,code,timeout=10):
        return run_stage(name,[sys.executable,"-c",code],root,timeout,os.environ.copy(),report)

    good = stage("success",f"from pathlib import Path; Path({str(report)!r}).write_text('{{\"qualified\":true}}')")
    if not good["passed"]:
        raise AssertionError(good)
    report.unlink()
    if stage("missing","pass")["passed"]:
        raise AssertionError("missing report accepted")
    bad = stage("failed","import sys; print('diagnostic',file=sys.stderr); sys.exit(2)")
    if bad["passed"] or bad["returncode"] != 2 or "diagnostic" not in (root/"failed.stderr.log").read_text():
        raise AssertionError(bad)
    report.write_text('{"qualified":false}',encoding="utf-8")
    if stage("unqualified","pass")["passed"]:
        raise AssertionError("unqualified result accepted")
    if stage("timeout","import time; time.sleep(5)",1)["passed"]:
        raise AssertionError("timeout accepted")
print("Evidence collection qualification passed")

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    baseline = root / "baseline"
    current = root / "current"
    baseline.mkdir()
    current.mkdir()
    manifest = {"complete": True, "passed": True, "experiment": "foundation",
                "suite": "gemv", "runs": 1, "host": "test", "configuration": "Release",
                "adapter": 0, "warmup_submissions_per_case": 1, "measured_submissions_per_case": 3}
    (baseline / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for directory in (baseline, current):
        (directory / "vk-capabilities.stdout.log").write_text("test device\n", encoding="utf-8")

    cases = foundation_cases("gemv")
    for directory, scale in ((baseline, 2), (current, 1)):
        with (directory / "vk-run-1.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(FOUNDATION_FIELDS)
            for key in sorted(cases):
                for sample in range(3):
                    writer.writerow((*key, sample, 0.01*scale, 0.02*scale, 0.03*scale, 0.05*scale, 0))

    raw = current / "vk-run-1.csv"
    groups, lines = read_foundation(raw, cases)
    compare_foundation(current, baseline, "vk", manifest, [groups])
    with (current / "vk.comparison.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != len(cases) or any(float(row["gpu_speedup"]) != 2 or
                                     float(row["wall_speedup"]) != 2 for row in rows):
        raise AssertionError("incorrect benchmark comparison")

    raw.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    try:
        read_foundation(raw, cases)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete suite accepted")

    (current / "vk-capabilities.stdout.log").write_text("different device\n", encoding="utf-8")
    try:
        compare_foundation(current, baseline, "vk", manifest, [groups])
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched device accepted")
print("Foundation benchmark evidence qualification passed")
