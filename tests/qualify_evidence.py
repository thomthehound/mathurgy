from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from qualify_hardware import run_stage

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
