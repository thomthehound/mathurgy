from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from qualify_hardware import run_stage
from benchmark_gpu import write_foundation_run_order
from benchmark_gpu import FOUNDATION_FIELDS, CAMPAIGN_SUITES, RETIRED_FACTOR_CASES, RETIRED_SUBGROUP_CASES, SEGMENTED_SCHEDULE_CASES, foundation_cases, read_foundation, compare_foundation
from benchmark_gpu import LIFECYCLE_FIELDS, LIFECYCLE_CASES, read_lifecycle, summarize_lifecycle_runs
from benchmark_gpu import PROVISION_FIELDS, PROVISION_CASES, read_provisioned, summarize_phase_runs
from benchmark_gpu import PLAN_FIELDS, PLAN_CASES, read_execution_plan
from benchmark_gpu import INFLIGHT_FIELDS, INFLIGHT_CASES, INFLIGHT_PLACEMENT_CASES, INFLIGHT_FUSION_CASES, read_inflight
from benchmark_gpu import SUSTAINED_FIELDS, SUSTAINED_CASES, GEMM_PREPARATION_FIELDS, GEMM_PREPARATION_CASES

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
                "adapter": 0, "warmup_submissions_per_case": 1, "measured_submissions_per_case": 3,
                "gpu_timestamp_boundaries": {"vk": "all_commands/all_commands", "d3d12": "end_query/end_query"}}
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
    ordered = dict(manifest, stages=[
        {"name":"vk-warmup-1", "passed":True, "started_utc":"2026-01-01T00:00:00+00:00", "wall_s":2.0},
        {"name":"vk-run-1", "passed":True, "started_utc":"2026-01-01T00:00:02+00:00", "wall_s":1.0}])
    warmup = read_foundation(baseline / "vk-run-1.csv", cases)[0]
    write_foundation_run_order(current, ordered, {"vk-warmup-1":warmup, "vk-run-1":groups})
    with (current / "foundation-run-order.csv").open(newline="", encoding="utf-8") as source:
        records = list(csv.DictReader(source))
    for phase, timing, part in (("warmup", .02, records[:len(cases)]), ("run", .01, records[len(cases):])):
        if (len(part) != len(cases) or [int(r["case_order"]) for r in part] != list(range(1,len(cases)+1))
                or any(r["phase"] != phase or float(r["gpu_median_ms"]) != timing for r in part)):
            raise AssertionError("incorrect chronological benchmark evidence")
    try:
        compare_foundation(current, baseline, "vk", dict(manifest, warmup_processes_per_run=1), [groups])
    except ValueError as exc:
        if "warm-up policy" not in str(exc):
            raise
    else:
        raise AssertionError("mismatched process warm-up policy accepted")
    try:
        compare_foundation(current, baseline, "vk",
                           dict(manifest, gpu_timestamp_boundaries={"vk": "top_of_pipe/bottom_of_pipe"}), [groups])
    except ValueError as exc:
        if "timestamp boundary convention" not in str(exc):
            raise
    else:
        raise AssertionError("mismatched timestamp convention accepted")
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

with TemporaryDirectory() as tmp:
    raw = Path(tmp) / "phases.csv"
    cases = foundation_cases("iterative-phases")
    if len(cases) != 3 * len(foundation_cases("iterative")) or cases & foundation_cases("all"):
        raise AssertionError("solver phase cases changed the foundation matrix")
    with raw.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(FOUNDATION_FIELDS)
        for key in sorted(cases):
            for sample in range(3):
                writer.writerow((*key, sample, 0.01, 0.02, 0.03, 0.05, int(key[0].endswith("_step"))))
    groups, lines = read_foundation(raw, cases)
    for i, line in enumerate(lines):
        if line.startswith("cg_step,"):
            lines[i] = line.rsplit(",", 1)[0] + ",0"
            break
    raw.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        read_foundation(raw, cases)
    except ValueError:
        pass
    else:
        raise AssertionError("zero completed steps accepted for active iteration")
print("Solver phase evidence qualification passed")

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    cases = foundation_cases("campaign")
    parts = [foundation_cases(suite) for suite in CAMPAIGN_SUITES]
    if len(cases) != 250 or len(cases) != sum(map(len, parts)) or cases != set.union(*parts):
        raise AssertionError("incorrect campaign workload matrix")
    baseline = root / "baseline"
    baseline.mkdir()
    manifest = {"complete": True, "passed": True, "experiment": "foundation",
                "suite": "all", "runs": 1, "host": "test", "configuration": "Release",
                "adapter": 0, "warmup_submissions_per_case": 1, "measured_submissions_per_case": 3,
                "gpu_timestamp_boundaries": {"vk": "all_commands/all_commands", "d3d12": "end_query/end_query"}}
    for directory in (root, baseline):
        (directory / "vk-capabilities.stdout.log").write_text("test device\n", encoding="utf-8")
    original = foundation_cases("all")

    def write_cases(directory, selected):
        with (directory / "vk-run-1.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(FOUNDATION_FIELDS)
            for key in sorted(selected):
                for sample in range(3):
                    writer.writerow((*key, sample, 0.01, 0.02, 0.03, 0.05,
                                     int(key[0] in ("cg", "pcg", "cg_step", "pcg_step", "cg_resident", "pcg_resident"))))

    write_cases(root, cases)
    groups, _ = read_foundation(root / "vk-run-1.csv", cases)
    # Compare the original baseline, the previous campaign with retired
    # schedules, and the current campaign with an explicit case matrix.
    for previous, selected in (
            (manifest, original),
            (dict(manifest, suite="campaign"),
             {case for case in cases if not (case in SEGMENTED_SCHEDULE_CASES and case[4] == 2)}
             | RETIRED_FACTOR_CASES | RETIRED_SUBGROUP_CASES),
            (dict(manifest, suite="campaign", cases=sorted(cases)), cases)):
        (baseline / "manifest.json").write_text(json.dumps(previous), encoding="utf-8")
        write_cases(baseline, selected)
        compare_foundation(root, baseline, "vk", dict(manifest, suite="campaign"), [groups])
        with (root / "vk.comparison.csv").open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        if len(rows) != len(original):
            raise AssertionError("campaign baseline comparison must cover the original matrix")
print("Full campaign evidence qualification passed")

with TemporaryDirectory() as tmp:
    raw = Path(tmp) / "batched.csv"
    cases = foundation_cases("batched-solvers")
    if len(cases) != 18 or cases & foundation_cases("campaign"):
        raise AssertionError("incorrect batched solver workload matrix")
    with raw.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(FOUNDATION_FIELDS)
        for key in sorted(cases):
            for sample in range(3):
                writer.writerow((*key, sample, 0.01, 0.02, 0.03, 0.05, key[2]*8))
    _, lines = read_foundation(raw, cases)
    for i, line in enumerate(lines):
        if line.startswith("cg_batch,64,32,"):
            lines[i] = line.rsplit(",", 1)[0] + ",31"
            break
    raw.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        read_foundation(raw, cases)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete batch iteration count accepted")
print("Batched solver evidence qualification passed")

with TemporaryDirectory() as tmp:
    raw = Path(tmp) / "completion.csv"
    for suite, size in (("solver-completion", 72), ("reduction-completion", 18), ("solver-closeout", 46)):
        cases = foundation_cases(suite)
        if len(cases) != size or len(foundation_cases("campaign")) != 250:
            raise AssertionError("incorrect completion workload matrix")
        with raw.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(FOUNDATION_FIELDS)
            for key in sorted(cases):
                iterations = 8 if key[0] in ("cg", "pcg", "cg_budget", "pcg_budget") else int(key[0].endswith("_step"))
                for sample in range(3):
                    writer.writerow((*key, sample, 0.01, 0.02, 0.03, 0.05, iterations))
        _, lines = read_foundation(raw, cases)
        raw.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        try:
            read_foundation(raw, cases)
        except ValueError:
            pass
        else:
            raise AssertionError("incomplete completion evidence accepted")
print("Completion experiment evidence qualification passed")

with TemporaryDirectory() as tmp:
    raw = Path(tmp) / "indexed.csv"
    cases = foundation_cases("indexed-reductions")
    if len(cases) != 360 or cases & foundation_cases("campaign"):
        raise AssertionError("incorrect indexed workload matrix")
    with raw.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(FOUNDATION_FIELDS)
        for key in sorted(cases):
            for sample in range(3):
                writer.writerow((*key, sample, 0.01, 0.02, 0.03, 0.05, 0))
    read_foundation(raw, cases)
print("Indexed reduction evidence qualification passed")

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    raw = root / "lifecycle.csv"
    if len(LIFECYCLE_CASES) != 102:
        raise AssertionError("incorrect lifecycle matrix")
    with raw.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(LIFECYCLE_FIELDS)
        for key in sorted(LIFECYCLE_CASES):
            for sample in range(3):
                writer.writerow((*key, sample, 4096, 4 if key[0]=="indexed_topology" and key[4]==3 else 0,
                                 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07))
    groups, data = read_lifecycle(raw)
    summarize_lifecycle_runs(root, "lifecycle", [groups])
    raw.write_text("\n".join(data[:-1]) + "\n", encoding="utf-8")
    try:
        read_lifecycle(raw)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete lifecycle evidence accepted")
print("Sparse lifecycle evidence qualification passed")

segments = foundation_cases("segmented-schedules")
if len(segments) != 15 or not segments <= foundation_cases("campaign"):
    raise AssertionError("incorrect segmented workload matrix")
radix = foundation_cases("radix-diagnostic")
if len(radix) != 13 or radix & foundation_cases("campaign"):
    raise AssertionError("incorrect radix diagnostic workload matrix")

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    raw = root / "provisioned.csv"
    if len(PROVISION_CASES) != 54:
        raise AssertionError("incorrect provisioned matrix")
    with raw.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(PROVISION_FIELDS)
        for key in sorted(PROVISION_CASES):
            size = key[1]*key[2]*4
            for sample in range(3):
                writer.writerow((*key, sample, (5 if key[4]==2 else 7)*size, 3*size, size, 5*size,
                                 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.13))
    groups, data = read_provisioned(raw)
    summarize_phase_runs(root, "provisioned", [groups], PROVISION_FIELDS, 4)
    raw.write_text("\n".join(data[:-1]) + "\n", encoding="utf-8")
    try:
        read_provisioned(raw)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete provisioned evidence accepted")
print("Provisioned execution evidence qualification passed")

for cases, count in ((INFLIGHT_CASES, 18), (INFLIGHT_PLACEMENT_CASES, 36), (INFLIGHT_FUSION_CASES, 18)):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = root / "inflight.csv"
        if len(cases) != count:
            raise AssertionError("incorrect in-flight matrix")
        with raw.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(INFLIGHT_FIELDS)
            for key in sorted(cases):
                size = key[1]*key[2]*4
                for sample in range(3):
                    slots = 1 if key[0].endswith("_fused_direct") else 2
                    writer.writerow((*key, sample, (3+slots*key[4])*size, 8*size,
                                     0 if key[0].endswith("_direct") else 8*size,
                                     "vk:3", 0.01, 0.02, 0.03, 0.07, 0.04))
        groups, data = read_inflight(raw, cases, "vk")
        summarize_phase_runs(root, "inflight", [groups], INFLIGHT_FIELDS, 4)
        raw.write_text("\n".join(data[:-1]) + "\n", encoding="utf-8")
        try:
            read_inflight(raw, cases, "vk")
        except ValueError:
            pass
        else:
            raise AssertionError("incomplete in-flight evidence accepted")
print("In-flight execution evidence qualification passed")

for fields, cases in ((SUSTAINED_FIELDS, SUSTAINED_CASES),
                      (GEMM_PREPARATION_FIELDS, GEMM_PREPARATION_CASES)):
    with TemporaryDirectory() as tmp:
        raw = Path(tmp) / "sustained.csv"
        selected = {("sustained_gemm", 128, 128, 1, 4), ("sustained_gemm", 128, 128, 128, 1)}
        if not selected <= cases:
            raise AssertionError("incorrect submission timing cases")
        preparation = fields == GEMM_PREPARATION_FIELDS
        size = 128*128*4
        with raw.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(fields)
            for key in sorted(selected):
                probe = 0.01 if key[3] == 1 else 0.0
                for sample in range(3):
                    writer.writerow((*key, sample, (130+int(preparation))*size, 128*size, 128*size,
                                     "vk:3", 0.01, 0.03, 0.02, 0.07, 0.04, 0.05, 0.04, 0,
                                     probe, 0.03-probe, *([0.01] if preparation else [])))
        groups, lines = read_inflight(raw, selected, "vk", fields)
        values = lines[1].split(",")
        values[fields.index("submit_call_ms")] = "0.025"
        lines[1] = ",".join(values)
        raw.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            read_inflight(raw, selected, "vk", fields)
        except ValueError:
            pass
        else:
            raise AssertionError("inconsistent submission timing accepted")
print("Sustained execution submission timing qualification passed")


fourier_cases = foundation_cases("fourier")
if len(fourier_cases) != 162 or fourier_cases & foundation_cases("campaign"):
    raise AssertionError("Fourier benchmark matrix mismatch")

real_fourier_cases = foundation_cases("real-fourier")
if len(real_fourier_cases) != 254 or real_fourier_cases & (fourier_cases | foundation_cases("campaign")):
    raise AssertionError("real Fourier benchmark matrix mismatch")

nd_fourier_cases = foundation_cases("nd-fourier")
if len(nd_fourier_cases) != 200 or nd_fourier_cases & (fourier_cases | real_fourier_cases | foundation_cases("campaign")):
    raise AssertionError("multidimensional Fourier benchmark matrix mismatch")

dense_solver_cases = foundation_cases("dense-solvers")
if len(dense_solver_cases) != 45 or dense_solver_cases & foundation_cases("campaign"):
    raise AssertionError("dense solver benchmark matrix mismatch")
with TemporaryDirectory() as tmp:
    raw = Path(tmp) / "dense.csv"
    with raw.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(FOUNDATION_FIELDS)
        for key in sorted(dense_solver_cases):
            iterations = 5 * key[3] if key[0] in ("dense_symmetric", "dense_hermitian", "dense_generalized") else 0
            for sample in range(3):
                writer.writerow((*key, sample, 0.01, 0.02, 0.03, 0.05, iterations))
    _, lines = read_foundation(raw, dense_solver_cases)
    for operation, invalid in (("dense_symmetric", 31), ("dense_hermitian", 1025),
                               ("dense_generalized", 0), ("dense_qr_solve", 1)):
        bad = lines.copy()
        index = next(i for i, line in enumerate(bad)
                     if line.split(",")[0] == operation and line.split(",")[3] == "32")
        bad[index] = bad[index].rsplit(",", 1)[0] + "," + str(invalid)
        raw.write_text("\n".join(bad) + "\n", encoding="utf-8")
        try:
            read_foundation(raw, dense_solver_cases)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid dense solver iteration count accepted")
print("Dense solver evidence qualification passed")
precision_cases = foundation_cases("precision")
if len(precision_cases) != 24 or precision_cases & foundation_cases("campaign"):
    raise AssertionError("precision benchmark matrix mismatch")
spatial_cases = foundation_cases("spatial")
if len(spatial_cases) != 108 or spatial_cases & foundation_cases("campaign"):
    raise AssertionError("spatial benchmark matrix mismatch")

block_sparse_cases = foundation_cases("block-sparse")
if len(block_sparse_cases) != 64 or block_sparse_cases & foundation_cases("campaign"):
    raise AssertionError("block sparse benchmark matrix mismatch")

field_poisson_cases = foundation_cases("field-poisson")
if len(field_poisson_cases) != 22 or field_poisson_cases & foundation_cases("campaign"):
    raise AssertionError("matched field Poisson benchmark matrix mismatch")

poisson_cases = foundation_cases("poisson")
if len(poisson_cases) != 50 or poisson_cases & (nd_fourier_cases | foundation_cases("campaign")):
    raise AssertionError("periodic Poisson benchmark matrix mismatch")

complex_cases = foundation_cases("complex")
if len(complex_cases) != 54 or complex_cases & foundation_cases("campaign"):
    raise AssertionError("complex benchmark matrix mismatch")

bandwidth = foundation_cases("bandwidth")
if len(bandwidth) != 28 or bandwidth & foundation_cases("campaign"):
    raise AssertionError("incorrect bandwidth workload matrix")

periodic_pair_cases = foundation_cases("periodic-pairs")
if len(periodic_pair_cases) != 36 or periodic_pair_cases & foundation_cases("campaign"):
    raise AssertionError("periodic pair benchmark matrix mismatch")

periodic_full_cases = foundation_cases("periodic-full-schedules")
if len(periodic_full_cases) != 24 or len(periodic_full_cases & periodic_pair_cases) != 12:
    raise AssertionError("periodic full schedule matrix mismatch")

from benchmark_gpu import OVERLAP_STREAM_CASES
with TemporaryDirectory() as tmp:
    raw = Path(tmp) / "overlap-stream.csv"
    with raw.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(INFLIGHT_FIELDS)
        for key in sorted(OVERLAP_STREAM_CASES):
            operation, length, hop, frames, capacity = key
            direct = operation.endswith("_direct")
            fb, rb = 8*length, 8*hop
            sizes = (2*fb+capacity*(fb+(0 if direct else rb)), capacity*rb,
                     2*frames*fb+(0 if direct else 2*(frames+3)*rb))
            for sample in range(3):
                writer.writerow((*key, sample, *sizes, "vk:0", .01, .02, .03, .1, .01))
    read_inflight(raw, OVERLAP_STREAM_CASES, "vk")
    try:
        read_inflight(raw, OVERLAP_STREAM_CASES, "d3d12")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted Vulkan placement for D3D12")
    lines = raw.read_text(encoding="utf-8").splitlines()
    wrong = [lines[0]]
    for line in lines[1:]:
        row = line.split(",")
        row[9] = "d3d12:write_back" if row[0].endswith("_direct") else "d3d12:readback"
        wrong.append(",".join(row))
    raw.write_text("\n".join(wrong)+"\n", encoding="utf-8")
    read_inflight(raw, OVERLAP_STREAM_CASES, "d3d12")
    try:
        read_inflight(raw, OVERLAP_STREAM_CASES, "vk")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted D3D12 placement for Vulkan")
    row = lines[-1].split(",")
    row[8] = str(int(row[8])+4)
    raw.write_text("\n".join(lines[:-1]+[",".join(row)])+"\n", encoding="utf-8")
    try:
        read_inflight(raw, OVERLAP_STREAM_CASES, "vk")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted incorrect overlap stream transfer volume")

attention_cases = foundation_cases("attention")
if len(attention_cases) != 54 or attention_cases & foundation_cases("campaign"):
    raise AssertionError("attention benchmark matrix mismatch")

nonlinear_cases = foundation_cases("nonlinear")
if len(nonlinear_cases) != 33 or nonlinear_cases & foundation_cases("campaign"):
    raise AssertionError("nonlinear benchmark matrix mismatch")

regime_cases = foundation_cases("spatial-regime")
if len(regime_cases) != 12 or regime_cases & foundation_cases("spatial"):
    raise AssertionError("spatial regime benchmark matrix mismatch")

# A real collector subprocess can fail independently of completed benchmark
# evidence. Its result must survive context exit without suppressing summaries.
from benchmark_gpu import performance_trace
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    for code, expected, exit_code in (("print('{}')", True, 0),
                                      ("import sys; print('counter failure', file=sys.stderr); sys.exit(7)", False, 7),
                                      ("pass", False, 0)):
        with performance_trace(root, [sys.executable, "-c", code]) as trace:
            pass
        if trace["passed"] != expected or trace["returncode"] != exit_code or (root / "performance-counters.stop").exists():
            raise AssertionError("incorrect trace completion status")
        if (not expected) != ("error" in trace):
            raise AssertionError("incorrect trace failure diagnosis")
        if exit_code and "counter failure" not in (root / trace["stderr"]).read_text(encoding="utf-8"):
            raise AssertionError("missing collector error output")

# Both transition sequences use the same phase and probe matrix;
# only the prelude kernel differs. Every sample is retained.
direct_transition=foundation_cases("spatial-transition-direct")
tiled_transition=foundation_cases("spatial-transition-tiled")
probes={("spatial_transition_probe",192,256,16,phase) for phase in range(16)}
for kind,cases in (("direct",direct_transition),("tiled",tiled_transition)):
    expected=probes | {("spatial_transition_"+kind,192,256,depth,phase)
                       for phase,depth in [(1,1),(2,8),*((p,32) for p in range(3,13))]}
    if cases!=expected or cases & foundation_cases("spatial"):
        raise AssertionError("spatial transition benchmark matrix mismatch")
if (direct_transition & tiled_transition) != probes:
    raise AssertionError("spatial transition probe controls differ")

recovery_cases = foundation_cases("spatial-recovery")
if recovery_cases != {("spatial_recovery_probe",192,256,16,phase) for phase in range(9)}:
    raise AssertionError("spatial recovery benchmark matrix mismatch")

minimal_recovery_cases = foundation_cases("spatial-recovery-minimal")
if minimal_recovery_cases != {("spatial_recovery_minimal_probe",192,256,16,phase) for phase in range(10)}:
    raise AssertionError("minimal spatial recovery benchmark matrix mismatch")

context_recovery_cases = foundation_cases("spatial-recovery-context")
if context_recovery_cases != {("spatial_recovery_context_probe",192,256,16,phase) for phase in range(12)}:
    raise AssertionError("context spatial recovery benchmark matrix mismatch")

queue_recovery_cases = foundation_cases("spatial-recovery-queues")
if queue_recovery_cases != {("spatial_recovery_queues_probe",192,256,16,phase) for phase in range(18)}:
    raise AssertionError("queue spatial recovery benchmark matrix mismatch")

lifetime_recovery_cases = foundation_cases("spatial-recovery-lifetime")
if lifetime_recovery_cases != {("spatial_recovery_lifetime_probe",192,256,16,phase) for phase in range(24)}:
    raise AssertionError("lifetime spatial recovery benchmark matrix mismatch")

release_recovery_cases = foundation_cases("spatial-recovery-release")
if release_recovery_cases != {("spatial_recovery_release_probe",192,256,16,phase) for phase in range(36)}:
    raise AssertionError("release spatial recovery benchmark matrix mismatch")

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    raw = root / "execution-plan.csv"
    rows = []
    if len(PLAN_CASES) != 36:
        raise AssertionError("incorrect execution plan matrix")
    for key in sorted(PLAN_CASES):
        size = key[1]*key[2]*4
        for sample in range(3):
            rows.append([*key, sample, (3 if key[4] & 1 else 5)*size, 3*size,
                         0.1, 0.001 if key[4] & 2 else 0., 0.1, 0.01, 0.12, 0.13, 0.05])

    def write_plan(samples):
        with raw.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(PLAN_FIELDS)
            writer.writerows(samples)

    write_plan(rows)
    groups, _ = read_execution_plan(raw)
    summarize_phase_runs(root, "execution-plan", [groups, groups], PLAN_FIELDS, 2)
    with (root / "execution-plan.summary.csv").open(newline="", encoding="utf-8") as stream:
        summary = list(csv.DictReader(stream))
    if len(summary) != len(PLAN_CASES) or any(int(row["samples"]) != 6 for row in summary):
        raise AssertionError("incorrect execution plan summary")

    invalid_scratch = rows[0].copy()
    invalid_scratch[6] += 4
    invalid_binding = rows[0].copy()
    invalid_binding[9] = 0.001
    invalid_wall = rows[0].copy()
    invalid_wall[13] = 0.01
    for samples in (rows[:-1], rows+[rows[0]], [invalid_scratch]+rows[1:],
                    [invalid_binding]+rows[1:], [invalid_wall]+rows[1:]):
        write_plan(samples)
        try:
            read_execution_plan(raw)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid execution plan evidence accepted")
