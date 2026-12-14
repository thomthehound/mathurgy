# GPU performance worklist

The [foundation baseline](../research/experiments/results/gpu-foundation.md) supplies the reference workloads. Preserve the numerical, ownership and explicit placement contracts; compare GPU execution and host costs separately. This worklist is temporary: remove completed items and delete the file when the milestone closes. Keep durable measurements in the experiment results and current contracts in the architecture.

| Priority | Target | Measurement and acceptance |
|---|---|---|
| 1 | Solver dependencies | Measure the physically qualified serial and cooperative last-arrival gathers against separate reduction dispatches. Qualify and measure scalar CSR curvature-only and full completion schedules against the unchanged multipass recurrence. The single-reduction host study identifies breakdown and accuracy constraints; retain direct curvature unless an alternative has an independently qualified numerical contract. Extend batched resident CG/PCG qualification to varied conditioning, convergence histories and larger populations; eliminate terminal multipass work. Measure fused scalar CSR initialization and independent residual evaluation, wider Cholesky panels and trailing updates. |
| 2 | Sparse and parallel primitive regressions | Retain the recovered wide SpMM performance; review subgroup schedules against their measured costs. Isolate radix timing modes and medium-size vector regressions. |
| 3 | Dense contractions | Retain measured tile and split-column strategies; improve large contractions and fused epilogues at equal numerical accuracy. |
| 4 | Sparse and ordering primitives | Retain the scalar and tiled packing schedules; measure host topology preparation, upload and padded storage. Retain ordinary CSR for irregular workloads. Improve mixed row scheduling without penalizing clustered long rows. Preserve duplicates and stable ordering. |
| 5 | Native execution overhead | Measure resident batches, recording, submission, allocation and resource reuse. Compare repeated dependent and independent workloads without introducing hidden waits or copies. |

Use focused foundation suites while tuning; run the complete campaign on both APIs before accepting cumulative changes. Extend representative workloads when the current fixtures cannot distinguish competing designs. Compare multiple independent process medians and ranges, not isolated best samples. Additional hardware and instruction-specific variants require their own qualification; no arbitrary throughput threshold or implicit precision downgrade.

```powershell
python tools/benchmark_gpu.py --experiment foundation --suite campaign --backend both --runs 3 --baseline "build-evidence/<baseline-directory>"
```

The campaign builds once, qualifies numerical and asynchronous execution on each API, then measures 259 configurations per API. The original 107 are compared against the successful foundation baseline; the remaining configurations isolate solver phases and compare competing schedules on the current revision. The baseline directory must contain the successful manifest, raw CSVs and capability reports. Comparison reports retain actual CG/PCG iteration ranges; a speedup in a fixed recording budget is not necessarily an iteration speedup.
