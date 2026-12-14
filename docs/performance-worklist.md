# GPU performance worklist

The [foundation baseline](../research/experiments/results/gpu-foundation.md) supplies the reference workloads. Preserve the numerical, ownership and explicit placement contracts; compare GPU execution and host costs separately. This worklist is temporary: remove completed items and delete the file when the milestone closes. Keep durable measurements in the experiment results and current contracts in the architecture.

| Priority | Target | Measurement and acceptance |
|---|---|---|
| 1 | Column reductions and parallel primitives | Measure split column sums, subgroup arithmetic and scans; preserve coalesced accesses and account for partial storage. Qualify representative shapes and explicit scheduling choices. |
| 2 | Solver dependencies | Isolate initialization, useful iterations and terminal slots. Reduce triangular panel latency and narrow-RHS underutilization; retain correct pivot, breakdown and residual contracts. |
| 3 | Dense contractions | Measure microtiles, register pressure, shared-memory traffic and native subgroup/matrix arithmetic. Compare ordinary, pitched/transposed and fused epilogues at equal numerical accuracy. |
| 4 | Sparse and ordering primitives | Measure irregular row lengths and locality, stable radix ranking/scatter, transpose and compaction. Preserve duplicate semantics and stable ordering; include topology preparation costs. |
| 5 | Native execution overhead | Measure resident batches, recording, submission, allocation and resource reuse. Compare repeated dependent and independent workloads without introducing hidden waits or copies. |

Use focused foundation suites while tuning; run the complete campaign on both APIs before accepting cumulative changes. Extend representative workloads when the current fixtures cannot distinguish competing designs. Compare multiple independent process medians and ranges, not isolated best samples. Additional hardware and instruction-specific variants require their own qualification; no arbitrary throughput threshold or implicit precision downgrade.

```powershell
python tools/benchmark_gpu.py --experiment foundation --suite campaign --backend both --runs 3 --baseline "build-evidence/<baseline-directory>"
```

The campaign builds once, qualifies numerical and asynchronous execution on each API, then measures 253 configurations per API. The original 107 are compared against the successful foundation baseline; the remaining configurations isolate solver phases and compare competing schedules on the current revision. The baseline directory must contain the successful manifest, raw CSVs and capability reports. Comparison reports retain actual CG/PCG iteration ranges; a speedup in a fixed recording budget is not necessarily an iteration speedup.
