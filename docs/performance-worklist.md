# GPU performance worklist

Complete the native numerical execution foundation before expanding the operator families. The [foundation performance evidence](../research/experiments/results/gpu-foundation.md) defines the measured starting point; the [architecture](architecture.md) defines the contracts. This is a temporary closeout list. Remove completed items and delete the list at milestone completion.

## Final acceptance

- Complete cumulative source review and core, installed-package consumer, shader/build, native physical numerical and asynchronous qualification on both APIs. Preserve the independently qualified optional completion schedules. Report unsupported native execution and unmeasured hardware explicitly.
- Run the cumulative foundation campaign (250 configurations per API) against the original 107 matched cases. Run prepared sparse (120), batched solver (18), indexed reduction (360), solver closeout (46) and sparse lifecycle (102) suites on both APIs. Use five independent processes per case; retain the existing provisioning, in-flight, placement, fusion and bandwidth evidence where the execution path is unchanged.
- Review process medians and ranges, completed iterations, numerical checks and timing boundaries. Resolve material reproducible regressions attributable to this milestone. The earlier radix and medium-size vector timing variability is unresolved; write-only fill has no demonstrated end-to-end deficiency.
- Update durable contracts and results, consolidate the completed evidence, and remove this worklist at milestone completion. Do not introduce new numerical families or speculative execution mechanisms.

```powershell
python tools/benchmark_gpu.py --experiment foundation --suite campaign --backend both --runs 5 --baseline "build-evidence/<baseline-directory>"
python tools/benchmark_gpu.py --experiment foundation --suite prepared-sparse --backend both --runs 5
python tools/benchmark_gpu.py --experiment foundation --suite batched-solvers --backend both --runs 5
python tools/benchmark_gpu.py --experiment foundation --suite indexed-reductions --backend both --runs 5
python tools/benchmark_gpu.py --experiment foundation --suite solver-closeout --backend both --runs 5
python tools/benchmark_gpu.py --experiment sparse-lifecycle --backend both --runs 5
```

The baseline directory must contain a successful manifest, raw CSVs and matching capability reports. Use independent process medians and ranges; neither speedup nor a fixed iteration budget establishes equal numerical accuracy.

## Subsequent scope

Complex arithmetic and transforms, block-sparse and general batched contractions, eigensolvers, structured fields and spatial operators, nonlinear and temporal compositions, broader precision and new accelerator execution are subsequent numerical research. Preserve their requirements in current contracts where needed; implementation and qualification are not closeout gates.
