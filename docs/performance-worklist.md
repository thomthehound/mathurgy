# GPU performance worklist

Complete the native numerical execution foundation before expanding the operator families. The [foundation performance evidence](../research/experiments/results/gpu-foundation.md) defines the measured starting point; the [architecture](architecture.md) defines the contracts. This is a temporary closeout list. Remove completed items and delete the list at milestone completion.

## 1. Solver execution and numerical qualification

- Run the `reduction-completion` and `solver-completion` suites on both APIs to compare the qualified last-arrival gather variants, scalar CSR curvature-only and full completion schedules against the ordinary multipass recurrence. Include fused initialization and independent residual evaluation. Keep direct curvature and the existing recurrence contract unless an alternative is independently qualified.
- Eliminate avoidable terminal GPU work. Measure remaining command recording and dispatch overhead separately; zero-group indirect dispatch does not remove the recorded commands. Compare bounded resident and multipass schedules without host polling, hidden waits or unsupported cross-workgroup progress assumptions.
- Extend resident CG/PCG fixtures to varied SPD sparsity, conditioning, convergence histories and batch sizes. Check true residuals, solution error, independent status and breakdown; do not treat a budget or recursive residual as an accuracy guarantee.
- Retain the measured narrow triangular solve and 16-row Cholesky improvements; compare existing alternate panel schedules, retaining only justified implementations. New solver families and general factorizations are outside closeout.

## 2. General primitives and sparse ownership

- Establish indexed uint32 sum/min/max reduction contracts with explicit destination initialization or accumulation, producer-established index bounds, modulo sum and defined identities. Compare direct native atomic publication with destination-owned ordered reduction using existing ordering/segmentation machinery. Include an FP32 destination-owned sum with specified ordering and error contract; native floating atomics are capability-specific research, not a prerequisite.
- Qualify empty populations, repeated indices, unreferenced destinations, highly contended and dispersed keys, and repeated execution. Measure contention, preparation, temporary bytes and resident execution independently.
- Measure original CSR and sliced topology construction, coefficient preparation, allocation, explicit placement and resident refresh. Preserve separate topology/value ownership and both measured packing schedules. Improve mixed-row scheduling only where measured deficiencies justify a bounded change. No implicit conversion or mandatory compaction.
- Review existing scans, reductions, radix sorting and subgroup schedules. Investigate distinct timing populations and medium-size vector regressions using matched fixtures; remove redundant or consistently unproductive schedules without discarding independently justified capability paths.

## 3. Execution architecture and bounded performance work

- Review actual consumer paths for allocation and view lifetimes, placement and mapping, alignment, descriptor/binding costs, dependency tracking, async submission and workspace retirement. Keep the existing explicit owner/borrower model; fix concrete defects and eliminate redundant work rather than introduce a general allocator, scheduler or graph abstraction.
- Measure resident dependent and independent batches, recording, submission/completion, allocation and reusable storage separately. Exercise cross-submission dependencies and retirement with real consumers. Account for live bytes and transfers, not only kernel time.
- Retain measured dense contraction, split-column and fused epilogue strategies. Address material reproducible regressions or demonstrated high-cost memory/dependency bottlenecks in the current operator set. Do not require universal schedule selection, peak throughput or arbitrary hardware thresholds.
- Review common mathematical types and public interfaces for unnecessary GPU-specific assumptions, inconsistent naming or ownership. Preserve native execution boundaries and explicit arithmetic/representation choices. No speculative common IR or unimplemented backend interface.

## 4. Final acceptance

- Complete a subtractive review of the cumulative changes: every retained kernel, schedule, allocation, synchronization operation, wrapper and test must have a concrete contract or measured purpose. Preserve independently qualified research paths with a stated reason for retention.
- Run core and installed-package consumer tests, shader/build qualification and both native physical numerical/asynchronous suites. Run the cumulative foundation campaign and the prepared sparse, batched solver and new indexed-reduction/lifecycle measurements on both APIs. Add focused evidence for changed execution paths. Preserve numerical and lifetime qualification; report unsupported capabilities and unmeasured hardware explicitly.
- Compare the original 107 cases with matched historical evidence; compare competing schedules within current runs. Retain medians, sample ranges, completed iterations, numerical checks and timing boundaries. Resolve material reproducible regressions attributable to this milestone; document unresolved timing variability rather than inventing causes or changing qualification.
- Update current contracts and durable performance evidence. Record genuinely outstanding research separately; remove completed worklist and avoid retaining alternate implementations solely for hypothetical future use.

```powershell
python tools/benchmark_gpu.py --experiment foundation --suite campaign --backend both --runs 3 --baseline "build-evidence/<baseline-directory>"
python tools/benchmark_gpu.py --experiment foundation --suite prepared-sparse --backend both --runs 3
python tools/benchmark_gpu.py --experiment foundation --suite batched-solvers --backend both --runs 3
```

The existing campaign measures 259 configurations per API after numerical and asynchronous qualification; the prepared sparse and batched solver suites add 120 and 18 configurations. Extend the measurement matrix only for concrete closeout changes. The baseline directory must contain a successful manifest, raw CSVs and matching capability reports. Use independent process medians and ranges; neither speedup nor a fixed iteration budget establishes equal numerical accuracy.

## Subsequent scope

Complex arithmetic and transforms, block-sparse and general batched contractions, eigensolvers, structured fields and spatial operators, nonlinear and temporal compositions, broader precision and new accelerator execution are subsequent numerical research. Preserve their requirements in current contracts where needed; implementation and qualification are not closeout gates.
