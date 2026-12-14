# GPU performance worklist

Complete the native numerical execution foundation before expanding the operator families. The [foundation performance evidence](../research/experiments/results/gpu-foundation.md) defines the measured starting point; the [architecture](architecture.md) defines the contracts. This is a temporary closeout list. Remove completed items and delete the list at milestone completion.

## 1. General primitives and sparse ownership

- Retain packed segmented sums for short segments and ordinary sums for longer segments. The measured subgroup segmented scan and reduction candidates have no material advantage on the qualified adapter; review their remaining uses and remove unjustified implementations before final acceptance.
- Isolate the recurring Vulkan 65536-key, 16-bit radix timing population using the same stable-sort fixture, already provisioned workspace and separate pass timing. Repeat the medium-size vector cases with matched storage and timing boundaries. Keep qualification unchanged; retain unresolved variability in the evidence if no concrete defect is established.

## 2. Execution architecture and bounded performance work

- Review actual consumer paths for allocation and view lifetimes, placement and mapping, alignment, descriptor/binding costs, dependency tracking, async submission and workspace retirement. Provision persistent resources, numerical scratch and in-flight workspaces once for a bounded workload; separate provisioning and steady-state recording. Compare grouped native allocation with independent native buffers and reuse of provisioned storage in actual numerical compositions. Verify no native allocation, implicit transfer or wait enters repeated recording. Dynamic capacity growth belongs at explicit provisioning boundaries. Keep the existing explicit owner/borrower model; fix concrete defects and eliminate redundant work rather than introduce a general allocator, scheduler or graph abstraction.
- Measure resident dependent and independent batches, recording, submission/completion, allocation and reusable storage separately. Exercise cross-submission dependencies and retirement with real consumers. Account for live bytes and transfers, not only kernel time.
- Retain measured dense contraction, split-column and fused epilogue strategies. Address material reproducible regressions or demonstrated high-cost memory/dependency bottlenecks in the current operator set. Do not require universal schedule selection, peak throughput or arbitrary hardware thresholds.
- Review common mathematical types and public interfaces for unnecessary GPU-specific assumptions, inconsistent naming or ownership. Preserve native execution boundaries and explicit arithmetic/representation choices. No speculative common IR or unimplemented backend interface.

## 3. Final acceptance

- Complete a subtractive review of the cumulative changes: every retained kernel, schedule, allocation, synchronization operation, wrapper and test must have a concrete contract or measured purpose. Preserve independently qualified research paths with a stated reason for retention.
- Run core and installed-package consumer tests, shader/build qualification and both native physical numerical/asynchronous suites. Run the cumulative foundation campaign and the prepared sparse, batched solver and new indexed-reduction/lifecycle measurements on both APIs. Add focused evidence for changed execution paths. Preserve numerical and lifetime qualification; report unsupported capabilities and unmeasured hardware explicitly.
- Compare the original 107 cases with matched historical evidence; compare competing schedules within current runs. Retain medians, sample ranges, completed iterations, numerical checks and timing boundaries. Resolve material reproducible regressions attributable to this milestone; document unresolved timing variability rather than inventing causes or changing qualification.
- Update current contracts and durable performance evidence. Record genuinely outstanding research separately; remove completed worklist and avoid retaining alternate implementations solely for hypothetical future use.

```powershell
python tools/benchmark_gpu.py --experiment foundation --suite campaign --backend both --runs 3 --baseline "build-evidence/<baseline-directory>"
python tools/benchmark_gpu.py --experiment foundation --suite prepared-sparse --backend both --runs 3
python tools/benchmark_gpu.py --experiment foundation --suite batched-solvers --backend both --runs 3
```

The existing campaign measures 253 configurations per API after numerical and asynchronous qualification; the prepared sparse and batched solver suites add 120 and 18 configurations. Extend the measurement matrix only for concrete closeout changes. The baseline directory must contain a successful manifest, raw CSVs and matching capability reports. Use independent process medians and ranges; neither speedup nor a fixed iteration budget establishes equal numerical accuracy.

## Subsequent scope

Complex arithmetic and transforms, block-sparse and general batched contractions, eigensolvers, structured fields and spatial operators, nonlinear and temporal compositions, broader precision and new accelerator execution are subsequent numerical research. Preserve their requirements in current contracts where needed; implementation and qualification are not closeout gates.
