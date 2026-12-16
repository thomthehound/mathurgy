# Native GPU foundation performance

## Qualified baseline

Physical measurements on 2026-12-14: AMD Radeon 8060S, Windows 11 build 26300, Release, adapter 0 on both APIs. D3D12 reports shader model 6.8, UMA without cache-coherent UMA, and wave widths 32–64. Vulkan reports API 1.4.359, subgroup width 64 and supported widths 32–64. The ordinary foundation benchmark does not request optional cooperative matrix execution.

| Campaign (UTC) | Configurations per API | Independent runs per API | Validated timed samples, both APIs |
|---|---:|---:|---:|
| 05:25 | 75 | 3 | 1,350 |
| 05:32 | 107 | 3 | 1,926 |

Both campaigns completed successfully with no build warnings or nonempty error logs. The second adds solver benchmarks without changing production kernels. Each configuration has one warmup and three measured submissions per process. API order alternates between runs. Numerical validation, allocation, preparation and readback are excluded from timing. CG/PCG includes initialization and all 32 recorded iteration slots; actual iteration counts are reported separately. Cholesky factorization and repeated-factor solves are timed separately.

Reproduce with:

```powershell
python tools/benchmark_gpu.py --experiment foundation --backend both --runs 3
```

The collector retains capability reports, raw samples, manifests and per-run/aggregate summaries. The tables below record the 05:32 campaign's median of process medians. Ranges are the minimum and maximum process medians, not confidence intervals. Aggregates were checked against the individual samples.

## Ordinary numerical operations

GPU time in microseconds.

| Operation | Extent | D3D12 | Vulkan |
|---|---|---:|---:|
| AXPBY | 8,388,608 | 457.24 | 458.36 |
| Dot | 8,388,608 | 287.08 | 285.80 |
| Exclusive scan | 1,048,576 | 31.32 | 28.80 |
| Radix sort, 8 bits | 1,048,576 | 110.76 | 110.88 |
| Radix sort, 16 bits | 1,048,576 | 232.12 | 231.60 |
| Radix sort, 32 bits | 1,048,576 | 476.96 | 468.60 |
| GEMM | 1024 × 1024 × 1024 | 452.64 | 368.52 |
| GEMV | 4096 × 256 | 7.36 | 7.76 |
| GEMV, transpose | 4096 × 256 physical | 86.00 | 78.00 |

AXPBY reaches approximately 220 GB/s of logical operand traffic (three FP32 vectors); dot reaches approximately 234 GB/s (two vectors). These are effective rates, not measured physical memory bandwidth. GEMM reaches 4.74 and 5.83 TFLOPS respectively, counting two operations per multiply-accumulate. Full-width radix sorting processes about 2.2 billion keys/s on both APIs. Bounded-domain sorting benefits from avoiding unnecessary digit passes.

Transposed GEMV on the tall matrix is 11.7 and 10.1 times slower than the corresponding row-oriented contraction. The column-oriented kernel exposes only 16 workgroups for 256 output columns. Splitting the reduction dimension is a candidate for improving occupancy without sacrificing coalesced access.

Small contractions are dominated by synchronous submission and completion costs: the 4096 × 256 GEMV has median host wall times of 49.7 and 47.7 microseconds despite less than 8 microseconds of queue execution. Resident dependent sequences should be evaluated separately from synchronous calls.

## CSR row scheduling

32,768 rows, fixed stored entries per row. GPU time in microseconds.

| Entries per row | Lanes per row | D3D12 | Vulkan |
|---:|---:|---:|---:|
| 3 | 1 | 3.40 | 4.40 |
| 3 | 8 | 4.24 | 6.40 |
| 3 | 32 | 12.56 | 23.48 |
| 3 | 128 | 44.48 | 90.32 |
| 17 | 1 | 93.16 | 94.76 |
| 17 | 8 | 11.04 | 15.16 |
| 17 | 32 | 13.12 | 24.24 |
| 17 | 128 | 45.28 | 92.32 |
| 129 | 1 | 1347.44 | 1344.60 |
| 129 | 8 | 204.76 | 159.32 |
| 129 | 32 | 66.12 | 94.68 |
| 129 | 128 | 84.56 | 155.68 |

The best measured schedule for these three row widths is respectively one, eight and 32 lanes on both APIs. The one-lane path is 13.1 and 20.5 times faster than the workgroup path at three entries per row; at 129 entries the 32-lane path is approximately 20.4 and 14.2 times faster than the one-lane path. Preserve explicit schedules. These fixed-width cases do not establish optimal schedules for irregular distributions, locality, other sizes or architectures.

## Iterative and direct solvers

CG and Jacobi PCG solve the same diagonally dominant tridiagonal SPD system with independent solution and residual checks. GPU time in microseconds, including initialization and the 32-slot budget.

| Rows | Representation / schedule | CG D3D12 | CG Vulkan | PCG D3D12 | PCG Vulkan | Completed CG / PCG iterations |
|---:|---|---:|---:|---:|---:|---|
| 1024 | Dense | 231.16 | 230.60 | 220.88 | 220.16 | 10 / 9 |
| 1024 | CSR, 1 lane | 125.44 | 133.40 | 122.92 | 131.76 | 10 / 9 |
| 32768 | CSR, 1 lane | 129.00 | 147.20 | 131.60 | 153.12 | 9 / 9 |
| 65535 | CSR, 1 lane | 179.48 | 229.24 | 193.96 | 245.36 | 9 / 9 |
| 65535 | CSR, 8 lanes | 209.84 | 265.64 | 217.68 | 279.88 | 9 / 9 |
| 65535 | CSR, 128 lanes | 1025.44 | 1948.32 | 1034.24 | 1960.88 | 9 / 9 |

For scalar CSR CG at 65,535 rows, host recording medians are 89.6 and 53.3 microseconds; total wall times are 330.5 and 334.3 microseconds. Terminal slots retain recorded command and scalar-control overhead. The batch time divided by completed iterations is not an isolated iteration cost. PCG does not necessarily accelerate a well-conditioned system; the result depends on preconditioner cost and its effect on convergence.

Direct solver GPU time in microseconds:

| Rows | Operation / RHS columns | D3D12 | Vulkan |
|---:|---|---:|---:|
| 64 | Factor | 47.60 | 42.92 |
| 256 | Factor | 229.36 | 216.44 |
| 1024 | Factor | 1237.96 | 1319.40 |
| 1024 | Solve, 1 | 957.92 | 1107.40 |
| 1024 | Solve, 32 | 986.00 | 1145.04 |
| 1024 | Solve, 128 | 1084.56 | 1361.92 |

Factorization and reuse of the resident factor pass the exact fixture checks. The 1024-row triangular solve contains 254 dependent panel/update dispatches for the two substitutions. The modest cost increase from one to 128 RHS columns is consistent with substantial panel/dependency overhead. Separate panel and update timing is needed to attribute the cost precisely.

## Repeatability and limits

| Workload | D3D12 run-median range (µs) | Vulkan run-median range (µs) |
|---|---:|---:|
| AXPBY, 8.39M | 455.44–478.68 | 432.88–460.92 |
| GEMM, 1024³ | 451.96–453.40 | 368.00–716.36 |
| Radix, 32-bit, 1.05M | 475.44–477.36 | 467.56–834.40 |
| GEMV, tall transpose | 85.92–87.08 | 74.96–78.28 |
| CSR CG, 65535, 1 lane | 179.28–183.40 | 229.24–229.56 |
| Cholesky, 1024 | 1228.08–1242.16 | 1316.84–1320.44 |

Some Vulkan cases exhibit substantial interprocess variation. Even with unchanged numerical kernels, the two campaigns differ in some timings: the first Vulkan three-entry SpMV workgroup median is 46.48 microseconds versus 90.32 in the second. Clock, cache, driver or execution-mode explanations remain unestablished. Compare repeated runs and matched configuration rather than selecting the fastest observation. These measurements establish a single-adapter baseline, not cross-device qualification, peak utilization or speedup over an earlier implementation.


## Split transposed GEMV

The 256-row tiled column reduction was measured against the focused 06:02 foundation campaign on the same adapter. Both 06:11 and 06:13 campaigns passed all 144 timed numerical samples. Each entry is the median of three process medians, in microseconds.

| Physical matrix | API | Foundation | First split campaign | Repeat split campaign |
|---|---|---:|---:|---:|
| 4096 × 256 | D3D12 | 86.52 | 2.12 | 7.60 |
| 4096 × 256 | Vulkan | 74.68 | 6.64 | 6.76 |
| 2048 × 2048 | D3D12 | 45.36 | 27.12 | 24.96 |
| 2048 × 2048 | Vulkan | 41.28 | 26.28 | 26.08 |

Both passes are included in the timing; the tall case uses 16 KiB of reusable partial storage. Its D3D12 individual samples span 2.08–8.04 microseconds in both campaigns, with an unresolved bimodal distribution. The repeat campaign establishes approximately 11-fold median GPU acceleration on both APIs, with wall-time acceleration of 2.48 and 2.85 respectively. Other GEMV configurations retain their original schedule and comparable GPU timing. The measurements do not establish a general tile-size optimum or automatic strategy-selection threshold.

## Cumulative optimization campaign

The 07:18 campaign completed physical numerical and asynchronous qualification on both APIs, followed by 253 configurations per API, three independent processes and 4,554 validated timed submissions. The same adapter and capability reports matched the 05:32 baseline. Both asynchronous fixtures passed cross-submission dependencies and workspace reuse. No standard-error logs were nonempty. Times below are medians of process medians in microseconds.

| Workload | D3D12 baseline → current | Vulkan baseline → current |
|---|---:|---:|
| GEMV transpose, 4096 × 256 | 86.00 → 7.68 | 78.00 → 7.08 |
| GEMV transpose, 2048 × 2048 | 45.36 → 26.76 | 40.88 → 26.52 |
| GEMM, 1024³ | 452.64 → 422.48 | 368.52 → 275.48 |
| SpMM, 1024 rows, 16 RHS, 17 entries/row | 5.04 → 3.92 | 7.92 → 4.28 |
| Cholesky solve, 1024 rows, 1 RHS | 957.92 → 510.52 | 1107.40 → 520.12 |
| Cholesky solve, 1024 rows, 32 RHS | 986.00 → 987.08 | 1145.04 → 1145.72 |
| Cholesky factor, 1024 rows | 1237.96 → 1236.68 | 1319.40 → 1319.32 |

For the narrow 1024-row solve, recording time fell from 62.6 to 16.4 µs on D3D12 and 58.8 to 15.7 µs on Vulkan; wall time fell from 1111.2 to 612.2 and 1236.1 to 590.7 µs. Factorization was unchanged. The tall transposed GEMV again exhibited D3D12 timing variation (process medians 2.12, 7.68, 7.96 µs); the median acceleration is approximately 11-fold on both APIs.

### Schedule comparisons

Paired measurements within the current campaign, GPU time in µs:

| Workload / schedule | D3D12 | Vulkan |
|---|---:|---:|
| GEMM 128³, 32 / 64 tile | 6.28 / 13.28 | 6.20 / 11.32 |
| GEMM 512³, 32 / 64 tile | 65.96 / 60.08 | 104.88 / 68.08 |
| GEMM 1024³, 32 / 64 tile | 441.20 / 420.64 | 756.84 / 477.96 |
| Matrix column sum 4096 × 256, direct / split | 86.08 / 7.92 | 78.00 / 6.92 |
| Matrix column sum 2048², direct / split | 44.80 / 25.04 | 40.92 / 26.20 |
| Matrix column sum 256 × 4096, direct / split | 6.48 / 7.16 | 6.36 / 6.96 |
| uint32 sum 8.39M, shared / subgroup | 48.40 / 49.84 | 77.20 / 83.28 |
| FP32 sum 8.39M, shared / subgroup | 48.00 / 49.84 | 78.04 / 82.24 |
| FP32 dot 8.39M, shared / subgroup | 285.72 / 284.32 | 274.72 / 275.04 |
| Exclusive scan 1.05M, shared / subgroup | 29.68 / 41.28 | 42.08 / 64.92 |

The wider GEMM tile is useful for large square contractions but loses on small and narrow shapes. The Vulkan 1024³ paired timings differ substantially from the same shapes in the foundation portion of this campaign; exact acceleration is execution-condition dependent. Split column reductions give consistent gains for tall and square matrices, not for the wide 256 × 4096 case.

The subgroup reduction implementation does not improve bulk throughput on this adapter. The ordered native scan is consistently slower at 1.05M elements despite eliminating workgroup barriers; segmented scan performance was not isolated. These measurements do not support making the new subgroup schedules defaults. Reduced synchronization alone is not evidence of increased throughput.

### Irregular sparse scheduling

65,535 rows, GPU time in µs. The fixed-width column lists the fastest measured fixed-width schedule.

| Distribution | D3D12 adaptive / best fixed | Vulkan adaptive / best fixed |
|---|---:|---:|
| Isolated 1024-entry rows | 32.68 / 35.52 (32 lanes) | 47.60 / 64.32 (32 lanes) |
| Clustered 129-entry rows | 145.20 / 26.76 (32 lanes) | 171.12 / 44.16 (8 lanes) |
| Alternating empty and 129-entry rows | 119.96 / 85.36 (32 lanes) | 301.44 / 153.08 (32 lanes) |

At 32,768 rows with isolated long rows, adaptive execution takes 13.96 and 23.20 µs versus 21.08 and 37.16 µs for the best fixed-width schedule. Its local serial handling of multiple long rows limits performance on clustered and alternating distributions. It remains a specialized schedule, not a universal replacement.

### Iteration phases

Scalar CSR at 65,535 rows, GPU time in µs:

| Phase | CG D3D12 / Vulkan | PCG D3D12 / Vulkan |
|---|---:|---:|
| Initialization | 8.28 / 12.88 | 9.40 / 13.48 |
| First active step | 12.40 / 17.88 | 13.44 / 19.72 |
| 32 terminal slots | 83.48 / 87.08 | 83.56 / 87.08 |

The terminal batch completes zero iterations and preserves the solution and public state exactly. CG terminal recording costs 104.4 and 74.4 µs; terminal wall times are 247.8 and 219.9 µs. All foundation CG/PCG iteration counts remain identical to the baseline. Terminal dispatch and recording costs remain a substantial optimization target.

### Regressions and repeatability

The 257-column, 17-entry SpMM case on D3D12 regressed from 15.96 to 21.00 µs, with separated sample ranges (15.88–16.16 vs 20.56–21.32). The changed wide schedule needs investigation. Vulkan does not exhibit the same consistent regression. The shared-memory exclusive scan is slightly slower than the historical baseline despite fewer barriers; the large D3D12 scan changes from 31.32 to 32.40 µs.

The apparent five-fold D3D12 regression for 65,536-key 16-bit radix sort is not a uniform change: both campaigns contain fast samples near 29–30 µs and slow samples near 140–147 µs. Their population frequencies differ. Treat the timing modes as unresolved, not as evidence of a five-fold algorithmic slowdown. Small vector timings also exhibit distinct timing populations. The campaign establishes numerical qualification and workload-specific performance on one adapter, not a general hardware selection policy.

## Ownership and prepared sparse campaign

The 17:49 and 17:50 UTC campaigns on 2026-12-14 passed physical numerical and asynchronous qualification and 6,390 timed numerical submissions across both APIs (259 foundation and 96 prepared sparse configurations per API, three processes, three measured submissions). The adapter and capability reports matched the original foundation evidence. Timings below are medians of process medians in microseconds. The original 107-case comparison retains identical completed iteration ranges.

| Workload | D3D12 baseline → current | Vulkan baseline → current |
|---|---:|---:|
| GEMV transpose, 4096 × 256 | 86.00 → 7.92 | 78.00 → 7.12 |
| GEMM, 1024³ | 452.64 → 420.88 | 368.52 → 279.72 |
| Cholesky factor, 1024 rows | 1237.96 → 689.08 | 1319.40 → 729.32 |
| Cholesky solve, 1024 rows, 1 RHS | 957.92 → 510.36 | 1107.40 → 517.88 |
| SpMM, 1024 rows, 257 RHS, 17 entries/row | 16.00 → 16.00 | 24.24 → 18.28 |
| CSR CG, 65535 rows, scalar | 179.48 → 176.08 | 229.24 → 226.44 |

The 16-row Cholesky schedule beats the 32-row schedule at all three tested dimensions on both APIs. At 1024 rows the respective times are 690.72/733.60 and 729.72/858.80. Resident single-workgroup CG at 256 rows takes 19.64/15.64 versus 118.36/125.44 for multipass CG; PCG takes 17.88/14.72 versus 116.24/123.24. Larger multipass solves remain dominated in part by terminal slots: 32 scalar CG terminal slots at 65535 rows take 85.92/88.08 with zero completed iterations. Subgroup segmented sums provide no material consistent speedup, and subgroup scans lose in every measured configuration. At 1,048,576 values in 4096 segments the shared/subgroup scan times are 18.44/30.52 and 26.44/50.04.

### Prepared sparse representation

65535 rows; best direct CSR includes adaptive execution. Timings include only the indicated resident operations.

| Distribution | API | Best direct CSR | Sliced SpMV | Scalar pack | Pack + SpMV |
|---|---|---:|---:|---:|---:|
| 3 entries/row | D3D12 | 6.72 | 4.88 | 3.20 | 7.00 |
| 3 entries/row | Vulkan | 8.00 | 6.48 | 3.56 | 10.40 |
| 17 entries/row | D3D12 | 21.20 | 17.16 | 98.92 | 102.72 |
| 17 entries/row | Vulkan | 30.20 | 28.32 | 72.80 | 103.32 |
| Bounded irregular | D3D12 | 6.64 | 16.16 | 6.96 | 26.04 |
| Bounded irregular | Vulkan | 10.64 | 17.76 | 11.48 | 31.20 |
| Isolated 129-entry outliers | D3D12 | 11.12 | 41.64 | 14.80 | 57.92 |
| Isolated 129-entry outliers | Vulkan | 19.20 | 75.92 | 26.12 | 102.00 |

Sliced execution wins four of 12 workload shapes per API, all large uniform populations. The scalar packer is particularly expensive at width 17: D3D12 process medians span 79.24–99.08 µs, Vulkan 72.64–79.56 µs. Separate pack and contraction medians imply estimated amortization of 2/3 contractions at width 3 and 25/39 at width 17 on the two APIs at 65535 rows, excluding topology preparation and placement. No measured pack-and-contract batch beats the fastest direct schedule for its shape. At width 17 the Vulkan sliced contraction process medians span 17.80–28.80 µs; the amortization estimates are not selection thresholds. The packer is a row-to-entry-major transpose with strided source reads; a tiled local transpose is a candidate to improve input and output locality without extra persistent storage.

Adaptive CSR improves clustered 129-entry rows at 65535 rows relative to the preceding campaign (145.20 → 69.64 and 171.12 → 61.60), but the best fixed-width schedules still take 27.24 and 43.96. Alternating long and empty rows remain unfavorable to adaptive execution. Vulkan 65536-key 16-bit radix sort exhibits distinct sample populations near 31–43, 138–140 and 201–205 µs; the median regression is not a uniform slowdown. Historical speedups and schedule comparisons are specific to this adapter and timing conditions.

### Tiled coefficient packing

The 18:01 UTC focused campaign passed all 2,160 timed samples (120 configurations per API, three processes, three measured submissions). Times are medians of process medians in microseconds for uniform 17-entry rows.

| Rows | D3D12 scalar / tiled | Vulkan scalar / tiled |
|---|---:|---:|
| 1024 | 2.16 / 2.16 | 2.08 / 2.72 |
| 32768 | 31.16 / 9.72 | 32.36 / 12.92 |
| 65535 | 98.92 / 16.76 | 84.00 / 23.08 |

The largest pack-and-contract batch improves from 116.12 to 35.12 µs and 111.76 to 50.48 µs respectively. The tiled packer loses on three-entry rows and does not materially improve the outlier-heavy large fixtures. Retain both explicit schedules. At 65535 rows with width 17, even tiled pack-and-contract is slower than direct CSR (20.92 and 30.20 µs). Coefficient reuse remains necessary to amortize conversion. The focused suite validates every measured result but does not repeat the complete physical or asynchronous qualification.

### Batched resident sparse solvers

The 18:15 UTC focused campaign on 2026-12-14 passed all 324 timed submissions (18 configurations per API, three processes and three measured submissions), with no nonempty error logs. Independently valued tridiagonal systems share one CSR topology. Each system completed eight CG or seven PCG iterations within a 32-step budget. Times are medians of process medians in microseconds; each entry covers the entire batch.

| Order | Systems | CG D3D12 | CG Vulkan | PCG D3D12 | PCG Vulkan |
|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 12.68 | 10.80 | 11.56 | 9.96 |
| 64 | 32 | 12.64 | 10.76 | 11.48 | 9.80 |
| 64 | 256 | 15.08 | 12.44 | 13.48 | 11.40 |
| 129 | 1 | 15.48 | 12.40 | 13.80 | 11.52 |
| 129 | 32 | 14.96 | 12.20 | 13.72 | 11.24 |
| 129 | 256 | 17.64 | 14.20 | 15.96 | 13.20 |
| 256 | 1 | 16.16 | 13.04 | 14.88 | 11.96 |
| 256 | 32 | 16.16 | 13.04 | 14.40 | 11.88 |
| 256 | 256 | 19.40 | 15.56 | 17.68 | 14.52 |

At order 256, CG throughput increases by approximately 213 and 215 times between one and 256 systems; queue throughput is 13.2 and 16.5 million systems/s. Synchronous batch wall medians are 71.6 and 64.9 µs. GPU process medians for the 256-system CG case span 19.40–19.44 and 15.32–15.68 µs. These rates exclude allocation, placement, reset and validation. The focused suite validates each timed result, but does not repeat full numerical and asynchronous qualification. The fixtures are well-conditioned; broader sparsity, conditioning, heterogeneous convergence histories and larger batches remain unmeasured.

### Cross-workgroup completion

The 18:40 UTC campaigns on 2026-12-14 passed the completion and fused solver physical qualification and all 1,620 timed submissions (90 configurations per API, three processes and three measured submissions). Both used the same Release revision and matching adapter reports. Timings are medians of process medians in microseconds.

| Elements | D3D12 hierarchical / serial / cooperative | Vulkan hierarchical / serial / cooperative |
|---:|---:|---:|
| 65535 | 1.96 / 26.24 / 2.40 | 1.84 / 25.16 / 2.40 |
| 1048579 | 8.08 / 396.56 / 13.48 | 6.68 / 383.72 / 14.72 |
| 8388608 | 52.48 / 3235.96 / 106.72 | 77.76 / 3043.88 / 199.32 |

Hierarchical reduction wins all six extents on both APIs; last-arrival gathering is not a general replacement. The fused solver schedules have a different purpose: eliminate separate scalar-control dispatches.

| Workload | Rows | D3D12 ordinary / curvature / full | Vulkan ordinary / curvature / full |
|---|---:|---:|---:|
| CG, 32 slots | 1024 | 123.28 / 112.84 / 103.24 | 130.92 / 116.64 / 104.12 |
| CG, 32 slots | 32768 | 128.68 / 117.28 / 107.68 | 137.08 / 123.52 / 112.04 |
| CG, 32 slots | 65535 | 176.36 / 165.48 / 164.60 | 188.64 / 180.08 / 172.40 |
| PCG, 32 slots | 1024 | 120.88 / 109.88 / 100.16 | 129.16 / 113.48 / 100.84 |
| PCG, 32 slots | 32768 | 131.68 / 120.00 / 110.40 | 140.48 / 126.56 / 113.92 |
| PCG, 32 slots | 65535 | 181.64 / 179.28 / 174.80 | 201.88 / 191.56 / 179.56 |
| CG, one active iteration | 65535 | 12.56 / 12.36 / 12.32 | 18.00 / 17.92 / 18.76 |
| PCG, one active iteration | 65535 | 13.68 / 13.48 / 13.32 | 19.60 / 19.64 / 20.04 |
| CG, 32 terminal slots | 65535 | 85.88 / 71.56 / 58.44 | 88.84 / 69.56 / 57.44 |
| PCG, 32 terminal slots | 65535 | 85.84 / 71.44 / 58.48 | 88.48 / 69.72 / 57.60 |

Completed iteration counts are identical: ten for 1024-row CG, nine for all other solves, one for active steps and zero for initialization and terminal slots. Full completion reduces recorded scalar CSR dispatches from five to three per iteration and wins all complete-solve medians. Active iteration improvements are small and not consistent. At 65535 rows the full CG terminal batch still records 96 indirect commands, with no completed numerical work. Queue time is nearly size-independent (58.44 and 57.44 µs), or approximately 0.61 and 0.60 µs per recorded command including batch overhead; this is not an isolated native command latency. Host recording is 79.5 and 64.1 µs versus ordinary 105.7 and 76.5 µs. Full CG solve wall medians improve from 332.7 to 298.6 and 298.5 to 273.3 µs. The largest Vulkan full CG solve has process medians 172.20–213.08 µs and a 743.92 µs maximum sample; do not infer uniform active speedup. Preserve ordinary multipass and prefer full completion for further explicit fused-schedule evaluation. Remaining zero-grid command costs require a different execution mechanism or a smaller caller-selected budget, not another arithmetic reduction.

### Solver budget and independent residual

The 18:47 UTC focused campaign on 2026-12-14 passed both fused schedule qualification runs and all 828 timed submissions (46 configurations per API, three processes, three measured submissions); all error logs were empty. Every budget completes ten iterations for order-1024 CG and nine for the remaining CG/PCG fixtures. Medians of process medians in microseconds follow.

| Solver / order | Slots | D3D12 ordinary / full | Vulkan ordinary / full |
|---|---:|---:|---:|
| CG / 1024 | 16 | 81.80 / 74.88 | 87.68 / 76.20 |
| CG / 1024 | 32 | 123.28 / 103.12 | 130.72 / 104.28 |
| CG / 1024 | 64 | 207.72 / 159.96 | 217.80 / 161.04 |
| CG / 65535 | 16 | 141.72 / 136.48 | 145.72 / 143.60 |
| CG / 65535 | 32 | 183.52 / 164.48 | 189.28 / 172.00 |
| CG / 65535 | 64 | 268.76 / 217.24 | 277.92 / 269.52 |
| PCG / 65535 | 16 | 152.56 / 146.00 | 157.48 / 195.76 |
| PCG / 65535 | 32 | 194.28 / 175.36 | 201.80 / 224.20 |
| PCG / 65535 | 64 | 279.40 / 231.36 | 290.40 / 280.32 |

At 65535 rows ordinary CG wall time decreases from 513.0 to 251.4 µs on D3D12 and 445.7 to 233.9 µs on Vulkan when the budget falls from 64 to 16. Full completion is not uniformly faster: the largest Vulkan PCG fixture loses at 16 and 32 slots, with process medians at 16 slots spanning 152.36–196.20 µs versus 157.20–198.96 for ordinary. Keep completion explicitly selectable; budget is caller-owned. Zero-grid indirect commands retain recorded and queue-processing costs, and another arithmetic reduction cannot remove them. Further device-driven execution research is separate from the current milestone.

| Residual rows | D3D12 scalar / 8 / 128 lanes | Vulkan scalar / 8 / 128 lanes |
|---:|---:|---:|
| 1024 | 1.36 / 2.32 / 3.92 | 3.16 / 2.88 / 4.04 |
| 32768 | 1.32 / 5.52 / 44.08 | 4.12 / 5.28 / 44.72 |
| 65535 | 7.08 / 9.00 / 85.60 | 6.48 / 12.80 / 168.88 |

Dense residual at 1024 rows takes 10.48 and 10.04 µs. Each independent residual agrees with a double-precision reference, leaves public iteration state and solution unchanged, and permits continued convergence. The scalar CSR schedule retains its fused row residual evaluation; cooperative and dense schedules retain their independent matrix-vector contracts. No new residual kernel is justified by these fixtures.

The 32-row Cholesky panel candidate lost to the 16-row schedule at every previously measured order on both APIs. Remove the wider specialization from the native catalog and active campaign while retaining its historical measurements. The surviving factorization preserves the lower-triangle, partial-factor and status contracts. The cumulative active campaign now contains 253 configurations per API; the original 107 historical comparison cases are unchanged.

### Indexed reductions

The 18:58 UTC focused campaign on 2026-12-14 passed the build and all 3240 timed submissions (180 configurations per API, three processes, three measured submissions). Each timed output was validated; the focused suite did not repeat full numerical/asynchronous qualification. Timings are medians of process medians in microseconds for 1048576 contributions.

| Destinations / distribution | D3D12 sum fill+atomic / gather / atomic | Vulkan sum fill+atomic / gather / atomic |
|---|---:|---:|
| 64 concentrated | 368.72 / 2497.48 / 368.56 | 370.28 / 2516.92 / 370.04 |
| 64 dispersed | 50.40 / 52.04 / 49.88 | 51.00 / 49.56 / 50.48 |
| 64 skewed | 338.24 / 2188.20 / 337.48 | 338.64 / 2218.04 / 340.96 |
| 4096 concentrated | 368.72 / 2479.04 / 368.52 | 372.92 / 2517.08 / 372.80 |
| 4096 dispersed | 54.44 / 103.20 / 53.80 | 106.20 / 125.48 / 105.72 |
| 4096 skewed | 327.92 / 2159.00 / 327.40 | 332.52 / 2240.92 / 331.84 |

Unsigned extrema exhibit similar timing. FP32 gather at 4096 destinations takes 2340.36 / 103.48 / 2151.16 and 2354.16 / 124.40 / 2082.04 µs for concentrated, dispersed and skewed keys. One workgroup per destination exposes insufficient parallelism when incidence is concentrated. Native atomics distribute input processing but serialize contended publication. A bounded tiled gather with a contiguous second reduction can distribute long lists while retaining independently owned values and reusable topology. Preparation, placement and scratch costs remain outside these intervals.

### Tiled indexed reductions

The 19:04 UTC campaign on 2026-12-14 passed the build and all 4536 timed submissions (252 configurations per API, three processes, three measured submissions). All error logs were empty. The only reported worktree change was an untracked evidence archive. Each timed output was validated; full numerical and asynchronous qualification was not repeated. Times are medians of process medians in microseconds, with 1048576 contributions.

| Destinations / distribution | D3D12 uint sum atomic+fill / gather / tiled | Vulkan uint sum atomic+fill / gather / tiled |
|---|---:|---:|
| 64 concentrated | 368.96 / 2458.32 / 20.00 | 372.32 / 2498.12 / 20.36 |
| 64 dispersed | 50.40 / 45.84 / 41.00 | 53.40 / 52.40 / 79.20 |
| 64 skewed | 338.36 / 2067.40 / 22.52 | 341.40 / 2249.56 / 30.40 |
| 4096 concentrated | 369.04 / 2443.92 / 21.92 | 373.20 / 2465.96 / 25.04 |
| 4096 dispersed | 54.40 / 102.96 / 110.12 | 106.12 / 126.60 / 138.48 |
| 4096 skewed | 327.88 / 2203.72 / 36.56 | 332.32 / 2238.48 / 43.68 |

For 4096 destinations, FP32 single-workgroup / tiled medians are 2424.68 / 21.44, 102.52 / 108.64, 2067.36 / 35.92 on D3D12 and 2385.00 / 23.52, 124.08 / 134.64, 2042.80 / 41.72 on Vulkan (concentrated, dispersed, skewed). Integer min/max show the same concentrated-case benefit. Largest concentrated integer sum tiled process medians span 19.04–22.12 and 24.72–25.08 µs. Synchronous wall medians decrease from 2560.2 to 80.2 and 2568.3 to 82.2 µs versus single-workgroup gather.

Tiling is useful for long lists, not a universal replacement for direct publication or single-workgroup gathering. For 1048576 contributions to one destination, 1024 partials require 4096 scratch bytes; the prepared tile-offset and destination-tile arrays contain 1025 and D+1 words respectively. Preparation and placement remain outside these timings. Dynamic keys still incur contended global atomics; a bounded local bucket table can aggregate matching keys before publication without requiring topology preparation.

### Workgroup-local indexed aggregation

The 19:08 UTC focused campaign on 2026-12-14 passed all nine stages and 6480 timed submissions (360 configurations per API, three processes, three measured submissions). Error logs were empty; the only worktree change was an untracked archive. Each timed result was verified, without repeating the full physical qualification suite. Integer sum medians of process medians, microseconds, for 1048576 contributions:

| Destinations / distribution | D3D12 direct+fill / local+fill | Vulkan direct+fill / local+fill |
|---|---:|---:|
| 64 concentrated | 369.08 / 40.16 | 370.16 / 40.04 |
| 64 dispersed | 50.28 / 11.60 | 53.40 / 14.32 |
| 64 skewed | 338.44 / 36.04 | 341.40 / 68.80 |
| 4096 concentrated | 369.36 / 40.20 | 373.20 / 77.36 |
| 4096 dispersed | 54.36 / 59.36 | 106.20 / 116.32 |
| 4096 skewed | 328.08 / 39.04 | 332.60 / 76.36 |

Local aggregation improves concentrated and skewed dynamic populations at scale and also improves dispersed keys in a small destination domain. Direct atomics remain preferable for dispersed large destination domains and small populations. Tiled prepared gathering remains faster for the largest concentrated workloads (22.28 and 24.08 µs for 4096 destinations); single-workgroup gathering avoids scratch and extra dispatches for short lists. Retain explicit selection of all four schedules. No additional global scratch or topology preparation is needed for local aggregation.

### Sparse and indexed lifecycle

The 19:14 UTC campaign on 2026-12-14 passed all nine stages and 1836 samples (102 configurations per API, three processes, three measured samples), with empty error logs and byte-for-byte placement verification. Setup totals below are medians of per-process medians of sample-wise sums of host preparation, native allocations, staging writes, recording and synchronous submission/completion; GPU copy is included in submission/completion and not added twice. Values are milliseconds.

| Indexed topology, 1048576 contributions, 4096 destinations | D3D12 keys / incidence / tiled | Vulkan keys / incidence / tiled |
|---|---:|---:|
| Concentrated | 1.0140 / 2.7622 / 3.5920 | 1.1323 / 2.3255 / 2.9947 |
| Dispersed | 1.1068 / 4.9900 / 5.7333 | 0.8761 / 3.9588 / 4.4535 |
| Skewed | 1.0638 / 5.6072 / 6.5622 | 0.9220 / 5.3013 / 6.3527 |

For the concentrated tiled case host preparation takes 0.8146/0.8253 ms, device allocation 1.3635/0.9468 ms and upload allocation 1.1948/0.9872 ms. GPU copy takes 0.0305/0.0341 ms. Logical payload is 4214792 bytes plus 4096 scratch bytes. Additional setup divided by the resident GPU-time saving versus the best dynamic integer sum schedule estimates break-even at 144/35 concentrated and 2083/168 skewed executions; dispersed tiled execution is slower. Using synchronous wall savings instead gives 153/34 and 1833/148. These estimates combine separate campaigns and assume unchanged topology and already resident common values; small time differences are sensitive to variability.

| CSR rows 65535, distribution | D3D12 topology ordinary / sliced | Vulkan topology ordinary / sliced | D3D12 values ordinary / sliced | Vulkan values ordinary / sliced |
|---|---:|---:|---:|---:|
| Uniform 3 | 1.2757 / 1.4502 | 0.9665 / 1.1437 | 0.7299 / 0.8323 | 0.5619 / 0.6792 |
| Uniform 17 | 1.8600 / 2.7881 | 1.7894 / 2.4662 | 1.4305 / 2.2515 | 1.3360 / 2.0000 |
| Bounded irregular | 1.3588 / 1.9068 | 0.9720 / 1.5320 | 0.7776 / 1.1523 | 0.5948 / 1.1129 |
| Outlier-heavy | 1.6864 / 3.7051 | 1.2695 / 3.1883 | 0.8604 / 2.8652 | 0.7441 / 2.6921 |

The outlier-heavy population expands logical coefficient storage from 1307064 to 10103932 bytes (7.73x), and resident sliced contraction loses to ordinary CSR. For uniform 3 and 17 rows, comparison with the best direct contraction in the tiled packing campaign gives approximate setup amortization of 118/172 and 466/493 GPU executions respectively, assuming unchanged values. Repeated host packing and placement adds further cost if coefficients change. Native allocation dominates many placement measurements; retain owners and reuse staging rather than conceal preparation or allocation inside numerical execution. No universal conversion or mixed-row layout change is justified by these data.

### Short segmented reductions and ordering/vector repeat

Four focused campaigns at revision 48a02a4b (2026-12-14, 19:20–19:21 UTC) passed all builds and 900 timed samples (50 configurations per API across the four suites). All error logs were empty. Each measured result passed its numerical reference check; these focused suites did not repeat the full numerical/asynchronous qualification. GPU times are medians of process medians, in microseconds.

| Segment width | D3D12 uint ordinary / packed | Vulkan uint ordinary / packed | D3D12 FP32 ordinary / packed | Vulkan FP32 ordinary / packed |
|---:|---:|---:|---:|---:|
| 32 | 30.80 / 9.68 | 29.68 / 9.08 | 32.36 / 9.72 | 30.20 / 9.20 |
| 256 | 7.44 / 12.24 | 6.84 / 11.48 | 7.36 / 12.24 | 6.72 / 10.52 |
| 4096 | 8.16 / 24.44 | 7.20 / 20.00 | 8.24 / 24.32 | 7.04 / 20.00 |

Packing four 32-lane owners into a 128-lane workgroup reduces short-segment times by 3.18–3.33x without additional global scratch or dispatches. The original 128-lane owner is faster for longer segments. Both schedules are justified. The native subgroup sums have no material advantage over the ordinary tree in the repeat; subgroup scans lose at all three widths on both APIs. For width 256, ordinary/subgroup scan medians are 18.72/30.32 and 14.80/29.60 µs. Review the remaining native variants for retention.

| Ordering workload | D3D12 | Vulkan |
|---|---:|---:|
| Scan 1024 | 2.16 | 2.60 |
| Scan 65536 | 2.52 | 4.12 |
| Scan 1048576 | 32.24 | 26.84 |
| Radix 65536, 8 bits | 14.76 | 15.12 |
| Radix 65536, 16 bits | 30.40 | 137.20 |
| Radix 65536, 32 bits | 60.80 | 58.56 |
| Radix 1048576, 16 bits | 234.32 | 233.80 |
| Radix 1048576, 32 bits | 479.68 | 472.64 |

The recurring Vulkan 65536-key 16-bit timing modes remain: process medians 137.24, 137.20 and 30.24 µs. The eight- and 32-bit cases and the larger 16-bit case do not show the same behavior. Sorting scratch and resident buffers are provisioned outside the timed loop, so fresh native allocation is not part of these measurements. The cause is unresolved.

| Vector workload | D3D12 | Vulkan |
|---|---:|---:|
| axpby 65536 | 1.12 | 1.48 |
| axpby 1048576 | 15.76 | 12.76 |
| axpby 8388608 | 457.88 | 461.60 |
| dot 65536 | 2.36 | 2.40 |
| dot 1048576 | 13.48 | 11.44 |
| dot 8388608 | 287.36 | 288.40 |

D3D12 65536-element axpby returns to the earlier approximately 1.1 µs timing; 1048576-element axpby process medians remain 12.20, 15.84, 15.76 µs and dot medians 12.04, 13.56, 13.48 µs. These measurements warrant matched storage and repeat characterization, not a change to numerical semantics. Lifecycle setup costs are separate from these resident timings.

### Radix timing diagnostic

The 19:36 UTC campaign on 2026-12-14 passed all 15 stages and 468 timed submissions (13 configurations per API, six processes, three measured submissions), with empty error logs and exact key/payload validation. Full 65536-key 16-bit sorts gave the following medians of process medians in microseconds.

| Width execution order | D3D12 | Vulkan |
|---|---:|---:|
| 8, 16, 32 | 143.74 | 30.16 |
| 16, 32, 8 | 30.28 | 30.14 |
| 32, 8, 16 | 30.32 | 30.54 |

D3D12 has five anomalous process/case medians among 18 (four in the first rotation, one in the third); Vulkan has one in the second rotation. In each of those six anomalous cases the first measured sample is approximately 30 µs and the last two are approximately 136–148 µs. Recording time remains comparable and submit/wait time rises with queue time. Eight- and 32-bit full-sort medians remain approximately 15 and 59–61 µs.

| Isolated digit shift | D3D12 median / process range | Vulkan median / process range |
|---:|---:|---:|
| 0 | 8.08 / 7.04–8.12 | 7.86 / 7.76–7.92 |
| 4 | 8.12 / 8.04–8.12 | 7.64 / 7.56–7.76 |
| 8 | 8.12 / 8.08–8.72 | 8.26 / 8.12–37.76 |
| 12 | 8.16 / 8.12–8.76 | 8.40 / 8.28–37.28 |

Vulkan's slow isolated samples also follow a normal first sample. Isolated submissions use the stable input ordering of the corresponding digit but different storage and submission boundaries; they cannot be summed as a complete-sort measurement. Slow populations occur on both APIs and allocation is outside the measured loop. No causal defect in the sorting algorithm or either backend has been established. Retain the normal numerical contract and record the timing variability rather than change the algorithm on this evidence alone.

### Provisioned execution

The 19:44 UTC campaign on 2026-12-14 passed all nine stages and 972 measured samples (54 configurations per API, three processes, three samples). Error logs were empty and all numerical results matched independent references. Focused measurements do not repeat the full physical qualification. Times below are medians of process medians in milliseconds for 32 four-dispatch repetitions.

| Workload | D3D12 device allocation independent / grouped / reuse | Vulkan device allocation independent / grouped / reuse | D3D12 GPU independent / grouped / reuse | Vulkan GPU independent / grouped / reuse |
|---|---:|---:|---:|---:|
| Vector 65536 | 1.9409 / 0.3060 / 0.2883 | 1.5044 / 0.2379 / 0.2136 | 0.10512 / 0.10512 / 0.10512 | 0.10828 / 0.10792 / 0.10788 |
| Vector 1048576 | 3.0837 / 1.0402 / 0.8409 | 2.3355 / 0.9980 / 0.8121 | 1.70344 / 1.64060 / 1.63828 | 1.65612 / 1.65584 / 1.65328 |
| Vector 8388608 | 8.1038 / 5.2179 / 3.7316 | 6.6554 / 4.9263 / 3.5396 | 56.39048 / 55.47020 / 55.61684 | 54.43848 / 54.26656 / 54.28272 |
| Matrix 1024 square | 3.0845 / 1.4306 / 1.1657 | 2.6309 / 1.4816 / 1.1238 | 29.33864 / 29.99824 / 29.22412 | 49.93208 / 49.42544 / 49.78940 |

The largest vector provisioned device storage falls from 224 MiB to 160 MiB (28.6%) with unchanged arithmetic and explicit transfer volume. Total setup (sample-wise sum of allocation, staging and placement) is 24.6728 / 22.3181 / 19.0593 ms and 23.2767 / 21.5964 / 18.8922 ms. Grouped allocation improves provisioning, particularly for small native buffers. The two-slot plan reduces capacity without a demonstrated sustained execution penalty at the largest sizes. It does not establish faster kernels or reduced physical memory traffic.

The Vulkan 65536-element grouped one-repetition vector has process medians spanning 3.92–6.12 µs; the 1048576-element, eight-repetition grouped case spans 416.12–513.32 µs. The corresponding D3D12 reuse case spans 409.24–508.68 µs. Small execution differences are not conclusive. Subsequent closeout measurements use five independent processes by default; preserve raw samples and investigate timing modes separately.

### Bounded in-flight execution

The 19:49 UTC campaign on 2026-12-14 passed all 21 stages and 972 measured batches (18 configurations per API, nine processes, three samples). Each batch executes eight distinct jobs across sixteen submissions, with exact output validation. All error logs were empty. The focused study does not repeat full physical qualification. Wall time includes command recording, submission, explicit admission/completion waits and eight copies to readback, but excludes CPU mapping and numerical validation. Medians of process medians, milliseconds:

| Workload | D3D12 1 / 2 / 4 workspaces | Vulkan 1 / 2 / 4 workspaces |
|---|---:|---:|
| Vector 65536 | 0.4718 / 0.2856 / 0.2407 | 0.5036 / 0.3208 / 0.3218 |
| Vector 1048576 | 2.0128 / 1.8530 / 1.8030 | 2.2217 / 1.9982 / 1.9848 |
| Vector 8388608 | 19.6606 / 18.7237 / 18.0309 | 18.7505 / 18.8725 / 18.7098 |
| Matrix 128 square | 0.5866 / 0.3376 / 0.3328 | 0.5823 / 0.4588 / 0.4509 |
| Matrix 512 square | 3.1031 / 2.3132 / 2.2402 | 3.9944 / 3.1504 / 3.1166 |
| Matrix 1024 square | 9.5627 / 8.7877 / 9.1297 | 15.2681 / 14.4366 / 14.4831 |

For vector 65536 the D3D12 process ranges are 0.4214–0.7536, 0.2425–0.5164 and 0.2159–0.3692 ms; Vulkan ranges are 0.4847–0.5432, 0.3119–0.4027 and 0.3065–0.3954 ms. Vulkan median explicit wait time falls from 0.1826 to 0.0258 ms with two workspaces, while submission remains 0.2513 ms. At matrix 1024, two workspaces give the lowest medians on both APIs, with overlapping two/four process ranges. For vector 8388608, increasing capacity from one to four raises resident logical storage from 160 to 352 MiB; the readback population is another 256 MiB for every capacity. D3D12 gains 1.09x and Vulkan approximately 1.00x. Small and medium jobs benefit from admission pipelining, but four slots are not universally justified. This is single-queue throughput, not simultaneous multi-queue execution. Compare direct host-visible result publication against staged delivery before drawing conclusions about physical memory traffic.

### Direct host-visible result placement

The 19:58 UTC campaign on 2026-12-14 passed all 21 stages and 1944 measured batches (36 configurations per API, nine processes, three samples). Error logs were empty. All numerical outputs matched the independent references. The sum of recorded stage durations was 251.42 s; median D3D12/Vulkan process durations were 3.59/23.28 s. Delivery times below are medians of process medians of the sample-wise sum of queue completion and CPU consumption, excluding reference verification. Units are milliseconds; two workspaces and eight jobs per batch.

| Workload | D3D12 staged / direct delivery | Vulkan staged / direct delivery |
|---|---:|---:|
| Vector 65536 | 0.2862 / 0.2948 | 0.3863 / 3.6793 |
| Vector 1048576 | 2.8332 / 2.6201 | 2.9936 / 162.4793 |
| Vector 8388608 | 28.5373 / 25.9643 | 28.8966 / 1298.0035 |
| Matrix 128 square | 0.3704 / 0.3384 | 0.4537 / 1.1288 |
| Matrix 512 square | 2.5287 / 2.5160 | 3.3136 / 33.5402 |
| Matrix 1024 square | 9.8526 / 9.7234 | 15.3889 / 176.0819 |

For vector 8388608, D3D12 staged/direct queue medians are 18.9274/16.1997 ms and host reads 9.7021/9.7407 ms. Vulkan queue medians are 19.3379/17.4791 ms and host reads 9.7281/1280.5826 ms. Direct publication eliminates 256 MiB of explicit copy payload per batch, but does not guarantee faster host access.

The Vulkan capability report exposes uncached coherent host-visible types (1, 2 and equivalent variants) and cached coherent host-visible types (3 and equivalent variants). The measured revision preferred cached memory for readback, but selected the first compatible type for unspecified host-visible shader storage. Native indices were not recorded per sample, so the exact selected type is unverified. The large host-read penalty is consistent with uncached placement rather than numerical execution. Align unspecified host-visible storage with the existing cached readback preference, preserve explicit index selection, and record actual result placement in subsequent runs. Compare the same workload before attributing the measured penalty to caching definitively.

### Cached direct publication

The 20:06 UTC campaign on 2026-12-14 passed all 13 stages and 1080 measured batches (36 configurations per API, five processes, three samples). All error logs were empty and numerical results passed. The sum of stage durations was 49.86 s; median D3D12/Vulkan benchmark process durations were 3.76/3.96 s. All Vulkan staged and direct results report memory type 3 (host-visible, coherent and cached). Two-workspace delivery times, medians of process medians of the sample-wise sum of queue completion and CPU consumption, milliseconds:

| Workload | D3D12 staged / direct | Vulkan staged / direct |
|---|---:|---:|
| Vector 65536 | 0.3340 / 0.3296 | 0.4191 / 0.3862 |
| Vector 1048576 | 2.6836 / 2.6185 | 2.9791 / 2.6760 |
| Vector 8388608 | 28.5760 / 26.1273 | 28.7875 / 26.6781 |
| Matrix 128 square | 0.3490 / 0.3367 | 0.4478 / 0.4544 |
| Matrix 512 square | 2.5058 / 2.4889 | 3.3153 / 3.3086 |
| Matrix 1024 square | 9.6978 / 9.6569 | 15.6456 / 15.4494 |

Largest direct vector queue medians are 16.3535/16.8788 ms and CPU consumption 9.7645/9.6983 ms. Vulkan direct delivery improves from 1298.0035 to 26.6781 ms. Host read payload throughput is approximately 27.5/27.7 GB/s; direct delivery payload throughput is 10.3/10.1 GB/s. The four-dispatch vector chain has 3 GiB of logical numerical operand reads and writes for 256 MiB of useful output, giving effective logical operand throughput of 197/191 GB/s over the queue completion interval. These are not DRAM-controller measurements. CPU consumption includes a host memcpy to the reference comparison array and is not a pure read-only bandwidth test. Eliminate unnecessary intermediate materializations before interpreting useful result throughput as a hardware bandwidth limit.

### Fused vector delivery

The 20:12 UTC campaign on 2026-12-14 passed all 21 stages and 972 measured batches (18 configurations per API, nine processes, three samples), with empty error logs. Outputs matched the exact reference; full physical qualification was not repeated. Each batch executes eight jobs with two submissions per job. Both paths directly publish host-visible output. With two workspaces, medians of process medians in milliseconds:

| Vector elements | D3D12 queue ordinary / fused | Vulkan queue ordinary / fused | D3D12 delivery ordinary / fused | Vulkan delivery ordinary / fused |
|---:|---:|---:|---:|---:|
| 65536 | 0.3010 / 0.2727 | 0.3795 / 0.3621 | 0.3447 / 0.3219 | 0.4160 / 0.4005 |
| 1048576 | 1.6102 / 1.2758 | 1.8937 / 1.6648 | 2.5814 / 2.1842 | 2.9111 / 2.6395 |
| 8388608 | 16.0248 / 10.9534 | 16.7020 / 11.8546 | 24.9144 / 20.7181 | 26.4472 / 21.4015 |

Delivery is the sample-wise sum of queue completion and CPU consumption; reference verification is excluded. Largest-case queue process medians span 14.9584–16.3186 / 10.1370–11.4733 ms on D3D12 and 16.3188–17.0077 / 10.8512–12.1548 ms on Vulkan. Logical operand traffic decreases from 3 GiB to 2 GiB and provisioned numerical storage from 224 to 160 MiB, with unchanged output capacity and submission count. The fused operation is justified by reduced materialization and measured execution benefit. Host consumption remains approximately 9.7–9.8 ms. Establish operation-specific bandwidth with the existing resident kernels rather than infer physical traffic from result delivery.

### Effective resident operand bandwidth

The 20:16 UTC campaign on 2026-12-14 passed all 21 stages and 1512 measured submissions (28 configurations per API, nine processes, three measured samples). All error logs were empty; every measured output passed its exact reference. Full physical qualification was not repeated. The build was Release on Windows and the only reported worktree change was an untracked evidence archive.

Effective logical GB/s below are operand bytes divided by the median of process-median GPU times. Copy, fill, scale, AXPBY, fused AXPBY-add, sum and dot count respectively 8, 4, 8, 12, 16, 4 and 8 bytes per element; reductions exclude their small scratch and scalar output. Allocation, upload, output initialization and validation are untimed.

| Operation | D3D12 65536 / 1048576 / 8388608 / 16776960 | Vulkan 65536 / 1048576 / 8388608 / 16776960 |
|---|---:|---:|
| Copy | 624.2 / 866.6 / 222.7 / 211.0 | 374.5 / 881.2 / 224.3 / 215.2 |
| Fill | 297.9 / 699.1 / 152.2 / 153.4 | 327.7 / 667.9 / 151.9 / 172.2 |
| Scale | 595.8 / 1033.1 / 241.2 / 221.0 | 546.1 / 1008.2 / 239.0 / 236.0 |
| AXPBY | 728.2 / 967.9 / 221.2 / 213.0 | 531.4 / 983.0 / 221.4 / 229.5 |
| Fused AXPBY-add | 546.1 / 802.0 / 215.7 / 212.0 | 557.8 / 980.0 / 218.4 / 225.7 |
| Sum | 139.4 / 516.5 / 665.2 / 238.3 | 139.4 / 609.6 / 636.9 / 247.2 |
| Dot | 214.9 / 620.5 / 232.7 / 232.8 | 218.5 / 728.2 / 234.7 / 242.4 |

Largest extent medians and process-median ranges, microseconds:

| Operation | D3D12 median / range | Vulkan median / range |
|---|---:|---:|
| Copy | 635.96 / 630.44–642.16 | 623.76 / 568.24–629.76 |
| Fill | 437.60 / 344.20–439.44 | 389.80 / 213.00–439.12 |
| Scale | 607.32 / 602.44–617.44 | 568.64 / 546.84–648.48 |
| AXPBY | 945.16 / 943.72–959.04 | 877.36 / 857.44–896.04 |
| Fused AXPBY-add | 1266.04 / 1262.68–1280.36 | 1189.36 / 1182.08–1210.44 |
| Sum | 281.64 / 278.88–286.28 | 271.44 / 269.64–287.60 |
| Dot | 576.44 / 572.96–580.52 | 553.68 / 550.64–555.40 |

Smaller arrays show substantial cache effects, including the 32 MiB single-input sum. These measurements neither establish physical memory-controller traffic nor determine the system's sustained DRAM limit. Large mixed streams achieve 210–247 GB/s of logical throughput; write-only fill is slower and has distinct timing populations. No application-level bottleneck attributable to fill is established. Prioritize materialization elimination, locality, placement and storage lifetime over speculative isolated bandwidth tuning. The medium-size vector and radix timing variability remain unresolved.

### Final performance qualification

The final Release campaign on Windows, 2026-12-14, passed 87 stages and 26,880 measured samples across both native APIs on the Radeon 8060S. Each configuration has five independent processes and three measured samples per process. All recorded error logs were empty. The foundation suite includes physical numerical and asynchronous qualification; solver closeout also includes optional completion qualification.

| Suite | Configurations per API | Samples across both APIs |
|---|---:|---:|
| Foundation campaign | 250 | 7500 |
| Prepared sparse | 120 | 3600 |
| Batched solvers | 18 | 540 |
| Indexed reductions | 360 | 10800 |
| Solver closeout | 46 | 1380 |
| Sparse lifecycle | 102 | 3060 |

Installed-package core, D3D12 and Vulkan consumer tests passed independently, including the prepared sparse, fused vector and indexed reduction composition. Windows/Linux core and installed core tests, evidence qualification and GPU/shader compilation passed in CI.

The original 107 configurations per API were compared against matched baseline evidence. GPU speedup exceeds 1.10 for 13 D3D12 and 26 Vulkan cases; 92 and 79 remain within a factor of 1.10; two on each API are slower by more than that factor. Completed iteration ranges are unchanged for all matched cases. Transposed GEMV (4096 by 256) improves 10.86x/11.02x on D3D12/Vulkan; single-RHS Cholesky solve at order 1024 improves 1.88x/2.15x.

| Slower matched case | Baseline GPU µs | Final median µs | Final process median range µs |
|---|---:|---:|---:|
| D3D12 AXPBY 1048576 | 12.88 | 15.72 | 12.36–15.80 |
| D3D12 dot 1048576 | 11.48 | 13.52 | 11.32–13.60 |
| Vulkan GEMM 32 cubed | 2.04 | 2.28 | 2.28–2.48 |
| Vulkan GEMM 128 cubed | 5.64 | 6.32 | 6.28–6.32 |

The medium-size vector cases retain distinct timing populations, including process medians near baseline. The Vulkan GEMM differences are small in absolute time but reproducible within this campaign; corresponding median host wall times change from 41.7 to 44.2 µs and 45.8 to 48.1 µs. No causal implementation defect has been established. Radix variability and lower fill throughput remain documented in the focused evidence. The qualified foundation retains these results rather than claiming uniform acceleration. Physical coverage is limited to the measured adapter and driver; the unsupported graph execution mechanisms and other hardware targets remain independently unqualified.

## Complex arithmetic: initial physical performance

Windows Release, 2026-12-14, Radeon 8060S, Vulkan driver 8389024. Both APIs passed complex arithmetic, reductions, pitched contractions and independent strided batches. The initial complex campaign passed 13 stages, with 50 configurations per API, five independent processes and three measured samples each (1500 measured samples). The timing boundary excludes allocation, upload, output seeding and readback verification.

Bilinear dot, GPU median of process medians (µs):

| Complex elements | D3D12 fused / materialized | Vulkan fused / materialized |
|---:|---:|---:|
| 1024 | 1.32 / 2.16 | 1.88 / 2.32 |
| 65536 | 4.48 / 3.68 | 3.56 / 3.96 |
| 1048576 | 27.08 / 46.24 | 21.96 / 38.16 |
| 8388608 | 591.40 / 1184.68 | 568.04 / 1138.20 |

The largest fused contraction reads 128 MiB of logical inputs at 227/236 GB/s (D3D12/Vulkan); it avoids a 64 MiB intermediate and 128 MiB of additional logical traffic. These are not measured physical bus bytes. The D3D12 65536-element exception has nearly identical complete submission medians (51.70/51.50 µs).

For 256 independent square matrices, individual dispatch versus population dispatch (µs):

| Order | D3D12 GPU | Vulkan GPU | D3D12 wall | Vulkan wall |
|---:|---:|---:|---:|---:|
| 4 | 396.40 / 1.64 | 406.44 / 1.32 | 516.40 / 51.10 | 514.50 / 40.80 |
| 8 | 401.24 / 1.80 | 413.08 / 2.20 | 522.80 / 54.10 | 518.50 / 40.10 |
| 16 | 415.08 / 5.52 | 421.28 / 7.32 | 539.20 / 58.10 | 528.30 / 47.50 |

The population schedule eliminates per-matrix recording. For a single order-16 matrix the tiled schedule has lower GPU time on both APIs.

Direct GEMM and GEMV (GPU µs):

| Case | D3D12 median / process range | Vulkan median / process range |
|---|---:|---:|
| GEMM 512 cubed | 161.24 / 159.28–163.52 | 207.84 / 112.52–208.04 |
| GEMM 1024 cubed | 1068.04 / 1059.44–1071.48 | 1631.68 / 855.00–1639.36 |
| GEMV physical 4096 x 256 | 10.80 / 10.76–10.92 | 11.48 / 10.76–11.60 |
| Adjoint GEMV physical 4096 x 256 | 87.68 / 87.16–88.88 | 80.12 / 79.40–80.76 |

The adjoint contraction assigns 16 workgroups to the long physical row extent. The large Vulkan GEMM timings have distinct process populations; no causal implementation defect is established.

### Split adjoint contraction

The expanded campaign passed all 13 stages and 1620 measured samples across both APIs, with 54 configurations per API. Direct and split adjoint GEMV, GPU and complete resident submission medians (µs):

| Physical matrix | D3D12 GPU direct / split | Vulkan GPU direct / split | D3D12 wall direct / split | Vulkan wall direct / split |
|---:|---:|---:|---:|---:|
| 32 x 128 | 1.60 / 1.36 | 1.48 / 2.16 | 49.70 / 51.10 | 44.90 / 45.10 |
| 256 x 4096 | 9.24 / 12.80 | 10.08 / 15.92 | 65.10 / 67.90 | 62.90 / 64.40 |
| 2048 x 2048 | 56.48 / 39.28 | 61.04 / 45.92 | 121.20 / 98.10 | 121.30 / 98.10 |
| 4096 x 256 | 87.64 / 10.64 | 80.16 / 11.08 | 149.10 / 65.00 | 135.70 / 51.50 |

The 4096 x 256 split uses 256 workgroups and 32 KiB of output-major partials; the direct schedule uses 16 workgroups. The split achieves 8.24x/7.23x GPU and 2.29x/2.63x complete resident submission acceleration. Both schedules are justified: splitting benefits the long reduction dimension and square case, but increases cost for shallow reductions. Scratch allocation and host delivery are outside these timing boundaries; partial production and final reduction are inside.

Vulkan GEMM variability recurs: at 512 cubed the process medians are 112.40–207.76 µs and at 1024 cubed 854.88–1636.68 µs. The first process is fast for both extents, and the other four are slower. D3D12 medians are 160.72 and 1074.64 µs with narrow ranges. This is reproducible timing variability, not a demonstrated kernel defect. Retain the qualified direct GEMM implementation pending evidence of a causal mechanism.

## Fourier transforms: initial physical performance

Windows Release, 2026-12-14, Radeon 8060S, both D3D12 and Vulkan. The initial resident campaign passed 13 stages, 88 configurations per API, five independent processes and three measured samples per process (2640 measured samples). All measured outputs agreed with independent analytic spectra. Allocation, upload, coefficient preparation, output seeding and verification are outside timing boundaries. Times below are medians of process medians.

GPU execution (µs), eight transforms:

| Length | D3D12 direct mixed / Bluestein | Vulkan direct mixed / Bluestein |
|---:|---:|---:|
| 2700 | 11.76 / 42.08 | 10.40 / 35.16 |
| 10125 | 23.56 / 148.32 | 22.76 / 135.96 |
| 96000 | 953.32 / 2396.24 | 831.68 / 2152.68 |

Direct values use the faster measured factor order on each backend. At length 96000, direct staging requires 750 KiB per transform and Bluestein requires 4 MiB. Factor ordering is a schedule input, not a mathematical property.

Selected single-transform GPU / complete submission times (µs):

| Schedule and length | D3D12 | Vulkan |
|---|---:|---:|
| Local radix-2 1024 | 8.60 / 68.1 | 6.32 / 47.6 |
| Staged radix-2 2048 | 2.68 / 56.4 | 3.76 / 45.7 |
| Local Bluestein 509 | 15.64 / 68.1 | 10.72 / 53.2 |
| Staged Bluestein 521 | 9.60 / 71.6 | 8.76 / 52.4 |
| Staged radix-2 1048576 | 1296.64 / 1416.6 | 1604.28 / 1802.6 |
| Staged mixed 1000000 | 1043.72 / 1228.4 | 964.76 / 1203.3 |
| Staged Bluestein 524287 | 1642.08 / 1775.0 | 2261.60 / 2526.7 |

The local/staged comparisons above differ in length: they motivate a controlled same-length experiment, not a fixed crossover threshold. Small populations can benefit from decomposition even when the full transform fits in shared memory. At length 1024 and batch 64, local radix-2 takes 9.12/7.00 µs against local mixed-radix 17.36/16.04 µs (D3D12/Vulkan); the specialized butterfly schedule remains justified. For a single transform, the local mixed 1000 case takes 10.32/9.44 µs versus staged Bluestein 9.60/8.36 µs; at batch 64, local mixed takes 11.48/10.12 µs versus 81.96/65.36 µs. Population changes the relative economics.

Large staged operations have substantial process-level variation: D3D12 mixed 65536 x 8 has a 3.81x maximum/minimum process-median ratio, and Vulkan radix-2 65536 x 8 has 5.51x. Neither is attributed to a particular kernel defect. The long strided access of the first and final stages motivates a tiled schedule with neighboring independent transforms in one group, retaining the same global workspace and pass count. Compare alternatives using both resident GPU and submission times.

### Controlled local/staged and tiled comparisons

The expanded campaign passed all 13 stages, 125 configurations per API and 3750 measured samples. The 88 common configurations have a median initial/current GPU-time ratio of 1.00 on both APIs; individual large cases vary substantially across processes and campaigns.

GPU execution (µs), independent staging / four-transform tiled staging:

| Length x batch | D3D12 | Vulkan |
|---:|---:|---:|
| 2048 x 8 | 7.84 / 3.96 | 6.32 / 6.04 |
| 65536 x 1 | 20.72 / 9.08 | 19.04 / 16.24 |
| 65536 x 8 | 137.68 / 112.80 | 226.56 / 172.72 |
| 1048576 x 1 | 982.84 / 869.84 | 1664.92 / 911.28 |

The million-point Vulkan process-median ranges are 1592.40–1741.68 µs independent and 805.84–927.92 µs tiled, with complete submission medians of 1853.1 and 1096.3 µs. D3D12 ranges overlap (952.36–1209.88 and 746.36–1013.16 µs). The tiled schedule uses 32 KiB shared memory rather than 8 KiB, without changing global scratch or dispatch count. Retain both access schedules.

Same-length GPU execution (µs), local / independent staged radix-2:

| Length x batch | D3D12 | Vulkan |
|---:|---:|---:|
| 512 x 1 | 4.52 / 2.12 | 3.80 / 3.04 |
| 512 x 64 | 5.12 / 17.00 | 3.92 / 12.36 |
| 1024 x 1 | 8.60 / 2.68 | 6.36 / 3.36 |
| 1024 x 64 | 8.72 / 24.68 | 6.60 / 18.76 |

The schedule preference reverses with transform population. At 1024 x 1 the staged schedule also reduces complete submission from 69.0 to 56.7 µs on D3D12 and 48.0 to 45.5 µs on Vulkan. At 1024 x 64 local wins in both timing domains.

Same-length Bluestein GPU execution (µs), local / seven-pass staged:

| Length x batch | D3D12 | Vulkan |
|---:|---:|---:|
| 127 x 1 | 5.20 / 7.84 | 4.08 / 6.76 |
| 509 x 1 | 15.56 / 8.76 | 10.68 / 7.72 |
| 512 x 64 | 16.16 / 51.00 | 10.84 / 36.20 |

At length 509 x 1, complete submission still favors local (67.4 / 71.5 µs D3D12, 52.7 / 53.0 µs Vulkan). More parallel GPU work does not guarantee lower invocation latency. Fuse the standalone chirp/extension, spectral product and final chirp/truncation into the neighboring FFT passes to test whether reducing dispatch and global intermediate traffic changes this tradeoff.

### Bluestein pass fusion

The four-pass campaign passed 13 stages and 4860 measured samples, with 162 configurations per API and five independent processes. GPU and complete submission medians were independently reproduced from the raw samples. The four-pass schedule improves 36 of 37 GPU medians and 35 of 37 complete submission medians on each API. Median seven-pass/four-pass speed ratios are 1.105/1.119 for GPU time and 1.094/1.064 for complete submission (D3D12/Vulkan).

GPU execution (µs), seven-pass / four-pass:

| Length x batch | D3D12 | Vulkan |
|---:|---:|---:|
| 509 x 1 | 8.76 / 6.48 | 7.72 / 6.40 |
| 2053 x 1 | 13.64 / 9.48 | 14.20 / 12.16 |
| 10125 x 8 | 149.08 / 128.24 | 135.80 / 115.24 |
| 96000 x 8 | 2323.88 / 2857.48 | 2284.80 / 3273.64 |
| 524287 x 1 | 1838.92 / 1832.68 | 2339.24 / 2275.08 |

At 96000 x 8 the four-pass schedule loses in every process on both APIs. D3D12 seven-pass/four-pass process ranges are 2278.88–2408.20 / 2602.68–2935.88 µs; Vulkan ranges are 2085.92–2848.44 / 2361.92–3323.96 µs. Complete submission medians regress from 2444.5 to 3014.7 µs and from 2451.3 to 3484.5 µs respectively. This is a controlled workload-specific regression, not sufficient evidence of a particular hardware mechanism.

The fused endpoints and spectral product couple additional coefficient loads to the strided staged FFT access pattern. Test the existing four-transform tile with fusion before retiring the seven-pass schedule. The tile changes shared-memory consumption and lane ownership, not the convolution arithmetic, coefficient representation, number of global passes or global workspace. The smooth length 96000 is already served by a substantially faster direct mixed-radix transform; include it as an execution diagnostic, not as a recommended convolution workload.

### Tiled Bluestein fusion

The tiled fusion campaign passed all 13 stages, 199 configurations per API and 5970 measured samples. Independent recomputation of the raw process medians agrees with the summaries; all stderr logs are empty. The faster of the two four-pass schedules beats seven-pass staging in all 37 GPU and complete submission comparisons on each API. Median seven-pass/best-four-pass speed ratios are 1.321/1.231 for GPU time and 1.166/1.093 for complete submission (D3D12/Vulkan).

GPU execution (µs), seven-pass / independent four-pass / tiled four-pass:

| Length x batch | D3D12 | Vulkan |
|---:|---:|---:|
| 509 x 1 | 8.72 / 6.52 / 6.64 | 7.72 / 6.36 / 6.68 |
| 2053 x 1 | 13.64 / 9.52 / 9.76 | 14.28 / 12.12 / 11.44 |
| 65521 x 8 | 1524.44 / 1379.32 / 1226.12 | 1516.92 / 1756.92 / 1452.56 |
| 96000 x 8 | 2336.04 / 2525.60 / 1753.48 | 2771.48 / 3335.36 / 2291.40 |
| 524287 x 1 | 1841.60 / 1779.72 / 1444.40 | 2045.76 / 2279.28 / 1565.96 |

Tiled fusion improves 23/37 and 22/37 GPU medians against independent fusion. At 96000 x 8 complete submission falls from 2429.3 to 1939.5 µs on D3D12 and 2967.6 to 2522.8 µs on Vulkan relative to seven-pass staging. The results support improving locality when fusing adjacent operations, without establishing a specific hardware-level cause.

Retain the two fused schedules: independent staging exposes more workgroups and uses 8 KiB shared storage; tiled staging improves access locality at 32 KiB. Local Bluestein remains useful for short batched transforms (512 x 64: 16.16/10.80 µs local versus 41.28/32.48 µs tiled fused). Remove the standalone chirp, spectral-product and truncation kernels and the seven-pass recording path. Preserve their measurements; the resident regression suite contains the 162 remaining configurations. These findings characterize the tested device and workload matrix, not a universal schedule-selection threshold.

### Real Fourier execution and preparation

The real-fourier campaign passed 13 stages, 254 configurations per API and 7620 measured samples. All stderr logs are empty. Raw per-process GPU and complete-submission medians reproduce the summaries. Forward transforms are unnormalized; inverse transforms are length-normalized and consume independently prepared frequency data. Complex baselines already have resident complex input.

For 36 matched smooth real/complex comparisons, the real schedules improve 26/36 and 28/36 GPU medians, with median complex/real speed ratios of 1.125/1.118 (D3D12/Vulkan). Complete-submission ratios are 1.018/1.049. The local even forward reconstruction can offset the arithmetic savings at small populations; the inverse does not require that final pairing. Odd real boundaries reduce external storage without halving the internal transform.

For 40 matched Bluestein boundary comparisons, the best full-length real/complex GPU-time ratios (complex/real) have medians of 1.001/1.009. Boundary specialization alone does not substantially reduce the convolution arithmetic. Large-case improvements are workload-specific.

For 22 matched even-length forward/inverse comparisons, the best packed schedule beats the best full-length real schedule in 21/22 and 22/22 GPU medians, with median speed ratios 1.965/1.712. Complete submission improves 20/22 on both APIs, with median ratios 1.298/1.263. Tiled packing improves 14/22 GPU medians against independent packing on each API; retain both.

Selected single forward transforms, GPU time (µs), full-length real / independent packed / tiled packed:

| Length | D3D12 | Vulkan |
|---:|---:|---:|
| 1018 | 6.96 / 7.00 / 7.36 | 7.04 / 6.80 / 7.36 |
| 131042 | 179.72 / 86.68 / 56.52 | 256.92 / 136.64 / 113.72 |
| 524286 | 1140.00 / 464.00 / 335.92 | 1519.32 / 622.00 / 465.56 |

At 524286, complete submission falls from 1261.3 to 414.4 µs on D3D12 and from 1629.5 to 533.3 µs on Vulkan. The staged packed forward uses five passes instead of four, but half the convolution extent and invocation scratch. At 1018 x 1 the schedules are close, and full-length staging remains competitive. Keep the full-length real boundary variants for arbitrary odd lengths and the small-population comparison; there is no distinct even-only full-length implementation to remove. The local packed schedule also wins where staging overhead dominates. No universal selection threshold follows from these measurements.

Preparation wall time (ms), excluding allocation, pipeline creation and verification:

| Preparation | D3D12 | Vulkan |
|---|---:|---:|
| Full roots 65536 | 0.413 | 0.338 |
| Full roots 192000 | 1.118 | 1.150 |
| Full Bluestein 131042 | 3.751 | 3.713 |
| Packed Bluestein 131042 | 2.283 | 2.294 |
| Full Bluestein 524286 | 13.767 | 14.056 |
| Packed Bluestein 524286 | 9.656 | 9.678 |

At 524286 the packed preparation recording medians are 8.350/8.350 ms; GPU medians are 1.069/1.109 ms. Host generation and upload-memory writes dominate this timing boundary. Preparation costs about 23/18 times the corresponding tiled packed forward submission, so preparation must be reusable independently of invocation storage. This ratio expresses relative cost, not a break-even count against an alternative. Packed preparation is already cheaper than full preparation at this length. Retain explicit coefficient ownership and schedule selection; do not regenerate coefficients during resident execution. Host generation optimization is a separate measured opportunity, not a prerequisite for multidimensional composition.

### Multidimensional axis and layout scheduling

The nd-fourier campaign passed 13 stages, 200 configurations per API and 6000 measured samples. Raw process medians reproduce the reported GPU and complete-submission medians; stderr logs are empty. Both real and complex transforms consume independently prepared inverse spectra. Each schedule includes its explicit permutations but no canonicalization copies.

GPU winner counts for 36 matched 3D direction/domain/geometry/population cases per API:

| Schedule | D3D12 | Vulkan |
|---|---:|---:|
| Strided both | 22 | 16 |
| Transpose y only | 3 | 7 |
| Transpose z only | 6 | 5 |
| Transpose both | 5 | 8 |

Hybrids improve on the better of the two extreme schedules by up to 1.219/1.290x GPU and 1.192/1.257x complete submission (D3D12/Vulkan). For the real 64^3 batch-four forward, y-only transposition takes 1.141/1.061 ms GPU versus 1.526/1.526 ms strided and 1.391/1.355 ms fully transposed. For the complex 64^3 batch-four inverse, the Vulkan y-only schedule takes 1.133 ms against 1.462 ms strided and 1.488 ms fully transposed.

Single 128^3 real inverse GPU times (ms):

| Schedule | D3D12 | Vulkan |
|---|---:|---:|
| Strided both | 1.093 | 1.361 |
| Transpose y only | 0.989 | 1.245 |
| Transpose z only | 1.020 | 1.062 |
| Transpose both | 0.887 | 1.264 |

The fastest forward and inverse GPU schedules differ in 11 of 32 matched geometry/domain/population cases on each API. Selecting each direction in isolation can require a permutation between incompatible spectra. Optimize the dependent pipeline and retain physical order as part of the prepared execution contract. All four 3D schedules earn their place; express them as combinations of the same rank-independent axis passes rather than separate implementations. The results do not justify an automatic device-independent selection heuristic.

### Resident periodic spectral Poisson composition

The poisson campaign passed all 13 stages, with 50 configurations per API and 1500 measured solves. Raw per-process medians reproduce the summary GPU and complete-submission medians; stderr logs are empty. Each timed submission contains the complete forward transform, in-place spectral diagonal application, and inverse transform. Source transfers, reusable coefficient and diagonal preparation, guard seeding, and verification are excluded.

Selected GPU medians (ms), best measured schedule per API:

| Grid and batch count | D3D12 | Vulkan |
|---|---:|---:|
| 256 x 256 x 1 | 0.02192 | 0.02548 |
| 64^3 x 1 | 0.22248 | 0.33588 |
| 64^3 x 4 | 1.21052 | 1.81604 |
| 96 x 100 x 120 x 1 | 1.02408 | 1.26100 |
| 128^3 x 1 | 1.57608 | 1.99112 |

For the single 128^3 solve, the respective best GPU schedules transpose z only and transpose both outer axes. Their complete-submission medians are 1.7884 and 2.2306 ms. All four layout combinations win at least one of the nine matched 3D workloads across the two APIs. The best hybrid improves over the better of the two extreme schedules in 2/9 and 3/9 GPU comparisons, with maximum ratios of 1.103/1.039 (D3D12/Vulkan).

The minimum sum of the earlier isolated real forward and inverse GPU medians selects a different schedule from the measured complete solve in 6/16 and 7/16 workloads; complete-submission choices differ in 9/16 on both APIs. These are separate campaigns at different revisions, not a controlled measurement of fusion or locality. The measured pipeline-to-isolated-GPU-sum ratios range from 0.334 to 2.341 on D3D12 and 0.193 to 2.708 on Vulkan. They cannot be interpreted as the cost of the diagonal or as a guaranteed composition speedup. Use end-to-end matched measurements for future execution-plan decisions.

The Vulkan 256 x 256 batch-eight strided solve has process GPU medians of 0.74040, 1.13392, 0.15404, 0.96488 and 0.15576 ms. The transposed medians are 0.14080, 1.01464, 0.13992, 0.68456 and 0.14660 ms. Their aggregate medians differ substantially but their process distributions overlap. No cause or portable schedule threshold is established. Retain explicit layout selection; future scheduler calibration must account for measurement variability.

The periodic solver uses continuous spectral eigenvalues and projects out the constant mode. A separately discretized matrix-free elliptic solver is a distinct operator; compare both against manufactured solutions and grid refinement rather than demanding identical finite-grid solutions.

### Benchmark reproducibility and unresolved Vulkan execution regimes

The spatial campaign with nine interleaved runs exhibited two Vulkan GPU timing regimes. A conventional 256 x 192 x 16 zero-exterior FP32 contraction measured about 255 and 535 microseconds; submission completion time followed the GPU interval rather than recording time. Vulkan-only execution predominantly reproduced the slower regime. The split did not consistently follow alternating backend order across campaigns.

Five independent measured processes, each preceded by a full matching warm-up process, substantially improved reproducibility. All 23 stages and 6480 warm-up and measured samples passed exact numerical verification. Across 108 configurations per API, the median max/min process-median spread decreased from 1.87% to 1.38% on D3D12 and from 11.27% to 1.54% on Vulkan. The warmed Vulkan conventional zero-exterior case measured 534.96–537.00 microseconds despite warm-up medians spanning 254.88–536.20 microseconds. Small halo materializations retain substantial relative timing variation.

The standard benchmark protocol retains warm-up and measured evidence separately, with only the measured runs contributing to aggregate statistics. Existing per-case warm-up submissions remain in place. The underlying Vulkan discrepancy is unresolved: the warm-up protocol establishes a reproducible regime, not an explanation or an optimal execution state. Investigate workload-order effects, driver-managed device state, GPU clocks and queue scheduling with separate diagnostic campaigns. Do not infer a universal scheduling threshold or claim the slower regime is inherent to Vulkan.

### Native and compensated contraction precision

Five paired warm-up and measured runs on Radeon 8060S passed all 23 stages, with 1440 recorded GPU timings and 1920 accuracy records (including per-case warm-up submissions). All arithmetic results were invariant across APIs and processes. Native FP64 matched the exact dyadic references; compensated FP32 matched every correctly rounded binary32 reference element in both patterns. The general-pattern relative Frobenius errors for ordinary and compensated FP32 were respectively 2.804e-7/2.468e-8, 5.979e-7/2.592e-8 and 2.765e-7/2.533e-8 for the three geometries below. Both ordinary schedules lost the entire cancellation-heavy result; compensated FP32 recovered it exactly.

Median measured-process GPU intervals in microseconds, general pattern:

| M x N x K | D3D12 FP32 | D3D12 blocked | D3D12 compensated | D3D12 FP64 | Vulkan FP32 | Vulkan blocked | Vulkan compensated | Vulkan FP64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 x 64 x 257 | 13.80 | 29.16 | 12.72 | 20.20 | 12.56 | 23.48 | 13.12 | 16.48 |
| 192 x 128 x 1024 | 46.44 | 99.88 | 64.60 | 152.68 | 46.84 | 81.80 | 110.64 | 234.76 |
| 512 x 512 x 256 | 34.24 | 31.24 | 183.16 | 337.00 | 55.24 | 36.48 | 291.48 | 615.92 |

Compensated FP32 is 1.26–2.39 times faster than native FP64 across the twelve matched comparisons. FP32 output cannot retain information beyond its final storage resolution; correctly rounded output in these fixtures does not establish a general correctly rounded contract. The schedules differ in tile and register blocking, so timing ratios are not isolated arithmetic throughput measurements. Conversion, upload and readback are outside the timed resident contractions.

Median max/min process-median spread was 1.67% on D3D12 and 0.95% on Vulkan. The 64 x 64 x 257 cancellation-heavy ordinary FP32 case exhibited 4.37x and 4.53x spreads respectively despite paired warm-ups. The underlying timing-state investigation remains open; variability is not exclusive to Vulkan.

### Mixed-precision SPD refinement

Dense manufactured Walsh-basis SPD systems with exact binary32 coefficients and five right-hand sides passed qualification on both physical backends. The first correction solves from zero with the FP32 Cholesky factor. Five further corrections reuse that factor with FP64 residual evaluation and solution accumulation.

| Order | Spectral condition number | D3D12 forward error, 1 / 6 corrections | Vulkan forward error, 1 / 6 corrections |
| ---: | ---: | ---: | ---: |
| 32 | 4096 | 3.63511e-5 / 1.27547e-13 | 3.72823e-5 / 1.21942e-13 |
| 64 | 65536 | 6.46844e-4 / 1.59068e-12 | 7.16283e-4 / 1.57284e-12 |
| 128 | 262144 | 1.92509e-3 / 6.36793e-12 | 1.71213e-3 / 7.04565e-12 |

After six corrections, normwise backward errors were 4.17e-17 to 4.78e-17 across both backends. These are manufactured systems, not a guarantee of refinement convergence for arbitrary SPD inputs. The factor rejection and independently pitched storage contracts also passed.

### Batched eigensystems and lattice dynamics

Real symmetric and complex Hermitian eigensystems of orders 1, 2, 7, 16 and 32, generalized Hermitian-definite compositions and mass-weighted diatomic lattice dynamical matrices passed physical qualification on Radeon 8060S on both APIs. Maximum observed errors:

| Quantity | D3D12 | Vulkan |
| --- | ---: | ---: |
| Symmetric relative eigenpair residual | 7.33412e-7 | 6.45864e-7 |
| Symmetric orthogonality RMS | 8.76619e-7 | 7.12695e-7 |
| Symmetric clustered projector error | 1.41771e-6 | 1.37342e-6 |
| Hermitian relative eigenpair residual | 1.95256e-6 | 7.02697e-7 |
| Hermitian orthogonality RMS | 1.14769e-6 | 9.29615e-7 |
| Hermitian clustered projector error | 1.63790e-5 | 1.91038e-6 |
| Generalized scaled residual | 9.87966e-8 | 9.65529e-8 |
| Generalized metric orthogonality RMS | 1.01759e-6 | 8.44887e-7 |
| Generalized Cholesky reconstruction | 5.94225e-8 | 5.94225e-8 |
| Generalized maximum eigenvalue error | 1.04904e-5 | 8.58307e-6 |
| Lattice maximum assembly error | 7.88486e-8 | 7.88486e-8 |
| Lattice maximum eigenvalue error | 9.53674e-7 | 9.53674e-7 |
| Lattice relative eigenpair residual | 1.43222e-7 | 1.43222e-7 |
| Lattice acoustic projector error | 4.14785e-8 | 4.14785e-8 |
| Gamma acoustic eigenvalue error | 0 | 0 |

The order-16 clustered Hermitian fixture converged in five sweeps on D3D12 (projector error 1.63790e-5) and six on Vulkan (1.10584e-6). Both satisfy the specified acceptance criteria. The off-diagonal stopping tolerance does not guarantee a fixed clustered-subspace error independently of the spectral separation. The largest tested order converged in six sweeps on both APIs. The unstable one- and three-polarization lattice models retained minimum eigenvalues of -0.921165 and -0.866464 on both APIs, without clipping or acoustic sum-rule correction.

Batched resident CG and Jacobi PCG restart qualification on 33 nontridiagonal 129-row systems passed on both APIs. The maximum errors in the independently recomputed residual norm were 3.36046e-7 and 3.17894e-7 respectively; the recursive/recomputed norm gaps were 6.45452e-7 and 7.92854e-7. Successful systems used 10–22 and 9–21 total iterations across the interrupted and restarted recurrences. Zero-budget recomputation preserved the iterate; exact-initial and indefinite systems retained their distinct convergence and breakdown contracts.

### Dense solver populations

Five paired warm-up and measured processes on Radeon 8060S passed all 23 stages, with 1350 measured timing samples across 45 configurations per API. Installed dense consumer qualification passed. All timed numerical checks passed, and aggregate Jacobi sweep counts were invariant across runs and APIs. Median GPU intervals (microseconds; median of the five process medians), 256 matrices:

| Operation | Order | D3D12 | Vulkan |
| --- | ---: | ---: | ---: |
| QR + least squares | 8 | 74.40 | 91.48 |
| QR + least squares | 16 | 244.28 | 264.80 |
| QR + least squares | 32 | 931.80 | 1730.64 |
| Reused QR solve | 8 | 11.36 | 21.16 |
| Reused QR solve | 16 | 24.60 | 46.48 |
| Reused QR solve | 32 | 181.96 | 255.88 |
| Symmetric eigen | 8 | 51.52 | 91.56 |
| Symmetric eigen | 16 | 131.16 | 286.40 |
| Symmetric eigen | 32 | 1524.08 | 2155.36 |
| Hermitian eigen | 8 | 78.80 | 138.60 |
| Hermitian eigen | 16 | 184.08 | 354.68 |
| Hermitian eigen | 32 | 1530.36 | 2105.20 |
| Generalized Hermitian eigen | 8 | 106.52 | 171.40 |
| Generalized Hermitian eigen | 16 | 245.76 | 448.76 |
| Generalized Hermitian eigen | 32 | 1366.48 | 2258.28 |

QR shapes are four times taller than their order, with five RHS columns. Reusing factors reduces the 256-matrix resident interval by 4.32–9.93x. Preparation copies and numerical verification are outside timed intervals. Generalized eigen timings include factorization, congruence, Jacobi and backsolve.

Median max/min process-median spread was 2.47% on D3D12 and 0.95% on Vulkan. Outliers include the order-32, 256-matrix QR solve (D3D12 1.95x, Vulkan 1.98x) and the order-16, 256-matrix symmetric eigensolver (Vulkan 3.63x). The timing-state investigation remains open. Apparent inversions between symmetric, complex and generalized solver timings at large populations must not be interpreted as intrinsic arithmetic costs.

### Periodic pair schedules

Five paired warm-up and measured processes on Radeon 8060S passed all
23 stages, with 1080 measured and 1080 warm-up process timing samples
across 36 configurations per API. Recomputed medians agree with the
summaries; error logs are empty. See the
[qualification contract](../../../docs/gpu-qualification.md#periodic-incidence-reduction).
GPU intervals in microseconds, full / atomic / incidence:

| Particles | Distribution | Lifecycle | D3D12 | Vulkan |
| ---: | --- | --- | ---: | ---: |
| 64 | Clustered | Retained | 15.00 / 223.36 / 2.16 | 20.84 / 218.08 / 3.36 |
| 64 | Clustered | Rebuilt | 21.16 / 257.48 / 42.04 | 25.76 / 261.68 / 52.16 |
| 64 | Dispersed | Retained | 21.92 / 20.20 / 2.16 | 31.40 / 20.48 / 2.80 |
| 64 | Dispersed | Rebuilt | 28.20 / 68.52 / 53.32 | 36.40 / 85.40 / 69.76 |
| 257 | Clustered | Retained | 47.56 / 1618.84 / 7.72 | 67.20 / 2805.56 / 16.88 |
| 257 | Clustered | Rebuilt | 55.84 / 1746.00 / 158.12 | 74.56 / 2957.96 / 188.16 |
| 257 | Dispersed | Retained | 48.72 / 78.44 / 3.32 | 71.08 / 82.20 / 5.08 |
| 257 | Dispersed | Rebuilt | 57.00 / 179.28 / 113.08 | 78.72 / 230.40 / 157.40 |
| 1025 | Clustered | Retained | 177.04 / 25519.68 / 250.24 | 254.04 / 46423.80 / 214.08 |
| 1025 | Clustered | Rebuilt | 185.20 / 26057.16 / 1214.32 | 262.56 / 47046.08 / 1272.52 |
| 1025 | Dispersed | Retained | 157.80 / 1368.60 / 18.20 | 236.00 / 2467.68 / 29.92 |
| 1025 | Dispersed | Rebuilt | 166.20 / 1686.96 / 338.40 | 243.44 / 2888.36 / 486.20 |

The independent reference gives 2016/180, 32896/3200 and
524800/52267 clustered/dispersed pairs. These benchmark positions
differ slightly from the boundary-injected qualification fixtures.
Full traversal wins all rebuilt cases on GPU and complete submission.
Retained incidence wins five of six D3D12 and all six Vulkan GPU
comparisons; the 1025 clustered Vulkan full/incidence complete
submission medians are 311.5/342.6 microseconds, reversing the GPU
ordering. For 1025 dispersed, retained incidence wins over full by
8.67x/7.89x GPU and 2.97x/3.03x complete submission. Approximate
additional rebuild cost divided by retained GPU saving suggests
break-even at 2.23/2.18 total evaluations per topology
for that dispersed case; the estimate subtracts separate medians,
not separately measured preparation times.

At capacity 524800, endpoints occupy 4.004 MiB (8 bytes/pair);
incidence adds 4.004 MiB and ten-component pair values add 20.020 MiB
(56 bytes/pair including endpoints, 28.027 MiB total). These logical
sizes exclude row offsets, scans, bin and sort scratch and native
allocation overhead. Full traversal needs no pair-proportional
storage. All benchmark schedules share the same provisioned fixture
allocations; this is an accounting comparison of required buffers,
not a measured peak-memory experiment. Pair-parallel dispatch uses
capacity rather than realized count.

The portable CAS accumulation is particularly unfavorable for
clustered interactions. The measurements do not establish the
cost of native FP32 atomics or isolate contention from shader
execution and memory traffic. Median max/min process-median
spread is 0.97%/0.84% across the configurations; the largest spread
is 1.168x for Vulkan clustered retained incidence at 1025 particles.
Retain the measured controls and compare parallel destination-owned
traversal, avoiding pair-proportional storage and shortening
accumulation chains. No trajectory-level conservation conclusion
follows from this campaign.

### Parallel destination-owned periodic traversal

Five paired warm-up and measured processes passed all 23 stages, 720
measured and 720 warm-up samples, 24 configurations per API. Recomputed
raw process medians match the summaries; error logs are empty. All timed
numerical checks passed. GPU time in microseconds, scalar / 32 lanes:

| Particles | Distribution | Lifecycle | D3D12 | Vulkan |
| ---: | --- | --- | ---: | ---: |
| 64 | Clustered | Retained | 15.00 / 6.84 | 20.84 / 6.32 |
| 64 | Clustered | Rebuilt | 21.16 / 13.00 | 25.76 / 11.40 |
| 64 | Dispersed | Retained | 21.92 / 7.44 | 31.44 / 7.72 |
| 64 | Dispersed | Rebuilt | 28.20 / 14.24 | 36.36 / 12.68 |
| 257 | Clustered | Retained | 47.00 / 8.60 | 67.16 / 10.80 |
| 257 | Clustered | Rebuilt | 55.28 / 16.32 | 74.56 / 18.08 |
| 257 | Dispersed | Retained | 49.32 / 8.56 | 71.08 / 8.72 |
| 257 | Dispersed | Rebuilt | 57.00 / 16.16 | 78.60 / 15.92 |
| 1025 | Clustered | Retained | 176.72 / 17.68 | 254.08 / 38.88 |
| 1025 | Clustered | Rebuilt | 185.12 / 25.64 | 263.04 / 46.68 |
| 1025 | Dispersed | Retained | 158.08 / 12.96 | 236.08 / 22.28 |
| 1025 | Dispersed | Rebuilt | 166.04 / 20.92 | 243.12 / 29.92 |

Parallel traversal wins every matched GPU and wall comparison. At
1025 particles, rebuilt wall medians fall from 251.3/321.5 to
83.2/103.4 microseconds clustered and from 230.2/302.9 to 78.3/83.8
microseconds dispersed (D3D12/Vulkan). Relative to the earlier retained
incidence campaign, its 1025-particle GPU medians are smaller in all
four matched cases. This is a cross-campaign comparison; the dispersed
differences are smaller than the clustered ones. No pair-proportional
global workspace is required, and the mathematical interaction
multiplicity is unchanged relative to scalar traversal. Parallelism
within one destination and the local reduction tree are independently
selectable from ownership and pair materialization. The benchmark does
not record numerical error maxima or trajectory drift.

Median max/min process-median spread is 0.67%/1.00%. The 1025 clustered
Vulkan retained parallel case has process medians 38.92, 38.88, 23.68,
39.12 and 24.24 microseconds; the timing regimes remain unresolved.
Retain scalar traversal as a control and qualify the parallel edge
cases and temporal composition. No universal lane selection threshold
is established.

### Bounded overlap-add stream delivery

All 23 stages passed on Radeon 8060S with five paired warm-up and
measured processes per API, 18 configurations per API, 540 measured
and 540 warm-up samples. All delivered numerical results and final
state checks passed; error logs are empty. Recomputed medians of
process medians match the summaries. See the
[streaming contract](../../../docs/gpu-qualification.md#weighted-overlap-add).

Wall milliseconds for two streams (256 input frames and six tail
hops), including input staging, submission, waits and CPU consumption.
Each entry lists capacities 1 / 2 / 4:

| Frame length | API | Staged | Direct host-visible |
| ---: | --- | ---: | ---: |
| 256 | D3D12 | 13.5062 / 6.8146 / 4.0986 | 12.4659 / 6.0844 / 3.6028 |
| 256 | Vulkan | 10.7151 / 4.4479 / 4.4601 | 10.3365 / 4.3589 / 4.3543 |
| 4096 | D3D12 | 14.8102 / 7.8638 / 5.0150 | 13.7591 / 6.5383 / 4.3526 |
| 4096 | Vulkan | 11.9674 / 5.9619 / 5.9063 | 12.8128 / 5.9481 / 5.8001 |
| 65536 | D3D12 | 21.0782 / 11.7205 / 9.2103 | 20.4237 / 11.1097 / 9.1093 |
| 65536 | Vulkan | 22.0750 / 12.9363 / 12.8449 | 21.9201 / 12.9624 / 12.6318 |

At length 256, direct D3D12 delivery improves 3.46x from one to
four slots; Vulkan improves 2.37x from one to two, with essentially
no additional improvement at four. At length 65536, corresponding
gains are 2.24x and 1.69x. At two slots, Vulkan's length-256
direct explicit wait median is 0.0826 ms while submission is
3.8521 ms, compared with D3D12 4.2388 and 1.2164 ms. At four
slots the medians are 0.0820/3.8443 ms and 1.9623/1.0389 ms.
Thus submission overhead is material even when explicit waits are
nearly eliminated; these host timings do not explain the separate
GPU execution timing regimes. Median max/min wall process-median
ratios are 1.103/1.114, with maxima 1.239/1.549 (D3D12/Vulkan).
Small differences between two and four slots or placement paths
are not reliable universal rankings.

At length 65536 and capacity four, staged/direct device logical
storage is 3.5/3 MiB, host result storage 0.5 MiB and upload
storage 2 MiB. The two circular accumulators account for 1 MiB
of device storage. Each batch copies 128 MiB of input and, for
staged output, another 32.75 MiB of results. Direct output removes
these logical result copies, not necessarily physical memory traffic.
At four slots the direct path is only 1.011x/1.017x faster than
staging at this length. These storage counts exclude allocation
overhead and reference-only readback.

The original Vulkan CSVs incorrectly label native memory placement
as D3D12. Backend-specific entry points now supply native placement
reporting, and the evidence parser rejects cross-backend labels.
The original timing and numerical results remain valid; the actual
Vulkan memory-type indices in those measurements are not established.
No placement-specific causal inference is drawn from them.

The single-process corrective placement run passed all five stages
and 108 measured samples, with empty error logs and independently
recomputed medians. All Vulkan staged and direct samples report
type 3 (host-visible, coherent, cached, not device-local); D3D12
reports readback and write-back respectively. This establishes
placement for the corrective run only. It is not a replacement
five-process timing campaign.

### Mask density and resident attention schedules

The initial materialized/tiled campaign passed all 23 stages, with
1080 measured and 1080 warm-up samples across 36 configurations per
API. All error logs are empty; independently recomputed GPU medians
match the summaries. Median max/min process-median GPU ratios are
1.0072/1.0088 (D3D12/Vulkan), maxima 1.187/1.049.
GPU intervals in microseconds, materialized / tiled:

| Queries x keys | Mask | D3D12 | Vulkan |
| --- | --- | ---: | ---: |
| 1 x 4096 | Full | 155.24 / 842.24 | 174.16 / 744.32 |
| 1 x 4096 | Causal | 155.80 / 842.08 | 173.96 / 730.08 |
| 1 x 4096 | Window | 149.48 / 14.36 | 167.80 / 12.56 |
| 64 x 1024 | Full | 45.96 / 210.52 | 53.20 / 193.52 |
| 64 x 1024 | Causal | 46.00 / 210.52 | 53.28 / 193.36 |
| 64 x 1024 | Window | 44.16 / 12.68 | 51.56 / 11.60 |
| 256 x 1024 | Full | 56.20 / 213.00 | 68.28 / 216.24 |
| 256 x 1024 | Causal | 56.12 / 211.92 | 68.20 / 211.88 |
| 256 x 1024 | Window | 54.32 / 13.00 | 66.00 / 13.84 |
| 257 x 513 | Full | 31.84 / 101.48 | 41.60 / 153.56 |
| 257 x 513 | Causal | 31.88 / 100.28 | 40.76 / 129.84 |
| 257 x 513 | Window | 30.16 / 13.04 | 39.64 / 18.28 |
| 512 x 512 | Full | 36.68 / 114.28 | 47.20 / 184.44 |
| 512 x 512 | Causal | 35.72 / 107.88 | 46.36 / 111.48 |
| 512 x 512 | Window | 34.80 / 21.68 | 45.52 / 25.20 |
| 1024 x 1024 | Full | 116.32 / 393.00 | 144.28 / 700.92 |
| 1024 x 1024 | Causal | 101.28 / 237.64 | 135.60 / 321.92 |
| 1024 x 1024 | Window | 95.52 / 35.52 | 130.88 / 44.44 |

All full and causal configurations favor materialization; every
window configuration favors tiling, also for complete submission
time. At 1 x 4096 the causal interval is identical to full;
the full-to-window tiled GPU improvement is 58.7x/59.3x.
The window contains 1/64 of the keys, and the materialized
contractions still cover the full shape. For 1024 x 1024, full
tiled execution avoids 4 MiB of logical scratch but takes
3.38x/4.86x longer on the GPU. Single-query full tiled execution
has one workgroup and 128 sequential 32-key tiles; the observed
performance is consistent with limited parallelism and repeated
local synchronization, not an isolated measurement of either cost.

The next controlled alternative splits the key axis with explicit
partial state. At 1 x 4096 and width 64 the scratch is 4224 bytes
rather than 16384; at 1024 x 1024 it is 1081344 bytes rather
than 4194304. The unsplit tiled control has no global scratch.
Retain mask density, realized interval lengths, output-channel
partitioning, partial state and available query parallelism as
independent scheduling inputs. No universal crossover threshold
is established.

### Split-key attention

All 23 stages passed in the matched three-schedule campaign, with
1620 measured and 1620 warm-up samples across 54 configurations per
API. Error logs are empty; independently recomputed GPU and wall
medians agree with the summaries. Median max/min process-median GPU
ratios are 1.0075/1.0126, maxima 1.160/1.047 (D3D12/Vulkan).
GPU microseconds, materialized / tiled / split:

| Queries x keys | Mask | D3D12 | Vulkan |
| --- | --- | ---: | ---: |
| 1 x 4096 | Full | 155.08 / 841.40 / 5.60 | 174.24 / 742.48 / 52.04 |
| 1 x 4096 | Causal | 155.68 / 840.76 / 5.60 | 174.04 / 742.40 / 52.04 |
| 1 x 4096 | Window | 148.28 / 14.40 / 2.08 | 168.16 / 12.84 / 13.80 |
| 64 x 1024 | Full | 45.96 / 210.52 / 57.20 | 53.20 / 193.48 / 57.40 |
| 64 x 1024 | Causal | 46.04 / 210.56 / 57.16 | 53.32 / 193.36 / 57.08 |
| 64 x 1024 | Window | 44.16 / 12.68 / 14.08 | 51.76 / 11.60 / 12.64 |
| 256 x 1024 | Full | 56.00 / 213.00 / 116.24 | 68.68 / 216.16 / 189.12 |
| 256 x 1024 | Causal | 55.96 / 211.96 / 115.92 | 68.64 / 212.00 / 164.40 |
| 256 x 1024 | Window | 54.32 / 12.88 / 14.48 | 66.16 / 13.76 / 15.08 |
| 257 x 513 | Full | 31.84 / 101.52 / 93.72 | 41.56 / 153.60 / 148.24 |
| 257 x 513 | Causal | 31.36 / 100.28 / 82.28 | 40.92 / 129.64 / 113.08 |
| 257 x 513 | Window | 30.20 / 13.08 / 14.68 | 39.56 / 18.24 / 20.44 |
| 512 x 512 | Full | 36.24 / 114.32 / 105.64 | 47.24 / 184.68 / 170.44 |
| 512 x 512 | Causal | 35.56 / 107.84 / 65.96 | 46.40 / 111.72 / 101.08 |
| 512 x 512 | Window | 34.76 / 21.68 / 23.60 | 45.44 / 25.20 / 27.72 |
| 1024 x 1024 | Full | 115.72 / 393.48 / 321.80 | 145.00 / 700.96 / 502.96 |
| 1024 x 1024 | Causal | 101.12 / 238.24 / 196.16 | 134.28 / 322.28 / 258.20 |
| 1024 x 1024 | Window | 96.16 / 35.80 / 38.12 | 130.84 / 44.44 / 48.40 |

Single-query full wall medians are 225.1/921.6/120.4 us (D3D12)
and 231.2/817.0/112.0 us (Vulkan). Split improves complete
submission 1.87x/2.06x versus materialization, using 4224 rather
than 16384 scratch bytes. The 5.60 us D3D12 GPU interval differs
substantially from Vulkan and does not imply a corresponding
wall advantage; timestamp boundaries and execution regimes warrant
independent investigation. For all other full/causal populations
materialization wins GPU time. Tiling wins all window GPU comparisons
except D3D12 single-query, where tiled/split wall medians are
73.8/74.3 us. Retain all three schedules for distinct measured
workloads, not universal thresholds. Split partial storage and
additional dispatch are justified by key-axis parallelism in the
low-query case. The timed output checks and the separate
[pitched partial/empty-domain guard suite](../../../docs/gpu-qualification.md#interval-masked-attention) passed on both APIs.

### Nonlinear composition performance

Five paired warm-up and measured processes on Radeon 8060S
passed all 23 stages, with 990 measured and 990 warm-up samples
across 33 configurations per API. Error logs are empty; all
per-case sample sets are complete, and independently recomputed
GPU, recording, submit/wait and wall medians match the summaries.
Median max/min process-median GPU ratios are 1.00261/1.04211,
maxima 1.06214/1.07568 (D3D12/Vulkan). Wall ratios have medians
1.05538/1.05381. The numerical checks use the
[explicit contracts](../../../docs/gpu-qualification.md#nonlinear-composition-performance-and-argument-representation).

Burgers GPU and wall intervals in microseconds for all 32
steps, fused / materialized:

| Cells | D3D12 GPU | Vulkan GPU | D3D12 wall | Vulkan wall |
| ---: | ---: | ---: | ---: | ---: |
| 257 | 15.36 / 32.80 | 14.08 / 31.88 | 87.20 / 117.60 | 70.50 / 99.90 |
| 4096 | 15.68 / 34.12 | 15.32 / 33.80 | 86.80 / 122.60 | 70.70 / 100.90 |
| 65536 | 27.08 / 57.96 | 37.56 / 76.16 | 96.50 / 149.20 | 96.60 / 144.50 |

Fusion wins all comparisons, improving GPU time 2.03–2.26x
and complete submission 1.35–1.55x, while reducing numerical
field storage from 12 to 8 bytes per cell. This removes one
dispatch per time step and recomputes oriented fluxes; it does
not isolate individual synchronization or memory-traffic costs.

Boys moment GPU intervals in microseconds, FP32 / FP16 / BF16
argument storage, all with FP32 evaluation and accumulation:

| Arguments | Order | D3D12 | Vulkan |
| ---: | ---: | ---: | ---: |
| 257 | 0 | 2.08 / 2.12 / 2.12 | 3.52 / 3.60 / 3.60 |
| 257 | 8 | 5.60 / 5.60 / 5.60 | 7.88 / 7.96 / 7.92 |
| 257 | 16 | 5.60 / 5.60 / 5.60 | 7.88 / 7.96 / 7.92 |
| 4096 | 0 | 6.76 / 6.76 / 6.76 | 7.96 / 7.96 / 8.00 |
| 4096 | 8 | 62.00 / 61.44 / 61.44 | 78.56 / 79.16 / 79.16 |
| 4096 | 16 | 60.84 / 61.44 / 61.44 | 83.48 / 82.12 / 82.76 |
| 65536 | 0 | 86.36 / 87.36 / 86.88 | 82.52 / 81.12 / 82.24 |
| 65536 | 8 | 1163.48 / 1162.16 / 1168.52 | 1225.96 / 1209.40 / 1201.16 |
| 65536 | 16 | 1382.04 / 1377.32 / 1379.80 | 1310.88 / 1309.72 / 1276.88 |

At 65536 arguments and order 16, complete submission medians
are 1468.50/1471.10/1476.40 us and 1393.50/1391.20/1366.90 us.
Narrowing reduces argument storage from 256 to 128 KiB, but
the materialized FP32 ladder retains 4.25 MiB, plus 256 KiB
of FP32 coefficients. All three representations pass their
decoded-domain bounds. The measured timing differences do not
justify narrowing solely for speed. The independent host
representation study finds maximum order-16 changes of 0.6644%
and 4.8261% from FP16 and BF16 rounding alone. Input rounding
can dominate qualified evaluation error, particularly at high
order; allocation reduction alone does not justify it. A
streamed or fused moment accumulation remains an algorithmic
alternative when the ladder has no independent consumer.

### Isolated spatial timing regimes

The initial predecessor/batch-depth diagnostic passed all 23
numerical stages with 360 measured and 360 warm-up samples.
All numerical-stage error logs are empty; independently
recomputed per-process timing medians match the retained summaries.
Windows counter collection terminated with CounterApiError
(invalid counter sample), produced no telemetry, and prevented
normal campaign finalization. The following medians of measured
process medians are independently reconstructed from raw evidence;
they are not a successful traced campaign. Units are microseconds
per target dispatch (32-dispatch batch interval divided by 32).

| Order | Predecessor | D3D12 single / batch | Vulkan single / batch |
| --- | --- | ---: | ---: |
| Forward | None | 274.96 / 280.88 | 535.72 / 555.34 |
| Forward | Conventional | 287.28 / 285.15 | 536.44 / 535.68 |
| Forward | Tiled | 291.48 / 289.14 | 536.00 / 535.89 |
| Reverse | None | 275.72 / 278.67 | 537.40 / 536.43 |
| Reverse | Conventional | 284.08 / 282.07 | 537.48 / 536.62 |
| Reverse | Tiled | 291.52 / 285.80 | 536.08 / 535.99 |

Measured process-median ranges across all conditions are
274.84–296.00 us on D3D12 and 522.76–577.16 us on Vulkan.
Neither the tested immediate predecessor nor 32 repeated
dispatches recovers the approximately 255 us Vulkan regime
in measured processes. The persistent difference in device intervals is not
explained by per-submission host overhead. The earlier regime
remains unexplained; no device-clock or driver-state correlation
is available from this run.

The corrective traced campaign passed all 12 stages, with 144
measured and 144 warm-up samples. Independently recomputed
GPU, recording, submission/wait and wall medians match the
aggregate summaries. All numerical-stage error logs are empty.
The counter error recurs four times, but collection retains
1468 valid GPU instance samples and 32 invalid samples
(status 0xc0000bc6, null value), plus four valid readings each
of processor utility and frequency. There are four counter
records spanning 6.49 seconds; CPU frequency is reported as
3000 MHz and total processor utility ranges from 2.62% to
3.37%. GPU engine utilization is not GPU frequency, and the
sampling intervals cannot resolve individual dispatches.
No causal correlation with hardware or driver state is established.

Repeated median GPU microseconds per target dispatch:

| Order | Predecessor | D3D12 single / batch | Vulkan single / batch |
| --- | --- | ---: | ---: |
| Forward | None | 274.76 / 280.36 | 536.16 / 555.16 |
| Forward | Conventional | 284.76 / 284.44 | 537.10 / 549.20 |
| Forward | Tiled | 292.84 / 287.22 | 532.82 / 543.07 |
| Reverse | None | 275.66 / 280.31 | 536.80 / 536.48 |
| Reverse | Conventional | 289.14 / 283.20 | 537.06 / 538.21 |
| Reverse | Tiled | 289.94 / 289.20 | 534.30 / 535.93 |

Measured process-median ranges across conditions are
274.72–294.68 us and 529.04–575.28 us respectively. The
Vulkan median remains 1.82–1.98 times the matched D3D12
median across conditions. Neither campaign recovers the earlier fast regime in measured
processes. Warm-up process evidence below establishes a separate
within-process transition. No backend-wide cost ratio or
causal explanation follows from these measurements.

A post-reboot repetition passed all 12 stages, with 144 measured
and 144 warm-up samples. Native capability reports are unchanged
from the corrective traced run. The counter collector retains
1080 valid GPU samples and 16 invalid samples, reporting two
CounterApiError diagnostics; all numerical-stage error logs
are empty. Across the 24 matched measured cases, GPU medians
change by -1.36% to +2.87% on D3D12 and -0.97% to +3.69%
on Vulkan. Post-reboot measured process-median intervals are
275.32–299.84 us and 523.49–579.10 us per dispatch respectively.

Chronological raw warm-up samples from all three campaigns
reveal a fast-to-slow transition within the first Vulkan process.
The conventional target pipeline, input and destination remain
unchanged. First Vulkan warm-up process medians, microseconds
per dispatch, in actual execution order:

| Prelude / target batch | Initial | Corrective trace | Post-reboot trace |
| --- | ---: | ---: | ---: |
| None / 1 | 254.84 | 255.32 | 256.60 |
| None / 32 | 256.40 | 256.99 | 257.21 |
| Conventional / 1 | 259.08 | 259.76 | 256.92 |
| Conventional / 32 | 259.51 | 259.13 | 256.53 |
| Tiled / 1 | 536.04 | 276.52 | 264.24 |
| Tiled / 32 | 535.48 | 556.10 | 537.45 |
| Tiled / 1 (reverse) | 536.76 | 536.72 | 526.56 |
| Tiled / 32 (reverse) | 535.86 | 535.62 | 537.66 |
| Conventional / 1 (reverse) | 537.00 | 536.12 | 538.64 |
| Conventional / 32 (reverse) | 547.51 | 540.25 | 538.18 |
| None / 1 (reverse) | 538.16 | 537.96 | 539.20 |
| None / 32 (reverse) | 536.37 | 536.09 | 538.12 |

In the corrective trace, individual samples of the first
tiled-prelude single-dispatch case are 271.00, 276.52 and
586.92 us; the transition is visible within the configuration.
After reboot, the none/32 case completes in a median 8.370 ms
wall time in the first warm-up and 17.706 ms in measured
processes. Thus the timing regimes are also present in CPU
completion measurements. The association with tiled preludes
is confounded by cumulative execution and elapsed time.
A conventional-only sequence and early/repeated tiled preludes
with the same target pipeline are needed to isolate the trigger.
Pipeline recreation or static shader compilation alone cannot
account for the observed within-process transition. Coarse
telemetry does not establish its cause.

### Unprimed within-process transition sequences

Both Vulkan-only sequences passed all three stages, with 84
timed submissions each (48 conventional probes and 36 prelude
batches), no discarded submissions and empty error logs.
Independent medians match all retained summaries. Both include
the original five-second initial idle interval and begin in the
slow regime. Median conventional probe GPU times in microseconds:

| Phase | Conventional prelude | Tiled prelude |
| --- | ---: | ---: |
| Initial | 537.12 | 537.32 |
| 1 dispatch | 537.76 | 536.60 |
| 8 dispatches | 537.96 | 536.76 |
| Final 32-dispatch batch | 539.60 | 525.48 |
| Idle 1 s | 540.12 | 540.08 |
| Idle 5 s | 539.84 | 540.04 |
| Idle 15 s | 540.20 | 539.40 |

All 48 conventional probes range from 524.44 to 843.13 us in
the conventional-only sequence and 523.76 to 1190.79 us in
the tiled-prelude sequence. First probes after 5 and 15 seconds
idle are 843.13/831.60 us and 998.12/885.28 us respectively.
No fast regime is observed; idle can increase initial probe
latency. Tiled prelude dispatches themselves range from 197.47
to 201.96 us (normalized batch intervals). The slow initial
state prevents any conclusion about whether tiled work triggers
the transition. All three previously observed fast initial
Vulkan processes immediately followed two D3D12 spatial-regime
processes, a precondition absent here. The next controlled
comparison removes the initial intentional idle and varies
that cross-API precondition explicitly.

### Cross-API primed transition sequences

Both D3D12-primed Vulkan sequences passed all six stages, with
84 timed Vulkan submissions and 72 retained D3D12 prime samples
each. Error logs are empty. Independent medians from the Vulkan
raw samples match the aggregate summaries. Both Vulkan sequences
begin near 256 us per conventional probe after two D3D12
spatial-regime processes, with no initial intentional idle.

Median conventional probe GPU intervals (us):

| Phase | Conventional prelude | Tiled prelude |
| --- | ---: | ---: |
| Initial | 256.68 | 256.08 |
| 1 dispatch | 256.24 | 256.04 |
| 8 dispatches | 255.76 | 256.32 |
| Phase 8, 32 dispatches | 260.24 | 275.12 |
| Phase 9, 32 dispatches | 538.04 | 283.08 |
| Final 32-dispatch batch | 574.84 | 279.12 |
| Idle 1 s | 539.40 | 539.04 |
| Idle 5 s | 538.64 | 539.04 |
| Idle 15 s | 538.04 | 527.68 |

The conventional-only sequence transitions at phase 8 sample 2
after 603 prelude dispatches and 155.40 ms of cumulative timed
prelude GPU intervals. The preceding probe is 260.12 us; the
transition probe is 554.92 us (wall 1.0183 ms). Its preceding
32-dispatch batch still takes 8.272 ms; the next batch takes
19.06052 ms. Tiled dispatches are not necessary for the
transition.

The tiled-prelude sequence remains fast through all 987 prelude
dispatches (104.36 ms of cumulative timed prelude GPU intervals).
The 32-dispatch tiled batch intervals per dispatch range from
102.51 to 109.75 us, versus 197.47 to 201.96 us in the earlier
unprimed tiled sequence. After the first prescribed one-second
idle, the conventional probe intervals are 802.16, 538.88 and
539.04 us. A transition therefore does not require executing
the conventional shader continuously, nor does the fast state
survive the prescribed idle in this sequence.

The archive contains the two primed sequences only. Matched
immediate-start unprimed timings remain to be reviewed; the
earlier unprimed sequences also differed in initial idle.
Cross-API history is associated with the fast initial regime,
but the necessary and sufficient conditions and physical cause
are not established. Both distinct kernels exhibit substantial
timing differences; shared clock, power or scheduling state
warrants investigation before attributing the effect to
static shader compilation. No clock measurements were recorded.

### Live-device cross-API recovery

The first recovery campaign passed all six stages, including
27 individually qualified Vulkan probes and 144 retained
D3D12 timing samples from four intervention processes. Stage
error logs are empty. The Windows power scheme is recorded as
High performance; the operator reports the platform TDP
profile as Balanced. No power setting is modified by the
experiment.

Conventional Vulkan probe medians, in microseconds, from
the same device, pipeline and allocations:

| Phase | GPU | Complete wall |
| --- | ---: | ---: |
| Initial | 537.44 | 665.90 |
| First D3D12 intervention | 252.48 | 320.70 |
| Idle 1 s | 539.60 | 640.50 |
| Idle 5 s | 538.68 | 654.60 |
| Duration-matched idle | 539.84 | 652.90 |
| Second D3D12 intervention | 251.64 | 326.60 |
| Idle 1 s | 537.80 | 596.50 |
| Idle 5 s | 537.40 | 649.00 |
| Duration-matched idle | 538.08 | 651.10 |

Interventions take 1623.39 and 1641.43 ms respectively,
including process creation, execution and teardown. Individual
GPU probe intervals after the first intervention are 726.92,
252.48 and 252.40 us; after the second they are 259.92,
250.36 and 251.64 us. Initial probes after idle can be slower
than the steady slow regime. Both interventions restore fast
execution, with corresponding completion-time improvements;
the benefit is lost by the next one-second idle probe group.
Idle alone for the intervention duration does not recover it.

Static shader compilation, pipeline creation and Vulkan device
initialization alone cannot explain recovery on the existing
pipeline. Dynamic shared device or driver state is implicated.
The experiment does not measure GPU clocks, power or firmware
state and does not establish a specific power-management
defect. A separately selected platform TDP profile is an
independent control; hold the Windows scheme fixed.

#### Platform TDP control

The maximum platform TDP repetition passed all six stages,
27 Vulkan probes and 144 D3D12 intervention samples. Raw
timing medians agree with the retained summaries. Stage error
logs are empty. Both campaigns use the same executable revision,
Release build, adapter index, identical capability reports
and Windows High performance scheme. The platform profile
is operator-reported.

| Phase | Balanced GPU (us) | Maximum TDP GPU (us) | Maximum TDP wall (us) |
| --- | ---: | ---: | ---: |
| Initial | 537.44 | 536.08 | 659.80 |
| First D3D12 intervention | 252.48 | 252.00 | 307.20 |
| Idle 1 s | 539.60 | 535.72 | 661.70 |
| Idle 5 s | 538.68 | 537.28 | 667.10 |
| Duration-matched idle | 539.84 | 538.64 | 651.30 |
| Second D3D12 intervention | 251.64 | 253.12 | 315.10 |
| Idle 1 s | 537.80 | 538.52 | 650.60 |
| Idle 5 s | 537.40 | 747.36 | 871.30 |
| Duration-matched idle | 538.08 | 538.12 | 664.40 |

The eight other phase medians differ by at most 0.72%.
The second five-second idle group at maximum TDP contains
819.48, 747.36 and 537.84 us probes, consistent with transient
slow probes rather than a sustained new regime. Intervention
durations are 1642.90 and 1574.65 ms. D3D12 intervention
per-dispatch process medians across all cases span
274.52–356.24 us on Balanced and 271.00–286.28 us at maximum
TDP. Matched case medians across the four processes span
274.70–287.98 and 274.66–275.96 us respectively. This small
campaign indicates more uniform D3D12 intervals, not a
general performance guarantee.

The higher platform TDP ceiling does not eliminate the
Vulkan transition, nor materially change its steady fast
and slow intervals. A TDP ceiling alone is insufficient
to explain the observed effect. Dynamic clock selection,
power policy and scheduling remain unmeasured. Do not
change the reference profile or introduce cross-API priming
into ordinary execution.

### Minimal cross-API intervention results

The minimal recovery campaign passed all six stages, 30
Vulkan probes and 72 sustained D3D12 samples. All four
short child processes completed with explicit success
records. Median GPU intervals from the unchanged Vulkan
pipeline, in microseconds:

| Intervention | Before | After | Intervention wall (ms) |
| --- | ---: | ---: | ---: |
| Context creation and destruction | 537.28 | 252.44 | 110.810 |
| Empty submission | 538.44 | 252.20 | 111.350 |
| Pipeline and allocation setup | 537.04 | 252.24 | 106.664 |
| Single verified fill | 539.68 | 251.72 | 113.178 |
| Two spatial-regime processes | 543.24 | 252.20 | 1593.010 |

The second and third probe after every intervention are
250.96–252.44 us (including 250.96 us following context-only
initialization). The first probe may be slower. Before each
intervention, the second and third baseline probes are
536.64–543.24 us. The context-only intervention constructs
and destroys a D3D12 device, compute queue, allocator,
command list, fence and dispatch signature, but submits no
commands. Explicit D3D12 GPU computation is not necessary
to induce recovery. The trigger may occur earlier than
queue creation; isolate process startup, DXGI and native
device initialization separately. No direct clock or power
measurement establishes the mechanism.

### Initialization boundary

The spatial-recovery-context campaign passed all six stages,
36 Vulkan probes and six independent child processes on
Radeon 8060S (reported Vulkan driver version 8389024, Windows
High performance scheme). Median intervals in microseconds:

| Intervention | Before GPU | After GPU | After wall | Intervention wall (ms) |
| --- | ---: | ---: | ---: | ---: |
| Process only | 536.56 | 537.60 | 663.40 | 19.348 |
| DXGI factory | 538.40 | 537.48 | 647.70 | 32.446 |
| Adapter selection | 536.12 | 531.88 | 650.70 | 28.344 |
| Bare D3D12 device | 538.32 | 523.96 | 588.80 | 107.107 |
| Device and compute queue | 539.12 | 252.60 | 310.70 | 112.338 |
| Full context | 538.52 | 251.60 | 303.80 | 110.728 |

Only the queue and full-context interventions restore the
previously observed fast regime. The second and third GPU
probes after queue creation are 252.08 and 252.60 us;
after full context they are 250.96 and 251.60 us. The queue
and device are destroyed before the Vulkan probes; no
D3D12 command list is submitted. The bare-device intervention
takes nearly as long as queue creation without restoring
the fast regime. Queue creation is the first sufficient
tested initialization boundary, not proof of a particular
driver, scheduler or power-management mechanism. The six
interventions occur in fixed order on one machine; repeat
with varied order, queue types and independent workloads
before generalizing.

### Native queue-type isolation

All six stages passed on Radeon 8060S under Windows 11 build
26300 with the High performance scheme. The mirrored campaign
retains 54 exact-reference Vulkan probes and nine successful child
processes. Median GPU and wall intervals in microseconds:

| Intervention | Before GPU | After GPU | Before wall | After wall |
| --- | ---: | ---: | ---: | ---: |
| Device | 536.36 | 524.24 | 660.7 | 585.7 |
| Compute | 538.40 | 251.52 | 657.2 | 333.8 |
| Direct | 538.28 | 523.80 | 674.8 | 625.8 |
| Copy | 538.88 | 523.00 | 718.9 | 664.1 |
| Device | 540.36 | 525.00 | 665.6 | 654.5 |
| Copy | 536.28 | 524.28 | 663.3 | 665.6 |
| Direct | 537.72 | 524.48 | 668.5 | 636.5 |
| Compute | 540.00 | 251.68 | 651.9 | 304.6 |
| Device | 537.76 | 524.12 | 671.6 | 584.6 |

The two compute queue interventions restore the fast regime;
no direct, copy or bare-device intervention does. All child
processes take 105.558–113.545 ms. The first post-compute
probes are 335.80 and 440.12 us; the subsequent probes are
251.36/251.52 and 251.68/251.48 us. The remaining interventions
produce second and third probes near 523–526 us, not the fast
regime. General queue creation or shader-capable queue creation
alone does not explain recovery. The physical engine mapping,
clock behavior and driver scheduling policy remain unmeasured.
Retain an idle compute queue across idle intervals and compare
with a retained bare device to distinguish lifetime from creation.

### Retained compute queue lifetime

All six stages passed on Radeon 8060S under Windows 11 build
26300, High performance scheme, with 72 numerical probes and
four successful child processes. Median GPU intervals in
microseconds:

| Phase | Device 1 | Compute 1 | Compute 2 | Device 2 |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 537.48 | 538.44 | 538.24 | 537.68 |
| Child ready | 535.76 | 261.48 | 261.76 | 536.76 |
| Held, 1 s idle | 535.76 | 536.20 | 536.00 | 539.28 |
| Held, further 5 s idle | 539.00 | 538.48 | 537.76 | 538.56 |
| Child exited | 524.40 | 251.76 | 252.40 | 525.12 |
| Post-exit, 1 s idle | 539.52 | 538.56 | 537.56 | 745.60 |

The compute readiness wall intervals are 315.6 and 317.9 us;
the post-exit wall intervals are 325.0 and 302.8 us. An idle
retained compute queue does not sustain the fast regime.
Both creation and subsequent child teardown restore it
transiently; after either event one second of idle restores
the slow regime. The second event includes queue and device
release and process exit, so it does not isolate queue
destruction. The final bare-device control contains elevated
first and second post-idle probes (1271.59 and 745.60 us),
followed by 537.12 us. Bare-device controls never enter the
fast regime. Separate the release boundaries while retaining
the device and process. No physical mechanism is established.

### Isolated queue release

The staged release campaign passed all six stages on Radeon
8060S, Windows build 26300, High performance scheme. All 108
Vulkan probes and four ordered child completion records passed.
Raw sample medians agree with the retained summaries. GPU
intervals in microseconds:

| Phase | Device 1 | Compute 1 | Compute 2 | Device 2 |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 536.88 | 536.24 | 537.96 | 536.84 |
| Initialization | 535.84 | 262.36 | 261.92 | 536.44 |
| Idle 1 s | 534.88 | 539.88 | 714.88 | 536.64 |
| Queue reference release | 522.96 | 262.80 | 263.32 | 535.68 |
| Idle 1 s | 536.44 | 537.52 | 537.24 | 537.04 |
| Device reference release | 537.64 | 539.00 | 538.32 | 538.32 |
| Idle 1 s | 538.16 | 537.68 | 537.00 | 537.08 |
| Child exit | 535.36 | 536.68 | 536.68 | 536.68 |
| Idle 1 s | 537.80 | 536.68 | 539.44 | 537.76 |

The compute creation wall medians are 313.4 and 315.5 us;
the queue-release wall medians are 315.0 and 314.7 us.
Initialization and queue release each restore the fast regime
while the same D3D12 device and child remain alive. The
subsequent device release and child exit do not. The second
compute cycle has elevated post-creation idle samples
(742.44, 714.88, 536.68 us, sorted); it does not remain fast.
No D3D12 command lists are submitted. These results isolate
both compute queue lifetime boundaries, not their underlying
physical mechanism. Repeated queue transitions on a retained
device are a candidate diagnostic stimulus; their ability to
sustain the fast regime and their costs remain unmeasured.

### Periodic compute queue transitions

The first external queue-pulse campaign contains an unprimed
control and a pulse-on run, each with all three stages passed
and 84 numerical samples (48 probes and 36 prelude samples).
Both manifests identify the same clean source revision, Release
configuration, Windows build 26300 and adapter index 0; the
Vulkan capability reports are byte-identical. The native
queue-pulse executable builds successfully. The intervention
is the separately launched utility with the prescribed 100 ms
idle interval; its console output is not included in the
evidence and actual transition cadence and cost are unverified.

Pooled sample medians, in microseconds:

| Sample group | Count per run | Off GPU | On GPU | Off wall | On wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| All single probes | 48 | 536.12 | 255.60 | 661.10 | 361.25 |
| Probes before idle phases | 39 | 535.84 | 255.44 | 660.70 | 361.60 |
| Probes following idle | 9 | 537.80 | 256.00 | 661.90 | 360.50 |
| 32-dispatch preludes | 30 | 17126.04 | 8162.72 | 17198.40 | 8294.45 |

All 39 pre-idle probes with pulse enabled lie between 254.08
and 279.92 us; none of the 48 control probes falls below
522.92 us. Six of nine post-idle probes are below 300 us,
with slower first probes (379.60, 565.36, 631.08 us) after
the 1, 5 and 15 second idle intervals. Every 32-dispatch
pulse-on sample (8151.84–8708.72 us GPU) is faster than every
control sample (16728.56–19102.20 us). Wall intervals
corroborate the improvement. The complete process durations
are 21.983 and 21.653 s, including explicit idle and setup;
they do not represent dispatch throughput.

Periodic queue transitions are sufficient to recover the
fast regime across the tested active sequence. They do not
eliminate all post-idle latency. Repeat the off control after
stopping the utility, record transition costs and compare
intervals and independent workloads. Power cost, tail latency,
physical mechanism and generality across devices are unverified.

A subsequent run with a reported 500 ms pulse interval passes
all three stages and all 84 samples at the same clean revision,
adapter index and Release configuration. Pooled sample medians
in microseconds:

| Sample group | Count | GPU | Wall |
| --- | ---: | ---: | ---: |
| All single probes | 48 | 255.56 | 366.15 |
| Probes before idle phases | 39 | 255.48 | 366.40 |
| 32-dispatch preludes | 30 | 8163.10 | 8292.40 |

The batch GPU median differs from the 100 ms run by 0.38 us.
At both intervals 45 of 48 probes are below 300 us. At 500 ms,
38 of 39 pre-idle probes are below 300 us; the exception is
332.44 us. First probes after 1, 5 and 15 seconds idle are
257.28, 466.36 and 560.36 us respectively; all subsequent
probes in those groups are below 300 us. All 32-dispatch
GPU intervals (8149.68–8761.16 us) remain below the fastest
unprimed batch. A fivefold reduction in nominal transition
frequency preserves median throughput in this sequence.
The 500 ms interval is reported externally; pulse console
statistics, actual cadence, longer intervals and sustained
independent workloads remain outstanding.

A subsequent run with a reported 2000 ms interval passes all
three stages and 84 samples at the same clean source revision,
adapter index and Release configuration. Pooled sample medians
in microseconds:

| Sample group | Count | GPU | Wall |
| --- | ---: | ---: | ---: |
| All single probes | 48 | 536.42 | 681.40 |
| Probes before idle phases | 39 | 536.12 | 683.60 |
| Probes following idle | 9 | 540.16 | 665.60 |
| 32-dispatch preludes | 30 | 17135.68 | 17271.95 |

No single probe falls below 534.12 us; all 32-dispatch GPU
intervals are 17110.84–18961.84 us. Median throughput is
essentially unprimed, unlike the 100 and 500 ms runs. First
probes after 1, 5 and 15 seconds idle are 808.52, 749.36 and
818.48 us. The tested 2000 ms interval does not preserve the
fast regime at the sampled times. The benchmark's active
sequence is short relative to that interval, and the external
utility's transition timestamps and costs are not present.
This does not establish a sharp recovery lifetime threshold.
Repeat with intermediate intervals and sustained work across
many transitions, including a stopped-utility control.

### Pulse cadence and transition costs

The 1000 ms run passes all three stages and 84 numerical
samples at the same clean revision and configuration; the
Vulkan capability report matches the 500 and 2000 ms runs.
The single-probe GPU and wall medians are 535.90 and 665.70
us; the 32-dispatch medians are 17124.74 and 17260.80 us.
All 15 probes in phases 0–4 fall below 300 us, and no
subsequent probe does. The six 32-dispatch batches in phases
3–4 take 8150.24–8157.56 us GPU; phase 5 contains a 9806.16
us batch followed by two slow batches (17761.40 and
18184.32 us). Phases 6–12 remain slow. The intermediate
batch is consistent with a transition within a submission;
the transition timestamps are unavailable.

Console statistics identify the same Radeon 8060S adapter
(vendor 4098, device 5510) for all four intervals. Operation
durations are CPU wall intervals in microseconds, and
elapsed time is in seconds:

| Idle (ms) | Creates | Create min/mean/max | Releases | Release min/mean/max | Elapsed |
| ---: | ---: | --- | ---: | --- | ---: |
| 100 | 1119 | 2001.9/3431.81/6699.4 | 1118 | 930.9/2313.01/6581.7 | 249.227 |
| 500 | 176 | 2207.9/4027.08/12078.4 | 176 | 1635/3362.95/5611 | 178.867 |
| 1000 | 34 | 2187.6/4122.73/5571.2 | 34 | 1866.6/3651.88/6282.7 | 68.7236 |
| 2000 | 32 | 2379.7/3952.46/5534.3 | 31 | 1929.7/3405.93/4654.5 | 126.588 |

Derived rates and aggregate measured API wall-time fractions:

| Idle (ms) | Transitions/s | Mean elapsed per counted transition (ms) | API wall fraction |
| ---: | ---: | ---: | ---: |
| 100 | 8.976 | 111.41 | 2.578% |
| 500 | 1.968 | 508.14 | 0.727% |
| 1000 | 0.989 | 1010.64 | 0.385% |
| 2000 | 0.498 | 2009.33 | 0.183% |

The fraction is (create count times mean create duration plus
release count times mean release duration) divided by elapsed
time. It excludes final cleanup and does not measure CPU
utilization, GPU occupancy, power or interference. These
aggregate statistics establish cadence and costs over the
utility sessions, not individual transition timestamps during
the benchmark. At 1000 ms the active sequence loses the
initial recovery. A 750 ms interval and timestamped sustained
work across many transitions are needed to characterize
recovery duration and recurrence. The 500 ms interval is
the longest tested interval preserving active-sequence median
throughput.

The 750 ms run passes all three stages and all 84 samples at
the same clean source revision, adapter index and configuration.
The pooled single-probe medians are 256.06 us GPU and 391.55 us
wall; the 32-dispatch medians are 8165.80 and 8302.50 us.
Thirty of 48 single probes fall below 300 us. All 27 probes
in phases 0–8 are fast; phase 9 contains one fast probe
followed by 537.36 and 537.68 us. The first 19 of 30
32-dispatch batches take 8147.84–8225.72 us GPU; the remaining
11 take 17122.80–18402.16 us. Following the first idle
interval, two of three probes recover; the six subsequent
idle-phase probes remain slow. Median throughput conceals
the bimodal distribution. A 750 ms pulse does not reliably
preserve the fast regime. The 500 ms interval remains the
longest effective interval in the tested short sequences.
The actual 750 ms cadence is not independently recorded.
Continuous timestamped measurement is needed to resolve
transition timing and recurrence.

### Continuous queue-transition correlation

Five 30-second traces of eight-dispatch spatial batches use
a common 10 MHz Windows performance counter. Batch sequences
are contiguous and host timestamps ordered. Every pulse trace
starts before and ends after its corresponding Vulkan trace.

| Pulse idle (ms) | Batches | GPU median per dispatch (us) | Fast batches (<300 us/dispatch) | Verified dispatches/s |
| --- | ---: | ---: | ---: | ---: |
| Off | 5866 | 537.75 | 0 | 1564.18 |
| 500 | 9110 | 257.22 | 7283 | 2429.32 |
| 625 | 8491 | 262.86 | 5955 | 2264.17 |
| 750 | 8069 | 263.12 | 4988 | 2151.66 |
| 1000 | 7403 | 267.14 | 3728 | 1973.99 |

Throughput includes preparation, submission, readback and
reference verification over the recorded interval. The four
pulse traces contain 59, 47, 39 and 30 transitions overlapping
their respective measurement windows. Mean start-to-start
intervals over the utility traces are 507.08, 637.46, 754.10
and 1005.75 ms, including any final cleanup transition.
The 500 ms run improves complete throughput by 55.3%, but
only 79.9% of batches are fast. Even the 1000 ms run gains
26.2% over 30 seconds, unlike the short sequence.

Assign batches to the most recent completed queue operation
at submission, excluding batches whose submission/completion
interval intersects the next operation. Pool the four runs
by elapsed time since operation completion:

| Age (ms) | Create: fast/total | Release: fast/total |
| --- | ---: | ---: |
| 0–150 | 4519/4519 | 4605/4605 |
| 150–200 | approximately 95.9% of 1469 | 1545/1545 |
| 200–500 | 0/5100 | 9221/9221 |
| 500–550 | 0/596 | approximately 60.3% of 824 |
| 550–1050 | 0/2486 | 0/2422 |

Recovery expires near 200 ms after creation and near 550 ms
after release, across all tested cadences. These are observed
host-time windows, not exact GPU event timestamps or measured
clock states. The asymmetric windows explain why equal
intervals produce recurring slow batches even at 500 ms.
A shorter retained-queue interval than released-queue interval
is a possible diagnostic refinement, not a production remedy.

No further pulse tuning is required for numerical expansion
or compiler readiness. Keep measurements made with external
intervention separate from unprimed qualification and cost
calibration. Independent workloads, devices, stopped-utility
repetition, power and the underlying physical mechanism remain
unverified; they are separate platform research.

Reanalysis of the individual submission ages narrows the
observed boundary: the earliest slow creation-associated
batch begins at 197.117 ms and the latest fast batch at
197.499 ms. Following release the corresponding ages are
519.733 and 524.957 ms. These intervals overlap because
the submission age is not the exact GPU execution time.
The 150–200 ms creation bin contains 1409 fast batches of
1469; the 500–550 ms release bin contains 497 of 824.
A held interval of 150 ms and a released interval of 450 ms
provide margins against both observed boundaries. Compare
against the continuous symmetric and stopped controls.
Frequency and scheduling measurements are required to
distinguish timed performance policy from other mechanisms.

### Asymmetric queue-transition recovery

The 150 ms held / 450 ms released trace contains 10486
contiguous, verified eight-dispatch batches over 29.9999 s
(83888 dispatches). All batches fall below 300 us per dispatch.
Median, 99th percentile and maximum GPU intervals per
dispatch are 256.985, 257.656 and 259.740 us. Complete
throughput is 2796.27 dispatches/s, 78.8% above the unprimed
control and 15.1% above the symmetric 500 ms run. The GPU
interval is 2.09 times faster than the unprimed median.

The corresponding pulse trace brackets the full measurement
and contains 73 creations and 73 releases. Mean creation and
release API durations are 3.275 and 1.707 ms, respectively.
Actual held waits range from 152.10 to 160.64 ms (mean
156.09 ms); released waits range from 456.04 to 463.14 ms
(mean 460.52 ms). All remain within the previously observed
recovery windows.

Of 10486 submissions, 136 overlap a queue operation.
The overlapping GPU intervals have median 257.323 us and
99th percentile 258.496 us per dispatch, versus 256.985 and
257.610 us without overlap. The overlapping recording-through-
completion wall interval per dispatch has median 270.744 us
and 99th percentile 288.686 us, versus 273.650 and 281.600 us
without overlap. No overlapping batch enters the slow regime.
These results establish sustained recovery for this fixture,
not for all workloads or extended operating durations.
The stopped-utility repetition, engine frequency, power cost
and cross-device behavior remain unverified.

### Independent engine telemetry control

The native telemetry instrument compiles and records node 0
(engine type 1, 3D) on the Radeon 8060S. Both 30-second
Vulkan traces have contiguous batch sequences, ordered
timestamps and complete telemetry coverage. GPU intervals
are in microseconds per dispatch:

| Configuration | Batches | GPU median | GPU p99 | Fast batches | Verified dispatches/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 5866 | 537.750 | 631.439 | 0 | 1564.18 |
| Telemetry only | 5823 | 537.740 | 639.104 | 0 | 1552.67 |
| 150/450 ms pulse | 10486 | 256.985 | 257.656 | 10486 | 2796.27 |
| Pulse and telemetry | 10460 | 256.755 | 257.592 | 10459 | 2789.32 |

Telemetry does not restore the fast regime alone. With the
pulse, only the initial batch exceeds 300 us per dispatch
(318.430 us); all subsequent batches are fast. Complete
throughput differs by less than 1% between the respective
sampled and unsampled controls. These single runs do not
establish a general telemetry overhead bound.

| Node 0 measurement | Telemetry only | Pulse and telemetry |
| --- | ---: | ---: |
| Samples overlapping workload | 941 | 942 |
| Mean reported frequency (GHz) | 2.827921 | 2.828106 |
| Median reported frequency (GHz) | 2.900 | 2.900 |
| Mean frequency after first second (GHz) | 2.873095 | 2.873076 |
| Samples at or above 2.8 GHz | 845 | 846 |
| Minimum reported frequency (GHz) | 0.780 | 0.779 |
| Mean sample interval (ms) | 31.884 | 31.866 |
| Mean query duration (ms) | 0.855 | 0.880 |

The frequency distributions and initial ramp are nearly
identical despite a 2.09-fold difference in median execution
time. Both runs report zero voltage throughout; voltage is
not established. The 3D node's reported frequency is not an
explanation for the two timing regimes. This does not rule
out a different execution node, another clock domain,
effective execution-resource availability or a reporting
limitation. Identify the active process engine before
interpreting its telemetry. Compare independent arithmetic
and memory workloads and retain a stopped-intervention
control. The physical mechanism remains unresolved.

Windows GPU Engine process counters identify physical adapter 0,
engine 0, type 3D as the active Vulkan spatial workload engine.
Five one-second utilization samples are 73.65, 74.07, 74.70,
74.09 and 74.95 percent (mean 74.292%). No other active engine
is reported for that process. This identifies the sampled node,
but engine busy time does not measure CU or SIMD occupancy.
The measured execution-time difference is not explained by
the reported frequency of the active engine. Other clock domains,
resource availability and telemetry fidelity remain unresolved.
Compare matched independent GEMM and streaming bandwidth workloads
with and without the asymmetric intervention, and sample adapter
memory performance data in the spatial control.

A subsequent five-sample GPU Engine counter capture with
the asymmetric intervention active reports Vulkan engine 0
(3D) utilization of 64.13, 64.24, 63.99, 64.98 and 64.51
percent (mean 64.37%). All seven other exposed engine
instances for the Vulkan process and all eight instances for
the pulse process report zero utilization. Both processes
are attributed to the same adapter LUID and physical adapter
index. All captured counter statuses are zero. The earlier
unprimed capture averages 74.292% engine 0 utilization.
No migration or loss of process attribution is observed in
this capture. The pulse submits no GPU commands.
The counter captures are not paired with simultaneous
numerical timing traces; busy time alone does not establish
execution-resource occupancy or work per unit busy time.

### Independent arithmetic and streaming workloads

Matched pulse-off and pulse-on GEMM, bandwidth and vector
campaigns pass all 30 stages and 738 measured samples across
18 independent benchmark processes. All manifests identify
the same clean revision, Release configuration, Windows
build 26300 and adapter 0. The Vulkan capability reports
are byte-identical. Each case has one warm-up submission
and three measured submissions per process, with three
processes per campaign and no separate warm-up process.
The off campaigns precede the on campaigns; intervention
timestamps and an interleaved or final off control are absent.

GPU medians of process medians, in microseconds:

| GEMM (M,N,K) | Off | On | Off/on |
| --- | ---: | ---: | ---: |
| 32,32,32 | 2.24 | 2.24 | 1.000 |
| 64,1024,128 | 8.84 | 6.64 | 1.331 |
| 128,128,128 | 6.24 | 6.20 | 1.006 |
| 512,512,512 | 67.84 | 49.44 | 1.372 |
| 1024,1024,1024 | 456.60 | 279.04 | 1.636 |

The largest GEMM reaches 7.70 nominal FP32 TFLOPS versus
4.70 unprimed (2MNK convention). Its wall median drops from
516.20 to 334.80 us. All nine on samples for that case
(259.28–304.92 us) are faster than all nine off samples
(445.32–475.08 us). Larger square GEMMs use a different
tile schedule than the small cases; size and schedule effects
are not independently isolated by this campaign.

Bandwidth GPU median ratios (off/on); sizes count FP32
elements per vector, not total resident working set:

| Operation | 65536 | 1048576 | 8388608 | 16776960 |
| --- | ---: | ---: | ---: | ---: |
| Copy | 1.143 | 1.084 | 0.972 | 0.903 |
| Fill | 1.700 | 1.866 | 1.989 | 1.021 |
| Scale | 1.542 | 1.433 | 1.566 | 1.052 |
| AXPBY | 1.194 | 1.025 | 1.032 | 0.962 |
| Fused | 1.140 | 1.007 | 0.939 | 0.942 |
| Sum | 1.000 | 1.436 | 1.553 | 0.979 |
| Dot | 1.000 | 1.014 | 0.973 | 0.979 |

At the largest size, nominal copy traffic (one read and
one write) yields 236.6 GB/s off versus 213.6 GB/s on,
not an improvement. The largest-size ratios span 0.903–1.052.
Several smaller fill, scale and sum cases accelerate markedly.
Fill at 8388608 elements has widely varying samples in
both conditions. The independent vector suite reproduces
the AXPBY and dot pattern: large-vector ratios are near
unity, with 65536-element AXPBY improving by 1.222 times.

Recovery is not spatial-kernel-specific, and a uniform
increase in external memory bandwidth cannot account for
the results. On-chip data movement, cache behavior and
effective arithmetic resources remain candidates. These
measurements do not isolate cache residency, execution
occupancy or memory clock. Compare adapter memory telemetry
and a fixed-traffic arithmetic-intensity sweep; keep the
workload schedules identical within each comparison.

### Adapter memory and power telemetry

Matched 30-second spatial traces contain 5075 unprimed
and 8601 pulse-on eight-dispatch batches (109408 verified
dispatches). Both sequences are contiguous with ordered
host timestamps and complete telemetry coverage.

| Measurement | Off | 150/450 ms pulse |
| --- | ---: | ---: |
| Median GPU interval per dispatch (us) | 537.535 | 256.775 |
| GPU p99 (us/dispatch) | 620.461 | 257.460 |
| Fast batches (<300 us/dispatch) | 0/5075 | 8601/8601 |
| Complete verified dispatches/s | 1353.12 | 2293.44 |
| Telemetry samples inside workload | 941 | 942 |
| Mean engine frequency (GHz) | 2.827437 | 2.828934 |
| Mean memory frequency (MHz) | 980.892 | 997.734 |
| Mean relative power (%) | 4.5726 | 6.7877 |
| Mean temperature (C) | 48.548 | 49.902 |

Engine-frequency medians are 2.900 GHz in both runs. Memory
frequency medians are 983 and 1000 MHz. The reported power
increases 48.4% while GPU execution throughput increases
2.093 times. Relative power is not watts, and its increase
may be a consequence of higher execution throughput rather
than its cause. Voltage and memory-transfer fields are zero
throughout. The power-state override field is one (powered
on) throughout, not a performance-level identifier.

Complete throughput is lower in both runs than in the prior
engine-only telemetry campaign; the cause of that difference
is not established. The GPU intervals reproduce both regimes.
Neither reported frequency difference accounts for the GPU
timing ratio. Unreported clock domains and execution resources
remain unresolved. The runtime selects the first compute-capable
Vulkan queue family; the observed workload is attributed to
the 3D node. Compare explicitly selected compute-capable
families with no external intervention before introducing
additional arithmetic probes.

### Native Vulkan queue-family comparison

The Radeon 8060S exposes eight queues in family 0
(graphics/compute/transfer) and eight in family 1
(compute/transfer without graphics). Both support 64-bit
timestamps. The remaining three families do not support
compute. Explicit queue selection leaves the shader,
allocation and workload unchanged.

Four 30-second spatial timelines in mirrored 0,1,1,0
order run without the external pulse or telemetry sampler.
All 27302 eight-dispatch batches have contiguous sequences
and ordered host timestamps (218416 verified dispatches).

| Run | Family | GPU median (us/dispatch) | GPU p99 (us/dispatch) | Fast batches (<300 us) | Verified dispatches/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 537.785 | 628.857 | 0/5075 | 1353.15 |
| 2 | 1 | 257.660 | 258.635 | 8552/8552 | 2280.42 |
| 3 | 1 | 257.960 | 258.630 | 8602/8603 | 2294.00 |
| 4 | 0 | 537.895 | 633.391 | 54/5072 | 1352.37 |

Family 1 sustains the fast regime independently of D3D12.
Its one batch above 300 us takes 324.755 us per dispatch;
none exceed 450 us. The final family 0 run begins with
54 fast batches, last starting at 179.048 ms, followed
by its first slow batch at 182.987 ms. The transient
after family 1 execution resembles the cross-API recovery
window, but the exact trigger is not isolated by these
separate processes. The mirrored sequence establishes
a native queue-family-dependent performance distinction,
not a universal defect in graphics-capable queues.

The compute runtime now prefers timestamp-capable compute
families, then graphics-free compute within that class,
retaining native enumeration order for ties. Explicit family
selection remains available. No external intervention is
required by the runtime. The Release build and host numerical
test pass. All three native qualification invocations select
family 1 (flags 14, 64-bit timestamps). The ordinary numerical
suite passes, including indirect dispatch; asynchronous
qualification passes 12 dependency/context-reuse batches and
16 completion-aware workspace batches. Both host-visible
GEMM/reduction fixtures pass three CPU/GPU access cycles
with exact guards. Independent workload performance and the
underlying shared device policy remain open. Earlier results
using the original first compute family are not measurements
of the new default.

### Dedicated compute queue performance baseline — independent controls

The 2026-12-15 Release campaign on the Radeon 8060S passes all
96 stages, with 149 configurations per API and 4470 measured
samples. Each suite uses five measured processes, each preceded
by a matching warm-up process, and three measured submissions per
case. All 40 Vulkan warm-up and measured processes report family 1,
flags 14 and 64-bit timestamps. Vulkan suites precede D3D12 suites;
all stderr logs are empty. The hardware TDP setting is not recorded
in the manifests.

Median GPU intervals (microseconds):

| GEMM (M,N,K) | Vulkan | D3D12 |
| --- | ---: | ---: |
| 32,32,32 | 2.92 | 2.20 |
| 64,1024,128 | 7.28 | 7.44 |
| 128,128,128 | 6.80 | 6.28 |
| 512,512,512 | 49.92 | 58.20 |
| 1024,1024,1024 | 282.12 | 422.56 |

The largest Vulkan GEMM delivers 7.61 nominal FP32 TFLOPS, versus
4.70 in the historical unprimed control and 7.70 with external
intervention. Its wall median is 332.8 us versus 488.5 us on
D3D12. All ten GEMM configurations have a ratio of maximum to
minimum process median below 1.10.

At 16776960 FP32 elements, nominal copy bandwidth is 209.3 GB/s
on Vulkan and 210.1 GB/s on D3D12. Across the seven bandwidth
operations at this extent the D3D12/Vulkan GPU-time ratio ranges
from 0.991 to 1.077. Large streaming costs remain distinct from
the arithmetic recovery.

For the 192 x 256 field, inner extent 16, variant 2:

| Spatial schedule | Vulkan GPU us | D3D12 GPU us | Vulkan wall us | D3D12 wall us |
| --- | ---: | ---: | ---: | ---: |
| Direct FP32 | 257.12 | 274.60 | 311.3 | 335.8 |
| Tiled FP32 | 105.04 | 145.12 | 159.1 | 205.5 |
| Integer contraction | 262.44 | 339.96 | 317.1 | 401.5 |
| Fused integer epilogue | 291.76 | 376.88 | 351.8 | 442.0 |

The large direct spatial Vulkan case reproduces the recovered
execution interval; its five process medians span 256.80–257.32 us.
The tiled FP32 schedule remains preferable for this case on both
APIs. Small-workload variability persists: process median
max/min exceeds 1.10 in 11 Vulkan and 18 D3D12 configurations,
including isolated small halo construction cases. The new data
do not establish uniform acceleration or a general cross-device
cost model. Earlier Vulkan costs remain historical observations
rather than calibration of the corrected default. Repeat the
retained foundation and numerical expansion campaigns before
revising broader schedule selection.

### Dedicated compute queue performance baseline — retained foundation

The 2026-12-15 Release repeat passes all 152 stages and 26880
measured samples: 896 configurations per API across the six
final PR2 campaign families. Each configuration has five
independent measured processes, three submissions per process,
and matching warm-up processes. All 60 Vulkan measured and
warm-up processes report queue family 1, flags 14, 64-bit
timestamps. All error logs are empty; the only reported
worktree changes are two untracked evidence archives.
The hardware TDP setting is not recorded in the manifests.

| Campaign | Configurations per API | Samples across both APIs |
| --- | ---: | ---: |
| Foundation | 250 | 7500 |
| Prepared sparse | 120 | 3600 |
| Batched solvers | 18 | 540 |
| Indexed reductions | 360 | 10800 |
| Solver closeout | 46 | 1380 |
| Sparse lifecycle | 102 | 3060 |

Recomputed GPU medians from the raw measured submissions agree
with the supplied summaries. Completed iteration ranges match
across APIs for all 794 non-lifecycle configurations.
D3D12/Vulkan median GPU-time ratios by campaign are 0.906,
0.877, 1.163, 0.888 and 0.864 respectively (lifecycle excluded);
corresponding recording-through-completion median ratios are
1.111, 1.244, 1.346, 1.236 and 1.068. These are unweighted
medians of matched case ratios, not aggregate workload speedups.

Vulkan paired GEMM timings for tile 32/64 are 51.24/50.40 us
at 512 cubed and 394.64/279.32 us at 1024 cubed, versus
historical 104.88/68.08 and 756.84/477.96 us. The larger tile
still wins at 1024 cubed; at 512 cubed its advantage is small.
Split transposed GEMV at 4096 by 256 takes 7.88 us versus
78.24 us direct. Packed FP32 segmented sum at width 32 takes
10.00 us versus 32.04 us ordinary; the ordinary schedule wins
at widths 256 and 4096. At 65535 irregular CSR rows, adaptive
versus fastest fixed-width Vulkan schedules take 37.32/39.12,
73.56/29.04 and 197.40/92.16 us for isolated, clustered and
alternating long rows respectively. Sliced SpMV wins four of
12 shapes per API, all uniform populations of 32768 or 65535
rows. At 65535 uniform 17-entry rows Vulkan scalar/tiled
coefficient packing takes 86.64/17.92 us; tiled pack plus
contraction takes 36.44 us, versus 20.60 us best direct CSR.

Full solver completion wins all 18 matched budgets per API,
with ordinary/full GPU ratios of 1.017–1.304 on Vulkan and
1.036–1.308 on D3D12. The previously unfavorable largest
Vulkan PCG fixture now favors full completion at every
budget:

| PCG rows 65535, slots | Vulkan ordinary/full (us) | D3D12 ordinary/full (us) |
| ---: | ---: | ---: |
| 16 | 164.72/158.40 | 152.24/146.92 |
| 32 | 215.88/193.92 | 194.56/175.32 |
| 64 | 318.04/264.88 | 279.84/231.68 |

All six Vulkan process-median ranges for this comparison
span at most 1.24 us within each configuration and do not
overlap between schedules at matched budgets. The budget
remains caller-owned. Batched CG at order 256 and population
256 takes 16.08/19.40 us GPU and 62.8/74.3 us wall on
Vulkan/D3D12, with eight iterations per system.

Indexed uint sum, 1048576 contributions and 4096 destinations,
Vulkan GPU medians in us:

| Distribution | Direct + fill | Gather | Tiled | Local + fill |
| --- | ---: | ---: | ---: | ---: |
| Concentrated | 369.40 | 2543.56 | 22.36 | 40.76 |
| Dispersed | 55.32 | 99.84 | 105.12 | 59.88 |
| Skewed | 328.88 | 2251.92 | 37.48 | 39.88 |

The historical Vulkan local-aggregation disadvantage on large
destination domains is much smaller; direct atomics still win
the dispersed case, while prepared tiling narrowly beats
local aggregation for skewed keys. For concentrated keys,
Vulkan setup (keys/incidence/tiled) costs 0.7722/2.1590/2.6977
ms; D3D12 costs 0.9759/2.6884/3.5233 ms. Setup is the median
of process medians of sample-wise sums, excluding GPU copy
time already included in completion. Comparing tiled versus
local-plus-fill on Vulkan implies approximately 105 resident
executions to amortize extra concentrated-topology setup
and 2279 for skewed keys (GPU intervals only; separate
campaigns, unchanged topology, common resident values).
The latter estimate is sensitive to the small timing difference.

Process-median maximum/minimum ratios exceed 1.10 in 70
Vulkan and 87 D3D12 non-lifecycle configurations out of
794 each. All 18 batched solver configurations per API are
within 1.04; all 46 Vulkan solver-closeout cases within 1.06.
Vulkan 65536-key 16-bit radix sort retains distinct modes:
13 samples at 32.76–33.44 us and two at 148.20–149.32 us.
D3D12 samples span 29.88–31.04 us. The queue correction
does not resolve every timing anomaly.

These results supersede historical costs for the measured
foundation configurations on the corrected default. They
support retention of the current explicit schedules, not
universal backend or schedule thresholds. Numerical expansion
and earlier representation experiments remain to be repeated.

### Dedicated compute queue performance baseline — numerical expansion

The 2026-12-15 Release repeat passes all 336 stages and 31200
measured samples (1040 configurations per API, 14 suites, five
processes and three samples per case, with matching warm-up
processes). All 140 Vulkan benchmark and warm-up processes report
family 1, flags 14 and 64-bit timestamps. GPU medians recomputed
from raw submissions agree with all 13 foundation suite summaries
on both APIs. Field Poisson, block sparse and precision stderr
contains discretization, setup and accuracy diagnostics.
Hardware TDP is not recorded in the manifests.

| Suite | Cases/API | D3D12/Vulkan GPU median ratio | Wall median ratio |
| --- | ---: | ---: | ---: |
| Complex | 54 | 0.918 | 1.197 |
| Fourier | 162 | 1.012 | 1.373 |
| Real Fourier | 254 | 0.982 | 1.249 |
| N-dimensional Fourier | 200 | 1.105 | 1.206 |
| Spectral Poisson | 50 | 1.144 | 1.184 |
| Field Poisson | 22 | 1.067 | 1.198 |
| Block sparse | 64 | 0.963 | 1.078 |
| Precision | 24 | 1.048 | 1.139 |
| Dense solvers | 45 | 0.868 | 1.038 |
| Periodic pairs | 36 | 0.749 | 0.976 |
| Periodic full schedules | 24 | 0.751 | 1.014 |
| Attention | 54 | 1.029 | 1.072 |
| Nonlinear | 33 | 0.782 | 1.157 |
| Overlap stream | 18 | — | 0.953 |

Ratios are unweighted medians of matched case ratios; overlap
stream measures complete delivery rather than GPU timestamps.
The periodic full schedules overlap the periodic pair controls.

For 512 x 512 x 256, precision variant 0, GPU times in us:

| Representation | Vulkan | D3D12 |
| --- | ---: | ---: |
| Ordinary FP32 | 27.52 | 34.64 |
| Blocked FP32 | 27.24 | 31.24 |
| Compensated FP32 | 148.72 | 140.16 |
| Native FP64 | 337.28 | 336.76 |

Compensated arithmetic remains cheaper than native FP64 at
this shape but is not an equivalent FP64 output contract.
At 192 x 128 x 1024 variant 0, compensated/native FP64
takes 70.52/146.16 us on Vulkan and 64.36/153.08 on D3D12.
Retain accuracy and output encoding independently of cost.

Parallel destination-owned periodic traversal at 1025 particles,
variant 0, takes 24.80/17.68 us versus scalar 255.92/177.16
on Vulkan/D3D12. At variant 2 it takes 14.60/12.96 versus
238.76/158.12 us. Parallel traversal wins all 12 matched
comparisons per API without changing topology ownership.
At 1025 particles variant 0, atomic publication takes
25.48/25.49 ms and retained incidence 249.72/251.48 us.
Repeated arithmetic can be much cheaper than contested
publication or materialized pair state.

At 128 cubed the continuous spectral Poisson variant 0 costs
0.984/1.194 ms and discrete spectral 1.687/2.224 ms on
Vulkan/D3D12, versus matrix-free CG 4.620/3.822 ms at its
specified budget. The continuous and discrete operators have
different contracts; these intervals are not interchangeable
solver costs. Fused Burgers evolution at 65536 values costs
28.32/27.08 us versus materialized 62.76/57.96 us for 32 steps.
Boys moment FP32/FP16/BF16 argument variants at 65536 inputs
and 17 orders take 1.245/1.261/1.274 ms on Vulkan and
1.375/1.373/1.377 ms on D3D12. Narrow storage does not
materially reduce this complete composition's execution cost.

At 65536-frame overlap stream with four slots, staged/direct
delivery takes 11.731/11.729 ms on Vulkan and 9.229/9.035 ms
on D3D12. Direct publication does not guarantee a meaningful
delivery advantage. Retain placement and admission as explicit
selection dimensions.

### Open execution timing investigations after queue correction

Dedicated compute resolves the measured sustained spatial
slow regime, not all platform timing discrepancies. Retain
these observations as open research rather than universal
Vulkan defects or verified clock-policy explanations.

**Radix sorting.** The corrected 65536-key 16-bit Vulkan
fixture contains 13 samples at 32.76–33.44 us and two at
148.20–149.32 us (D3D12 29.88–31.04 us). The historical
campaigns also contain multiple modes on both APIs.
Repeat with fixed input, retained pipelines and allocations,
chronological per-pass timestamps, matched 8/16/32-bit controls,
batch depth and idle/predecessor controls. Compare native Vulkan
families and D3D12 queues in mirrored order. Measure timestamped
GPU intervals and complete repeated-work throughput independently.
Isolate pass, submission and process boundaries before changing
the sort or introducing a runtime policy.

**Cross-workload variability.** Among 1022 GPU-timed
configurations per API, 136 Vulkan and 177 D3D12 have a
max/min process median ratio above 1.10. The N-dimensional FFT
counts are 64/200 and 76/200. Selected extrema (GPU us):

| API | Case (rows,cols,inner,variant) | Min/max process median |
| --- | --- | ---: |
| Vulkan | nd_fft_real (32,40,60,65) | 211.80/981.80 |
| Vulkan | nd_fft_complex (1,256,256,69) | 102.32/434.56 |
| Vulkan | fft_bluestein_fused_tiled (65521,8,131072,0) | 387.28/1243.08 |
| Vulkan | dense_symmetric (16,16,256,0) | 161.80/486.92 |
| D3D12 | fft_mixed_staged (65536,8,256,0) | 176.56/647.84 |

The same FP32 contraction (64,64,257,1) exhibits nearly
identical separated sample bands on both APIs: Vulkan
13.16–14.84 and 60.28–62.08 us; D3D12 13.80–15.08 and
62.44–63.16 us. Process median ratios are 4.509 and 4.512.
This is a useful shared-platform control, not proof of a common
cause. Preserve chronology and compare pass intervals, repeated
wall throughput and independent engine attribution. Distinguish
workload-intrinsic execution, timestamp semantics, preemption,
shared platform state and measurement interference experimentally.

**Low-population split-key attention.** The historical API
discrepancy survives dedicated compute. At one query, 4096 keys,
64 query/key channels, full/causal/window GPU medians are
52.80/53.68/15.40 us on Vulkan and 5.60/5.60/2.08 us on D3D12.
Full-mask sample ranges are 52.60–53.12 and 5.56–5.60 us.
Yet full-mask wall medians are 108.8 and 118.4 us respectively.
At larger populations split execution is much closer across
APIs. Full/causal materialization remains favored by GPU time
except single-query split and the 64-query Vulkan causal case;
windowed tiling wins except D3D12 single-query split.
Repeat independent queries in resident batches with separate
timing of partial and merge dispatches and matched timestamp
boundaries. Compare native generated code, resource use and
occupancy only after verifying timing semantics. GPU interval
and synchronous delivery measure different boundaries; neither
alone establishes sustained arithmetic throughput.

The original queue-transition mechanism remains unresolved.
Do not introduce queue pulsing, forced cross-API activity or
speculative scheduling into the native runtime. These studies
remain open independently of numerical correctness; uncertain
costs must not become hard-coded compiler thresholds.

**Exact arithmetic configuration control.** The
[representation recalibration](gpu-arithmetic.md#dedicated-compute-queue-recalibration)
reduces the historical 53-bit native INT64 ordinary/cooperative
Vulkan GPU-time ratio from 1.87 to 1.032 at 512 cubed.
Both current configurations select family 1; all matched
native methods differ by at most 3.2% in median GPU time.
This is consistent with the former discrepancy being
execution-condition-dependent, but does not isolate its cause.
Cooperative byte and CRT methods retain their distinct matrix
execution advantage.

The 53-bit limb32 contraction at 1024 by 1024 by 96
exhibits persistent timing variability across all six
campaigns containing it. Process median intervals (ms):

| Campaign | Vulkan ordinary | Vulkan cooperative | D3D12 |
| --- | ---: | ---: | ---: |
| 53-bit matrix | 1.29332–2.16600 | 1.29840–2.17240 | 1.88492–2.75704 |
| 53-bit matrix native comparison | 1.26932–2.18720 | 1.29484–2.15972 | 1.89896–2.77052 |

All 60 Vulkan raw samples of this case across the four
campaigns fall in 1.26860–1.33432 or 2.04352–2.29616 ms.
D3D12 shows multiple populations rather than an identical
two-band distribution. Include this fixed-workload case
with radix, FP32 contraction and FFT controls in the
chronological repeated-work investigation. The native INT64
alternative remains faster; that does not explain the
limb32 timing behavior. No numerical failures occur.

### Dedicated compute queue performance baseline — execution and storage

The Release repeat on 2026-12-15 passes all 276 stages across
14 campaigns, 458 campaign/configuration combinations and
8820 measured samples. Six suites per API use five measured
processes; the radix diagnostic uses 30. Each measured process
has a matching warm-up process and three measured samples per
configuration. All error logs are empty. The 122 Vulkan queue
reports identify family 1, flags 14 and 64-bit timestamps.
GPU, wall, device-allocation and host-read medians independently
recomputed where applicable agree with the summaries. Hardware
TDP is not recorded in the manifests.

Provisioning, independent/grouped/reused allocation, 32
four-dispatch repetitions; milliseconds:

| Workload | Vulkan allocation | D3D12 allocation | Vulkan GPU | D3D12 GPU |
| --- | ---: | ---: | ---: | ---: |
| Vector 65536 | 1.4383/0.2408/0.2146 | 1.8330/0.3063/0.2883 | 0.11400/0.11388/0.11328 | 0.10524/0.10524/0.10520 |
| Vector 8388608 | 7.8310/5.0405/3.6186 | 7.3805/6.0873/3.7524 | 55.70264/55.71656/55.47908 | 55.74640/55.69028/55.52244 |
| Matrix 1024 square | 2.4799/1.8975/1.1632 | 2.8508/1.2341/1.0038 | 27.19940/27.67204/27.26916 | 29.22836/30.01168/29.41656 |

The corrected Vulkan matrix chain no longer exhibits the
historical approximately 50 ms GPU cost. Reuse reduces device
storage from 224 to 160 MiB for the largest vector and 28 to
20 MiB for the largest matrix without a material median GPU
penalty. Grouping and reuse retain different storage and
provisioning benefits rather than implying faster arithmetic.

For eight 65536-element vector jobs, staged in-flight wall
medians with one/two/four slots are 0.4877/0.3309/0.3316 ms
on Vulkan and 0.4413/0.2882/0.2365 ms on D3D12. Device bytes
increase from 1310720 to 1835008 and 2883584. For the placement
comparison at two slots, staged/direct wall medians are
0.3055/0.3073 and 0.2489/0.2524 ms. Host read is measured
separately; both Vulkan modes report memory type 3. No
universal benefit from removing the explicit copy is shown.

For eight 8388608-element vector jobs at two slots, direct
chain/fused-direct wall medians are 16.5627/10.3441 ms
on Vulkan and 16.1973/10.3283 ms on D3D12. Device capacity
falls from 224 to 160 MiB. Host-read medians remain near
9.7 ms separately. Fusion improves the device-delivery
boundary but cannot eliminate CPU consumption. Four slots
are slower than two in the fused large-vector fixture.

Full solver completion wins all six matched CG/PCG solve
medians per API. For CG at 65535 rows, 32 slots, ordinary/
curvature/full GPU intervals are 204.16/194.08/185.96 us
on Vulkan and 183.36/176.48/164.52 us on D3D12. One active
step remains near 15 and 12 us respectively. Terminal slots
complete no numerical iterations yet take 104.76/82.80/73.24
and 85.96/71.44/58.48 us. For 8388608-element sum, hierarchical/
serial last-arrival/cooperative last-arrival GPU intervals
are 48.36/3081.24/121.36 and 51.72/3131.64/103.88 us. The
hierarchical schedule wins all but one of the 12 matched
API/extent comparisons (Vulkan 257 elements). Completion
fusion in a dependent solver does not establish superiority
of last-arrival reduction for bulk arithmetic.

### Extended radix diagnostic after queue correction

Thirty measured processes and 30 matching warm-up processes
per API repeat the existing 13-case diagnostic (2340 measured
samples across APIs). The full 65536-key 16-bit sort accounts
for 270 measured samples per API, with 90 at each of the
three sample positions. Separate slow samples using a GPU
interval above 80 us; the measured populations leave a
gap around that threshold.

| API | Fast samples | Slow samples | Fast GPU range (us) | Slow GPU range (us) |
| --- | ---: | ---: | ---: | ---: |
| Vulkan | 245 | 25 | 32.04–46.80 | 147.32–150.64 |
| D3D12 | 236 | 34 | 28.84–45.52 | 109.44–148.92 |

| API/state | GPU median (us) | Record median (us) | Submit/wait median (us) | Wall median (us) |
| --- | ---: | ---: | ---: | ---: |
| Vulkan fast | 32.56 | 8.0 | 93.6 | 102.4 |
| Vulkan slow | 148.60 | 7.7 | 252.1 | 259.9 |
| D3D12 fast | 30.12 | 10.1 | 93.15 | 103.30 |
| D3D12 slow | 145.42 | 10.1 | 270.65 | 280.75 |

Wall and submit/wait intervals corroborate GPU timing while
recording remains comparable. A timestamp-only explanation is
insufficient; queue scheduling, effective execution resources,
memory access and other physical causes remain unisolated.

| API | Slow sample 0 | Slow sample 1 | Slow sample 2 | Affected processes |
| --- | ---: | ---: | ---: | ---: |
| Vulkan | 1 | 11 | 13 | 12/30 |
| D3D12 | 0 | 16 | 18 | 14/30 |

Classifying each three-sample group by chronology, Vulkan
has 76 FFF, 10 FSS, 3 FFS and 1 SSF; D3D12 has 72 FFF,
16 FSS and 2 FFS (F fast, S slow). Slow observations occur
in all three width rotations: 8/5/12 on Vulkan and 13/6/15
on D3D12. Matching warm-up processes contain 33 and 41 slow
full-sort samples respectively. Eight- and 32-bit full sorts
never cross the diagnostic threshold; their maximum GPU
intervals are 17.28/78.00 and 15.76/61.80 us.

Isolated digit submissions also exhibit a sequence effect.
Using 20 us to separate slow isolated samples:

| Shift | Vulkan slow / 90 | D3D12 slow / 90 |
| ---: | ---: | ---: |
| 0 | 0 | 0 |
| 4 | 0 | 0 |
| 8 | 4 | 1 |
| 12 | 12 | 17 |

The slow isolated digit medians are 42.84 and 39.48 us,
versus 9.28 and 8.12 us for the pooled fast digit samples.
Slow isolated wall medians are 148.45 and 165.80 us versus
52.30 and 67.30 us. The digit controls differ in input
ordering, storage and submission boundaries from the full
sort; their timings cannot be summed to explain the latter.

The evidence supports a sequence-dependent shared-platform
investigation, not an API-specific workaround. Next isolate
the full-sort internal histogram, scan and scatter intervals
in the same submission, with an uninstrumented throughput
control. Compare retained identical input and output storage,
repeated dispatches within one submission versus separate
submissions, controlled predecessor and idle intervals, and
queue selection in mirrored order. Keep input digit
distribution and state explicit. Establish whether the slow
interval arises inside a pass or between passes before
changing algorithms, synchronization or runtime policy.

The `radix-trace` diagnostic compares ordinary endpoint timing
and opt-in intermediate native timestamps on the same sort,
resident buffers, grouped scratch and dispatch sequence.
It rotates 8-, 16- and 32-bit widths and alternates which
timing mode runs first by rotation. Each case verifies stable
keys and payloads. Raw stderr records
`radix_trace_intervals,rotation,bits,sample,total_ms,...`:
three successive intervals (rank/count, prefix, scatter)
per digit, followed by the interval to batch end. Sample
-1 is the in-process warm-up. Trace rows are emitted after
the measured sequence; the driver validates complete coverage
and agreement with ordinary batch timestamps. These are
intervals between native command boundaries, not isolated
shader execution times. Compare traced and endpoint-only
populations before interpreting the stage distribution.

### In-submission radix stage timing

The 2026-12-15 Release radix-trace campaign passes all 123
stages, 3240 measured submissions, 3240 matching warm-up
process submissions and 4320 intermediate traces (including
in-process warm-ups). All 60 Vulkan processes select family
1, flags 14, 64-bit timestamps. Recomputed GPU medians agree
with per-process summaries, all 3240 measured trace totals
match the corresponding endpoint intervals, and all trace
interval sums reproduce their totals.

At 65536 keys and 16 bits, classify slow samples above 80 us:

| API / timing | Slow / 270 | Fast GPU median (us) | Slow GPU median (us) | Fast/slow wall medians (us) |
| --- | ---: | ---: | ---: | ---: |
| Vulkan endpoint | 20 | 32.80 | 149.00 | 87.95/237.30 |
| Vulkan traced | 21 | 33.80 | 165.40 | 90.50/265.10 |
| D3D12 endpoint | 49 | 30.20 | 145.04 | 96.50/264.30 |
| D3D12 traced | 35 | 30.88 | 162.08 | 96.70/283.90 |

Intermediate timestamps preserve both populations but change
the slow intervals and may change incidence. The traced and
endpoint-only runs are distinct sequences, not paired samples
of the same device state. Recording medians remain within
0.1 us between fast and slow in each configuration.

Stage medians in us, fast/slow, for the measured traced
16-bit submissions:

| Interval | Vulkan (249/21 samples) | D3D12 (235/35 samples) |
| --- | ---: | ---: |
| Rank/count 0 | 2.56/10.60 | 1.60/7.24 |
| Prefix 0 | 2.84/14.44 | 2.92/15.00 |
| Scatter 0 | 3.24/16.00 | 3.16/15.88 |
| Rank/count 4 | 2.04/9.36 | 1.56/8.80 |
| Prefix 4 | 2.44/13.12 | 2.64/14.16 |
| Scatter 4 | 3.16/15.24 | 2.92/15.52 |
| Rank/count 8 | 1.88/9.60 | 1.64/9.20 |
| Prefix 8 | 2.40/12.92 | 2.60/13.92 |
| Scatter 8 | 3.48/17.92 | 3.40/17.80 |
| Rank/count 12 | 1.64/9.28 | 1.64/9.32 |
| Prefix 12 | 2.60/13.36 | 2.60/13.96 |
| Scatter 12 | 5.12/22.48 | 3.84/20.36 |
| Final checkpoint to batch end | 0.24/1.20 | 0.24/1.16 |

All 13 Vulkan interval populations are disjoint; 12 of 13
are disjoint on D3D12. Median interval ratios range from
4.14 to 5.66 on Vulkan and 4.53 to 5.68 on D3D12.
The additional time is distributed throughout the submission,
starting at the first rank/count interval. No single late
digit or stage explains it. Even the final interval, with
no intervening numerical dispatch, increases about fivefold:
all measured fast tails on either API are 0.24–0.28 us;
slow tails are 1.20–1.24 us on Vulkan and 1.16–1.20 us on
D3D12. All measured 8- and 32-bit traced tails are in the
fast range, including the occasional longer stage interval.
This is evidence of a broader execution condition involving
native command boundaries, not a direct measurement of any
physical clock or isolated shader duration. Wall completion
also increases; a timestamp-only artifact is insufficient
as an explanation of the original anomaly.

Vulkan endpoint and traced slow counts by sample position
are 0/7/13 and 0/8/13; D3D12 counts are 1/22/26 and
13/16/6. D3D12 traced groups include ten slow/slow/fast
and three slow/fast/fast sequences. The earlier predominance
of later slow samples is not invariant under tracing;
the instrumentation/order interaction remains unresolved.

Next distinguish batch-wide state from workload-specific
effects by placing fixed, independent arithmetic and memory
probes and adjacent timestamp pairs immediately before and
after the sort in the same submission. Retain the endpoint
control and a sort-free probe sequence. Compare equal-work
separate submissions, controlled idle/predecessor conditions
and repeated resident work without host verification between
submissions, verifying every output afterward. Measure
whether the state persists across the sort boundary and
whether it affects unrelated dispatches. Use independent
telemetry only after establishing a reproducible timing
condition. No particular frequency, power state, memory
clock, preemption mechanism or driver defect is established.

#### Independent probe sequence

The `radix-probe` suite compares three sequences, each with
endpoint-only and intermediate timestamps: sort only (variant
0), GEMM and native copy before and after sorting (1), and
the same two probe pairs without sorting (2). The GEMM is
128 cubed FP32 with exact integer-valued inputs; the native
copy transfers 1048576 bytes. Both probes use independent
resident storage, distinct pre/post outputs and exact host
verification. All sequences restore keys/payloads and poison
probe outputs in a separate preparation submission. Width,
sequence variant and instrumentation order rotate. The
original `radix-trace` remains the control without probe
preparation. No external priming or system telemetry is used.

The foundation CSV encodes width in `cols`, rotation in
`inner` and sequence in `variant`. Raw stderr trace rows
are `radix_probe_intervals,rotation,bits,variant,sample,total_ms,...`.
Intervals are batch start to first mark, adjacent marks,
optional pre-GEMM and pre-copy, optional rank/prefix/scatter
triplets per digit, optional post-GEMM and post-copy, adjacent
marks, and final mark to batch end. The driver validates
all rows, including in-process warm-ups, and reconstructs
the endpoint interval. Probe and sort output checks remain
outside the timed submission; this experiment does not yet
remove intervening host verification or vary idle duration.


#### Independent probe results

The 2026-12-15 Release campaign passes all 123 stages,
9720 measured and 9720 matching warm-up process submissions,
and 12960 intermediate traces including in-process warm-ups.
All 60 Vulkan processes select family 1, flags 14, 64-bit
timestamps. The 9720 measured trace totals agree with
their corresponding endpoint intervals; all interval
counts and sums match. Recomputed per-process GPU, recording,
submission and wall medians agree with the supplied summaries.

For the nominal 16-bit width, traced slow samples identified
by final timestamp intervals above 0.8 us:

| Sequence | Vulkan measured / warm-up | D3D12 measured / warm-up |
| --- | ---: | ---: |
| Sort only | 10 / 10 | 11 / 7 |
| Bracketed sort | 5 / 5 | 1 / 4 |
| Probes only | 0 / 0 | 0 / 0 |

Each column component contains 270 submissions, excluding
in-process warm-ups. No 8- or 32-bit traced sequence has a
slow final interval.

Vulkan bracketed 16-bit sort, fast/slow medians in us
(265/5 measured submissions):

| Interval | Fast | Slow |
| --- | ---: | ---: |
| Initial adjacent timestamps | 0.24 | 1.16 |
| Pre-GEMM | 6.72 | 30.52 |
| Pre-copy | 2.40 | 10.64 |
| First rank/count | 1.96 | 9.96 |
| Post-GEMM | 5.92 | 28.52 |
| Post-copy | 4.44 | 14.88 |
| Final interval | 0.24 | 1.16 |
| Total GPU | 52.56 | 250.56 |
| Wall | 116.6 | 350.1 |

The one slow D3D12 measured bracketed trace has GPU/wall
intervals of 224.40/470.9 us versus fast medians of
45.72/118.9. The initial adjacent timestamps and both
GEMM intervals are already slow. The D3D12 native-copy
intervals are close to adjacent timestamp costs; do not
interpret them as isolated copy throughput.

Endpoint-only probe sequences with no sort dispatch
exhibit separated timing populations at nominal width 16.
For Vulkan, the fast/slow split above 40 us yields 258/12
measured samples, GPU medians 19.14/78.52 us and wall
medians 65.7/181.1 us. For D3D12, the split above 30 us
yields 261/9, GPU medians 9.92/38.00 us and wall medians
64.4/144.7 us. Matching warm-up processes yield 9 and 16
slow endpoint-only probe samples respectively. These
submissions contain no radix dispatch; previous submissions
in the process can still contain sorts. The host still
constructs and sorts the reference keys for every width
before the sequence, and all variants retain the same
preparation submission.

All separated slow populations occur in the first
sequence variant and first instrumentation mode after
preparing the nominal 16-bit workload: rotation 0 sort-only
traced, rotation 1 bracketed-sort traced, rotation 2
probe-only endpoint. Neither endpoint-only sort variant
exceeds 80 us (sort only) or 120 us (bracketed) in the
16-bit workload. The traced probe-only sequence is always
fast. Consequently, the absence of slow samples in a
particular variant or timing mode does not establish that
it prevents the condition. Sequence position, nominal
width, host preparation and instrumentation order remain
confounded. The presence of the slow state before a
bracketed sort and in unrelated dispatches establishes
that radix arithmetic is not necessary within the affected
submission. It does not establish the initiating event.

Next remove all GPU radix work from the process, isolate
host reference construction from elapsed idle duration,
and compare identical probe submissions after controlled
predecessors and gaps. Record chronological CPU intervals
as well as native timestamp intervals. Do not infer a
particular power-management switch or introduce priming
as a production policy.

#### Host gap control

The `probe-gap` suite creates no radix GPU pipelines and
records only the two independent GEMM/copy pairs. It
compares requested sleeps of 0, 100, 1000, 4000, 16000 and
64000 us and CPU construction/stable sorting of the
65536-key 8-, 16- and 32-bit references. Each intervention
occurs either before or after the same output preparation
submission. The actual CPU gap, interval from preceding
readback completion to preparation start, and preparation
wall time are retained. The first sample follows fixture
initialization; subsequent samples follow verified probe
readback. This isolates host activity and elapsed gaps
without claiming equal realized sleep and CPU-sort durations.

Foundation CSV columns encode requested gap in `cols`,
host reference width in `inner` (zero for sleep) and gap
position in `variant` (0 before, 1 after preparation).
Both endpoint-only and traced samples are retained.
Raw stderr rows are
`probe_gap_intervals,gap_us,bits,position,traced,sample,preceding_ms,gap_ms,prepare_ms,total_ms,...`.
Traces contain the same eight probe-only intervals as
the preceding experiment. The driver validates complete
coverage, including in-process warm-ups, and agreement with
batch endpoint timing. No system settings are changed.

#### Host gap results

The 2026-12-15 Release probe-gap campaign passes all 123
stages, with 6480 measured submissions, 6480 matching
warm-up process submissions and 17280 host timing rows
including in-process warm-ups. All 60 Vulkan processes
select family 1, flags 14, 64-bit timestamps. Recomputed
per-process GPU, recording, submission and wall medians
agree with the summaries. Every intermediate trace has
eight intervals whose sum agrees with the batch endpoint.

Classifying GPU intervals above 40 us (Vulkan) or 30 us
(D3D12) as slow for this probe composition:

| Intervention | Vulkan slow / samples | D3D12 slow / samples |
| --- | ---: | ---: |
| No deliberate gap | 0/360 | 0/360 |
| Host reference sorting | 1/1080 | 0/1080 |
| Host sleep | 1773/1800 | 1784/1800 |

The single CPU-sort outlier follows an 8-bit reference
taking 1.811 ms; its GPU/wall intervals are 86.56/305.7 us.
No 16-bit reference-sort sample is slow. Median host sort
times for 8/16/32-bit inputs are 0.992/1.788/0.873 ms
on Vulkan and 0.918/1.726/0.847 ms on D3D12.

| Requested sleep (ms) | Actual median Vulkan / D3D12 (ms) |
| --- | ---: |
| 0.1 | 14.623/14.745 |
| 1 | 14.633/14.760 |
| 4 | 14.637/14.760 |
| 16 | 30.598/30.745 |
| 64 | 77.109/77.302 |

The short sleep requests do not isolate a sub-15-ms
transition threshold. Measured sleep durations, host
activity and OS scheduling remain distinct variables.
Slow probe incidence remains high when a preparation
submission follows the sleep (891/900 Vulkan, 893/900
D3D12), as well as when sleep follows preparation
(892/900 and 891/900). This is not a first-dispatch-only
delay. Across traced submissions, median final timestamp
intervals remain 0.24/1.20 us for the fast/slow populations
on both APIs; those populations are disjoint. Vulkan
endpoint-only fast/slow median GPU intervals are
20.44/88.72 us and wall intervals 89.85/370.00 us.
D3D12 values are 10.04/42.88 and 83.00/329.90 us.

The experiment reproduces the broader condition without
any GPU radix pipelines or dispatches. Host sleeping is
a highly reproducible intervention; neither a particular
clock domain nor an idle-duration threshold is established.

#### Fine host gap sweep

The Windows `probe-gap-fine` suite retains the same
verified probe workload and preparation sequence. It
compares busy waiting (method 1) against a per-process
high-resolution native waitable timer (method 2), with
requested durations from 100 us through 32 ms, before
and after preparation. Actual durations are retained.
The timer is allocated once and does not change global
timer resolution or the power plan. The foundation CSV
uses `inner` for method rather than reference width in
this suite; raw gap rows use the same field layout.
Compare measured durations, not requested durations,
and inspect both endpoint and adjacent timestamp timing.

#### Fine host gap results

The Release campaign on 2026-12-15 passes all 123 stages,
with 15840 measured submissions, 15840 matching warm-up
process submissions and 42240 host timing rows including
in-process warm-ups. All 60 Vulkan processes select family
1, flags 14, 64-bit timestamps. All 31680 measured totals
match the foundation CSV; all 21120 intermediate traces
contain eight intervals and reconstruct the endpoint.
Recomputed GPU, recording, submission and wall medians
agree with all 10560 per-process summary rows.

Using the preceding probe thresholds (40 us Vulkan,
30 us D3D12), each entry below counts 360 measured
submissions across both timing modes and both preparation
positions, per API and gap method.

| Requested gap (ms) | Busy wait slow VK / DX | Blocked wait slow VK / DX |
| ---: | ---: | ---: |
| 0.1 | 0/0 | 0/0 |
| 0.5 | 0/0 | 0/0 |
| 1 | 0/0 | 0/0 |
| 2 | 0/0 | 54/66 |
| 3 | 340/343 | 352/358 |
| 4 | 358/360 | 346/347 |
| 6 | 358/360 | 356/360 |
| 8 | 357/360 | 326/326 |
| 12 | 353/359 | 358/360 |
| 16 | 345/353 | 354/360 |
| 32 | 356/355 | 355/354 |

Busy-wait medians match requested durations at the recorded
precision. The 2-ms blocked waits last a median of
2.2493/2.2775 ms (Vulkan/D3D12); slow and fast actual
durations overlap. Across all methods and positions,
no measured sample with an actual intervention duration
at most 2 ms is slow. At 3 ms busy waiting, the median
GPU intervals increase from 21.20/10.92 us (2 ms) to
87.94/42.64 us. Slow counts remain high in both preparation
positions (173/167 Vulkan, 172/171 D3D12 at 3 ms).
The threshold pertains to the controlled intervention
duration, not the exact time of the last hardware activity.

| Endpoint-only timing | Vulkan fast / slow (us) | D3D12 fast / slow (us) |
| --- | ---: | ---: |
| GPU | 19.48/86.96 | 9.88/42.04 |
| Wall | 86.05/309.10 | 83.10/278.45 |
| Record | 11.10/32.90 | 1.70/2.70 |
| Submit/wait | 74.35/275.70 | 80.90/272.95 |

Among traced samples classified by total GPU interval,
median final checkpoint intervals are 0.24/1.16 us on both
APIs; all but two Vulkan slow-total traces have the slow
tail, and all D3D12 slow-total traces have the slow tail.
The effect survives independent arithmetic, native copy,
and adjacent timestamp intervals, with actual wall
completion degradation. Traced interval boundaries do
not isolate overlapping engine execution.

CPU blocking is not necessary. The reproducible transition
between 2 and 3 ms of deliberate GPU inactivity strongly
supports an inactivity-dependent execution policy; actual
clock frequency, clock/power domain and firmware/driver
ownership are not established. The control does not establish
that the device as a whole is idle, since other applications
may submit work. A controlled clock-policy intervention
and independent hardware-state evidence are more informative
than further widening the gap matrix. Preserve default-policy
measurements and do not introduce keep-alive work or clock
overrides into normal execution.

#### Controlled clock-policy comparison

The clock-mode feature is reported available on the qualified
Radeon 8060S. The `probe-clock` and `probe-clock-profiling`
suites retain the fine-gap workload with 1, 2, 3 and 8 ms
busy waits, both preparation positions and both timing modes.
Only the latter suite requests a stable clock policy. Vulkan
explicitly enables the native feature in both suites and logs
the returned engine and memory clock ratios outside measured
work. Clock overrides are confined to explicit Vulkan
diagnostics; no Developer Mode requirement or native D3D12
clock override is used. Explicit restoration on successful
completion is checked; destruction also attempts restoration
following failure. No ordinary execution path requests an
override.

Compare default, profiling, and restored-default campaigns.
A Vulkan `--hold-profiling-clocks <adapter>` diagnostic
retains the requested policy without submitting work until
released by stdin. Measure D3D12 with its ordinary policy
while the holder is active and again after its release.
This tests cross-API influence without a keep-alive workload.
A reported clock ratio is a point observation, not a trace
of the clock throughout the timed submission.

The four six-process campaigns pass all 56 stages with
1152 measured submissions and matching warm-up submissions.
Each campaign contains 72 measured samples per gap.
Median GPU intervals (us):

| Gap (ms) | VK default | VK profiling | VK restored | DX with VK profiling holder |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 20.68 | 72.58 | 20.64 | 38.12 |
| 2 | 21.12 | 72.42 | 21.26 | 37.72 |
| 3 | 87.82 | 72.36 | 87.88 | 38.10 |
| 8 | 88.76 | 72.36 | 91.26 | 38.10 |

All 144 measured traced tails in each profiling-policy
campaign occupy 1.00–1.04 us, including the D3D12 campaign
with no Vulkan work submitted by the holder. The default
Vulkan campaigns have separate 0.24–0.28 and 1.16–1.20 us
populations. The policy removes the idle-dependent
transition but does not recover default fast performance.
The holder's query reports engine/peak 0.241379 and
memory/peak 2.25 under profiling, and 0.206897 and 0.5
after restoring default. The memory ratio exceeds unity;
do not infer a physical memory frequency from that value.
These queries are point observations, not in-dispatch
frequency measurements. No matched D3D12 post-release
campaign is included.

The `probe-clock-peak` suite requests the native peak
policy using the same Vulkan fixture. The
`--hold-peak-clocks <adapter>` command permits the same
cross-API test without Vulkan submissions. Peak is a
diagnostic clock/power policy, not a production requirement;
restoration and a matched ordinary D3D12 measurement are
required before evaluating the cross-API effect.

#### Peak policy and cross-API reversal

The three Release campaigns on 2026-12-15 pass all 42
stages, with 864 measured submissions, 864 matching
warm-up process submissions and 2304 host timing rows
including in-process warm-ups. All 1152 intermediate
traces reconstruct their endpoint; the raw measured
totals and 576 per-process summary rows agree.

Median native GPU intervals (us), 72 measured samples
per gap and condition:

| Gap (ms) | VK peak | DX with VK peak holder | DX restored default |
| ---: | ---: | ---: | ---: |
| 1 | 19.06 | 10.08 | 11.08 |
| 2 | 19.04 | 10.12 | 11.20 |
| 3 | 18.94 | 10.08 | 42.88 |
| 8 | 18.98 | 10.34 | 43.10 |

No peak-policy submission exceeds the established slow
threshold of 40 us (VK) or 30 us (DX), including the
independent D3D12 process with a non-submitting Vulkan
holder. All 288 measured traced tails under peak policy
are 0.24–0.28 us. With default restored, D3D12 has
67/72 and 69/72 slow samples at 3 and 8 ms respectively,
and none at 1 or 2 ms. Its traced tails again occupy
0.24–0.28 and 1.16–1.20 us. At 8 ms the D3D12
median wall interval changes from 144.10 us under peak
to 227.15 us under restored default. Vulkan peak median
wall intervals at 1/2/3/8 ms are 101.05/99.10/111.35/151.30
us: eliminating the native slow regime does not eliminate
all host-side timing variation.

The Vulkan peak and restoration calls succeed in all
12 measured and warm-up processes, reporting engine and
memory ratios of 1/1 and then approximately 0.206897/0.5.
The separate holder reports the same ratios. The controlled
policy change removes the native slow regime and release
restores it in the independent backend. This establishes
shared clock-policy influence on the observed execution
costs, not the exact internal clock domain or transition
mechanism. Preserve default-policy and controlled-peak
measurements as separate calibration conditions. Peak
policy is not a normal execution prerequisite; its
power, thermal and sustained-load costs are not qualified.

#### Residual native composition disparity under peak policy

Across the four gaps and both preparation positions, the
144 endpoint-only measured samples per backend have median
GPU intervals of 18.40 us (Vulkan) and 9.16 us (D3D12 with
the Vulkan peak holder). Median recording, submission/wait
and wall intervals are respectively 5.70/78.50/105.85 us
and 1.70/102.50/104.65 us. The native interval differs
substantially despite similar complete wall delivery.

For the 144 traced measured samples per backend, median
successive checkpoint intervals (us) are:

| Boundary interval | Vulkan | D3D12 |
| --- | ---: | ---: |
| Start to first marker | 0.76 | 0.24 |
| Adjacent pre-markers | 0.24 | 0.24 |
| First GEMM | 6.64 | 9.24 |
| First copy | 2.20 | 0.24 |
| Second GEMM | 6.32 | 0.24 |
| Second copy | 3.04 | 0.24 |
| Adjacent final markers | 0.24 | 0.24 |
| Final marker to endpoint | 0.24 | 0.24 |

All probe outputs are verified. The D3D12 trace attributes
almost the entire interval to its first GEMM boundary.
These intervals are not isolated kernel or transfer costs.
The earlier default-policy isolated 128-cubed GEMM campaign
has GPU medians of 6.80/6.28 us (Vulkan/D3D12); it is not
a matched peak-policy composition control.

The current Vulkan start timestamp uses TOP_OF_PIPE and its
subsequent timestamps use BOTTOM_OF_PIPE. D3D12 uses native
EndQuery timestamps for all boundaries. Compare matched
completion-stage endpoints, independently repeated GEMM and
copy workloads and their independent versus dependent
compositions before attributing the residual disparity to
kernel code, synchronization, scheduling or timing semantics.
Do not infer a backend-wide performance factor from this
probe or change the production synchronization contract
to equalize a timing result.

#### Completion-stage timing and recovery controls

Vulkan timed recordings now use native synchronization2
ALL_COMMANDS timestamps at the start, intermediate
checkpoints and end. D3D12 retains EndQuery at every
boundary. Both measure completion-stage queue intervals;
neither timestamp contract establishes isolated operation
durations or forbids subsequent independent work from
overlapping earlier work. No additional execution or
memory barriers are inserted by the measurement change.
Historical Vulkan results use a top-of-pipe start and
remain evidence under that convention. The campaign
manifest identifies the boundary convention; automatic
Vulkan baseline comparison rejects an incompatible
convention. Wall measurement boundaries are unchanged. Both host
wall measurements end at submission completion before
the CPU reads timestamps. D3D12's native query resolve
is included in the completed command list; Vulkan query
retrieval is performed after completion. Neither host
wall metric is an isolated kernel cost.

The established idle-entry transition does not establish
the recovery duration. Short preparation and numerical
submissions often leave the device in the slow population.
A utilization window, occupancy-sensitive policy or
hysteresis could explain persistence, but none is
qualified. No fixed wake latency or requirement for
artificial priming follows from the measurements.

The `probe-composition` control measures 2, 16 and 64
independent 128-cubed GEMMs, 1 MiB copies, alternating and
grouped GEMM/copy sequences, and a dependent copy chain.
Each destination is independently allocated, seeded
outside timing and verified against an exact reference.
The 512-cubed recovery control compares 1, 8 and 32
independent GEMMs after preparation with and without an
8-ms busy-wait gap. A separate 32-GEMM trace marks
completed prefixes of 1, 2, 4, 8, 16 and 32 dispatches;
the retained interval totals must reconstruct the batch.
This distinguishes sustained demand from repeatedly
restarting short submissions without assuming a clock
ramp threshold. Compare default-policy recovery and
controlled-peak composition separately. The latter may
use a non-submitting Vulkan holder for both backends.
The default-policy composition and recovery campaign
and matched controlled-peak composition campaigns are
qualified below.

#### Default-policy composition and recovery results

The 2026-12-15 Release campaign passes all 27 stages:
828 measured submissions and 828 matching warm-up process
submissions across both APIs. All 12 Vulkan processes
select family 1, flags 14, 64-bit timestamps. Recomputed
per-process and aggregate medians agree with the CSV
summaries. All 192 recovery traces, including in-process
warm-ups, reconstruct their endpoint intervals.

Median GPU / wall intervals (us), 18 measured samples
per case and backend with completion-stage timestamps:

| 128-cubed GEMMs, independent destinations | Vulkan | D3D12 |
| ---: | ---: | ---: |
| 2 | 11.96 / 58.55 | 6.56 / 58.10 |
| 16 | 87.34 / 141.75 | 16.96 / 81.50 |
| 64 | 340.10 / 402.95 | 54.36 / 127.00 |

At batch count 64 (64 of each operation in the mixed
cases), median GPU and wall intervals (us):

| Composition | Vulkan GPU / wall | D3D12 GPU / wall |
| --- | ---: | ---: |
| Independent copies | 394.90 / 549.90 | 356.00 / 545.05 |
| Alternating GEMM/copy | 1140.42 / 1332.15 | 480.64 / 677.90 |
| Grouped GEMM/copy | 948.52 / 1180.40 | 581.66 / 780.60 |
| Dependent copy chain | 440.48 / 594.60 | 405.24 / 579.75 |

Independent GEMM/copy compositions do not consistently
benefit from mixing the operations. Vulkan's alternating
sequence exceeds the sum of the separate batch GPU
medians by 55%. The 64-operation mixed and copy cases
have substantial run-to-run variation. Summing separately
measured medians does not establish concurrent execution
cost or engine overlap.

Median GPU intervals (us) for independent 512-cubed
GEMMs with prepared storage:

| Batch | VK 0 ms gap | VK 8 ms gap | DX 0 ms gap | DX 8 ms gap |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 50.56 | 246.86 | 64.32 | 310.82 |
| 8 | 402.80 | 1537.38 | 409.24 | 1379.92 |
| 32 | 2257.32 | 2373.24 | 1909.80 | 2714.32 |

The separate 32-GEMM recovery traces give median interval
cost per GEMM (us), with each interval normalized by
its number of dispatches before taking the median across
18 measured samples per case:

| Dispatch indices | VK 0 ms | VK 8 ms | DX 0 ms | DX 8 ms |
| --- | ---: | ---: | ---: | ---: |
| 1 | 247.20 | 248.68 | 377.24 | 378.80 |
| 2 | 240.52 | 241.76 | 181.98 | 185.30 |
| 3-4 | 119.55 | 174.00 | 167.63 | 252.60 |
| 5-8 | 50.18 | 50.36 | 47.15 | 47.57 |
| 9-16 | 50.27 | 50.20 | 47.16 | 47.15 |
| 17-32 | 50.32 | 50.29 | 47.92 | 47.88 |

The late intervals have converged under both gap
conditions. Every measured interval covering dispatches
17-32 lies between 50.18 and 50.45 us per GEMM on Vulkan,
and 47.75 and 49.76 us on D3D12. Slow initial intervals
occur even with no deliberate gap; the preparation,
recording and preceding verification still involve
host-mediated work. The recovery trace does not measure
clock transitions directly or establish GPU occupancy.
Its interval boundaries and the endpoint-only control
remain separate measurements.

Small independent resident GEMMs retain a substantial
Vulkan/D3D12 disparity, while the later large GEMM
intervals converge to similar costs. The controlled peak comparison below separates these
measurements from the idle-recovery penalty. For execution qualification, compare
equivalent useful work with synchronous delivery,
composed resident batches and bounded asynchronous
admission under the default policy; quantify sustained
throughput and ready-work starvation separately from
individual queue intervals.

#### Controlled-peak composition and recovery results

The subsequent two Release campaigns pass all 54 stages,
with 1260 measured and 1260 matching warm-up process
submissions across both APIs. All 24 Vulkan processes
report family 1, flags 14, 64-bit timestamps. Recomputed
per-process and aggregate medians agree with the CSV
summaries; all 192 recovery traces reconstruct their
endpoint. The external peak-clock holder is the requested
test condition; its state is not independently recorded
in these campaign manifests.

Median GPU / wall intervals (us) for independent
128-cubed GEMMs:

| Batch | Vulkan peak | D3D12 peak |
| ---: | ---: | ---: |
| 2 | 11.92 / 50.05 | 6.56 / 55.20 |
| 16 | 87.28 / 142.65 | 17.34 / 78.00 |
| 64 | 340.22 / 403.40 | 55.86 / 124.05 |

The small GEMM disparity persists under peak policy.
At count 64 the separate copy, alternating and grouped
GPU intervals (Vulkan/D3D12, us) are 293.96/299.10,
692.66/331.96 and 642.14/358.22, respectively. Vulkan's
alternating interval exceeds the sum of the separate
batch medians by 9.2%, versus 55% under default policy.
This control does not establish copy/compute overlap.

Median GPU intervals (us) for 512-cubed GEMMs:

| Batch | VK 0 ms | VK 8 ms | DX 0 ms | DX 8 ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 52.28 | 52.16 | 65.52 | 65.94 |
| 8 | 413.50 | 414.90 | 424.68 | 425.28 |
| 32 | 1661.20 | 1655.94 | 1622.40 | 1610.20 |

In the separate no-gap/8-ms recovery traces the first
dispatch intervals are 72.38/72.20 us (Vulkan) and
103.36/104.42 us (D3D12), compared with default-policy
247.20/248.68 and 377.24/378.80 us. The median normalized interval
per GEMM in the final 16 dispatches remains close to
the default late-interval costs (51.03/50.94 and
48.47/48.55 us). Peak removes the substantial idle
recovery penalty; residual intra-submission interval
variation remains. Sustained default-policy demand
already reaches comparable late-interval throughput.

#### Single-query attention isolation

The `attention-single` suite retains the three original
1-query, 4096-key, 64-channel FP32 attention schedules
and full, causal and window masks. It also records eight
independent split-key invocations per submission using
separate seeded partial and output workspaces and exact
guard checks against the same binary64 reference and
original error bound. The `attention_split_batch` CSV
uses `inner` for invocation count (width remains 64).
This separates single-delivery overhead from amortized
resident execution without changing the numerical kernel
or introducing dependencies between jobs.

The existing partials shader processes at most 256 keys
per group in 32-key tiles with 17 workgroup synchronization
points per full tile. The single-query full fixture launches
16 partial groups and one merge group. Backend lowering,
workgroup synchronization, occupancy and the dependent
merge are candidate costs, not established causes of the
measured discrepancy. Compare the unchanged schedules
under the completion-stage timestamp convention and
matched clock policy before specializing the shader.

#### Single-query attention peak results

Median GPU / wall intervals (us) for full attention,
one query, 4096 keys, 64 channels:

| Schedule | Vulkan | D3D12 |
| --- | ---: | ---: |
| Materialized | 173.36 / 226.25 | 155.76 / 223.40 |
| Tiled | 743.42 / 815.10 | 822.46 / 901.45 |
| Split-key | 52.40 / 108.90 | 5.60 / 115.05 |
| Eight independent split-key jobs | 326.26 / 381.00 | 294.24 / 406.95 |

Full and causal masks agree closely for this single query.
Eight-job split-key GPU intervals correspond to 40.78 us
(Vulkan) and 36.78 us (D3D12) per verified output.
The eight-job D3D12 interval is 52.5 times its single-job
interval, while the Vulkan ratio is 6.23. Complete wall
cost per job falls to 47.63/50.87 us, from 108.90/115.05
us for synchronous single-job delivery. The window-mask
split-key single/eight-job GPU intervals are
13.98/84.86 us (Vulkan) and 2.08/72.66 us (D3D12);
eight-job wall intervals are 141.60/143.25 us.

Single-job D3D12 completion-stage timing is not a reliable
estimate for scaling this attention schedule. The native
single-job intervals alone cannot identify isolated
shader cost, overlapped scheduling or timestamp
attribution. The batched and complete wall measurements
establish near-parity on this fixture. Retain the
single-job observation for investigation and do not
specialize the shader to match it. The residual small
GEMM discrepancy remains a separate measured case.

The next execution control compares identical resident
numerical jobs using synchronous submission, larger
recorded batches and bounded asynchronous submission
under ordinary clock policy. Independent verified output,
complete resident delivery time and host admission
behavior are the selection evidence.

#### Sustained resident GEMM delivery control

The `sustained-gemm` experiment uses 128 independently
allocated, poisoned and verified destinations for either
128- or 512-cubed GEMM with two shared resident operands.
All schedules execute the same 128 dispatches. The CSV
`inner` field is dispatches per submission (1, 4, 16 or
128); `variant` is the admission limit in outstanding
submissions (1, 2, 4 or 8, bounded by the submission
count). A depth of one waits for each preceding batch;
larger depths wait only at the explicit admission
boundary and final retirement. No host verification
occurs between numerical submissions.

Resident wall time includes recording, nonblocking
completion queries, submission and retirement. The
`drained_submissions` count excludes the first submission
and records whether the preceding submission has
completed when the next batch has finished recording.
It identifies observed queue drainage with known
remaining work, not the duration of hardware inactivity
or occupancy of physical execution units. The query
cost is included in submission time. First-retirement
latency is the host-observed time at the first explicit
wait, not an isolated dispatch duration. Transfer and
host-read times for the independent verification
consumer are separate from resident wall time. Logical
device and readback storage is fixed across schedules;
the admission limit bounds command contexts, not the
number of retained outputs. Measure under default clock
policy with no external activity intervention.

#### Sustained resident GEMM delivery results

The 2026-12-15 Release campaign passes all 27 stages,
936 measured and 936 matching warm-up process samples
across the two APIs, each containing 128 verified GEMMs.
All 12 Vulkan processes use queue family 1, flags 14,
64-bit timestamps. Recomputed per-process medians and
aggregate medians and extrema of process medians agree
with the supplied summaries. Clock policy is the
requested ordinary condition and is not recorded by
the campaign itself.

Median resident wall time (ms) for 128 independent
GEMMs, excluding the separately timed readback consumer:

| GEMM side | Batch/depth | Vulkan | D3D12 |
| ---: | --- | ---: | ---: |
| 128 | 1/1 | 5.48105 | 6.43390 |
| 128 | 1/4 | 2.17900 | 1.80580 |
| 128 | 4/4 | 0.92530 | 0.47935 |
| 128 | 16/4 | 0.78845 | 0.22430 |
| 128 | 128/1 | 0.76850 | 0.16960 |
| 512 | 1/1 | 14.91765 | 16.82590 |
| 512 | 1/4 | 7.81555 | 9.61245 |
| 512 | 4/4 | 7.04780 | 7.60925 |
| 512 | 16/4 | 6.81260 | 6.61820 |
| 512 | 128/1 | 6.88460 | 6.41775 |

The 128-cubed full batch improves throughput by 7.13x
(Vulkan) and 37.94x (D3D12), with identical mathematical
work and retained device storage. For 512-cubed the
best observed schedules improve throughput by 2.19x
(16/4 Vulkan) and 2.62x (128/1 D3D12). Depth alone
improves throughput, but at batch size one the Vulkan
submit phase remains about 2 ms per 128 submissions
for either matrix size and depth four. The D3D12 phase
is about 0.50/0.57 ms. At size 128 depth four, all
18 measured samples on Vulkan have zero observed
pre-submission drains; D3D12 has at most one. Depth one
requires all 127 inter-submission drains by construction.
A zero count establishes that no completed preceding
submission is observed at the sampled boundary; it does
not prove continuous shader activity within the queue.

For 128-cubed GEMMs the 16/4 schedule reaches 6.16/1.75 us
per result resident wall cost (Vulkan/D3D12), compared with
6.00/1.33 us for 128/1. Host-observed first retirement
is 140.65/64.10 us versus 768.50/169.60 us, respectively.
The 512-cubed 16/4 schedule delivers the population in
6.81/6.62 ms while first retirement occurs at 0.99/0.98 ms.
Do not delay a ready dependent consumer solely to make
a maximal batch.

Logical resident bytes are identical within each side:
8,519,680 or 136,314,880, respectively, plus 8,388,608
or 134,217,728 readback bytes, excluding native allocation
and recording-context overhead. At 128/1, the median
readback and host-read times are 0.80/0.17 ms on Vulkan
and 0.49/0.18 ms on D3D12 for side 128. The 512-cubed
population has 2.11/3.55 and 1.65/3.57 ms respectively.
Readback is a distinct consumer and can dominate small
resident numerical work.

The remaining small-GEMM discrepancy persists in
resident wall delivery even with a full batch. One
specific difference in the native implementations is
the prior output write: each destination was poisoned
by a compute dispatch in a completed preparation
submission. Vulkan tracks this writer across submission
boundaries and records a compute-to-compute buffer
barrier at the next use of each destination; D3D12
starts the next recording from decayed buffer states.
The Vulkan per-dispatch barrier can introduce execution
dependencies between otherwise independent dispatches.
Compare compute and native transfer preparation with
identical poisoned destinations and numerical work
before changing native synchronization. The transfer
variant is diagnostic, not a requirement for production
initialization.

#### GEMM preparation dependency control

The `gemm-preparation` experiment compares the same
resident GEMM workload in schedules 1/4, 16/4 and 128/1
with compute-filled or transfer-copied poison values.
The latter copies from one resident matrix seeded
before the campaign. Both use the same allocation
population, completed preparation submission, numerical
dispatches and exact output verification. The preparation
wall interval is reported separately. This isolates
the prior writer stage as a candidate cause of the
remaining small-GEMM discrepancy; preparation duration
and memory activity may also affect clock state.

#### GEMM preparation dependency results

The 2026-12-15 Release campaign passes all 27 stages,
432 measured and 432 matching warm-up process samples.
All 12 Vulkan processes use queue family 1, flags 14
and 64-bit timestamps.

Median resident wall time (ms) for 128 independent
GEMMs following completed compute or transfer preparation:

| GEMM side | Batch/depth | Vulkan compute | Vulkan transfer | D3D12 compute | D3D12 transfer |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | 1/4 | 2.13140 | 2.40375 | 1.80465 | 2.04855 |
| 128 | 16/4 | 0.78975 | 0.19330 | 0.23395 | 0.23335 |
| 128 | 128/1 | 0.77005 | 0.16710 | 0.17080 | 0.17115 |
| 512 | 1/4 | 7.88090 | 7.80850 | 10.05970 | 9.93055 |
| 512 | 16/4 | 6.83525 | 6.07055 | 6.71865 | 6.89920 |
| 512 | 128/1 | 6.75385 | 6.04090 | 6.68340 | 6.60110 |

Transfer preparation reduces fully batched 128-cubed
Vulkan resident time by 4.61x, to parity with D3D12.
The Vulkan per-process medians span 0.7488–0.7744 ms
for compute and 0.1659–0.1687 ms for transfer.
Preparation itself takes 0.21050/0.88655 ms, so copying
is not a general improvement to complete delivery.
The same preparation change has negligible effect on
the fully batched small D3D12 workload. At one dispatch
per submission, host submission remains material.

The difference is consistent with repeated compute-stage
execution dependencies between independent dispatches.
A resource-specific memory barrier restricts memory
access scope but does not restrict its execution scope
to that resource. The earlier compute writes have
already completed; ordering each independent dispatch
against preceding compute work in the new batch is
unnecessary.

The Vulkan queue uses a single timeline for completion
and device visibility. A recording imports the required
completed prefix once with an already satisfied queue
wait. Accesses to buffers used in unretired submissions
or in the current recording retain explicit dependency
barriers. Host publication retains its explicit memory
dependency. Repeated reads still advance last use,
so a subsequent writer respects outstanding readers.

#### Completed-prefix synchronization qualification

The repeated 2026-12-15 Release campaign passes all
27 stages and 432 measured and 432 matching warm-up
process samples. All 12 Vulkan processes use family 1,
flags 14 and 64-bit timestamps. The asynchronous
submission and completion-aware workspace-pool
qualifications pass on both APIs, including the
retired producer with multiple readers and a later
overwrite. Vulkan host-visible GEMM/reduction passes
both shapes and all three CPU/GPU access cycles.

Median resident wall time (ms) for 128 independent
GEMMs after the timeline change:

| GEMM side | Batch/depth | Vulkan compute | Vulkan transfer | D3D12 compute | D3D12 transfer |
| ---: | --- | ---: | ---: | ---: |
| 128 | 1/4 | 2.10220 | 2.12350 | 1.74545 | 1.90960 |
| 128 | 16/4 | 0.18200 | 0.18030 | 0.22915 | 0.22970 |
| 128 | 128/1 | 0.15490 | 0.15720 | 0.16940 | 0.17085 |
| 512 | 1/4 | 7.84050 | 8.12325 | 10.11985 | 10.07975 |
| 512 | 16/4 | 6.09495 | 6.13970 | 6.65150 | 6.77050 |
| 512 | 128/1 | 6.03885 | 6.10685 | 6.49850 | 6.62315 |

For a full batch of 128-cubed compute-prepared GEMMs,
resident delivery improves 4.97x (0.77005 to 0.15490 ms)
on Vulkan with unchanged dispatch count, kernels and
numerical work. The new compute and transfer process
median ranges overlap (0.14960–0.16040 and
0.15410–0.15900 ms). Compute preparation also falls
from 0.21050 to 0.13565 ms; it remains faster than
transfer preparation at 0.50775 ms. The 512-cubed
compute-prepared full batch improves 1.12x.
D3D12 resident results remain comparable. The
preparation-dependent Vulkan disparity is resolved.

At batch/depth 1/4 the 128-cubed Vulkan submit phase
remains 1.976 ms for 128 submissions, compared with
0.49115 ms on D3D12. Completed-prefix visibility
addresses unnecessary device ordering, not this
remaining host admission cost. No assumption about
physical unit occupancy or clock frequency follows
from these wall intervals.

#### Dependency frontier control

The `dependency-frontier` foundation suite records
64 independent two-GEMM chains in one timed submission,
each with distinct inputs, intermediate and final
storage. Every schedule executes 128 GEMMs with the
same pipeline, shapes, storage, numerical contract and
fully verified destinations. Chain groups of 1, 8 or
64 record all producers in a group before its consumers;
`inner` is the number of chains and `variant` is the
group width. The intermediate and final destinations
are poisoned in a completed preparation submission.
Measure 128- and 512-square problems. Preparation and
readback verification are outside the timed numerical
batch.

The control examines dependency placement within an
active recording independently of the completed-prefix
correction. Each chain has a required RAW dependency.
A native barrier's execution scope may nevertheless
serialize unrelated work. Compare useful-work delivery
at equal dispatch count and logical storage before
changing in-recording synchronization.

#### Dependency frontier results

The 2026-12-15 Release campaign passes all 27 stages
and 216 measured and 216 matching warm-up process
samples on the two APIs. All 12 Vulkan benchmark
processes use family 1, flags 14 and 64-bit timestamps.
Every measured chain produces its exact expected output.

Median completion-stage GPU interval (ms) for 128
GEMM dispatches in one recording:

| GEMM side | Group width | Vulkan | D3D12 |
| ---: | ---: | ---: | ---: |
| 128 | 1 | 0.37946 | 0.35660 |
| 128 | 8 | 0.37884 | 0.37190 |
| 128 | 64 | 0.41814 | 0.41822 |
| 512 | 1 | 7.39232 | 8.19652 |
| 512 | 8 | 6.86774 | 8.05978 |
| 512 | 64 | 7.85746 | 8.47888 |

Complete wall intervals for the same schedules:

| GEMM side | Group width | Vulkan | D3D12 |
| ---: | ---: | ---: | ---: |
| 128 | 1 | 0.45870 | 0.45400 |
| 128 | 8 | 0.45090 | 0.46485 |
| 128 | 64 | 0.49295 | 0.51025 |
| 512 | 1 | 7.65915 | 8.47090 |
| 512 | 8 | 7.08935 | 8.30255 |
| 512 | 64 | 8.10980 | 8.75100 |

At 512-cubed, width eight improves Vulkan GPU time
by 7.1% against width one. Width 64 is slower than
width eight on both APIs at both shapes; the observed
Vulkan process-median ranges for widths eight and 64
are disjoint. Grouping every producer first is not
a sufficient scheduling objective. The changed order
also changes temporal locality and when dependent
consumers become eligible. These results cannot
attribute the difference exclusively to synchronization.

The paired `dependency_frontier_batched` cases preserve
the exact dispatch ordering of each original case.
At the end of each producer group, the runtime records
all intermediate-buffer compute-read dependencies in
one native barrier call (`prepare_reads`). Ordinary
dispatch binding still handles all resource dependencies.
This isolates explicit barrier placement and coalescing
at constant numerical work, storage and ordering.
Retain the ordinary cases as paired controls. Width
one measures the cost of explicit preparation without
coalescing; widths eight and 64 test larger frontiers.

#### Paired read frontier qualification

The 2026-12-15 Release campaign passes all 27 stages,
432 measured and 432 matching warm-up process samples.
All 12 Vulkan benchmark processes use family 1, flags
14 and 64-bit timestamps. Recomputed process and
aggregate medians and extrema agree with the summaries.

Median GPU interval (ms) at unchanged dispatch order:

| GEMM side | Width | Vulkan individual | Vulkan batched | D3D12 individual | D3D12 batched |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 0.37156 | 0.37152 | 0.35604 | 0.35534 |
| 128 | 8 | 0.37532 | 0.11402 | 0.37008 | 0.13576 |
| 128 | 64 | 0.41644 | 0.10076 | 0.41766 | 0.11386 |
| 512 | 1 | 7.38896 | 7.46208 | 8.26032 | 8.30854 |
| 512 | 8 | 6.96216 | 6.11730 | 8.07440 | 7.00756 |
| 512 | 64 | 8.03378 | 6.18690 | 8.48400 | 6.69884 |

Median complete wall interval (ms):

| GEMM side | Width | Vulkan individual | Vulkan batched | D3D12 individual | D3D12 batched |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 0.45210 | 0.45055 | 0.45850 | 0.45735 |
| 128 | 8 | 0.44790 | 0.18295 | 0.46575 | 0.22005 |
| 128 | 64 | 0.48755 | 0.16925 | 0.51075 | 0.19290 |
| 512 | 1 | 7.69465 | 7.66475 | 8.50990 | 8.52400 |
| 512 | 8 | 7.22485 | 6.39440 | 8.28885 | 7.17710 |
| 512 | 64 | 8.22800 | 6.36155 | 8.70025 | 6.85605 |

Width one remains comparable on both APIs. For 128-cubed
width 64, the batched read dependencies improve GPU
throughput by 4.13x Vulkan and 3.67x D3D12, and
complete throughput by 2.88x and 2.65x respectively.
At 512-cubed width 64 the GPU gains are 1.30x and
1.27x. All actual intermediate-buffer dependencies
remain present; the lowering combines 64 resource
barriers into a single native call rather than placing
64 separate calls between independent consumers.
At 128-cubed, the wider batched frontier now wins
on both APIs. At 512-cubed the batched width eight
and 64 per-process GPU median ranges overlap.
Group width is not a fixed native binding-slot limit.
Do not infer a universal width optimum from this
fixture. The original unfavorable width-64 result
was strongly affected by individual barrier placement.

#### Split-attention frontier control

The `attention-frontier` foundation suite compares
eight independent single-query split-attention jobs
sharing resident query, key, value and interval data,
with distinct partial and final allocations. All use
4096 keys, 64 input channels and 64 output channels,
and full, causal and window masks. Sixteen dispatches
perform the same mathematical work under an interleaved
schedule, a grouped schedule with ordinary dependencies,
and the same grouped schedule with one prepared read
frontier. All schedules use the same validated
`attention_split_job` phase recorders, poisoned scratch
and destinations, and independent FP64 reference
verification and output guards. Validation and job
preparation are outside the timed interval. Existing
single-job attention retains its numerical contract.

#### Split-attention frontier qualification

The 2026-12-15 Release campaign passes all 27 stages,
324 measured and 324 matching warm-up process samples.
All 12 Vulkan processes use family 1, flags 14 and
64-bit timestamps. Recomputed medians and extrema
agree with the summaries. All outputs and guards
pass the independent numerical verification.

Median GPU interval (us) for eight split-attention jobs:

| Mask | Vulkan interleaved | Vulkan grouped | Vulkan batched | D3D12 interleaved | D3D12 grouped | D3D12 batched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 257.58 | 68.14 | 50.78 | 293.68 | 91.72 | 59.52 |
| Causal | 257.66 | 68.04 | 50.74 | 293.84 | 91.78 | 59.06 |
| Window | 66.24 | 21.82 | 14.62 | 72.60 | 20.80 | 15.42 |

Median complete wall interval (us):

| Mask | Vulkan interleaved | Vulkan grouped | Vulkan batched | D3D12 interleaved | D3D12 grouped | D3D12 batched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 362.05 | 121.30 | 98.55 | 412.80 | 156.70 | 120.95 |
| Causal | 358.95 | 120.70 | 99.20 | 411.05 | 156.65 | 121.90 |
| Window | 135.15 | 67.80 | 61.30 | 150.75 | 80.40 | 68.55 |

Full-mask GPU throughput improves 5.07x on Vulkan
and 4.93x on D3D12, with 3.67x and 3.41x complete
throughput gains. Grouping alone changes producer
and consumer ordering and pipeline binding. At identical
grouped dispatch order, preparing the complete read
frontier improves GPU throughput a further 1.34x and
1.54x respectively. All 16 dispatches, live numerical
storage and required dependencies are retained.
Select the frontier according to readiness, storage
and delivery requirements.

#### Readback publication frontier

The corrected GEMM preparation control retains a separate
readback consumer time. For 128 independent 128-cubed
GEMMs in one compute-prepared batch, Vulkan records
0.82140 ms and D3D12 0.48640 ms for that consumer;
512-cubed cases record 1.95735 and 1.57630 ms.

Vulkan readback allocations are exclusively GPU copy
destinations. Host access requires completion of all
conflicting uses. Record the required host-read
publication for each written readback allocation once
at the end of its submission, after all writes, in
one resource-barrier batch. Keep intervening GPU
dependencies and explicit host-visible publication
unchanged. The typed-view qualification overwrites
a poisoned readback through multiple range copies
in one recording and verifies the entire allocation
and guards.

#### Readback publication qualification

The 2026-12-15 Release preparation control passes all
27 stages, 432 measured and 432 matching warm-up process
samples. Both ordinary native qualification suites pass,
including typed-view guards, multiple writes to a single
readback allocation and split-attention qualification.
All 12 Vulkan benchmark processes use family 1, flags
14 and 64-bit timestamps. Recomputed medians and extrema
agree with the reported summaries.

Median readback consumer time (ms) for 128 independent
GEMMs after one completed compute-prepared batch:

| GEMM side | Vulkan previous | Vulkan batched publication | D3D12 previous | D3D12 repeat |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.82140 | 0.47280 | 0.48640 | 0.48470 |
| 512 | 1.95735 | 1.52975 | 1.57630 | 1.55655 |

The Vulkan readback consumer improves 1.74x and 1.28x,
respectively, at unchanged copy count and bytes. The small
case's per-process medians decrease from 0.79330–0.92370 ms
to 0.45230–0.48350 ms. The D3D12 control is comparable;
the Vulkan consumer now reaches parity. Resident wall
time of the small numerical batch is unchanged
(0.15490 to 0.15500 ms); it is distinct from readback
and host read costs. Resource-specific host publication
remains explicit at the final write boundary.

#### Submission timing decomposition

For 128 small compute-prepared GEMMs submitted one at
a time with admission depth four, the repeated Vulkan
submit phase measures 1.95775 ms and D3D12 0.53505 ms.
This phase includes the diagnostic preceding-submission
completion check as well as finishing and enqueueing
the command buffer. It is not an isolated native API
latency measurement. The prior runs show a similar
difference.

The sustained GEMM and preparation controls retain
`submit_ms` and report its component intervals:
`ready_probe_ms` measures the explicit drain-observation
checks, and `submit_call_ms` measures the remaining
finish-and-enqueue path, including instrumentation
boundary overhead. A single-submission case has no
drain check. The per-sample component intervals sum
to the submit phase, and complete resident wall time
retains recording and admission waits. Medians of
separate components need not sum exactly. Repeat the
full sustained GEMM schedule matrix after the native
synchronization corrections before changing submission
mechanisms. Physical measurement confirms the distinction.

#### Sustained delivery after synchronization correction

The repeated 2026-12-15 Release campaign passes all
27 stages, 936 measured and 936 matching warm-up process
samples. All 12 Vulkan processes use family 1, flags 14
and 64-bit timestamps. Recomputed process and aggregate
medians and extrema agree with the summaries. The timing
components sum to the submit interval in every sample.

Median resident wall time (ms), 128 independent GEMMs
with batch size/admission depth:

| GEMM side | Batch/depth | Vulkan initial | Vulkan corrected | D3D12 initial | D3D12 repeat |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | 1/1 | 5.48105 | 4.99680 | 6.43390 | 6.37570 |
| 128 | 1/4 | 2.17900 | 2.09950 | 1.80580 | 1.69600 |
| 128 | 16/4 | 0.78845 | 0.18125 | 0.22430 | 0.22805 |
| 128 | 128/1 | 0.76850 | 0.15580 | 0.16960 | 0.16825 |
| 512 | 1/1 | 14.91765 | 14.08370 | 16.82590 | 16.85235 |
| 512 | 1/4 | 7.81555 | 7.97825 | 9.61245 | 10.18220 |
| 512 | 16/4 | 6.81260 | 6.09720 | 6.61820 | 6.65770 |
| 512 | 128/1 | 6.88460 | 5.96095 | 6.41775 | 6.47505 |

The fully batched small Vulkan population improves
4.93x against the initial campaign, with repeat per-process
medians of 0.15110–0.15650 ms. Relative to synchronous single-job
delivery, full batching gives 32.07x/37.89x throughput on
Vulkan/D3D12 for small GEMMs and 2.36x/2.60x for larger
ones. With 16 jobs per submission and depth four, first
retirement occurs at 0.06700/0.06390 ms rather than
0.15575/0.16825 ms for full batching. The available
latency/throughput tradeoff does not require peak clocks.

Median submit components (ms), small GEMM population:

| Batch/depth | Vulkan completion probe | Vulkan finish/enqueue | D3D12 completion probe | D3D12 finish/enqueue |
| --- | ---: | ---: | ---: | ---: |
| 1/4 | 0.00320 | 1.96420 | 0.01630 | 0.45015 |
| 16/4 | 0.00010 | 0.12440 | 0.00130 | 0.02985 |
| 128/1 | 0 | 0.01590 | 0 | 0.00480 |

Across the measured matrix, the ratio of median completion
probe time to median submit time is at most 0.54% Vulkan
and 4.21% D3D12. The small-job Vulkan finish-and-enqueue
cost is approximately 15.3 us per submission at depth four,
versus 3.5 us on D3D12. These interval measurements include
native recording finalization and enqueueing; they do not
isolate individual driver calls. Both APIs record a median
zero observed drains at depth four for the small single-job
schedule. This is an observation at submission boundaries,
not a physical occupancy measurement.

The corrected full-batch small case reaches parity in
resident wall and readback consumer intervals. Retain
bounded asynchronous delivery for latency and admission,
and amortize native submission when dependencies and
consumer readiness permit. No further polling optimization
is indicated by this campaign. The numerical schedule
and synchronization audit remains separate.

#### Independent graph-head frontier

The 2026-12-15 Release `graph-heads` campaign passes
all 27 stages, 648 measured and 648 matching warm-up
process samples. All 12 Vulkan processes use family 1,
flags 14 and 64-bit timestamps. Recomputed medians and
extrema agree with the summaries.

The common affine normalization, direction contraction
and column-mean reduction use five dispatches and unchanged
live storage and numerical work. The matched schedules retain
the original interleaved order, advance both initial head
consumers before their final consumers, and coalesce the
grouped schedule's two intermediate read dependencies.
Every result passes the independent FP64 reference.

GPU interval / complete wall interval (us):

| Rows x width | Vulkan interleaved | Vulkan grouped | Vulkan coalesced | D3D12 interleaved | D3D12 grouped | D3D12 coalesced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 x 32 | 5.82 / 45.05 | 5.72 / 43.90 | 5.08 / 42.30 | 5.62 / 55.35 | 5.98 / 54.40 | 4.96 / 53.40 |
| 17 x 96 | 8.56 / 47.50 | 8.50 / 46.75 | 7.72 / 46.40 | 9.14 / 67.60 | 8.54 / 66.60 | 7.88 / 66.95 |
| 257 x 32 | 6.84 / 44.20 | 6.76 / 43.45 | 6.12 / 41.50 | 6.82 / 55.65 | 7.30 / 55.40 | 5.84 / 54.15 |
| 257 x 96 | 9.22 / 49.60 | 9.26 / 50.30 | 8.96 / 45.05 | 9.98 / 71.15 | 9.88 / 73.80 | 8.68 / 65.50 |
| 4096 x 32 | 18.92 / 83.55 | 18.56 / 66.45 | 17.34 / 63.55 | 65.40 / 176.15 | 18.30 / 82.45 | 17.16 / 79.90 |
| 4096 x 96 | 40.54 / 135.30 | 38.64 / 90.15 | 37.72 / 86.35 | 37.04 / 155.00 | 33.94 / 102.70 | 32.46 / 93.20 |

At unchanged grouped dispatch order the coalesced frontier
improves median GPU throughput in every case (1.024–1.126x
Vulkan and 1.046–1.250x D3D12). Complete wall medians
improve in eleven of twelve grouped comparisons. The
257 x 96 Vulkan ranges overlap; small differences are not
conclusive in isolation.

The 4096-row interleaved controls contain distinct fast and
slow process/sample populations. For D3D12 at width 32,
the interleaved GPU process medians span 18.24–84.60 us;
the grouped and coalesced ranges are 18.24–18.36 and
17.12–17.20 us. At width 96, the corresponding Vulkan
ranges are 39.08–148.20, 38.08–39.32 and 37.08–38.00 us.
The original control is consistently recorded first for
each shape. The slow population and wall interval
improvements cannot be attributed exclusively to frontier
placement. The matched grouped/coalesced comparison
supports retaining the new graph-head recording order;
complete optimizer physical qualification remains separate.

#### Copy-source frontier control

Independent device outputs produced in one recording
can be consumed by a population of native copies.
Preparing their copy-read visibility in a single
frontier expresses the same source dependencies before
the first consumer. Destinations retain their native
write dependencies and readback publication; later
writes to a prepared source still require ordering.

The `copy-frontier` control records 8 or 64 independent
fills followed by the same number of native copies
to readback, at 4096 or 262144 FP32 elements per
output. Compare ordinary per-copy source transitions
against a prepared source frontier at identical dispatch
and copy ordering, storage and byte count. Poison the
initial output population, vary exact per-sample results
and verify every host result. Alternate matched case
order across samples; source preparation is inside the
timed submission. The existing asynchronous qualification
exercises the frontier followed by an overwrite of a
copied source. The complete optimizer uses a frontier
for its three readback consumers. Physical qualification
and performance measurement are outstanding.

#### Copy-source frontier qualification

The 2026-12-16 Release `copy-frontier` campaign passes
all 27 stages, 288 measured and 288 matching warm-up
process samples. All 12 Vulkan processes use family 1,
flags 14 and 64-bit timestamps. Recomputed medians and
extrema agree with the summaries; all copied results
pass exact verification.

GPU interval / complete submission wall interval (us):

| Elements per result | Results | Vulkan individual | Vulkan coalesced | D3D12 individual | D3D12 coalesced |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 8 | 20.12 / 69.55 | 19.62 / 67.40 | 17.40 / 86.60 | 16.92 / 80.75 |
| 4096 | 64 | 175.70 / 260.45 | 175.98 / 258.75 | 165.32 / 277.55 | 164.86 / 271.70 |
| 262144 | 8 | 35.68 / 130.95 | 31.98 / 127.05 | 81.86 / 189.50 | 82.64 / 193.15 |
| 262144 | 64 | 956.60 / 1131.20 | 870.92 / 1042.75 | 953.74 / 1142.80 | 874.12 / 1059.40 |

For the 64 MiB result population, GPU throughput improves
1.098x Vulkan and 1.091x D3D12; wall throughput improves
1.085x and 1.079x respectively. All six paired process
medians improve in both domains on both APIs. GPU
process-median ranges are 945.68–959.28 / 867.12–877.04 us
on Vulkan and 949.00–959.40 / 865.72–875.76 us on D3D12.
The smaller 64-result case has nearly unchanged GPU time.
The 8 MiB case contains distinct slow and fast timing
populations on both APIs, with overlapping process ranges;
its medians do not establish a reliable ordering preference.

Retain explicit copy-source dependency preparation for
ready output populations. The result supports coalescing
source dependencies, not requiring an extra preparation
call before every copy. CPU result consumption is outside
the timed interval. Same-recording numerical work, copies,
destinations and publication remain intact. The installed
consumer exercises a full and a ranged readback from one
prepared source, together with an independent reduction
result. The asynchronous copy/overwrite qualification
remains a separate physical gate.

### Numerical schedule audit

Review of the resident numerical recording paths and
qualified schedule comparisons distinguishes genuine
producer dependencies from avoidable scheduling constraints.

| Domain | Retention basis and dependency structure |
| --- | --- |
| Dense contraction and factorization | Retain split transpose contraction for narrow output populations, direct and blocked GEMM, and measured triangular/Cholesky panel widths. Panel/update and factor/solve chains carry real data dependencies; reuse retained factorizations rather than repeat them. |
| Sparse and irregular | Preserve explicit scalar, fixed-width, adaptive, sliced and packed schedules: row distribution and reuse determine costs. CSR topology preparation separates sorted-key offsets from permutation-derived column indices; coalesce these independent consumers. |
| Scan, reduction and ordering | Keep hierarchical partial/merge, scan upsweep/downsweep and radix rank/prefix/scatter phases. The dependency edges are real; cross-workgroup serial/cooperative completion is not an adequate replacement for measured hierarchical reduction. Packed segmented schedules retain extent-dependent advantages. |
| Fourier and spectral | Retain local, staged and tiled transforms according to extent, population and layout. The seven-pass Bluestein path was retired only after the faster of the two fused tiled/independent paths beat it across the measured matrix. Axis transforms and spectral multiplication carry real dependencies; layout selection and materialization remain explicit. |
| Iterative and structured | Retain ordinary and qualified completion schedules for CG/PCG; full completion wins the measured budgets, while terminal indirect commands remain a distinct delivery cost. Prefer the measured parallel destination-owned periodic traversal over scalar traversal where applicable. |
| Nonlinear composition | Retain measured fused vector/Burgers materialization reductions and explicit split attention; apply shared dependency frontiers to graph heads without changing arithmetic. |

Relevant comparisons are retained above, including the
corrected default-queue repeat. The audit does not establish
universally optimal kernel or resource schedules. Independent
populations of larger numerical programs remain a lowering
and qualification problem rather than a reason to introduce
unmeasured native scheduling machinery.

#### CSR topology frontier control

CSR transpose copies source column keys and initializes a
stable permutation before sorting. The offsets producer reads
sorted keys; transposed column construction reads the
permutation and original row offsets. Neither requires the
other's output. Prepare these read dependencies together
before either final producer, without changing sort order,
topology storage or numerical-value refresh.

The `csr-topology-frontier` control compares the same
key copy, iota, network or radix sort, offsets and transposed
column dispatches with ordinary and coalesced read dependencies.
The three shapes cover 255, 4097 and 65537 entries, with
empty rows and duplicate keys. Compare exact offsets, indices
and stable permutation to independent host references. Alternate
matched case order across samples. Timed intervals include
topology generation; consumer readback/validation is separate.
The 2026-12-16 Release campaign passes all 27 stages,
216 measured and 216 matching warm-up samples. All 12
Vulkan processes use queue family 1, flags 14 and 64-bit
timestamps. Recomputed process and campaign statistics agree
with the recorded summaries.

GPU interval / complete submission wall interval (us):

| Rows x columns | Entries | Vulkan ordinary | Vulkan coalesced | D3D12 ordinary | D3D12 coalesced |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 x 33 | 255 | 9.26 / 46.95 | 8.28 / 46.25 | 10.16 / 66.40 | 9.24 / 66.60 |
| 97 x 257 | 4097 | 23.86 / 78.90 | 22.64 / 71.60 | 23.46 / 87.95 | 21.96 / 86.65 |
| 513 x 1025 | 65537 | 35.26 / 87.50 | 33.44 / 86.25 | 32.68 / 97.85 | 31.00 / 96.95 |

GPU throughput improves 1.118x, 1.054x and 1.054x on Vulkan
and 1.100x, 1.068x and 1.054x on D3D12. Every paired GPU
process median improves (36/36); the ordinary and coalesced
GPU process-median ranges are disjoint in every comparison.
Wall throughput improves 1.015x, 1.102x and 1.014x on Vulkan
and 0.997x, 1.015x and 1.009x on D3D12. Submission overhead
limits the complete latency gain, especially for small
topologies.

Retain the coalesced topology frontier. Native topology/value,
complete model, asynchronous and installed core, Vulkan and
D3D12 consumer qualification subsequently pass.

### Reusable branched execution plan control

The `execution-plan` experiment records two successive pairs
of independent dense contractions, each followed by an
elementwise sum. The result feeds the next invocation.
Use exact dyadic weights implementing a pairwise Hadamard
transform, its inverse and a cyclic column permutation;
independently verify every final element against the
original resident input with the known repeated permutation.

Compare four variants with the same six dispatches per
invocation, identical dependency frontiers and dedicated
persistent input, output and weights:

| Variant | Recording | Logical scratch |
| ---: | --- | ---: |
| 0 | Direct typed operations | Five matrix slots |
| 1 | Direct typed operations | Three matrix slots |
| 2 | Prebound dispatch packets | Five matrix slots |
| 3 | Prebound dispatch packets | Three matrix slots |

The first two contraction results expire at the first
sum. The second pair can overwrite those slots after
that last consumer; it still requires genuine GPU
read-to-write dependencies. Peak logical scratch
liveness is three matrices in either storage plan.
The compact plan reduces provisioned scratch by 40%;
this is logical buffer capacity, not native heap size.
Prebinding resolves the fixed matrices, dispatch grids,
parameter words and resource ranges once for the initial
and feedback invocations. It does not reuse a native
command buffer, omit native validation or bypass resource
state tracking.

Measure 17x48, 257x96 and 1024x256 input matrices for
1, 8 and 32 successive invocations within one submission.
Report grouped scratch allocation, binding preparation,
GPU time, host recording, submission/wait, total execution
wall time and separate final readback/consumption.
Resident input and coefficient allocation/upload are common
to all variants and outside these intervals. Warm each
prepared program with a distinct input before recording
the timed recurrence. Rotate matched variant order across
samples. Physical results are outstanding.
