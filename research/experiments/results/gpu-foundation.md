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

## Performance follow-on

1. Split long column reductions into independently scheduled tiles, retaining an explicit workspace and reduction contract. Measure the crossover against the existing direct path.
2. Reduce dependent solver commands, especially terminal slots and narrow-RHS triangular panels. Measure initialization, active iterations and terminal overhead separately. Preserve breakdown, residual and correctly rounded recurrence coefficient requirements.
3. Improve GEMM microtiles, load scheduling and shared/register reuse. Evaluate native subgroup operations and matrix instructions under the same arithmetic contract; no implicit precision downgrade.
4. Improve radix ranking/scatter and CSR execution on irregular row distributions. Compare sparse schedules and storage costs at equal workloads.
5. Measure batched execution, native allocation and recording overhead, including independent installed consumers and additional devices where available.

These are performance-development objectives, not conditions for completion of the initial numerical foundation. Resolve correctness, public contract and packaging defects before release; do not require exhaustive performance optimization or an arbitrary throughput threshold.
