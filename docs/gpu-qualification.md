# GPU qualification

## FP32 tiled contraction — 2026-12-13

Physical device: AMD Radeon 8060S integrated GPU (PCI 1002:1586), driver 26.11.2 (LLPC), Vulkan device API 1.4.359.

| Tool | Version |
| --- | --- |
| MSVC x64 | 19.51.36263 |
| Windows SDK | 10.0.28000.0 |
| CMake | 4.5.1 |
| Vulkan SDK | 1.4.363.1 |
| Slang | 2026.17-25-gc7954ebd1 |
| SPIR-V Tools | 2026.4 |
| DXC | 1.9 (1.8.2505.32) |

Release builds of both qualification executables and the shader targets succeeded. The host numerical test passed; SPIR-V validation for Vulkan 1.4 passed. Both native executables selected the physical Radeon adapter.

| M | K | N | D3D12 maximum absolute error | Vulkan maximum absolute error |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 0 | 0 |
| 17 | 19 | 33 | 0 | 0 |
| 33 | 96 | 17 | 0 | 0 |
| 37 | 384 | 96 | 8.04475e-6 | 8.04475e-6 |
| 29 | 96 | 384 | 2.97184e-6 | 2.97184e-6 |
| 23 | 9 | 96 | 4.28695e-7 | 4.28695e-7 |

All six cases passed on each API against the independent host reference. Matching reported maxima do not establish elementwise bitwise equality.

The subsequent persistent-resource qualification repeated all six cases and passed three dependent-contraction submissions with changing inputs and retained device-local weights on both APIs. No intermediate host readback was performed.

## Mixed compute pipelines

Both native backends passed all original contraction cases, all three persistent dependent-contraction submissions and five contraction-plus-row-normalization cases. Layer normalization uses population variance and epsilon 1e-5.

| Rows × columns | D3D12 maximum absolute error | Vulkan maximum absolute error |
| --- | ---: | ---: |
| 17 × 1 | 0 | 0 |
| 17 × 33 | 2.26381e-7 | 2.26381e-7 |
| 17 × 96 | 2.52447e-7 | 2.52447e-7 |
| 17 × 257 | 2.54680e-7 | 2.54680e-7 |
| 17 × 384 | 2.28681e-7 | 2.28681e-7 |

The host numerical test and SPIR-V validation of the normalization shader also passed.

## Graph and optimizer operators

All prior cases, the host numerical test and SPIR-V validation passed on both native backends. The additional activation, affine normalization, CSR aggregation and optimizer cases passed.

| Workload | D3D12 maximum absolute error | Vulkan maximum absolute error |
| --- | ---: | ---: |
| Bias + SiLU | 5.64226e-7 | 5.64226e-7 |
| Bias + GELU | 2.10810e-7 | 2.11508e-7 |
| Bias + tanh | 9.62349e-8 | 9.88726e-8 |
| Affine normalization + CSR mean | 1.29562e-6 | 1.29562e-6 |
| Expanded graph block GELU | 2.00668e-7 | 2.00668e-7 |
| Residual graph block | 1.65341e-7 | 1.65341e-7 |
| History features (six cases, worst) | 5.56536e-7 | 9.07705e-7 |

Bias identity was exact. Masked RMS and raw gradient checks passed for all six cases, including zero gradients, all-pinned and single-free-row inputs, and magnitudes of order 1e20 and 1e-20. Column pooling, step-scale control and direction scaling passed their reference checks.

## Complete resident graph optimizer

Three consecutive inferences with 257 vertices, width 96 and deterministic parameters passed on both physical APIs. The raw gradient was exact; log scale and displacement satisfied independent reference bounds. Parameters, topology and workspace remained resident.

| Step | D3D12 maximum scale-normalized proposal error | Vulkan maximum scale-normalized proposal error |
| ---: | ---: | ---: |
| 1 | 1.03626e-6 | 1.43984e-6 |
| 2 | 8.50242e-7 | 1.04635e-6 |
| 3 | 1.18069e-6 | 1.61030e-6 |

## Pretrained graph optimizer

A trained width-96 single-block FP32 checkpoint exported on CPU passed three successive inferences over 257 vertices on both physical APIs. The raw masked gradient matched exactly.

| Step | D3D12 maximum scale-normalized proposal error | Vulkan maximum scale-normalized proposal error | Maximum log scale error (both APIs) |
| ---: | ---: | ---: | ---: |
| 1 | 2.40772e-6 | 3.89623e-6 | 0 |
| 2 | 5.14808e-6 | 4.03163e-6 | 1.90735e-6 |
| 3 | 7.00877e-6 | 4.05859e-6 | 1.90735e-6 |

The qualification limits are 2e-4 for scale-normalized proposal error and 1e-4 for absolute log scale error. This establishes model inference equivalence within those bounds, not physical solver equivalence.

## Resident inference latency

Baseline: 29 dispatches, width 96, 257 rows, pretrained parameters, fixed final-step input and history. Three warmups and 21 measured submissions; all qualification cases and final replay passed.

| API | GPU minimum / median / maximum (ms) | Host record + submit + wait minimum / median / maximum (ms) |
| --- | --- | --- |
| D3D12 | 0.0944 / 0.09576 / 0.09784 | 0.183 / 0.1903 / 0.2541 |
| Vulkan | 0.08552 / 0.08672 / 0.08824 | 0.1524 / 0.154 / 0.1899 |

Fused contraction epilogues reduce the sequence to 20 dispatches. Both APIs passed the complete numerical qualification and replay with unchanged reported errors.

| API | GPU minimum / median / maximum (ms) | Host record + submit + wait minimum / median / maximum (ms) |
| --- | --- | --- |
| D3D12 | 0.08868 / 0.09028 / 0.12928 | 0.1695 / 0.1728 / 0.3493 |
| Vulkan | 0.07792 / 0.0794 / 0.08124 | 0.1415 / 0.1446 / 0.1788 |

Specialized narrow and single-row contractions retain 20 dispatches. All four additional shape cases and all pretrained trajectories passed. Scaling results with the same width and sampling procedure:

| Vertices | API | GPU minimum / median / maximum (ms) | Host minimum / median / maximum (ms) | Worst proposal error over three steps |
| ---: | --- | --- | --- | ---: |
| 257 | D3D12 | 0.08668 / 0.08816 / 0.09008 | 0.1646 / 0.1697 / 0.2191 | 5.06658e-6 |
| 257 | Vulkan | 0.07608 / 0.07744 / 0.07932 | 0.1409 / 0.1424 / 0.1767 | 4.05859e-6 |
| 1025 | D3D12 | 0.15748 / 0.16084 / 0.1646 | 0.2338 / 0.2434 / 0.2863 | 6.37545e-6 |
| 1025 | Vulkan | 0.14292 / 0.14504 / 0.14856 | 0.2058 / 0.2101 / 0.282 | 7.08384e-6 |
| 4097 | D3D12 | 0.433 / 0.43448 / 0.4362 | 0.514 / 0.5337 / 0.549 | 6.88795e-6 |
| 4097 | Vulkan | 0.3894 / 0.39248 / 0.39608 | 0.4553 / 0.4621 / 0.4972 | 1.0414e-5 |
| 16385 | D3D12 | 1.5648 / 1.57452 / 1.61232 | 1.7214 / 1.7725 / 1.8776 | 1.23597e-5 |
| 16385 | Vulkan | 1.41876 / 1.44988 / 1.49196 | 1.5719 / 1.6213 / 1.7228 | 1.53035e-5 |

All raw gradients matched exactly and all log-scale comparisons passed.

Register blocking (32-by-32 output tile) passed all four workload sizes with unchanged reported numerical errors.

| Vertices | D3D12 GPU median (ms) | Vulkan GPU median (ms) | D3D12 host median (ms) | Vulkan host median (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 257 | 0.089 | 0.08728 | 0.17 | 0.1509 |
| 1025 | 0.12524 | 0.15276 | 0.2069 | 0.2179 |
| 4097 | 0.34436 | 0.4648 | 0.4291 | 0.5319 |
| 16385 | 1.03128 | 1.56228 | 1.1732 | 1.7008 |

The 32-by-32 tile improves D3D12 at larger sizes and regresses Vulkan at all tested sizes. At that stage the backend builds used 32-by-32 and 16-by-16 output tiles respectively. The current layout-aware register-blocked implementation uses 32-by-32 output tiles on both APIs.

The interval excludes input upload, output readback, pipeline creation and CPU reference evaluation. The host interval includes GPU execution and completion. These are single-graph latency measurements.

## Native arithmetic capabilities

The physical adapter exposes FP64, INT64, native 16-bit arithmetic and wave operations with widths 32–64 through D3D12. UMA is non-cache-coherent. The active runtime rejects the SM 6.10 query; subsequent queries establish SM 6.8 support. LinAlg operation availability is not established. Vulkan exposes FP64, INT64, FP16, INT8, 16-bit storage, subgroup arithmetic, default subgroup size 64 and size control from 32 to 64. The KHR cooperative matrix feature is available for compute, with eleven subgroup configurations of shape 16-by-16-by-16: FP16 inputs with FP32 accumulation (non-saturating), FP16 accumulation (both saturation modes), and all four INT8/UINT8 signedness combinations with INT32 accumulation (both saturation modes). BF16 shader types and dot products are advertised; BF16 cooperative matrices are not. This is capability evidence, not execution qualification.

## Cooperative matrix experiment

The scalar FP32 control passed all exact fixtures. Both independently compiled cooperative FP16/FP32 shaders passed zero products but failed the other exact cases, with matching reported mismatch counts and maximum absolute errors. All output values were finite.

| Fixture (M, K, N) | Exact mismatches (each cooperative shader) | Maximum absolute error |
| --- | ---: | ---: |
| Zero (16, 16, 16) | 0/256 | 0 |
| Left identity (16, 16, 16) | 64/256 | 1.19209e-7 |
| Right identity (16, 16, 16) | 82/256 | 2.38419e-7 |
| General (16, 16, 16) | 89/256 | 1.43051e-6 |
| General (16, 32, 16) | 95/256 | 1.96695e-6 |
| General (32, 32, 48) | 931/1536 | 1.90735e-6 |
| General (64, 128, 96) | 1541/6144 | 5.96046e-6 |

All operands and exact sums in these fixtures are representable. The advertised FP32 accumulator type does not establish internal rounding precision. Exact cooperative FP16/FP32 contraction is not qualified. A separate bounded-error experiment tests the conventional FP32 componentwise envelope gamma(2K) * sum(abs(Aik * Bkj)), where gamma(n) = n*u/(1-n*u), u = 2^-24. This is a comparison criterion, not a guaranteed error bound for cooperative matrix arithmetic. The scalar control remains exact, and exact mismatches remain visible in bounded mode. Both cooperative implementations passed all bounded fixtures on the physical adapter. The largest fraction of the envelope was 0.0624999 (right identity). Timing uses three warmups and 21 samples with resident operands; conversion and upload are excluded.

| M, K, N | Scalar FP32 median (ms) | Slang cooperative median (ms) | GLSL cooperative median (ms) | Maximum absolute error | Maximum bound fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64, 128, 96 | 0.0038 | 0.00272 | 0.00272 | 5.96046e-6 | 0.00253649 |
| 1024, 96, 384 | 0.02724 | 0.0068 | 0.0068 | 3.09944e-6 | 0.00230004 |
| 4096, 384, 96 | 0.1024 | 0.02396 | 0.02384 | 1.71661e-5 | 0.000812091 |

These results establish bounded execution for the tested inputs, not a general FP32-accuracy guarantee for arbitrary FP16 operands. Exact floating-point execution remains unqualified.

## Integer matrix experiment

Signed INT8 operands and non-saturating INT32 accumulation are requested independently of FP16 features. Scalar tiled integer arithmetic and cooperative matrix arithmetic consume identical packed INT8 buffers. The exact INT64 host reference checks every INT32 output. Complete 16-element tiles and K <= 131071 ensure every partial sum fits signed INT32 for any signed INT8 operands. The near-limit fixtures use K = 131056, with maximal positive products, maximal negative products and cancellation. Timing requires exact outputs before and after replay. The scalar and cooperative integer implementations passed every exact fixture on the physical adapter, including K = 131056 positive, negative and cancellation products.

| M, K, N | Scalar INT8/INT32 median (ms) | Cooperative INT8/INT32 median (ms) |
| --- | ---: | ---: |
| 64, 128, 96 | 0.004 | 0.0026 |
| 1024, 96, 384 | 0.03144 | 0.00584 |
| 4096, 384, 96 | 0.11444 | 0.02116 |

## Matrix register blocking

The 16-by-16 cooperative kernel loads one A and one B fragment per matrix instruction and launches one subgroup per workgroup. A separate blocked variant uses four 32-lane subgroups per workgroup, each retaining a 2-by-2 array of accumulator tiles. The workgroup covers 64-by-64 outputs, with complete 32-by-32 subgroup tiles at partial workgroup boundaries. Each subgroup loads two A and two B fragments for four matrix instructions, halving logical operand loads per matrix instruction. Identical exact integer and bounded floating-point contracts apply; both variants are measured on the same operands. Both blocked variants passed on the physical adapter, with matching floating-point error summaries and exact integer outputs, including near-limit accumulation.

| M, K, N | FP16 original / blocked median (ms) | INT8 original / blocked median (ms) |
| --- | ---: | ---: |
| 64, 128, 96 | 0.00276 / 0.00372 | 0.00260 / 0.00364 |
| 1024, 96, 384 | 0.00676 / 0.00532 | 0.00572 / 0.00536 |
| 4096, 384, 96 | 0.02404 / 0.01440 | 0.02088 / 0.01480 |

These measurements establish a baseline for future optimization, not a hardware performance ceiling.

## Resident representation conversion

The packed FP16 experiment composes FP32-to-FP16 packing with explicit zero padding, a cooperative contraction, and FP32 cropping in one native batch. Exact packed encodings are compared with the numerical core, including normal halfway cases and zero padding. The bounded contraction is compared with the independently rounded operands; input-conversion error is reported separately against the original FP32 inputs. No intermediate host transfer is required for execution. The four resident cases passed on the physical Vulkan adapter with exact packed encodings and zero padding.

| M, K, N | Maximum contraction error | Maximum input-conversion error |
| --- | ---: | ---: |
| 1, 1, 1 | 0 | 0.00193906 |
| 17, 19, 33 | 4.76837e-7 | 0.00674319 |
| 65, 31, 97 | 3.33786e-6 | 0.0108802 |
| 257, 96, 384 | 1.19209e-5 | 0.0123143 |

The full-range conversion implementation uses integer encoding operations with round-to-nearest-even, gradual underflow, signed zeros, infinities and canonical quiet NaNs. Both GPU targets qualify FP16 and BF16 independently of native narrow arithmetic support. Qualification expands every 16-bit encoding and tests narrowing at representable values, finite rounding boundaries and adjacent FP32 encodings, with explicit padding. Conversion returns encodings rather than exception flags. Both physical APIs passed all 65536 expansion encodings for each format, 256229 FP32 narrowing inputs for FP16 and 261626 for BF16, including dependent padded packing and unpacking. The four resident Vulkan contraction cases retained the reported errors after the conversion implementation changed.

## Parallel primitives

The shared scan and compaction qualification covers 1, 255, 256, 257, 65536, 65537 and 1000003 elements. Independent host prefix sums check modulo-2^32 addition and the final total. Stable compaction checks every selected payload and the untouched output tail for empty, full and irregular predicates, reusing scratch across submissions. Cases cross both hierarchy boundaries. Both physical APIs passed all seven sizes and all three selection patterns.

The integer reduction and histogram qualification checks 1, 257, 4097, 65537 and 1000003 elements. Global sums use modulo-2^32 arithmetic; offset-defined segments include empty, short, uneven and long ranges. Histograms use 1, 17 and 256 bins with concentrated, distributed and wholly out-of-range keys. Counts feed an exclusive scan in the same batch; every count, prefix and final total is checked against the host reference across repeated submissions. Both physical APIs passed all five sizes, including repeated histogram-to-scan sequences.

The stable uint32 key/payload ordering qualification checks 1, 31, 255, 256, 257, 4097, 65537 and 1000003 elements against a host stable sort. Both algorithms are tested on small extents; radix is also tested across tile and scan hierarchy boundaries. Equal maximal keys, reversed keys, ordered duplicates and irregular full-width keys exercise stability, padding and payload association across repeated submissions. Both physical APIs passed every size and distribution.

Resident sparse construction and SpMV qualification composes ordinal generation, stable row sorting, offset construction, column/value gather and multiplication in one batch. Independent host stable sorting and direct COO accumulation verify the permutation, offsets, columns, coefficients and result for 1-by-1, 17-by-33, 257-by-97 and 1025-by-513 matrices. Fixtures exercise duplicate entries, empty rows, skewed row lengths, exact dyadic products and non-dyadic FP32 products compared with a componentwise dot-product error envelope. Both physical APIs passed all eight fixtures with identical reported errors.

| Rows, columns, entries | Maximum bounded SpMV error |
| --- | ---: |
| 1, 1, 1 | 6.54996e-9 |
| 17, 33, 255 | 1.8258e-7 |
| 257, 97, 4097 | 8.99637e-7 |
| 1025, 513, 65537 | 2.72096e-5 |

All dyadic products and sums were exact.

Segmented scan and run encoding qualification covers 1, 255, 256, 257, 65537 and 1000003 elements. Offset-defined segments include empty ranges and multi-tile ranges, with modulo-2^32 sums. Run encoding exercises one run, distinct keys and repeated nonconsecutive keys crossing tile boundaries. The run count, keys, offsets (including terminal offset) and untouched capacity tails are compared with sequential host results. Both physical APIs passed every size and pattern.

Device-generated dispatch qualification composes flag scan, compaction, argument generation and native indirect dispatch. It checks 1, 256, 257 and 65537 elements with full, empty and irregular selections in one batch per extent, reusing the same argument allocation. Readback checks all three argument fields, every launched lane (including partial group padding), and the untouched output tail. Both physical APIs passed every extent and selection pattern.

Dynamic reduce-by-key qualification stably sorts unsigned key/value pairs, encodes runs, generates a two-dimensional dispatch grid, and reduces each run modulo 2^32 in one batch. Independent host maps check unique keys, sums and counts at 1, 257, 65537 and 1000003 entries, with single-key, distinct-key and irregular distributions. The grid fields, untouched output capacity and zero-run reduction are also checked. Both physical APIs passed all twelve integer fixtures, including the million-distinct-key case.

FP32 sums, dot products and segmented sums are qualified against independent FP64 references at 1, 255, 256, 257, 65536, 65537 and 1000003 elements. Dyadic fixtures require exact results; positive and signed non-dyadic fixtures and cancellation fixtures use a componentwise absolute error bound based on the reduction path length. The bound includes the FP64 reference summation error. Dynamic FP32 reduce-by-key checks the same key distributions and capacities as the integer path, with exact singleton sums and bounded irregular and cancellation sums. Nonfinite results fail qualification. These fixtures do not qualify exceptional values, underflow, overflow, order independence or correctly rounded summation. Both physical APIs passed all 28 reduction and 12 FP32 reduce-by-key fixtures with identical reported errors. Maximum bound fractions were 0.15633 for global/segmented sums and dots, and 0.10788 for reduce-by-key.

Indexed spring qualification constructs incidence once on the device, then evaluates three poses per topology without rebuilding it. Per-edge energies and gradients are compared with independent FP64 analytic references; the smooth single-edge fixture additionally checks central differences. Total energy and vertex gradients account for local evaluation error and reduction depth. The fixtures include isolated vertices, repeated and self edges, zero stiffness, zero rest length, coincident endpoints and skewed incidence. Both physical APIs passed all twelve fixtures with identical reported errors.

| Vertices, edges | Maximum total energy error | Maximum gradient error |
| --- | ---: | ---: |
| 3, 1 | 8.71384e-11 | 1.8242e-9 |
| 17, 127 | 1.65305e-6 | 7.2571e-7 |
| 257, 4097 | 4.26829e-4 | 5.04239e-5 |
| 1025, 65537 | 8.36848e-2 | 1.02082e-2 |

These are maximum absolute errors across the three poses, not normalized error or performance measurements.

## Library integration

Both native qualification suites passed after migration to the shared kernel catalog. A separate D3D12-only build generated the 45 library shaders and linked the native static library with Vulkan, GPU qualification and host tests disabled. Installed-package consumers for core, D3D12 and Vulkan passed independent build and execution.

Contiguous view qualification performs partial uploads into a shared input allocation, GEMM into an offset output range, and a dependent reduction into another range of the input allocation. It checks every element of both allocations including untouched guard regions, repeats the batch, exercises an empty copy and rejects out-of-range subviews. Both physical APIs passed the composed view qualification and the complete preceding suites.

The optional `--host-visible <shader-directory> <adapter-index>` qualification explicitly requests host-visible device allocations. It exercises three host-write/device-GEMM-and-reduction/host-read cycles over the same storage with exact outputs and guard regions, then modifies a GPU result through a read/write mapping and copies through device-only storage into a host-visible subrange and checks the complete allocation. Numerical evaluation requires no staging copies. This is a correctness test, not a comparison of memory bandwidth. D3D12 passed both fixtures on the physical adapter. Vulkan rejected the original conjunction of device-local, host-visible, host-coherent and host-cached flags. The revised host-visible coherent allocation contract passed both Vulkan fixtures. The physical adapter exposes separate device-local coherent uncached and non-device-local coherent cached memory types; no exposed type combines all four original properties. Placement performance remains unmeasured.

The optional `--async <shader-directory> <adapter-index>` qualification creates three recording contexts and submits three dependent batches before waiting for the last. Four repetitions verify queue-local completion numbers, reuse of contexts, native timestamps, exact contractions and reductions, and cross-submission read/write dependencies. CPU preparation of independent upload storage occurs between submissions. Both physical APIs passed all twelve batches, and the full numerical and host-visible suites remained qualified.

The same asynchronous qualification now exercises a two-entry compound workspace pool through sixteen numerical batches. It checks bounded acquisition, stable reuse after the final dependent submission rather than the initial producer, earlier retirement reuse without waiting for a later retirement, and exact readback of all contractions and the final consumer's reduction. A returned unused workspace requires no submission. Both physical APIs passed all sixteen workspace batches.

The optional memory characterization compares explicit host placements at 1 and 32 MiB. It measures scoped CPU mapping and memcpy, native buffer copies, and a streaming uint32 XOR shader, using three warmups and seven samples per operation. Native GPU timestamps and host record/submit/wait time are reported separately. Repeated accesses characterize warm steady-state behavior rather than cold-cache or peak DRAM bandwidth. Rates count one payload, not aggregate read-plus-write traffic. The destination is seeded and every final output word is checked; validation, allocation and host publication are outside timed GPU batches. All five placements passed on the Radeon 8060S. At 32 MiB, measured CPU read rates were 38.60 GB/s (D3D12 write-back), 0.207 GB/s (write-combine), and 0.208, 0.046 and 37.94 GB/s for Vulkan memory types 1, 2 and 3 respectively. Same-placement GPU shader payload rates were 102.29, 102.21, 78.52, 117.29 and 79.50 GB/s. These are platform-specific warm measurements; small-buffer variability and actual DRAM traffic are not established. No universal placement ranking follows from them. The default Vulkan readback selection now prefers compatible host-cached memory; explicit placement remains unchanged. The physical Vulkan adapter selected cached readback memory type 3, and the full numerical qualification passed.

Strided matrix qualification composes copy, tiled transpose and direct row sums on offset, independently pitched allocations. Exact dyadic inputs, signed zero and poison padding test 1x1, 3x19, 33x17 and 7x513 shapes, including tile tails and multi-iteration reductions. Copy and transpose compare every word bitwise; row sums and destination guard regions are checked. Empty copy records no work. Both physical APIs passed all four layouts and the preceding numerical suites.

Grouped allocation qualification creates five nonoverlapping device buffers in one native allocation, moves the four used buffers out of the group, destroys the container and unused buffer, and composes GEMM and reduction across the remaining buffers. Exact output and preserved inputs are checked after submission completion. Both physical APIs passed the grouped allocation and preceding numerical suites.

FP32 vector qualification composes immediate and device-produced coefficient linear combinations, in-place and out-of-place, over offset views in one submission. Dot and sum outputs supply the resident coefficients; intermediate and final vectors, input preservation and guard regions are verified. Sizes 1, 255, 256, 257 and 65537 exercise exact dyadic and bounded ordinary FP32 arithmetic. Empty views record no work. Both physical APIs passed all five vector lengths and preceding numerical suites.

The initial resident FP32 conjugate-gradient qualification solves manufactured diagonally dominant SPD tridiagonal systems of 1, 17, 257 and 1025 rows with nonzero initial guesses. It records bounded batches without intermediate state readback, verifies recursive residual convergence against an independent FP64 true residual and known solution, and tests an initially solved system, negative and zero curvature, an exhausted iteration budget and terminal-state preservation. It also checks resident FP32 residual recomputation against the independent FP64 residual, including continued recurrence after recomputation and initially solved systems. Both native APIs passed all eight cases on the Radeon 8060S, with identical reported results and all preceding numerical suites passing.

| Rows | Iterations | Recursive residual squared | Recomputed FP32 residual squared | Independent FP64 residual squared | Maximum solution error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0 | 0 | 0 | 0 |
| 17 | 9 | 4.23710e-11 | 3.66876e-11 | 3.68231e-11 | 8.04663e-7 |
| 257 | 11 | 2.82924e-11 | 4.19215e-11 | 4.36863e-11 | 8.94070e-7 |
| 1025 | 11 | 2.51463e-11 | 7.27561e-11 | 7.56681e-11 | 8.34465e-7 |

These manufactured systems qualify the recurrence and diagnostic under ordinary FP32 arithmetic; they do not establish general convergence guarantees or performance.

Device-controlled CG scheduling passed exact full/zero indirect packet checks for initialization, curvature breakdown, convergence and reinitialization, including terminal suppression and residual recomputation. Guarded typed GEMM covers independent pitches and all four input orientations. Typed sum, dot and segmented reductions cover guarded subranges and empty domains. Both installed GPU consumers exercise these contracts through dependent numerical sequences.


## Foundation integration

The final ordinary GPU qualification passed on both APIs, including dense and CSR algebra, all four CSR row schedules, fused CG/PCG, independent residual checks, guarded direct solves and exact arithmetic. The host numerical test and independently installed core, D3D12 and Vulkan consumers passed. Each native backend passed 12 asynchronous batches with cross-submission dependencies and context reuse, 16 batches with two completion-aware workspaces, and both host-visible contraction/reduction cases with three access cycles and exact guards. See the [foundation performance baseline](../research/experiments/results/gpu-foundation.md) for validated resident timing results. The physical qualification covers the tested Radeon adapter and does not establish minimum-device compatibility.

## Complex arithmetic

Both native APIs passed resident complex elementwise arithmetic, hierarchical sums and products including Hermitian symmetry and real squared norms, pitched GEMM/GEMV with transpose and adjoint, split adjoint reduction and strided batches. Independent binary64 references, exact dyadic cases, cancellation, offset views, partial tiles, dependent contractions and guard regions qualify the tested domains. The split schedule retains explicit partial storage and does not transpose the input. The 54-configuration physical campaign passed on each API; see the [complex performance evidence](../research/experiments/results/gpu-foundation.md#complex-arithmetic-initial-physical-performance). The final split workspace and empty-domain contract, full ordinary native GPU suites, host numerical tests and independently installed core, D3D12 and Vulkan consumers passed. The qualification is specific to the measured adapter and does not establish accuracy outside the ordinary FP32 contract.

## Shader inspection

The initial 16-by-16 output-tile intermediate representations specify 16-by-16 workgroups, two 256-element FP32 shared-memory tiles (2048 bytes total), two workgroup barriers per outer tile iteration, and matching 16-byte dimension layouts. DXIL expands the inner loop into 16 multiply/add pairs with fast-math flags; SPIR-V retains an inner loop with an explicit unroll hint and separate floating-point multiply and add operations.

These observations concern intermediate representations, not final machine instructions. Final register allocation, occupancy and memory bandwidth remain unmeasured.

The `real-fourier` foundation suite compares resident complex and real
forward (variant 0, unnormalized) and inverse (variant 1, by length)
transforms of the same real signal. Each inverse consumes independently
prepared frequency data. Complex baselines already have complex input
storage; real conversion costs are not added. The `inner` field records
the first factor of staged smooth transforms or the convolution length.
Each sample verifies the entire logical output against an analytic fixture.

Preparation operations (`fft_prepare_*`) use the same timing fields:
record time includes host coefficient generation and writing upload memory,
GPU time covers copies and the convolution-spectrum FFT where applicable,
and wall time includes recording and completion. Allocation, pipeline
creation and readback checks are excluded. Smooth real and complex
transforms share full-circle coefficients. Bluestein preparation checks
coefficient uploads, selected independently calculated spectrum bins and
Parseval; the resulting spectrum is then used in the resident benchmark.

The `nd-fourier` foundation suite times complete resident axis
compositions, including explicit permutations, with independently
prepared inverse spectra. Its rows/cols/inner fields are z/y/x grid
extents (z=1 for 2D). Variant is `8*batches + 4*direction + schedule`.
Direction 0 is unnormalized forward, direction 1 length-normalized
inverse. Schedule bits 0 and 1 select a transpose before the y and z
axes respectively. Unset bits select direct strided column FFTs.
Each schedule consumes and produces its own physical spectrum order;
no canonicalization copies are included. All use the same analytic
fixture, pitched endpoints and guard checks as qualification. Each
3D schedule uses two compact complex work arrays; the permutations
add dispatches and traffic, not additional workspace allocations.

Prepared grid schedules in `gpu/fourier_grid.hpp` accept logical axes
from innermost to outermost, independently selected column or transpose
access, and reusable coefficients in logical axis order. The signal-side
contiguous axis uses a local mixed-radix or real plan. The outer axes use
local mixed-radix plans. The prepared spectrum order is fastest to
slowest; the inverse reverses the recorded pass sequence. Scaling applies
independently to each transformed axis. Singleton outer axes require no
FFT or permutation dispatch. Compact workspace is zero, one
or two arrays depending on the pass count. Rank has no fixed maximum;
the supported axis lengths, shader index range and native dispatch
extents bound executable grids. Qualification uses ranks 1, 2, 3, 4 and
6, including asymmetric and singleton dimensions, rather than a separate
implementation or exhaustive schedule matrix for every rank.

Periodic spectral Poisson solves `-laplacian(u) = f - mean(f)` on a
rectangular periodic domain, with `mean(u) = 0`. The continuous operator
uses squared angular wave numbers, not finite-difference eigenvalues.
Prepare `periodic_poisson_diagonal` from the grid plan and positive
finite periods in logical axis order. Nonzero reciprocal eigenvalues
must be finite normal FP32 values. The zero coefficient is exactly zero.
The diagonal occupies one FP32 value per retained frequency, shared
across batches and reusable across invocations. Apply it in place with
`apply_spectral_diagonal` between an unnormalized forward transform and
a length-normalized inverse. No intermediate readback, host reduction,
or canonical spectrum conversion is required. Qualification uses
anisotropic domains, mixed signed frequencies, Nyquist modes, a
constant-only source, and successive distinct sources with the same
prepared diagonal.

The `poisson` suite uses the same grid shapes, batch counts and
permutation choices as the real multidimensional Fourier campaign.
Variant is `4*batches + schedule`. Timing includes the forward FFT,
in-place diagonal multiplication and inverse FFT in one submission;
source upload, diagonal preparation, guard seeding and readback
verification are excluded. The independent manufactured solution uses
bounded wave numbers at larger extents to avoid a changing source
dynamic range dominating the FP32 error contract. Small qualification
cases retain Nyquist modes and repeated distinct sources.

Local FFTs require distinct input and output allocations. Staged
transforms can reuse input as output after the initial pass consumes
it. Workspace must not overwrite a read-only signal or live reusable
coefficients. Native exclusive-write binding checks enforce
individual dispatch conflicts; Bluestein composition also rejects
cross-pass conflicts between work and convolution spectrum, scratch
and chirp or input, and output and reusable coefficient storage.

## Indexed vector sums

Both physical APIs passed pitched FP32 vector sums with widths 1, 3, 17
and 96, direct and tiled incidence, repeated sources, empty destinations,
coefficient refresh, and guarded output and partial storage. All exact
dyadic fixtures were exact, including 65536 incidence tiles. The bounded
fixtures reported identical maxima across APIs:

| Entries | Destinations | Width | Direct maximum absolute error | Tiled maximum absolute error |
| ---: | ---: | ---: | ---: | ---: |
| 3073 | 7 | 3 | 4.15742e-6 | 6.84708e-6 |
| 4097 | 257 | 17 | 1.51098e-5 | 4.12017e-6 |
| 257 | 257 | 96 | 5.96046e-8 | 5.96046e-8 |
| 66560 | 65535 | 3 | 2.41399e-6 | 2.5332e-6 |

The largest observed fractions of the schedule-specific rounding bounds
were 0.203125 (direct) and 0.101562 (tiled). Neither schedule consistently
minimized absolute error. Matching reported maxima do not establish
elementwise bitwise equality. No performance comparison is established.

## Periodic pair traversal

The destination-owned minimum-image pair composition passed physical
qualification on both APIs. Zero-, one-, two- and four-particle fixtures
were exact. The clustered and dispersed cases reported:

| Particles | Distribution | API | Maximum force error | Maximum energy error | Maximum virial error | Net force norm |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 257 | Clustered | D3D12 | 5.09918e-5 | 4.52491e-5 | 1.43464e-5 | 4.36255e-4 |
| 257 | Clustered | Vulkan | 4.74006e-5 | 4.52491e-5 | 1.43464e-5 | 3.88127e-4 |
| 257 | Dispersed | D3D12 | 2.563e-6 | 1.48204e-6 | 6.16186e-7 | 2.41776e-5 |
| 257 | Dispersed | Vulkan | 2.563e-6 | 1.48204e-6 | 7.49307e-7 | 2.71697e-5 |
| 1025 | Clustered | D3D12 | 4.75138e-4 | 2.52196e-4 | 6.35014e-5 | 5.82771e-3 |
| 1025 | Clustered | Vulkan | 5.05656e-4 | 2.52196e-4 | 6.35014e-5 | 4.33571e-3 |
| 1025 | Dispersed | D3D12 | 7.29039e-6 | 3.69839e-6 | 1.55758e-6 | 1.86999e-4 |
| 1025 | Dispersed | Vulkan | 7.07433e-6 | 3.69839e-6 | 2.03442e-6 | 2.71376e-4 |

The net force is a global residual of independently rounded particle
accumulations. These measurements do not establish trajectory energy
conservation or comparative performance.

## Periodic half-pair topology and atomic publication

Both APIs passed exact half-pair topology, capacity rejection, output
guards and dependent atomic publication against the independent all-pairs
reference. The full-traversal results above were unchanged after sharing
the cutoff predicate and minimum-image arithmetic. Both schedules were
exact for the zero-, one-, two- and four-particle fixtures.

| Particles | Distribution | Unordered pairs | API | Atomic maximum force error | Atomic maximum energy error | Atomic maximum virial error | Atomic net force norm |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 257 | Clustered | 32640 | D3D12 | 6.74129e-5 | 7.32373e-5 | 1.81611e-5 | 4.81423e-4 |
| 257 | Clustered | 32640 | Vulkan | 6.62506e-5 | 7.32373e-5 | 1.74048e-5 | 3.75957e-4 |
| 257 | Dispersed | 3609 | D3D12 | 2.04146e-6 | 1.47493e-6 | 7.35803e-7 | 2.02591e-5 |
| 257 | Dispersed | 3609 | Vulkan | 2.04146e-6 | 1.60914e-6 | 5.47181e-7 | 1.21412e-5 |
| 1025 | Clustered | 523776 | D3D12 | 4.90397e-4 | 2.90343e-4 | 6.80172e-5 | 4.30739e-3 |
| 1025 | Clustered | 523776 | Vulkan | 5.81950e-4 | 2.67454e-4 | 6.99388e-5 | 3.33421e-3 |
| 1025 | Dispersed | 51912 | D3D12 | 5.90086e-6 | 3.83703e-6 | 1.51753e-6 | 1.09876e-4 |
| 1025 | Dispersed | 51912 | Vulkan | 5.39795e-6 | 4.18491e-6 | 1.99437e-6 | 1.25336e-4 |

At fixed particle count the larger fixture changes its pair population
by 10.09x. Allocated capacity is distinct from the resident logical
extent. Insufficient capacity leaves the endpoints and atomic destination
storage untouched while reporting the required count. The atomic schedule
uses integer compare-exchange and has unspecified addition order; these
are single observed qualification measurements, not reproducibility or
statistical comparisons. Its net force residual is lower in seven of the
eight larger matched cases, but its largest local force errors are higher
in clustered cases. Pair-level antisymmetry does not imply exact global
momentum conservation after independent rounding. No performance or
trajectory energy-drift comparison is established.

## Periodic incidence reduction

Both physical APIs passed exact endpoint incidence, guarded outputs,
capacity rejection and coefficient-only refresh without rebuilding
incidence. All three schedules were exact for the small fixtures.
Larger incidence-reduction measurements:

| Particles | Distribution | API | Maximum force error | Maximum energy error | Maximum virial error | Net force norm |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 257 | Clustered | D3D12 | 1.82688e-5 | 9.04251e-6 | 1.82493e-6 | 1.36825e-4 |
| 257 | Clustered | Vulkan | 1.22488e-5 | 9.14274e-6 | 1.98977e-6 | 7.16737e-5 |
| 257 | Dispersed | D3D12 | 1.04308e-6 | 6.14641e-7 | 2.84927e-7 | 7.22590e-6 |
| 257 | Dispersed | Vulkan | 1.08778e-6 | 6.20426e-7 | 2.75191e-7 | 5.86856e-6 |
| 1025 | Clustered | D3D12 | 2.51755e-5 | 1.12901e-5 | 5.28520e-6 | 4.50133e-4 |
| 1025 | Clustered | Vulkan | 2.51755e-5 | 1.12901e-5 | 5.28520e-6 | 5.10945e-4 |
| 1025 | Dispersed | D3D12 | 1.29640e-6 | 8.17931e-7 | 4.26313e-7 | 1.27221e-5 |
| 1025 | Dispersed | Vulkan | 1.31875e-6 | 6.15069e-7 | 5.27361e-7 | 1.67067e-5 |

The incidence schedule lowers all four observed error metrics relative
to full traversal and the contemporaneous atomic samples in all eight
larger cases. For the clustered 1025-particle fixture, maximum force
error falls by 18.9x/20.1x and net force norm by 12.9x/8.5x relative to
full traversal (D3D12/Vulkan). The reduction uses 32 lanes per component
and a tree rather than a single serial accumulation; the arithmetic
remains FP32. Coefficient refresh at half stiffness halves the reported
errors and residuals to printed precision. The within-row incidence
order is unspecified at construction, so these observations do not
establish deterministic results, a general accuracy ordering or
trajectory conservation. The observed atomic errors also vary between
qualification runs.

The periodic-pairs foundation benchmark compares full traversal, atomic
publication and incidence reduction. Rows is particle count, cols is
the ten output components, inner is allocated unordered pair capacity
n(n-1)/2, and variant is 2*distribution + rebuild (clustered=0,
dispersed=1). Retained execution uses previously built bins or pair
topology and incidence; rebuilt execution includes all required
resident topology preparation in the same timed submission. Atomic
initialization is inside both timed atomic schedules. Position upload,
native allocation, pipeline creation, guard seeding and independent
readback checks are outside the timed interval. Rebuilt cases reconstruct
the same supplied positions per sample; distinct distributions are
separate cases, not a trajectory. The benchmark checks every output
component and total momentum, energy and virial, output guards, and
resident pair count for half-pair schedules. Pair-parallel dispatch
currently covers capacity, not just realized pair count.

The periodic-full-schedules suite compares the scalar and 32-lane
destination-owned schedules using the same position populations,
timing boundaries and independent reference as periodic-pairs. Four
destinations share a workgroup; each lane walks a strided subset of
each adjacent cell's incidence. A fixed local reduction tree combines
the ten components. The topology and global storage contract is
unchanged; no pair population or incidence workspace is required.

## Parallel periodic traversal and resident integration

Both APIs passed the parallel traversal edge cases and 256-step
velocity-Verlet trajectories with unequal masses, eight boundary
crossings and interaction populations varying between zero and eight
pairs. Parallel traversal maximum absolute errors:

| Particles | Distribution | API | Force | Energy | Virial | Net force norm |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 257 | Clustered | D3D12 | 7.37607e-6 | 7.74179e-6 | 1.82493e-6 | 9.68076e-5 |
| 257 | Clustered | Vulkan | 7.88271e-6 | 7.74179e-6 | 2.15950e-6 | 1.26131e-4 |
| 257 | Dispersed | D3D12 | 1.17719e-6 | 6.59452e-7 | 3.11513e-7 | 6.92218e-6 |
| 257 | Dispersed | Vulkan | 1.17719e-6 | 6.59452e-7 | 3.11513e-7 | 2.64697e-6 |
| 1025 | Clustered | D3D12 | 1.87755e-5 | 9.79086e-6 | 2.46626e-6 | 1.01971e-3 |
| 1025 | Clustered | Vulkan | 1.87755e-5 | 9.79086e-6 | 2.46626e-6 | 1.11083e-3 |
| 1025 | Dispersed | D3D12 | 1.16974e-6 | 6.48663e-7 | 3.31085e-7 | 1.66043e-5 |
| 1025 | Dispersed | Vulkan | 1.16974e-6 | 6.48663e-7 | 4.26313e-7 | 1.81854e-5 |

The clustered 1025-particle force error improves 25.3x/26.9x
relative to scalar traversal, with no pair-proportional storage.
All four error metrics improve relative to scalar traversal in these
eight cases. Incidence reduction has a smaller net force residual
in the clustered 1025-particle contemporaneous samples; no general
accuracy ordering follows.

Trajectory maxima at 16-step checkpoints (both traversal schedules
have the same printed maxima within each API):

| Metric | D3D12 | Vulkan |
| --- | ---: | ---: |
| Cartesian position error | 2.27627e-5 | 2.27627e-5 |
| Velocity error | 1.42108e-5 | 1.41512e-5 |
| Force error | 2.34243e-5 | 2.33752e-5 |
| Absolute energy drift | 4.84271e-5 | 4.84069e-5 |
| Independent FP64 energy drift | 4.35425e-5 | 4.35425e-5 |
| Momentum drift norm | 8.64277e-6 | 8.70232e-6 |

The reference uses the same time step, a separate FP64 all-pairs
force evaluation and independent integration. The maximum reference
energy drift includes finite-step integration error. Equal printed
maxima do not establish bitwise equality. This small, sparse trajectory
does not characterize dense or long-horizon conservation.

## Weighted overlap-add

Both APIs passed the circular accumulator qualification, including
exact coverage, independently interleaved stream state, non-divisible
hops, output and state guards, and split tail retirement.

| Frame length | Hop | Frames per stream | Uncovered samples (two streams) | Maximum absolute error (both APIs) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 17 | 7 | 2.38419e-7 |
| 17 | 5 | 129 | 121 | 2.38419e-7 |
| 31 | 31 | 17 | 210 | 2.38419e-7 |
| 257 | 64 | 129 | 1558 | 2.38419e-7 |

The logical state contains two FP32 values per frame sample, independent
of stream duration. Coverage zero publishes zero sample and zero
coverage, not an implicitly valid measurement. Retirement clears only
completed slots; the head and logical tail extent belong to the caller.
The qualification uses dyadic inputs and an independent FP64 numerator
and coverage reference. Equal printed errors do not establish bitwise
agreement or a general error bound.

The overlap-stream experiment uses two streams, each with 128 frames
and three tail hops, frame lengths 256, 4096 and 65536, hop length one
quarter of the frame, and one, two or four reusable delivery slots.
Each frame uploads samples and weights, accumulates and retires one
hop; tail operations only retire. One ordered queue preserves each
stream's dependency chain. A delivery slot is reused only after GPU
completion and CPU consumption. The timed interval includes upload
staging, recording, submission, waits and copying results into the
host sink; independent reference construction and verification are
outside the interval. Input source and host sink arrays are benchmark
fixtures, not resident stream working storage.

CSV rows, cols, inner and variant denote frame length, hop, frames
per stream and slot capacity. Device bytes count two accumulators
plus each slot's resident input and, for staged delivery, output.
Host result bytes count slot result storage, excluding the CPU sink;
host upload allocation is an additional eight bytes per frame sample
per slot. Copy bytes count logical GPU copies of both inputs and,
for staged delivery, every output hop including the tail. Native
allocation overhead is not included. Direct output uses native
host-visible storage and explicit host publication, with the chosen
memory type recorded. The benchmark checks every delivered sample
and coverage, and the zeroed final accumulator.

## Interval-masked attention

The materialized schedule records Q*K^T, an in-place scaled
row softmax, and P*V. Each query row has a resident half-open
key interval [first,last), including empty intervals. Full,
causal and windowed masks are expressible without a dense mask.
The interval producer guarantees ordered endpoints within the
key population. Finite FP32 inputs, finite dot-product
intermediates, finite scaled logits and finite output accumulation
intermediates are required; scale is
positive and normal. Exponential underflow in shifted logits
is permitted. An empty interval produces exact zero probabilities
and output; a zero key population produces zero output without
binding empty operands. Query/key width and value width are
independent and positive. The caller supplies pitched Q, K, V, score/probability workspace
and output views. Writable views are disjoint from other live
views; read-only operands may share storage. The workspace is overwritten with
normalized probabilities, not retained logits. No implicit
transpose or allocation is required. The initial mask contract
does not express disconnected key intervals within one query.

Qualification compares the full probability and output matrices
with an independent FP64 reference, including nonzero offsets,
independent pitches, negative and positive large logits, empty
and singleton masks, non-square populations and workgroup tails.

Both APIs passed materialized attention qualification. Maximum absolute
errors against the independent FP64 reference (identical printed maxima
on both APIs):

| Queries | Keys | Query/key width | Value width | Probability error | Output error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7 | 3 | 5 | 0 | 0 |
| 7 | 0 | 3 | 5 | 0 | 0 |
| 1 | 1 | 1 | 1 | 0 | 0 |
| 17 | 31 | 7 | 13 | 6.82154e-8 | 2.17846e-7 |
| 33 | 129 | 33 | 17 | 8.91065e-8 | 3.94828e-7 |
| 65 | 257 | 64 | 65 | 2.58507e-8 | 9.48749e-8 |

The tiled schedule processes only the selected key interval in blocks
of 32. Four lanes cooperate on each dot product; a workgroup owns a
query and up to 128 output channels. Scores and weights remain in local
storage. Running maximum, denominator and normalized output are updated
when the next tile arrives; a larger maximum rescales the retained
contribution. No global score or probability allocation is required.
Value widths greater than 128 use independent output-channel tiles,
recomputing the row normalization and scores for each. The schedule
does not expose probabilities to downstream consumers. It is an
explicit alternative to materialization, not a substitution when
probabilities have independent consumers.

Both APIs passed tiled attention qualification. The larger cross-tile
fixture includes a late increase in the maximum logit, positive and
negative queries, and a 131-channel output. Maximum absolute errors
against the FP64 reference (identical printed maxima on both APIs):

| Queries | Keys | Width | Value width | Materialized probability | Materialized output | Tiled output |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 31 | 7 | 13 | 6.82154e-8 | 2.17846e-7 | 2.17846e-7 |
| 33 | 129 | 33 | 17 | 8.91065e-8 | 3.94828e-7 | 2.80198e-7 |
| 65 | 257 | 64 | 65 | 2.58507e-8 | 9.48749e-8 | 9.48749e-8 |
| 10 | 513 | 33 | 131 | 6.39451e-8 | 1.67902e-7 | 1.67902e-7 |

Empty populations and singleton cases are exact for both schedules.
The measured errors do not imply bitwise equivalence or a universal
accuracy ordering.

The attention benchmark compares the complete resident contraction,
normalization and value accumulation, using compact operands and
identical inputs and masks for each schedule. CSV rows, cols and inner
are query count, key count and query/key width; variant is four times
the value width plus mask kind (0 full, 1 right-aligned causal, 2
right-aligned causal window of at most 64 keys). The query population
does not exceed the key population. The reference is independent FP64,
using bounded dyadic operands and scale 1/sqrt(width) rounded to FP32.
Every timed output is checked against the reference, with a 3e-5
absolute tolerance and exact guards. Allocation, input upload, output
seeding, readback and reference construction are outside the timed
interval. Materialized execution requires 4*rows*cols additional
logical bytes; tiled execution allocates no such workspace. Probabilities
are not independently consumed in this experiment. No peak native
allocation or physical transfer-volume measurement is implied.

Split-key attention divides each selected interval into independent
256-key partitions, reusing the tiled evaluation kernel. The caller
provides a pitched query-major partial matrix with
rows = queries*ceil(keys/256) and cols = value_width+2, obtained from
attention_partial_layout. Each active row stores its normalized value
vector, maximum logit and shifted denominator. Unused partitions
remain untouched and are not consumed. The merge computes a common
maximum and normalized weights for active partitions; empty intervals
produce zero output. No score matrix is produced. The two dispatches
have a fixed capacity grid; actual work follows interval lengths.
At most 256 partitions per query are supported by the existing key
extent. The benchmark adds this third schedule, for 54 cases per API.
Both APIs also passed the independent edge-case suite, including
pitched partials, untouched inactive partitions, exact empty and
singleton outputs, and guard checks. Split maximum output errors
for 17x31, 33x129, 65x257 and 10x513 are respectively
2.17846e-7, 3.39803e-7, 9.48749e-8 and 1.67902e-7 on both APIs.
Compact partial storage is 4*queries*ceil(keys/256)*(value_width+2)
bytes; it can exceed the score matrix for small key populations or
large value widths. Allocation and validation timing boundaries
remain unchanged.

## RMS normalization, positional rotations and gated contractions

Row RMS normalization computes x*gamma/sqrt(mean(x*x)+epsilon)
with positive normal epsilon, using peak scaling by the maximum of
sqrt(epsilon) and the row magnitude. This avoids overflow from
squaring large normal inputs. Underflow of negligible scaled terms
is allowed. Adjacent-pair rotation consumes explicit per-row
cosine/sine coefficients without implicit phase generation; the
coefficient producer determines the position and frequency policy.
The gated operation computes SiLU(gate)*value using the existing
stable activation. All three accept pitched matrices, positive
widths and empty row populations; rotations require even widths.
Read-only operands may share storage; writable views are disjoint.
Inputs are finite normal or zero, with finite arithmetic intermediates
except permitted underflow. The composition uses RMS normalization,
rotation, two independent projections, gating and output projection,
recorded without intermediate host access. Qualification checks each
intermediate and output against FP64, including zero rows, large
(1e20) and small (1e-20) input scales, independent pitches and guards.
Normalization and rotation errors are bounded relative to the row
reference magnitude, including the small-scale rows; zero input rows
must remain exactly zero through the composition.

Both APIs passed nonlinear composition qualification. Maximum absolute
errors against FP64 (RMS and rotation also pass row-relative checks):

| Rows | Width | Hidden | API | RMS | Rotation | Gate projection | Value projection | Gated | Output |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 34 | 65 | D3D12 | 1.68850e-7 | 2.49489e-7 | 9.44417e-8 | 1.03556e-7 | 3.00108e-8 | 6.70305e-9 |
| 17 | 34 | 65 | Vulkan | 1.04281e-7 | 1.88490e-7 | 9.44417e-8 | 1.51655e-7 | 3.50150e-8 | 5.79075e-9 |
| 33 | 258 | 131 | D3D12 | 1.62584e-7 | 3.35291e-7 | 4.56943e-7 | 1.42694e-6 | 1.31940e-6 | 1.81259e-7 |
| 33 | 258 | 131 | Vulkan | 2.41693e-7 | 3.43438e-7 | 4.56943e-7 | 1.39023e-6 | 8.42562e-7 | 2.55765e-7 |

Zero-population and singleton zero-input fixtures pass exactly.
Printed absolute maxima alone do not establish relative accuracy
on small rows; the separate row-relative checks do.

## Analytic decay derivatives and Gauss–Newton steps

For the resident parameter vector (a,b,c), the model is
a*exp(-b*t)+c. The residual subtracts the observation. The
materialized derivative has columns exp(-b*t), -a*t*exp(-b*t),
and 1. The direct Jacobian action evaluates their contraction
with a parameter-space direction without allocating the Jacobian
or residual. Both use the same analytic expression; the independent
FP64 reference and centered directional finite difference check
that expression. Empty sample populations record no work.

A Gauss–Newton step records evaluation, J^T*J, J^T*r, Cholesky
factorization, two triangular solves, and a status-gated subtraction
of the solved step. All operands remain resident within the step;
the caller admits each subsequent iteration after observing the
factor status. No damping, regularization, line search, or general
convergence claim is implicit. The reference uses independent FP64
normal equations and pivoted elimination. The fixture checks four
steps from a specified initial point on rounded observations of a
known model, and a rank-deficient zero-time population which must
report a failed pivot and preserve parameters. At the initial point,
the nonsingular fixture Jacobians have 2-norm condition numbers
14.78 and 15.06. Normal equations are a controlled choice for this
fixture, not a universal least-squares algorithm; QR and other
solver policies remain explicit alternatives.

Both APIs passed the decay derivative and resident fit fixtures.
Maximum residual/Jacobian errors are 1.04522e-7/1.49139e-7.
Maximum direct action errors are 9.07188e-8 (D3D12) and 1.03083e-7
(Vulkan); the materialized action maximum is 9.07188e-8 on both.
The independent FP64 centered finite difference differs from the
analytic action by at most 3.38320e-9.

| Samples | API | Maximum parameter error over four steps | Initial residual norm | Final residual norm |
| ---: | --- | ---: | ---: | ---: |
| 65 | D3D12 | 8.92917e-7 | 1.60595 | 3.37175e-7 |
| 65 | Vulkan | 5.21844e-7 | 1.60595 | 3.78149e-7 |
| 257 | D3D12 | 1.77862e-6 | 3.11630 | 6.30092e-7 |
| 257 | Vulkan | 1.77862e-6 | 3.11630 | 6.13667e-7 |

Both APIs reject the rank-deficient fixture at pivot 1, preserving
the entire parameter allocation. The empty-domain and singular
derivative fixtures are exact.

## Boys functions and screened Gaussian moments

F_m(T) = integral from 0 to 1 of u^(2m)*exp(-T*u*u) du.
The FP32 ladder publishes consecutive orders 0 through M, with
0 <= M <= 16 and finite resident arguments 0 <= T <= 256
(normal or zero). The argument producer owns the domain.
For T < 32, the highest requested order is seeded with the positive
series exp(-T)/(2M+1) times the sum of terms whose successive ratio
is 2T/(2M+2k+1), k = 1,2,... . The series stops when the new term
is no greater than 2^-25 of the sum, with at most 80 terms including
the constant term; downward recurrence produces lower orders.
For T >= 32, F_0 is seeded with sqrt(pi)/(2*sqrt(T)); the omitted
relative complementary-error-function tail is below 1.3e-15.
Upward recurrence then uses the retained exp(-T) correction.
Exponential and negligible term underflow are permitted.
No subtraction of nearly equal numbers is required in the
small-argument seed. No correctly rounded result is claimed.

Qualification uses independent composite Simpson FP64 quadrature
rather than either recurrence. It requires 4e-6 relative error
for every ladder value, including the two adjacent binary32
values around 32, zero, tiny arguments, and the highest order
at T=256. The identity dF_m/dT = -F_(m+1) is checked against
centered FP64 quadrature differences. The resident ladder feeds
an existing transposed GEMV to accumulate signed Gaussian moments
S_m = sum_i c_i F_m(T_i). The next moment supplies the negative
derivative under a common argument shift. Nearly cancelling
equal-argument pairs exercise error bounds relative to the sum
of absolute contributions, not the small residual. This is an
integral accumulation proxy, not a complete Gaussian integral
engine or a relative guarantee for arbitrarily ill-conditioned sums.
Empty sample populations publish zero accumulated moments.

Both APIs passed the Boys ladder and signed accumulation fixtures.

| Arguments | Order | API | Maximum relative error | Accumulation absolute error | Error / sum of magnitudes |
| ---: | ---: | --- | ---: | ---: | ---: |
| 65 | 0 | D3D12 | 2.04072e-7 | 2.30061e-6 | 4.53489e-8 |
| 65 | 0 | Vulkan | 2.19918e-7 | 8.35744e-8 | 1.64739e-9 |
| 65 | 1 | D3D12 | 1.35721e-7 | 2.77745e-6 | 5.47481e-8 |
| 65 | 1 | Vulkan | 3.15034e-7 | 2.77745e-6 | 5.47481e-8 |
| 65 | 8 | D3D12 | 5.60130e-7 | 3.73112e-6 | 7.35466e-8 |
| 65 | 8 | Vulkan | 5.60130e-7 | 3.25429e-6 | 6.65814e-8 |
| 257 | 16 | D3D12 | 1.58014e-6 | 1.93754e-6 | 8.83396e-8 |
| 257 | 16 | Vulkan | 1.35470e-6 | 7.22395e-7 | 7.03361e-8 |

Empty and singleton cases are exact. Maximum FP64 finite difference
relative error is 5.10334e-7. The maximum residual/magnitude ratios
for the four nontrivial populations are 3.73919e-5, 4.30336e-5,
4.51737e-5 and 4.53375e-5. The error/magnitude metric does not
constitute a relative error bound on the small accumulated residual.

## Periodic nonlinear conservation law

The one-dimensional inviscid Burgers equation uses flux f(u)=u^2/2.
A first-order finite-volume Euler step uses the Rusanov flux
G(a,b)=(a^2+b^2)/4-A*(b-a)/2 with a caller-supplied global speed
bound A >= max(abs(u)). The caller supplies lambda=dt/dx with
0 < lambda*A <= 1. This is a monotone conservative discretization
in exact arithmetic; no clipping or mass correction is applied.
Inputs and arithmetic intermediates must be finite normal or zero.
Periodic indexing gives one interface per cell, including singleton
and two-cell domains. The endpoints are distinct allocations.

The materialized schedule publishes each interface flux once and
uses it in both adjacent cell updates. The fused schedule evaluates
both oriented interface fluxes at each destination from the same
input state, using identical arithmetic, without global flux scratch.
Both read the previous time level exclusively; the caller alternates
the two field allocations. The materialized flux allocation has
one FP32 value per cell and is reusable. Empty populations record
no work. The speed bound and time step are physical/numerical
inputs, not automatically selected by the execution primitive.

Qualification compares both schedules at checkpoints to independent
FP64 finite-volume evolution, checks constant fields, periodic
small domains, non-power-of-two extents, odd and even step counts,
interface fluxes, storage guards, mass drift, the initial range and
non-increasing quadratic entropy at checkpoints. For smooth initial cell
averages of 0.25+0.5*sin(2*pi*x) on the unit periodic interval, a
pre-shock solution is evaluated by solving the characteristic
equation x=y+t*u0(y) and integrating over each cell by FP64 Simpson
quadrature. The final time is 1/16; the spatial refinement sequence
64,128,256 uses proportional time steps. Grid convergence and
discrete arithmetic error are separate checks. This is a bounded
first-order scalar conservation-law experiment, not a general
shock-capturing or multidimensional fluid solver.

Both APIs passed both schedules, including empty and small domains,
odd step count, flux and storage guards. All reported checkpoint
entropy increases are zero. Maximum discrete error and mean mass
drift:

| Cells | Steps | D3D12 both: error / drift | Vulkan fused: error / drift | Vulkan materialized: error / drift |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 16 | 7.58099e-8 / 8.67294e-9 | 6.87596e-8 / 4.56203e-9 | 5.74460e-8 / 2.85218e-9 |
| 128 | 32 | 9.98116e-8 / 6.19912e-9 | 1.03008e-7 / 9.16407e-9 | 1.03008e-7 / 9.30595e-9 |
| 256 | 64 | 1.63478e-7 / 4.96675e-9 | 1.63478e-7 / 7.40147e-9 | 1.63478e-7 / 5.09499e-9 |
| 257 | 65 | 1.42102e-7 / 5.59541e-9 | 1.53330e-7 / 7.61396e-9 | 2.01707e-7 / 4.43579e-9 |

FP64 continuum RMS errors are 0.00677303, 0.00340239, 0.00170492
and 0.00169879, respectively. The FP32 continuum RMS errors agree
within 1e-8 at printed precision. Refinement halves continuum
error; arithmetic error is much smaller than discretization error
for this smooth solution. These results do not establish exact
conservation or a precision policy for arbitrary nonlinear fields.

## Nonlinear composition performance and argument representation

The nonlinear campaign measures two complete resident compositions.
Burgers evolution records 32 consecutive time steps with either
fused evaluation or reusable materialized flux. It checks every
final cell against independent FP64 updates, guards, range and
mean mass drift. CSV rows is cell count, cols=1, inner=32 and
variant 0/1 is fused/materialized. Logical live field storage
is 8/12 bytes per cell respectively, excluding guards and readback.

Boys moment accumulation records the ladder and transposed GEMV
with FP32 arithmetic. Argument storage is FP32 or packed FP16/BF16
(two consecutive encodings per word, odd tail ignored). The packed
variants widen in the evaluation shader, with no intermediate
unpacked argument allocation. CSV rows is argument count, cols
is number of moments, inner=1, and variant 0/1/2 is FP32/FP16/BF16.
The fixture repeats a finite population of independently generated
arguments including values not exactly representable in narrow
formats; signed coefficients are FP32. Host conversion uses the
core round-to-nearest-even encoding contract. Independent FP64
quadrature is evaluated at original and decoded arguments.
Every ladder element must satisfy 4e-6 relative arithmetic error
against its decoded reference; each accumulated moment must
satisfy 8e-6 times the decoded sum of absolute contributions.
The original-domain error is separately bounded by the arithmetic
allowance plus the sum of absolute contribution changes due to
argument rounding. This is not a claim that narrow arguments
satisfy the original FP32 arithmetic tolerance. Argument storage
is 4*n or 4*ceil(n/2) bytes; the retained ladder occupies
4*n*cols bytes in all cases. Coefficients and output remain FP32.
All input encoding, allocation, upload, reset and verification
are outside the timed interval. The campaign does not measure
packing cost or native FP16/BF16 arithmetic throughput.

Both APIs passed the mixed-representation and complete-evolution
campaign. Every measured ladder and accumulated moment satisfies
the decoded-domain bounds, and each final field satisfies its
FP64 discrete reference, mass, range and guard checks. See
[matched timing and representation evidence](../research/experiments/results/gpu-foundation.md#nonlinear-composition-performance).

Independent host evaluation of the 257 distinct original and
rounded argument values using the binary64 incomplete gamma
relation gives maximum relative representation-only ladder errors:

| Maximum order | FP16 | BF16 |
| ---: | ---: | ---: |
| 0 | 2.01995e-4 | 1.43607e-3 |
| 8 | 3.42837e-3 | 2.45774e-2 |
| 16 | 6.64433e-3 | 4.82606e-2 |

These compare mathematical values at original and rounded
arguments; they are not GPU arithmetic errors. The original-domain
accumulation allowance includes representation sensitivity and
does not certify a particular relative accuracy for narrowed input.

## Spatial timing-regime diagnostic

The spatial-regime suite isolates the existing 256 x 192 x 16
zero-exterior, ungrouped FP32 spatial contraction with its original
inputs and exact reference. All measured dispatches use the
same conventional kernel and destination. The preparation phase
seeds the destination and optionally records 32 conventional
or 32 tiled contractions into a separate scratch field, completing
them before the timed submission. A no-predecessor case imposes
no numerical prelude beyond seeding; it does not establish cold
device state. Each measured submission records either one or
32 consecutive identical conventional contractions. Both orders
of predecessor cases are measured in the same process.

CSV rows, cols and inner retain spatial geometry. Variant
2*(3*order+predecessor)+batch, with order 0/1 forward/reverse,
predecessor 0/1/2 none/conventional/tiled and batch 0/1 one/32
dispatches. GPU and wall intervals describe the entire target batch,
not the preceding work. Each sample verifies the exact final field.
The existing chronological run-order evidence and optional coarse
Windows performance counters can identify associations, not GPU
clock or driver-state causation. No timestamp mechanism changes.

The initial diagnostic completed all numerical stages but the
Windows counter collector terminated on an invalid counter sample.
The trace file is empty. Independent raw timing analysis remains
usable; telemetry coverage and campaign finalization failed.
The collector preserves per-counter status, emits null rather
than a numeric value for invalid data, and retains counter errors
in its error log. At least one valid sample from each requested
counter category is required. Missing samples remain missing.
The benchmark records the collector as a separate stage and
finalizes numerical summaries even when requested telemetry fails;
the overall campaign still fails.

The corrective two-run campaign passed all 12 stages, including
trace collection and finalization. The collector reported four
CounterApiError diagnostics while retaining four counter records:
1468 valid GPU instance samples, 32 invalid samples with null
values and their original status, and four valid readings for
each CPU counter. Thus invalid counter instances recur without
invalidating the entire collection. All numerical-stage error
logs are empty. The trace cadence is too coarse to attribute
individual GPU intervals to particular device states. The
[repeated timing evidence](../research/experiments/results/gpu-foundation.md#isolated-spatial-timing-regimes)
shows the slower regime in measured processes. The first warm-up
process in each of three campaigns transitions from the fast to
the slow regime near the first tiled prelude, including after a
system reboot. The recorded warm-up timings are diagnostic data,
not part of the measured aggregate.

### Within-process spatial transition controls

The spatial-transition-direct and spatial-transition-tiled suites
use the same isolated spatial fixture, target pipeline and target
destination as the spatial-regime suite. Separate processes use
one prelude kernel exclusively. Three individual target probes
establish the observed baseline immediately after fixture setup.
The next phases interleave each timed prelude with one timed
conventional target dispatch. The prelude depth is 1 at phase 1,
8 at phase 2, and 32 at phases 3 through 12. Each phase records
three prelude/probe pairs; 987 prelude dispatches are recorded in
total. Destination seeding precedes the prelude; no copy, fill,
other dispatch, or pipeline creation intervenes between it and
the target. Both outputs are independently checked against the
exact reference after each pair. Phases 13, 14 and 15 each record
three probes without preludes, after respectively 1, 5 and 15
seconds of idle time. Idle intervals are prescribed controls,
not a guarantee of a cold or recovered device state.

CSV rows/cols describe the spatial geometry (192/256); inner
is 16 channels for spatial_transition_probe and the number of
dispatches for spatial_transition_direct or spatial_transition_tiled.
Variant is the chronological phase (0 through 15); sample is
0 through 2. All timed preludes and probes are recorded, including the first;
no per-case warm-up is discarded. The prelude interval measures
the whole prelude batch. Raw CSV row order retains the actual
interleaved execution sequence; aggregate medians alone are
insufficient to identify transitions. Run without a preceding
warm-up process for the initial comparison. If a process begins
in the slow regime, it cannot independently establish the
fast-to-slow trigger.

The initial two unprimed transition processes, which included
a five-second delay after fixture setup, passed all numerical
checks but began in the slower regime. Neither establishes
transition onset. All three preceding fast starts occurred in
the first Vulkan process immediately following two complete
D3D12 spatial-regime processes. Subsequent transition studies
omit the initial intentional delay and may request
--prime-d3d12, recording those two D3D12 processes immediately
before each Vulkan sequence. Priming requires a Vulkan-only
transition suite with no preceding Vulkan warm-up process.
The D3D12 stages retain their own validated raw timings and
chronological records and are excluded from Vulkan aggregates.
Unprimed sequences with the same revised initial setup provide
the control. There is no assumption that priming establishes a
particular device state; the measured initial probes determine
whether a fast-to-slow transition can be observed.

### Live-device cross-API recovery

The Windows spatial-recovery suite preserves one Vulkan device,
conventional pipeline, source, weights and destination throughout
two interventions. Three individual exact-reference probes are
recorded after five seconds of initial idle (phase 0). Each
intervention executes two independent D3D12 spatial-regime
processes while the Vulkan queue is idle. The same Vulkan
pipeline is then measured immediately, after one second idle,
after another five seconds idle, and after an additional idle
interval equal to the measured duration of the intervention.
These are phases 1–4 and 5–8 respectively. Each phase records
three probes with no discarded warm-up samples. The preceding
probe provides the baseline for each intervention or idle
control. An already-fast baseline cannot establish recovery.

The four D3D12 processes retain independently validated spatial
timing files; intervention durations include process creation,
fixture setup, execution and teardown. The Vulkan probe matrix
and intervention records are qualified separately. The active
Windows power scheme is captured without changing it. The
suite requires --backend vk and --no-run-warmup; it is a
diagnostic rather than a modification to normal execution.

The initial live-device recovery campaign passed all six stages
on Radeon 8060S, including all 27 Vulkan probes and four D3D12
intervention processes. Both interventions restore the fast
regime without recreating Vulkan state. The duration-matched
idle controls do not restore it. Platform TDP profiles and
Windows power schemes are distinct experimental variables.
The recorded Windows scheme is High performance; the platform
profile is Balanced as reported by the operator. The runner
does not change either setting. See
[recovery timings](../research/experiments/results/gpu-foundation.md#live-device-cross-api-recovery).

The maximum platform TDP repetition passed the same six stages
with identical reported adapter capabilities, executable revision
and Windows power scheme. Both Vulkan timing regimes and
recovery cycles persist. The TDP setting is reported by the
operator, not queried by the runner. Balanced remains the
reference platform profile.

### Minimal cross-API interventions

The spatial-recovery-minimal suite uses the live-device recovery
fixture and retains the same Vulkan device and target pipeline
through five D3D12 interventions. After five seconds of idle,
three probes establish a baseline before each intervention;
three further probes immediately follow it. Phases 2*i and
2*i+1 are respectively the baseline and post-intervention
probes for intervention i:

| i | Intervention |
| ---: | --- |
| 0 | Construct and destroy the D3D12 execution context, including queue, allocator, command list and fence; no submission |
| 1 | Same context, one empty command-list submission |
| 2 | Same context, create fill pipeline and seed a host-visible float allocation; no submission |
| 3 | Same setup, one fill dispatch and host publication; verify the exact result |
| 4 | Two complete spatial-regime processes (positive control) |

The first four interventions each use one independent D3D12
process. The final control reproduces the earlier two-process
intervention. Process exit, explicit success records, exact
fill and spatial results, intervention durations and all 30
Vulkan probes are checked. An already-fast baseline cannot
demonstrate recovery. Context creation includes queue creation;
it is not an isolated bare native device creation. The empty
submission, pipeline setup and single-dispatch controls narrow
the required activity without modifying normal runtime paths.
The runner queries the Windows power scheme but changes no
system or platform settings.

All six stages of the first minimal recovery campaign pass.
Every intervention restores the fast Vulkan regime, including
context creation without submission. GPU execution in D3D12
is not required. See
[measured results](../research/experiments/results/gpu-foundation.md#minimal-cross-api-intervention-results).

The spatial-recovery-context suite further isolates initialization.
It uses the same before/after probe protocol, with six separate
child processes, in this order: process only (no explicit GPU
API calls), DXGI factory, adapter selection, bare D3D12 device,
device plus compute queue, and complete execution context.
Each successive native initialization retains the preceding
objects until teardown. No command lists are submitted.
The process-only control still loads the linked executable
and its dependencies. The complete context is the established
positive control. All 36 probes and six intervention records
are retained; initial slow baselines must be observed before
inferring recovery.

The spatial-recovery-queues suite compares three normal-priority
D3D12 queue types without submission or allocation. Each intervention
creates and destroys its own native device and, except for the bare-device
control, one queue. The nine cycles use device, compute, direct, copy,
device, copy, direct, compute, device. Each has five seconds of idle,
three baseline probes and three post-intervention probes on the same
Vulkan pipeline. Phases 2*i and 2*i+1 identify the before and after
measurements. All 54 numerical probes and nine successful child processes
are required. Compare only cycles with an observed slow baseline;
qualification does not require a particular timing outcome.

The spatial-recovery-lifetime suite retains a bare D3D12 device or
an idle compute queue in a separate process until explicit release.
The four cycles use device, compute, compute, device. Each cycle
records six groups of three Vulkan probes: after five seconds of idle,
immediately after child readiness, after one second of idle while held,
after a further five seconds while held, immediately after child exit,
and after one second of idle following exit. The child signals readiness
only after native initialization and waits without submitting work.
The parent waits for successful child exit before post-release probes.
The intervention timing measures startup through readiness. All 72
probes and four child completion records are required.

The spatial-recovery-release suite uses the same event handshake to
separate queue reference release, device reference release and child
exit. The four cycles use bare device, compute queue, compute queue,
bare device. Nine groups of three probes per cycle measure the initial
five-second idle baseline, then immediately after initialization and
after one second of idle, after queue release (a no-op for the control)
and one second of idle, after device release and one second of idle,
and after child exit and one second of idle. The adapter and factory
remain live until child exit. Each release is acknowledged before
probing; all 108 numerical probes and four ordered child completion
records are required. No commands are submitted in the child.

The separate `mathurgy-queue-pulse` diagnostic retains one native
D3D12 device and alternates compute queue creation and release with
a caller-selected idle interval in milliseconds. It submits no
commands and changes no system settings. The console reports
adapter identity and CPU wall duration statistics for both operations
on Ctrl+C. A matched unprimed Vulkan transition sequence before,
during and after the diagnostic measures the external effect,
including sustained dispatches and idle periods. Keep the interval
and platform profile explicit. Neither sustained recovery nor
acceptable interference is a qualification assumption.

For continuous correlation, invoke `mathurgy-queue-pulse <adapter-index>
<idle-ms> [trace.csv]` with an optional trace path. Each transition
records the shared Windows performance-counter frequency and native
counter values bracketing the API call. Final cleanup release, if
needed, is marked separately. The console statistics retain their
existing meaning.

Invoke `mathurgy-qualify-vk --bench-spatial-timeline <shader-directory>
<adapter-index> <trace.csv>` for a 30-second sequence of eight-dispatch
batches of the same direct spatial fixture. There are no deliberate
idle intervals. Each batch is preceded by sentinel initialization and
followed by exact-reference verification. The CSV records counter values
before recording, before submission, after completion and after
verification, and the measured GPU interval. Both executables use
QueryPerformanceCounter and QueryPerformanceFrequency on the same host;
correlate by raw counter values and verify matching frequencies.
The CPU submission interval brackets execution but does not locate
individual GPU events within that interval. The trace captures host
preparation and verification gaps; it is not a saturated GPU-only
throughput test. Capture a stopped-utility control and separate pulse
traces for each interval, with the utility running before the Vulkan
trace starts and stopped after it completes. Require successful exit
from both executables.

The asymmetric queue-pulse form is
`mathurgy-queue-pulse --asymmetric <adapter-index> <held-ms> <released-ms> [trace.csv]`.
The held interval begins after queue creation; the released interval
begins after queue release. Both waits are interruptible. The symmetric
form uses the same interval for both waits. Use matched continuous
traces to measure fast-batch coverage, complete throughput and
transition-overlap latency; preserve the actual cadence in the trace.

The optional `mathurgy-gpu-telemetry` target uses D3DKMT adapter
queries without creating a rendering device or queue. Build it
explicitly; the instrument requires the native d3dkmthk.h header.
Invoke `mathurgy-gpu-telemetry <adapter-index> <node-ordinal>
<idle-ms> <trace.csv>` for a single physical adapter (index zero
within the selected DXGI adapter). The requested node's engine type
is reported before sampling. The trace contains reported engine
frequency in Hz, voltage in mV, and query begin/end QPC values.
A separate adapter performance query records memory frequency,
reported memory transfer bytes, relative power in tenths of a percent,
temperature in tenths of a degree Celsius and power-state override.
Each query has its own QPC interval. Relative power is not watts;
reported transfer bytes are not independently calibrated bandwidth.
Stop with Ctrl+C. The driver determines the refresh cadence of the
reported values; a 20 ms query interval does not guarantee 20 ms
hardware samples. Compare Vulkan traces without the sampler, with
the sampler alone and with both sampler and pulse. Do not assume
telemetry is non-perturbing or a zero reported frequency is a
measured zero hardware clock.

Vulkan capability reporting enumerates native queue families, their
queue counts, graphics/compute/transfer flags and timestamp widths.
The spatial timeline accepts an optional final queue-family index:
`--bench-spatial-timeline <shader-directory> <adapter-index> <trace.csv> [queue-family]`.
The selected family must support compute; timed submissions also
require timestamps. Default selection prefers timestamp-capable
compute families, then graphics-free compute within that class;
ties retain native enumeration order. Explicit selection overrides
the default. The runtime reports the selected family at creation.
Compare each timestamp-capable compute family with the pulse and
telemetry stopped, followed by a repeat of the initial family.
A Vulkan queue-family index is not a Windows GPU Engine node ordinal.
Earlier spatial recovery campaigns used the first compute-capable
family; new default-family results must not be treated as repeats
of those measurements.
