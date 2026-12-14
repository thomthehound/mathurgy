# Mathurgy

Numerical computing and compilation for heterogeneous architectures.

Mathurgy separates numerical semantics from execution representation and physical placement for scientific computing, graphics, machine learning and numerical optimization. Direct3D 12, Vulkan, AIE2 (XDNA1), AIE2P (XDNA2) and CPU execution are first-class targets. Mathematical contracts are shared; execution strategies are native.

The research objective is to make computation practical even when hardware lacks the required arithmetic, through representation transformations, mathematical reformulation and native execution. Resource selection is guided by measured workload performance. See [architecture](docs/architecture.md) for library boundaries and implementation milestones.

## Goals

- General numerical operations and representations usable independently of application domains.
- Native, independently selectable execution targets; no mandatory tensor framework or compiler.
- Measured algorithm and resource selection under explicit numerical contracts, including methods that exceed native arithmetic capabilities.
- Reusable library interfaces, with domain compositions serving as qualification workloads rather than defining the core.
- Familiar, concise and composable numerical APIs with predictable names, types and argument order. Common operations should be straightforward to invoke without sacrificing explicit numerical or execution control.
- Low integration friction and competitive end-to-end performance; no mandatory framework, hidden data movement or avoidable execution overhead.

## Implemented

### Numerical core

- Binary16, bfloat16, binary32, binary64 and binary80 format descriptors and canonical split encodings.
- Exact unsigned 64-bit significand multiplication using 16-bit limbs.
- Reference addition, subtraction, multiplication, fused multiply-add and interformat conversion: nearest-even rounding, gradual underflow, signed zeros, infinities, canonical quiet NaNs and per-operation exception flags.
- AIE architecture capability selection for block-floating-point execution.

### Native GPU libraries

| Area | Operations |
|---|---|
| Representation | Full-range FP16/BF16 encoding conversion |
| Parallel primitives | uint32 exclusive and segmented scans, device totals, stable compaction, bounded-key histograms, run encoding; uint32 and FP32 hierarchical, segmented and dynamic segmented reductions and reduce-by-key |
| Ordering | Stable uint32 key/payload comparison-network and radix sorting |
| Dense algebra | FP32 GEMM, GEMV, vector arithmetic, sum, dot, matrix sums; bit-preserving pitched copy and transpose |
| Complex arithmetic | Interleaved binary32 storage; resident addition, subtraction, multiplication, conjugation, real/complex scaling, sum, bilinear/Hermitian dot products, squared norm, pitched GEMM and GEMV with transpose/adjoint, strided small-matrix batches |
| Sparse algebra | Resident COO-to-CSR construction, CSR transpose, SpMV and SpMM |
| Solvers | CG, Jacobi PCG, Cholesky factorization and triangular solves |
| Numerical compositions | Row normalization, bias/activation, residual addition, CSR neighbor mean, masked RMS, history features, column pooling, adaptive step scaling, resident graph optimization and indexed Hookean energy with analytic gradients |
| Execution | Persistent buffers, explicit placement and transfers, pipeline-specific bindings, batched and device-generated indirect dispatch |

Exact finite FP16, BF16 and FP32 dot products support resident FP32 rounding. Exact compact signed 24-bit and 53-bit significand contractions produce INT64 and 128-bit results respectively, using explicit limb32 or native INT64 execution without global scratch. See [numerical research results](research/experiments/results/gpu-arithmetic.md).

The host reference and device implementations are qualified independently. Physical qualification of established kernels and composed workloads on both GPU APIs uses the Radeon 8060S; see [GPU qualification results](docs/gpu-qualification.md) for tested cases, numerical bounds and limitations. General numerical compiler lowering is not implemented.

## Build and qualify

From a Windows x64 developer shell:

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

On Linux x86-64:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Continuous integration qualifies the numerical core on Windows and Linux.

## Native library integration

Select only the targets needed by the consumer. For example, from a Windows x64 developer shell with Slang available:

```powershell
cmake -S . -B build-d3d12 -A x64 -DBUILD_TESTING=OFF -DMATHURGY_D3D12=ON
cmake --build build-d3d12 --config Release --target mathurgy-d3d12 --parallel
```

The D3D12 build does not require the Vulkan SDK. The default DXIL profile is Shader Model 6.6; `-DMATHURGY_DXIL_PROFILE=sm_6_4` selects a compatibility experiment, not a qualified minimum.

Select `MATHURGY_VK=ON` for Vulkan (Vulkan 1.4 SDK; runtime Vulkan 1.3 with VK_KHR_push_descriptor or Vulkan 1.4). Both backends may be enabled. On a fresh configuration, `MATHURGY_GPU_QUALIFICATION=ON` defaults both backend options to ON; only selected backends build qualification executables.

For a source-tree CMake consumer, set the desired options before `add_subdirectory` and link `mathurgy-d3d12` or `mathurgy-vk`. Each library builds its corresponding shader artifacts in its binary directory's `shaders` subdirectory. Deploy the required artifacts alongside the application and supply that directory at pipeline creation:

```cpp
#include <mathurgy/d3d12/runtime.hpp>
#include <mathurgy/gpu/gemm.hpp>

mathurgy::d3d12::device device(adapter_index);
auto contraction = device.create_pipeline(mathurgy::gpu::kernel::gemm, shader_directory);
```

The kernel catalog supplies the native artifact name and binding layout, including the qualified dense contraction tile geometry. Pipelines are explicitly created and retained by the consumer. Custom shaders can still use the native bytecode interface. Source-tree targets also have namespaced aliases (`mathurgy::core`, `mathurgy::aie`, `mathurgy::d3d12`, `mathurgy::vk`).

### Installed packages

Build the desired libraries and install them into a prefix:

```powershell
cmake --build build-gpu --config Release --parallel
cmake --install build-gpu --config Release --prefix build-install
```

A separate CMake project can consume the installation without building Mathurgy or its shaders:

```cmake
find_package(mathurgy CONFIG REQUIRED COMPONENTS d3d12)
target_link_libraries(my_application PRIVATE mathurgy::d3d12)
```

Set `CMAKE_PREFIX_PATH` to the installation prefix and request `d3d12`, `vk`, or both. Core and AIE interface targets are independently available. Core-only and D3D12-only consumers do not discover Vulkan; Vulkan consumers require loader development files for linking.

`mathurgy_SHADER_DIR` points to installed precompiled GPU artifacts. Deploy the required artifacts alongside the application and pass their directory at pipeline creation. Installed consumers do not need a shader compiler.

The independent consumer fixture builds against the installation rather than the source tree and exercises dependent contraction/reduction, exact significand contraction, resident CG, prepared sparse/fused/indexed composition and direct solves:

```powershell
cmake -S tests/consumer -B build-consumer -A x64 `
    "-DCMAKE_PREFIX_PATH=$PWD/build-install" `
    -DMATHURGY_CONSUMER_TARGET=d3d12 -DMATHURGY_TEST_ADAPTER=0
cmake --build build-consumer --config Release --parallel
ctest --test-dir build-consumer -C Release --output-on-failure
```

Select `vk` or `core` in a separate consumer build directory.

### Execution and memory

- **Placement:** Device, staging and host-visible allocations are explicit. Vulkan accepts a native memory-type index and exposes the chosen index via `memory_type_index()`; unspecified readback and host-visible storage placement prefer compatible host-cached memory. Explicit native indices permit other placements. D3D12 supports explicit L0 write-back and write-combine allocation via `allocate_host_visible`. Unsupported explicit requests fail without substitution.
- **Host access:** Scoped native mappings require compatible memory (host-visible coherent memory on Vulkan). Complete host access before recording; call `device.publish_host(buffer)` after the last GPU write and complete submission before CPU access.
- **Recording:** Devices accept an adapter index and in-flight context count (default one). Vulkan uses push descriptors and push constants; no application-supplied dispatch or descriptor budget is needed.
- **Binding ownership:** The device owns immutable native layouts, shared by compatible pipelines. Each pipeline owns its executable; operand views borrow storage. Recording state retains only the current native layout and bound operands, reset on every new recording. Resource access ordering is independent of binding changes.
- **Completion:** `submit_async()` returns a queue-local submission number; `ready(number)` polls and `wait(number)` waits. `try_begin()` reports exhaustion without waiting; `begin()` fails. `submit()` is the blocking convenience. Retain allocations and pipelines until completion.
- **Scratch:** `gpu::workspace_pool` preallocates caller-defined workspaces. `try_acquire()` never allocates or waits; `retire(workspace, submission)` releases storage after its last dependent submission (zero only if no recorded or outstanding uses exist). Persistent storage needs no pool.
- **Grouped allocation:** `device.allocate_group(sizes)` creates independently bindable buffers in disjoint native-aligned ranges of one shared allocation, with ordinary resource synchronization.

### Typed storage and views

The shared `row_major_layout` describes rows, columns and pitch. Views support bit-preserving strided copy and tiled transpose, direct FP32 sums and contractions without contiguous temporaries. FP32 `axpby` and `axpby_inplace` accept immediate or resident scalar coefficients; resident reductions can feed vector updates directly.

Typed GPU storage is available in `<mathurgy/gpu/storage.hpp>`. Allocation sizes, views and host transfers use elements rather than bytes; placement and submission remain explicit.

```cpp
auto upload = mathurgy::gpu::allocate<float>(device, values.size(), mathurgy::gpu::memory::upload);
auto resident = mathurgy::gpu::allocate<float>(device, values.size(), mathurgy::gpu::memory::device);
upload.write(values);
device.begin();
mathurgy::gpu::copy(device, upload.view(), resident.view());
device.submit();
```

A nonempty typed allocation owns one native buffer. `view(first, count)` and `matrix(layout, first)` borrow it without allocating or copying. Native allocation and copy alignment requirements still apply, and upload/readback spans cover the complete allocation. Use `native()` for native operations such as host publication. Zero-element typed allocations and empty typed views need no native storage; native placement applies only to nonempty allocations. `native()` requires backing storage. Empty copies record no commands; empty views cannot be bound to kernels. Native byte allocations remain nonempty.

Typed host-visible allocations also support element-oriented scoped mappings:

```cpp
auto shared = mathurgy::gpu::allocate<float>(device, values.size(), mathurgy::gpu::memory::host_visible);
{
    auto mapped = shared.map<mathurgy::gpu::host_access::write>();
    mapped.write(values);
}
```

Use `map<Access>(first, count)` for a subrange. Reads and writes transfer the complete mapped extent directly between host spans and native mapped memory, without staging or submission. Publication and completion are still required before CPU access to GPU-written data. Mapping requires a nonempty host-visible allocation.

FP32 GEMM derives contraction dimensions from matrix views. Row-major layouts default to compact storage; explicit row pitches, element offsets and input transposition are supported directly. The pipeline collection selects the compact specialization when applicable.

```cpp
auto fill = device.create_pipeline(mathurgy::gpu::kernel::fill32, shader_directory);
auto contraction = mathurgy::gpu::make_gemm_pipelines(device, shader_directory, fill);
auto a = mathurgy::gpu::matrix<float>(a_buffer, {m, k, a_pitch});
auto b = mathurgy::gpu::matrix<float>(b_buffer, {k, n});
auto c = mathurgy::gpu::matrix<float>(c_buffer, {m, n});
mathurgy::gpu::gemm(device, contraction, a, b, c);
```

Pass `gpu::matrix_op::transpose` for either input operation to consume its transposed orientation without a copy. The destination remains row-major. Select `make_gemm_pipelines<64>` for the larger output-tile schedule; the default is 32. Both schedules accept the same layouts and FP32 contract.

Segmented sums consume typed values, uint32 offsets and output views. Offsets are relative to the logical values and the producer guarantees valid monotone boundaries. The output extent determines the segment count.

```cpp
auto reductions = mathurgy::gpu::make_segmented_sum_pipelines(device, shader_directory, fill);
mathurgy::gpu::segmented_sum(device, reductions, values, offsets, sums);
```

FP32 and uint32 sums support empty segments and entirely empty logical inputs. A zero-segment output records no work. The shared `fill32` operation writes a 32-bit value over a typed vector or pitched matrix. The operator collections borrow the same fill pipeline; retain it through their recorded uses. Empty sum and dot produce zero, and zero-inner-dimension GEMM overwrites its logical result with zero while preserving padding.

For sparse computation, a CSR view combines typed row offsets, column indices and values. Its row and entry counts come from those views; the column count is explicit. The producer guarantees valid topology. SpMV and CG consume the same matrix representation without repacking. The current kernels use FP32 values and uint32 indices. SpMV supports all-zero matrices; CG requires a nonempty square SPD matrix.

```cpp
mathurgy::gpu::csr_view a(cols, offsets, columns, values);
auto kernels = mathurgy::gpu::make_cg_pipelines(device, shader_directory, fill);
auto spmv = device.create_pipeline(mathurgy::gpu::kernel::csr_spmv, shader_directory);
mathurgy::gpu::conjugate_gradient solver(device, kernels, spmv, a, tolerance_squared, x);

device.begin();
solver.record_init(b);
for (unsigned i = 0; i < budget; ++i)
    solver.record_step();
solver.record_residual_sq(b, norm_squared);
device.submit();
```

The collection owns the recurrence pipelines, which multiple solvers can share. Convergence uses the recursive residual; explicit recomputation is a diagnostic, not residual certification. Terminal convergence or breakdown preserves the solution and disables subsequent numerical dispatches.

Dense matrices use a pitched matrix view and the `gemv_fp32` pipeline instead. Optional Jacobi preconditioning borrows a resident positive inverse diagonal and the `pcg_init`, `pcg_control` and `pcg_update` pipelines. For short CSR rows, supply the `csr_cg_scalar` pipeline and select `gpu::csr_row_lanes::scalar` as the solver's optional schedule argument. Wider CSR rows use `csr_spmv` with `eight`, `thirty_two` or `workgroup` (default). The Jacobi preconditioner argument follows the schedule. Scalar CSR initialization and independent residual evaluation consume each row product directly; they do not write an intermediate matrix-vector product.

For independent small square systems with common CSR topology, `record_csr_cg_batch` dispatches one resident workgroup per system (1–256 rows). Coefficients, RHS, initial solutions and optional inverse diagonals are contiguous system-major ranges; the status extent determines batch count. Each system terminates independently. Select the same `cg_resident` or `pcg_resident` pipeline as the single-system operation. The `batched-solvers` suite measures 18 configurations per API; rows describe system order, columns describe batch count and iterations reports the sum of completed steps.

The caller retains the collection, borrowed pipelines, buffers and solver through completion. See the installed consumer fixture for upload, readback and convergence checks.

Indexed reductions in `mathurgy/gpu/indexed.hpp` operate on bounded destination indices without mandatory sorting. `indexed_accumulate` performs native uint32 sum (modulo 2^32), minimum or maximum into caller-initialized storage; unreferenced destinations remain unchanged. `indexed_identity` provides the reduction identities. `prepare_indexed` constructs stable destination offsets and incidence in caller-owned host spans. `indexed_reduce` borrows that topology and independent values, overwriting destinations with integer sum/min/max or ordinary FP32 sum (select the corresponding gather pipeline). Empty segments yield the identity. FP32 uses lane-strided incidence order and a fixed workgroup tree. No operation implicitly allocates, sorts, transfers or submits. For long incidence lists, `prepare_indexed_tiles` divides the prepared topology into contiguous tiles of at most 1024 contributions. `indexed_tile_count` gives the caller's partial storage extent. `indexed_reduce_tiled` records the gather and contiguous final reduction into caller-owned scratch, with independent coefficient storage and fixed two-level FP32 reduction order. The optional `indexed_atomic_local_uint` pipeline uses one shared key/value slot per lane, aggregating matching keys and publishing bucket collisions directly without retries or global scratch. The `indexed-reductions` suite measures 360 configurations per API across three input extents, two destination extents and concentrated, dispersed and skewed keys. Variant 0 includes identity fill and atomic accumulation; variant 1 uses resident prepared incidence; variant 2 measures accumulation into preinitialized destinations; variant 3 measures both passes of tiled gathering; variants 4 and 5 measure workgroup-local atomic aggregation with and without identity initialization. Preparation and placement are outside the measured interval.

For narrow CSR SpMM with at most 128 RHS columns, use `spmm<true>` with `csr_spmm_packed`. The ordinary `spmm` uses the full-width schedule.

For explicitly prepared, repeatedly contracted matrices, `gpu::sliced_csr_topology` packs host CSR topology into 32-row slices in entry-major order. Construct upload and device `gpu::sliced_csr_storage` instances, record `record_copy_from`, and retain both through upload completion. Use `pack_values` to write CSR-ordered coefficients into a caller-owned span of `packed_slots()` elements; upload coefficients independently, or record `record_pack_values(device, pack, offsets, source, destination)` with the `csr_pack_sliced` pipeline to transform resident CSR-ordered coefficients into resident packed storage. The borrowed CSR offsets must describe the topology used at preparation. Packing preserves all 32-bit coefficient encodings and leaves padding untouched; it needs no global scratch, allocation or submission. Select `record_pack_values<true>` with `csr_pack_sliced_tiled` for the explicit workgroup-local transpose schedule. Producers may also write directly in the packed layout. Subsequent `record_spmv` operations borrow the packed coefficients and input/output vectors and require no preparation or allocation. The topology can be shared between multiple coefficient allocations and need not be uploaded again when values change. Row order, duplicate entries and scalar row arithmetic are retained; padding is not evaluated. Storage overhead depends on the longest row in each slice, so ordinary CSR remains preferable for some irregular matrices. The `prepared-sparse` benchmark suite measures 120 configurations on uniform, bounded irregular and outlier-heavy matrices: 72 resident contractions (variant 0 is sliced, 1/8/32/128 are direct CSR row widths, and 256 is adaptive CSR), 24 resident coefficient packs and 24 dependent pack-and-contract batches (variant 0 scalar, 1 tiled). Host topology preparation and upload are outside these timing intervals.

For SpMV with predominantly short rows and occasional long outliers, `spmv_adaptive` uses the `csr_spmv_adaptive` pipeline. It groups short rows and cooperatively processes long rows in parallel batches without repacking or global scratch. Fixed-width schedules remain available.

The direct solver interface in `mathurgy/gpu/direct_solve.hpp` provides in-place lower Cholesky factorization, repeated SPD solves using the resident factor, and standalone lower/upper triangular solves with optional transposition. Both factor and RHS accept independent row pitches. A resident `uint32_t` status reports the first invalid pivot; `gpu::no_invalid_pivot` denotes success. Failed factorization does not regularize the input and suppresses subsequent solves using that status.

The reusable CSR transpose interface in `mathurgy/gpu/csr_transpose.hpp` prepares transposed topology and a stable value permutation separately from numerical updates. Sorting workspace can be released after preparation completes. Values can be refreshed without repeating the sort.

## Physical GPU qualification

From a Windows x64 developer shell with Vulkan 1.4 SDK and Slang available:

```powershell
cmake -S . -B build-gpu -A x64 -DMATHURGY_GPU_QUALIFICATION=ON
cmake --build build-gpu --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "GPU build failed" }
.\build-gpu\Release\mathurgy-qualify-d3d12.exe --list
.\build-gpu\Release\mathurgy-qualify-vk.exe --list
.\build-gpu\Release\mathurgy-qualify-d3d12.exe build-gpu/shaders 0
.\build-gpu\Release\mathurgy-qualify-vk.exe build-gpu/shaders 0
```

Select the API-specific adapter indices for the intended physical device. Qualification checks every output against independent references, using exact fixtures and bounded-error cases. See [GPU qualification results](docs/gpu-qualification.md) for numerical and performance evidence, including dependent contractions, graph operators, checkpoint inference and narrow contractions.

Use `--capabilities <adapter-index>` to inspect arithmetic and matrix capabilities. Optional native timestamps separate GPU execution from host recording and completion. A reference-only build has no GPU SDK dependency.

To qualify checkpoint-backed inference, export a CPU reference trajectory with the optional PyTorch tool. See [checkpoint qualification](docs/checkpoint-qualification.md). Native execution does not require Python.

For the optional Vulkan cooperative-matrix experiment:

```powershell
cmake -S . -B build-gpu -DMATHURGY_COOPERATIVE_MATRIX_QUALIFICATION=ON
cmake --build build-gpu --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "GPU build failed" }
foreach ($shader in @("cooperative_fp16", "cooperative_fp16_reference", "cooperative_int8", "cooperative_fp16_blocked", "cooperative_int8_blocked", "gemm_int8", "pack_fp16", "unpack_fp16", "pack_bf16", "unpack_bf16", "crop_fp32")) {
    spirv-val --target-env vulkan1.4 "build-gpu/shaders/$shader.spv"
    if ($LASTEXITCODE -ne 0) { throw "SPIR-V validation failed" }
}
.\build-gpu\Release\mathurgy-qualify-vk.exe --matrix-bounded build-gpu/shaders 0
.\build-gpu\Release\mathurgy-qualify-vk.exe --matrix-int8 build-gpu/shaders 0
.\build-gpu\Release\mathurgy-qualify-vk.exe --matrix-packed build-gpu/shaders 0
```

The experiment explicitly enables the detected FP16/FP32 cooperative matrix configuration. Resident contraction timing excludes conversion and upload; it does not change the optimizer precision contract.

Physical results:

- FP16/FP32 cooperative contraction passed the bounded-error contract (`--matrix-bounded`), but not the exact contract (`--matrix`). Both Slang and independent GLSL controls are included.
- Signed INT8/INT32 contraction and the register-blocked variants passed their respective exact or bounded contracts.
- Resident packing/cropping with arbitrary logical extents passed on Vulkan. Integer-based full-range FP16/BF16 encoding conversion passed on both APIs.

See the [qualification results](docs/gpu-qualification.md) for bounds and measurements.

## Physical AIE qualification

With a working AIE compiler and NPU runtime in the active Python environment:

```sh
python backends/aie/qualify.py --iterations 20
```

The experiment streams balanced INT8 residue channels through native matrix MACs, verifies every INT32 output against independent integer products, and reconstructs exact signed 64-bit operand matrix products on the host. It selects the native matrix geometry at kernel compilation for AIE2 and AIE2P. Output includes warm dispatch and readback timing; reconstruction and initial compilation are excluded from that measurement. Physical qualification requires an attached device.

## Research and experimental instruments

See [research](research/README.md) for numerical methods, literature and qualification requirements. [Experimental instruments](research/experiments/README.md) cover host CRT comparisons, platform collection, native AIE contractions, full-width INT16 matrix accumulation, copy and widening multiplication. Run the evidence collector with `python tools/qualify_hardware.py --target both` from the configured hardware environment.

### Foundation performance

See the [measured foundation baseline](research/experiments/results/gpu-foundation.md) for the physical GPU results, repeatability and performance follow-on.

```powershell
python tools/benchmark_gpu.py --experiment foundation --backend both --runs 3
```

Select `--suite vector`, `ordering`, `gemm`, `gemv`, `sparse`, `iterative` or `direct` to run only that workload group; the default `all` retains the complete matrix. Add `--baseline <evidence-directory>` to compare matching workloads with a successful previous foundation campaign. Comparison CSVs include queue and host wall speedups, recording times and completed iteration ranges. Configuration and capability reports must match; identical reports do not establish identical clocks or system load.

Every sample checks numerical output. Preparation, allocation and validation are outside the measured interval. CSVs separate GPU queue execution, CPU recording, submission/completion and wall time; raw evidence and summaries are retained under `build-evidence`.

| Suite | Workloads |
|---|---|
| `vector` | FP32 vector combinations and dots |
| `ordering` | Exclusive scan and bounded/full-width radix sort |
| `gemm`, `gemv` | Dense contractions, including both GEMV orientations |
| `sparse` | All four CSR SpMV schedules and CSR SpMM |
| `iterative` | CG/PCG initialization plus 32 recorded steps |
| `direct` | Cholesky factorization and repeated-factor solves, timed separately |

The CSV `variant` identifies radix key width, GEMV orientation (0/1), CSR lanes per row or dense CG/PCG (0). For CSR contractions, `inner` is stored entries per row; for CG/PCG it is the recording budget. Completed iterations are reported separately from terminal slots.

The `segmented-schedules` suite compares ordinary and packed segmented sums (variants 0 and 2) and measures the ordinary segmented scan at three segment lengths (15 configurations per API).

The `radix-diagnostic` suite records 65536-key sorts with rotated 8/16/32-bit ordering and isolates the four individual 16-bit digit passes using their actual incoming stable ordering (13 configurations per API). Isolated passes have separate submission boundaries; they are not an additive decomposition of the full sort. All resident storage is provisioned before timing.

The separate `sparse-irregular` suite compares four fixed-width SpMV schedules with the adaptive schedule (variant 0). Its `inner` field identifies isolated long rows (0), clustered long rows (1), or alternating empty and long rows (2).

The `contraction-schedules` suite compares 32/64 GEMM tiles and direct/split column sums and transposed GEMV on identical inputs.

The `resident-solvers` suite compares bounded one-dispatch CSR CG/PCG with the scalar multipass implementation for 64, 129 and 256 rows. `record_csr_cg` uses `cg_resident` (or `record_csr_cg<true>` with `pcg_resident` and a supplied inverse diagonal). Each call initializes from the supplied solution and stops at convergence, breakdown or the budget; it does not retain recurrence storage for continuation.

The separate `iterative-phases` suite measures initialization, one active iteration and 32 terminal slots independently. Each phase validates the initial state, the first iteration against an independent reference, or exact preservation of terminal state and solution. The iteration field counts completed iterations in the measured interval. This suite is excluded from `all` to preserve baseline compatibility.

The optional `solver-completion` and `reduction-completion` suites enable the completion shader build and run the corresponding physical qualification before timing. Solver variants 1, 2 and 3 compare scalar CSR multipass, curvature completion and full iteration completion (72 configurations per API). Reduction variants 0, 1 and 2 compare hierarchical reduction, serial last-arrival gather and cooperative last-arrival gather (18 configurations per API). These experiments require explicit device-scope publication on Vulkan. They remain outside the ordinary campaign; their numerical contracts and timing boundaries are unchanged. The `solver-closeout` suite uses the same optional completion build and qualification. It compares 16, 32 and 64 recorded slots for ordinary and fully fused scalar CSR CG/PCG, plus independent residual evaluation across the ordinary scalar, cooperative CSR and dense schedules (46 configurations per API). Each diagnostic is checked against a double-precision reference and followed by continued convergence; preparation and continuation are outside the timed interval.

The separate `--experiment sparse-lifecycle` measures 102 configurations per API, using the indexed and prepared-sparse workload shapes. Host preparation includes topology validation/construction or coefficient packing and its host allocations; source generation is excluded. Device allocation, upload allocation, staging write, GPU copy, copy recording and submission/completion have separate timing fields. Each placement is checked byte-for-byte outside the timed interval. Reported bytes are logical uploaded payload, plus separately allocated resident scratch; they exclude native heap granularity. Indexed topology variants 0/1/3 use original keys, prepared incidence or tiled incidence; common values are excluded. CSR topology and coefficient phases use variants 0/1 for ordinary/sliced layout. This is a placement study, not a contraction timing or a measure of asynchronous overlapped throughput.

The `--experiment provisioned-execution` study measures 54 configurations per API: dependent four-dispatch vector and dense contraction/residual chains repeated 1, 8 or 32 times. Variants 0/1 provision separate/grouped native buffers, and variant 2 groups two reusable intermediate slots. Arithmetic and dispatch counts are unchanged. Three persistent input arrays are preserved across replay. Logical device, upload, readback and peak live bytes are reported separately; native allocation granularity is excluded. Native provisioning, host-visible allocations, initial staging writes and placement are timed before the warmed resident execution. Each timed chain is verified against an independent exact reference. The measured chain contains no explicit transfer, allocation or intermediate host wait; readback is outside timing. This study is synchronous, not independent in-flight throughput.

The `--experiment inflight-execution` study measures eight independent jobs, each split into two ordered submissions with a cross-submission numerical dependency and explicit final readback. It compares capacities of one, two and four workspaces on a single queue with eight recording contexts (18 configurations per API). Three persistent inputs are shared and each workspace has two reusable intermediate buffers; final readback storage is separate per job. The timed interval includes recording, submission, explicit admission/completion waits and GPU copies to readback; CPU mapping and consumption are timed separately from numerical validation. Reported bytes are logical resident numerical storage, host result capacity and explicit transfer volume, not heap granularity or device traffic. No GPU timestamp is inferred from overlapping host phases. The default is five independent processes per API, with one warmup and three measured samples per case.

The opt-in `--experiment inflight-placement` compares the same workloads with direct final dispatch into host-visible result storage followed by explicit publication (36 configurations per API). Direct cases append `_direct` to the operation name. Persistent inputs, intermediate buffers, arithmetic, submission count and CPU consumption are matched. Direct output removes the final device-to-readback copy. Native host-visible storage must be available; allocation failure is not recovered by staging. The result placement field reports the selected Vulkan memory-type index or D3D12 heap policy. `wall_ms` ends at final queue completion; `host_read_ms` measures the sum of CPU mapping and consumption intervals, excluding independent reference checks. Their sum is delivery cost, not a continuous elapsed interval.

The `--experiment inflight-fusion` study compares two directly published vector chains at the same three extents and workspace capacities (18 configurations per API). The fused chain uses `axpby_add` in each of its two submissions, computing `(alpha*x + beta*y) + z` without an intermediate materialization. It retains one scratch array per workspace instead of two, and reduces logical numerical operand traffic from twelve arrays to eight per job. Both paths retain explicit publication and the same CPU consumption. FP32 contraction is permitted under the ordinary linear combination contract; no coefficient folding is required.

The focused foundation `bandwidth` suite measures 28 configurations per API at 65536, 1048576, 8388608 and 16776960 FP32 elements. Native copy, fill, scale, two- and three-input combinations, sum and dot use existing resident operators with independently checked output. For effective logical bandwidth use respectively 8, 4, 8, 12, 16, 4 and 8 input/output bytes per element divided by queue time (sum and dot exclude their small reduction scratch and scalar output). Allocations, input upload, output initialization and verification are outside timing; repeated measurements may benefit from cache residency. These are operation-specific effective rates, not physical DRAM traffic or a hardware peak guarantee.

Packed segmented sums use four independent 32-lane segment owners per workgroup instead of one 128-lane owner. Select `make_segmented_sum_pipelines<true>` for the packed schedule; the pipeline collection determines dispatch geometry when passed to `segmented_sum`. FP32 accumulation order differs. Both accept arbitrary monotone offset ranges including empty segments.

Use `--suite campaign` for physical and asynchronous qualification followed by all 250 configurations. With `--baseline`, the original 107 configurations are compared against historical evidence; the remaining configurations retain raw timings and summaries for current-revision comparisons.
