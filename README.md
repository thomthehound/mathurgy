# Mathurgy

Numerical computing and compilation for heterogeneous architectures.

Mathurgy separates numerical semantics from execution representation and physical placement for scientific computing, graphics, machine learning and numerical optimization. Direct3D 12, Vulkan, AIE2 (XDNA1), AIE2P (XDNA2) and CPU execution are first-class targets. Mathematical contracts are shared; execution strategies are native to each architecture. The research objective is to make numerical computations practical even on hardware without direct support for their required precision or operations, using representation transformations, mathematical reformulation and hardware-native execution. Mathurgy seeks to exploit the full set of available computational resources, including older instruction sets and specialized accelerators, wherever their measured contribution improves the chosen workload. See [architecture](docs/architecture.md) for library boundaries and implementation milestones.

## Goals

- General numerical operations and representations usable independently of application domains.
- Native, independently selectable execution targets; no mandatory tensor framework or compiler.
- Measured algorithm and resource selection under explicit numerical contracts, including methods that exceed native arithmetic capabilities.
- Reusable library interfaces, with domain compositions serving as qualification workloads rather than defining the core.
- Familiar, concise and composable numerical APIs with predictable names, types and argument order. Common operations should be straightforward to invoke without sacrificing explicit numerical or execution control.
- Low integration friction and competitive end-to-end performance; no mandatory framework, hidden data movement or avoidable execution overhead.

## Implemented

- Binary16, bfloat16, binary32, binary64 and binary80 format descriptors and canonical split encodings.
- Exact unsigned 64-bit significand multiplication using 16-bit limbs.
- Reference addition, subtraction, multiplication, fused multiply-add and interformat conversion with round-to-nearest-even, gradual underflow, signed zeros, infinities, canonical quiet NaNs and per-operation exception flags.
- AIE architecture capability selection for block-floating-point execution.
- Native Direct3D 12 and Vulkan compute libraries with persistent buffers, explicit staging copies, pipeline-specific bindings and batched dispatch; tiled FP32 contraction, plain and affine row normalization, bias/activation, residual addition, CSR neighbor mean, masked RMS, history feature assembly, column pooling, adaptive step scaling and a resident single-block graph optimizer.
- Full-range FP16/BF16 encoding conversion on both GPU APIs; hierarchical uint32 exclusive scan with device total and stable stream compaction, physically qualified on both APIs; hierarchical and segmented uint32 reductions and bounded-key histograms also physically qualified; stable key/payload comparison-network and radix sorting also physically qualified. Device-resident COO-to-row-grouped-CSR construction and FP32 SpMV are physically qualified; segmented exclusive scan and adjacent-key run encoding are physically qualified. Native indirect dispatch with device-generated dimensions is physically qualified; dynamic segmented reduction and composed uint32 reduce-by-key are physically qualified. FP32 sum, dot product, segmented sum and reduce-by-key are physically qualified. Resident indexed Hookean energy and analytic gradient evaluation are physically qualified on both APIs.
- Exact finite FP16, BF16 and FP32 dot products with resident FP32 rounding. Exact compact signed 24-bit and 53-bit significand contractions produce INT64 and 128-bit results respectively; explicit limb32 or native INT64 execution uses no global scratch. See [numerical research results](research/experiments/results/gpu-arithmetic.md) for measured strategy tradeoffs.

The reference implementation runs on the host. The host reference and device kernels are qualified separately. Initial FP32 contraction qualification passed on the Radeon 8060S using both GPU APIs; see [GPU qualification results](docs/gpu-qualification.md). General numerical compiler lowering is not implemented.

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

The D3D12 build does not require the Vulkan SDK. The default DXIL profile is Shader Model 6.6. Shader Model 6.4 can be selected with `-DMATHURGY_DXIL_PROFILE=sm_6_4` in a separate build directory for compatibility qualification; it is not yet a qualified minimum. Select `MATHURGY_VK=ON` instead for a Vulkan-only library build (Vulkan 1.4 SDK required; runtime requires Vulkan 1.3 with VK_KHR_push_descriptor or Vulkan 1.4). Both options may be enabled. With `MATHURGY_GPU_QUALIFICATION=ON`, the backend options default to ON on a fresh configuration; only selected backends build qualification executables.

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

Set `CMAKE_PREFIX_PATH` to the installation prefix. Request `vk` instead for that backend, or both when needed. The core and AIE interface targets are available independently; a core-only or D3D12-only consumer does not discover Vulkan, even when the package includes Vulkan. A Vulkan consumer needs the Vulkan loader development files for linking. The installation exposes `mathurgy_SHADER_DIR` when a GPU component is requested. It contains precompiled numerical artifacts, not qualification controls. Use this directory during development or deploy the required artifacts with the application and pass their directory when creating pipelines. No shader compiler is needed by the installed consumer.

The independent consumer fixture builds against the installation rather than the source tree and exercises dependent contraction/reduction, exact significand contraction and resident CG:

```powershell
cmake -S tests/consumer -B build-consumer -A x64 `
    "-DCMAKE_PREFIX_PATH=$PWD/build-install" `
    -DMATHURGY_CONSUMER_TARGET=d3d12 -DMATHURGY_TEST_ADAPTER=0
cmake --build build-consumer --config Release --parallel
ctest --test-dir build-consumer -C Release --output-on-failure
```

Select `vk` or `core` with a separate consumer build directory to exercise those components. Contiguous typed views borrow existing allocations and expose logical subranges for GEMM, native dispatch and partial copies. Explicit `gpu::memory::host_visible` allocations support scoped native CPU mappings (`buffer.map<gpu::host_access::write>(offset, bytes)`, `read` or `read_write`). Complete host access before recording. After the last GPU write, call `device.publish_host(buffer)` and complete submission before mapping for CPU access. The allocation requires compatible native memory properties and fails if unavailable. Vulkan requires host-visible coherent memory; use its capability report and the buffer's `memory_type_index()` to inspect actual locality and CPU caching. Ordinary device memory remains independently selectable. Vulkan accepts an optional exact native memory-type index at allocation; unspecified readback placement prefers host-cached compatible memory. D3D12 exposes `allocate_host_visible(bytes, host_cache::write_back)` and `host_cache::write_combine` for explicit L0 cache selection. Unsupported requests fail at native allocation; no substitution occurs. Both native devices accept an adapter index and optional in-flight recording context count. Vulkan uses push descriptors and push constants; neither backend requires an application-provided dispatch or descriptor budget. The default is one context; request more at device creation for overlapping CPU recording and GPU execution. `submit_async()` returns a queue-local submission number, `ready(number)` polls completion, and `wait(number)` waits explicitly. `try_begin()` returns false when all contexts are occupied; `begin()` reports exhaustion as an error, never a hidden wait. `submit()` remains the blocking convenience. Retain allocations and pipelines and avoid conflicting host access until the corresponding submissions complete. Optional `gpu::workspace_pool` constructs a fixed number of caller-defined workspaces (individual buffers or compound numerical scratch) once. `try_acquire()` borrows available storage without waiting or allocating; `retire(workspace, submission)` returns it for reuse after its last dependent submission. Supply zero only when there are no recorded or outstanding uses. Persistent allocations need no pool. The shared `row_major_layout` describes logical rows, columns and row pitch independently of the execution target. GPU matrix views use it for bit-preserving 32-bit strided copy and tiled transpose, and direct FP32 row reduction. Padding remains untouched; no contiguous temporary is required. Native `device.allocate_group(sizes)` creates independently bindable device buffers in one native allocation. Each buffer retains the shared heap lifetime; buffers occupy disjoint native-aligned ranges and use ordinary resource synchronization. No pool, aliasing or per-dispatch reference counting is involved. FP32 `gpu::axpby` and `gpu::axpby_inplace` accept typed vector views and either immediate coefficients or single-element device views. Resident dot products and reductions can feed vector updates directly; in-place updates need no temporary vector. The initial unpreconditioned FP32 CSR conjugate-gradient recurrence keeps solution, search direction, residual and coefficients resident. Callers record initialization and bounded iteration batches, then inspect the resident iteration state after completion. Terminal convergence or breakdown preserves the solution and disables subsequent numerical dispatches within the recorded iteration budget. Convergence refers to the recursive residual. An explicit resident recomputation of the squared FP32 residual is available without restarting the recurrence; this is a diagnostic, not residual certification. Additional strided operators and multiple native queues are subsequent integration work.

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

Pass `gpu::matrix_op::transpose` for either input operation to consume its transposed orientation without a copy. The destination remains row-major.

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

The collection owns the recurrence pipelines; multiple solvers and other operations can share them. Dense matrices use a pitched matrix view and the `gemv_fp32` pipeline instead. Optional Jacobi preconditioning borrows a resident positive inverse diagonal and the `pcg_init`, `pcg_control` and `pcg_update` pipelines. For short CSR rows, supply the `csr_cg_scalar` pipeline and select `gpu::csr_row_lanes::scalar` as the solver's optional schedule argument. Wider CSR rows use `csr_spmv` with `eight`, `thirty_two` or `workgroup` (default). The Jacobi preconditioner argument follows the schedule. The caller retains the collection, borrowed pipelines, buffers and solver through completion. See the installed consumer fixture for upload, readback and convergence checks.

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

Select the adapter indices reported for the intended physical GPU; the indices are API-specific. Each executable checks all output elements against an independent double-precision reference with exact fixtures and bounded-error cases. Dependent contractions with persistent weights passed on both physical GPU backends. Mixed-pipeline contraction and row normalization also passed on both APIs. The residual graph block, activations and optimizer-specific operators also passed. Three successive complete graph optimizer inferences passed on both physical APIs using deterministic weights. Checkpoint-backed inference passed on both physical APIs with fused epilogues. Specialized three-column and single-row contractions passed physical qualification through 16385 vertices. The dense FP32 contraction uses a 32-by-32 register-blocked output tile on both APIs. Strided operands load along their physical contiguous dimension. Use either executable with `--capabilities <adapter-index>` to inspect native arithmetic and matrix capability exposure. Optional native timestamp profiling measures resident inference separately from host recording and completion. Qualification supports either selected GPU backend or both; the reference-only build has no GPU SDK dependency.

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

This experiment requires the detected FP16/FP32 cooperative matrix configuration and explicitly enables its device features. It compares exact contractions of representable FP16 values with equivalent FP32 contractions, including resident execution timings. It excludes input conversion and upload, and does not change the optimizer precision contract. The experiment uses Slang and an independent GLSL control compiled with glslang from the Vulkan SDK. The exact diagnostic contract failed on the physical adapter. Use `--matrix-bounded` in place of `--matrix` to explicitly test a separate FP32-style componentwise error envelope before timing. Exact discrepancies are still reported; the exact contract remains unchanged. Bounded cooperative execution passed on the physical adapter; exact floating-point execution remains unqualified. The separate signed INT8/INT32 experiment passed exact integer qualification. Both matrix experiments also compare a register-blocked variant on compatible dimensions; both variants passed on the physical adapter. The resident packing and cropping experiment exercises arbitrary logical extents with explicit FP16 conversion; the initial FP16 resident conversion path passed on Vulkan. Full-range FP16/BF16 packing and unpacking use integer encodings and passed physical qualification on both APIs.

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

The resident benchmark covers FP32 vector combinations, dots, exclusive scans, bounded and full-width radix sorts, GEMM, GEMV in both orientations, all four CSR SpMV schedules, CSR SpMM, CG/PCG, Cholesky factorization and repeated-factor solves. Every sample checks the numerical output; input preparation, allocation and validation are outside the measured interval. The CSV separates native GPU queue time, CPU recording, submission/completion and total host wall time. Raw logs, capability reports and per-run/aggregate summaries are retained under `build-evidence`. The `variant` field identifies radix key width, GEMV transpose (0 or 1), or SpMV lanes per row. For standalone CSR contractions, `inner` is the number of stored entries per row. CG/PCG uses initialization and a fixed 32-step recording budget (the `inner` field); `variant` selects dense (0) or CSR lanes per row. Actual completed iterations are recorded separately; terminal packets are included in the measured batch. Cholesky factorization and solves use separate timings with the factor retained for subsequent right-hand sides.

The separate `--suite iterative-phases` measures initialization, one active iteration and 32 terminal iteration slots independently for the same CG/PCG configurations. Preparation and observation are outside the measured interval. The phase samples validate the zero initial solution and residual, the first iteration against an independent reference, or exact preservation of the converged solution and public state. The iteration field reports iterations completed during the measured phase (0, 1 or 0 respectively). This suite is excluded from `all` to retain compatibility with the foundation baseline.
