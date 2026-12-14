# Experimental instruments

The [GPU arithmetic campaign record](results/gpu-arithmetic.md) summarizes the physically measured results and implementation decisions. The [GPU foundation baseline](results/gpu-foundation.md) records resident primitive and solver performance.

From the repository root:

```sh
python research/experiments/crt.py --samples 1000 --iterations 3
python tools/collect_platform.py --target both --output build-evidence/platform.json
python backends/aie/qualify.py --iterations 20
python backends/aie/characterize.py --blocks 1 16 64 256 --iterations 20
python backends/aie/gemm16.py --blocks 64 --iterations 20
```

CRT is a host comparison of mathematical algorithms; Python timing does not predict accelerator performance. Platform collection requires the selected report utilities on PATH. The AIE programs require a working device compiler and runtime, NumPy and a physical NPU. The characterizer uses alternating input buffers, independently verifies every returned value, and emits individual call/readback samples and median/tail summaries. Copy and multiply transfer equal logical bytes. The timings include runtime dispatch and readback and cannot be interpreted as instruction throughput or physical DRAM bandwidth. First invocation includes any compilation/setup not already cached.

Keep platform and timing output in a local evidence directory. Record the compiler and runtime versions, installed driver, power profile and device architecture with each run. Repeat on AIE2 and AIE2P independently. No host substitution is supported.

## Resident GPU dot benchmarks

From a configured Windows build:

```powershell
python tools/benchmark_gpu.py
```

The runner builds Release, records backend capabilities, and executes three fresh processes per selected physical backend by default (adjust with `--runs`). Backend order alternates between repetitions. Each campaign has its own directory under build-evidence with a manifest, build and capability logs, per-process raw stdout/stderr, clean sample CSVs and per-process and cross-process summaries. Use `--backend d3d12` or `--backend vk` for a single backend; `--adapter` selects the index for the selected backends. The runner rejects incomplete or duplicate sample matrices and retains failed runs. A direct invocation of either qualification executable with `--bench-dot <shader-directory> <adapter-index>` runs the same instrument without evidence collection.

Identical finite dyadic inputs across FP16, BF16 and FP32 permit an exact independent integer reference. The common inputs use full BF16 significands; concentrated and spread exponents exercise band contention. Error reporting uses a binary64 reference approximation, while exact comparison and rounding use the independent integer reference. Ordinary FP32 accumulation, retained exact accumulation, exact accumulation followed by resident FP32 rounding, and isolated resident rounding are separate measurements. Rounding-only measurements prepare the exact accumulator outside the timed region and do not report contraction throughput. Each process performs one warmup and three measured submissions per case, rotating method order. Per-process summaries retain individual sample ranges; the cross-process summary reports the median and range of process medians, plus the overall sample range. Three process medians are a reproducibility check, not a tail estimate or a confidence interval. GPU timestamps bracket the complete resident operation; wall time includes command recording, submission and completion. Allocation, upload, output poisoning, readback and verification are outside both timings. Each result is checked, including retained exact values converted to binary80 without rounding. Raw output contains adapter identification followed by CSV rows. Compare raw samples, process medians, and input product throughput; do not interpret the latter as hardware floating-point instruction throughput.

## D3D12 shader-profile qualification

Use a separate build directory to qualify a lower shader profile without replacing the development artifacts:

```powershell
cmake -S . -B build-sm64 -A x64 -DMATHURGY_GPU_QUALIFICATION=ON -DMATHURGY_VK=OFF -DMATHURGY_DXIL_PROFILE=sm_6_4
cmake --build build-sm64 --config Release --parallel
& .\build-sm64\Release\mathurgy-qualify-d3d12.exe build-sm64/shaders 0
python tools/benchmark_gpu.py --experiment wide-matrix --backend d3d12 --build-dir build-sm64
```

Shader compilation and physical correctness are separate requirements. SM 6.6 remains the default; a successful SM 6.4 build or run on newer hardware alone does not establish support on an SM 6.4-only adapter.

## Exact matrix arithmetic (H3)

```powershell
python tools/benchmark_gpu.py --experiment wide-matrix
```

The common experiment runs on D3D12 and Vulkan using packed signed bytes and tiled general-purpose integer arithmetic. D3D12 additionally measures `packed_dot4`, using four signed packed byte dot products per four logical terms. It encodes operands into shared memory per tile, retains three exact coefficients in registers and writes interleaved INT64 words directly. There are no global encoding or intermediate result allocations. The `packed_dot4_blocked` variant computes four outputs per thread in a 32x32 workgroup tile, reusing encoded operands without adding global scratch. Both use Shader Model 6.4 integer dot instructions, not cooperative matrix instructions; physical acceleration is measured separately from numerical correctness. The instrument compares a direct tiled integer contraction, four balanced-byte contractions, and incremental mixed-radix CRT on identical signed 15-bit operands in packed int16 storage. All results are exact signed int64, independently verified for every submission. K is at most 16384; each signed byte contraction fits int32, and the odd modulus product exceeds twice the maximum absolute result. No quantization is involved.

Encoding, all byte contractions and resident reconstruction are timed together; upload, allocation, poisoning and readback are excluded. Scratch excludes original operands and the common int64 result. The digit path retains two byte planes per operand and one reusable int32 output plane. CRT retains only one byte plane per operand and one reusable int32 output plane regardless of channel count. The output itself holds the incremental reconstruction. This is a baseline for H3, not full floating-point GEMM emulation. The collector records capabilities and runs the instrument in three fresh processes per backend by default. Each case uses one warmup and three measured submissions. Per-process and aggregate summaries include exact-contraction throughput and peak explicit scratch bytes.

To measure the same decomposition and reconstruction with native cooperative INT8 matrix instructions on Vulkan:

```powershell
python tools/benchmark_gpu.py --experiment wide-matrix-cooperative
```

This separate experiment enables the optional matrix shaders and requires physical cooperative INT8 support. It retains the same scalar baseline, input sets, exact numerical contract and scratch accounting. The streamed byte and CRT methods use the blocked cooperative contraction. The additional fused byte method retains three INT32 coefficients per 16x16 subgroup tile, combines the cross products in one coefficient, and reconstructs the exact low and high words before storing them in two contiguous INT32 planes. It uses the same four packed operand planes but no intermediate result plane. The planar result occupies the same number of bytes as interleaved INT64; verification reads both layouts according to their contracts. The experiment does not measure a subsequent conversion to interleaved storage. The `digits_fused_blocked` variant uses two subgroups per 32x32 workgroup tile, each retaining two 16x16 results and reusing B fragments. Both fused strategies have identical numerical and global scratch contracts.

## Full-width significand contractions

```powershell
python tools/benchmark_gpu.py --experiment significand-matrix
python tools/benchmark_gpu.py --experiment significand-matrix-cooperative
```

These experiments compare direct 32-bit integer arithmetic, sixteen signed-byte contractions and streamed CRT for signed FP32 significands stored as INT32 with magnitudes at most 2^24 - 1. The operand generator includes all significand bits, independent signs, extrema and cancellation. At K <= 16384 the exact result magnitude is below 2^62; the direct kernel accumulates three signed radix-65536 coefficients and reconstructs once. The residue method selects from eight pairwise coprime odd moduli with product exceeding twice the result bound and fitting uint64. Full-width digit decomposition uses four balanced bytes per operand, including the sign/carry digit. The cooperative experiment changes only the byte contraction, not the numerical contract. Results are exact interleaved INT64 words. Exponent handling is not included; this is a significand contraction experiment, not arbitrary FP32 GEMM.

Compare native wide arithmetic under the same exact result contract:

```powershell
python tools/benchmark_gpu.py --experiment significand-matrix-native
```

This experiment requires INT64 and FP64 shader arithmetic. It adds a native signed INT64 multiply/accumulate kernel and a mixed native FP64/INT64 kernel to the common significand experiment. Both use the same 16x16 tile, operand buffers and exact interleaved output. The FP64 kernel accumulates 16 exact 48-bit products per partial (magnitude below 2^52), converts the partial to INT64 and accumulates the full result exactly. An unrestricted FP64 sum would not satisfy the contract for the full K range. The additional `native_int64_blocked` control computes four results per thread in a 32x32 tile, retaining four INT64 accumulators. All three have zero explicit global scratch. Vulkan enables the required arithmetic features at device creation; the ordinary experiments do not require them. Timings include wide arithmetic, conversion and tile data movement, rather than measuring isolated instruction throughput. To compare these controls against cooperative byte and CRT contractions in the same process and device, run `python tools/benchmark_gpu.py --experiment significand-matrix-native-cooperative`.

## FP64 significand contractions

```powershell
python tools/benchmark_gpu.py --experiment significand53-matrix
python tools/benchmark_gpu.py --experiment significand53-matrix-cooperative
```

The signed 53-bit significand experiment uses INT64 input storage and exact four-word two's-complement outputs. At K <= 16384 the magnitude is below 2^120, requiring up to 121 signed bits. Direct 32-bit arithmetic deposits 16x16-bit products into signed radix-65536 coefficients, propagating carries every 256 terms. Seven balanced bytes require 49 byte contractions; streamed CRT uses enough pairwise coprime odd moduli to exceed 2^(107 + ceil(log2(K))). Both reuse one INT32 partial plane, with seven encoded planes per operand for digits and one for CRT. The host reference uses independent 16-bit-limb multiplication and signed addition. No native INT64 or FP64 shader arithmetic is required. The common and cooperative variants use the same input distributions and numerical contract. Exponent variation and final floating-point rounding are separate research targets.

The `significand53-matrix-native` and `significand53-matrix-native-cooperative` experiments additionally compare a signed radix-2^27 decomposition using native INT64 accumulation. Each operand has two balanced digits; four products feed three coefficients, normalized every 512 terms into the 128-bit output. Both use the same exact reference and zero global scratch for the direct INT64 path. Native FP64 is not required.

## Numerical studies

```sh
python research/experiments/complex_and_rounding.py
python research/experiments/scientific.py
python research/experiments/single_reduction_cg.py
python research/experiments/placement_model.py
```

The scientific study requires NumPy, SciPy and mpmath. The [single-reduction CG study](results/single-reduction-cg.md) uses NumPy and SciPy to compare finite-precision recurrences. The other two require only Python. Reference output is under [results](results/). These are host mathematical and analytical experiments, not accelerator benchmarks. The solver results may vary with host math-library behavior; they illustrate four individual systems rather than a statistical convergence study. The unsuccessful refinement at condition number 1e9 and loss of positive definiteness after Gram rounding are important numerical constraints.

## Physical evidence collection

```sh
python tools/qualify_hardware.py --target both --iterations 20
```

Use `--target aie` for NPU-only testing or `--target vulkan` for Vulkan inventory. The Vulkan target currently collects capabilities only. Each run creates a new directory under build-evidence containing a manifest, per-stage stdout/stderr, JSON measurements, and the AIE compilation cache. An explicit --output directory must not already exist. Each experiment runs in its own process; failures are retained, independent experiments continue, and the command exits nonzero if any stage fails. A successful process without a qualified physical result is a failure. The first call includes cache-dependent setup, compilation and readback. Warm samples exclude host verification. The full-width INT16 probe uses the same 4×4×8 API microtile on both architectures; AIE2 may lower it to multiple instructions. It tests signed 64-bit accumulator extraction with both low and high words, including results beyond signed INT32. It is not a native instruction cycle measurement.

Capture power mode and background load separately; do not change power settings between comparative runs. Preserve the evidence directory, including failed compilation logs. The remaining GPU execution, tile-cycle, multi-tile scaling, BFP and sharing probes are not covered by this suite.
