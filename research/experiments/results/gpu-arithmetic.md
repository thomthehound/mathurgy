# GPU arithmetic campaign — December 2026

## Environment and method

Physical AMD Radeon 8060S, Windows 11 build 26300, Release, D3D12 SM 6.6 and Vulkan device API 1.4.359. D3D12 reports SM 6.8 and FP64/INT64 support; Vulkan additionally exposes signed INT8 cooperative matrices with INT32 accumulation. See the [qualification record](../../../docs/gpu-qualification.md) for the initial toolchain and driver record. The benchmark manifests identify the revision and actual commands; the later manifests do not independently record every compiler and driver version.

Results below are medians of three process medians, each with one warmup and three timed submissions. GPU times include resident encoding, contraction and reconstruction; allocations, upload, poisoning, readback and host verification are excluded. Wall samples remain separate. Every returned integer contraction result was compared with an independent exact reference. These timings characterize the complete kernels, not isolated instruction throughput or a universal dispatch policy.

## Dot products

8,388,608 terms, spread exponents, identical finite dyadic inputs (common eight-bit significands); milliseconds.

| API | Format | Ordinary | Exact retained | Exact + FP32 round |
| --- | --- | ---: | ---: | ---: |
| D3D12 | FP16 | 0.06284 | 0.07744 | 0.07876 |
| D3D12 | BF16 | 0.07096 | 0.09732 | 0.11072 |
| D3D12 | FP32 | 0.29400 | 0.43360 | 0.44460 |
| Vulkan | FP16 | 0.06964 | 0.07316 | 0.10324 |
| Vulkan | BF16 | 0.06424 | 0.10156 | 0.11164 |
| Vulkan | FP32 | 0.28388 | 0.40028 | 0.40312 |

The FP32 ordinary absolute error was 0.201019; correctly rounded FP32 error was 0.013519, and retained exact results had zero error. On this distribution ordinary narrow inputs already produced the same rounded value. One Vulkan process was slower across several narrow contraction methods; isolated rounding was stable. Full-significand and catastrophic-cancellation performance remain uncharacterized by this benchmark.

FP16 fixed-point accumulation, BF16/FP32 exponent bands, deferred carry reduction and resident rounding are retained as distinct numerical facilities. Do not replace exact operations with ordinary reduction on the basis of timing.

## Exact matrix contractions

Shape M=N=K=512, random signed inputs, milliseconds. The Vulkan byte decomposition, streamed CRT and cooperative fusion measurements use the matrix engine; the direct, native wide and D3D12 measurements use general compute. Integer output widths are 64 bits for 15/24-bit cases and 128 bits for 53-bit cases.

| Magnitude/operand contract | Method | D3D12 | Vulkan |
| --- | --- | ---: | ---: |
| Signed INT15 | Direct integer | 0.17468 | 0.16484 |
| Signed INT15 | Packed dot4 / cooperative blocked fusion | 0.06264 | 0.05892 |
| Signed INT15 | Streamed CRT | 0.73356 | 0.11968 |
| 24-bit magnitude | Limb32 | 0.78832 | 0.67996 |
| 24-bit magnitude | INT64 | 0.45272 | 0.10352 |
| 24-bit magnitude | Blocked INT64 | 0.49864 | 0.08368 |
| 24-bit magnitude | FP64 partial + INT64 | 2.07312 | 2.28868 |
| 24-bit magnitude | Byte decomposition | 2.28652 | 0.29404 |
| 24-bit magnitude | Streamed CRT | 1.23408 | 0.20600 |
| 53-bit magnitude | Limb32 | 2.61716 | 1.74040 |
| 53-bit magnitude | Radix-2^27 INT64 | 1.79788 | 0.34640 |
| 53-bit magnitude | Byte decomposition | 7.49864 | 1.20084 |
| 53-bit magnitude | Streamed CRT | 2.60412 | 0.61288 |

These are separate campaigns for each precision, not a single simultaneous comparison. For the final 53-bit native comparison, all nine processes and 972 measured samples passed. Vulkan native INT64 also measured 0.64876 ms on the noncooperative device configuration at the same shape; the cause of this configuration-dependent difference is not established. Do not assume the cooperative-device result transfers to other configurations.

At 53 bits, K=16384 requires up to 121 signed accumulator bits. Both direct strategies use zero explicit global scratch. At 512 cubed, 49 balanced-byte contractions use 4.5 MiB of scratch; streamed CRT uses 16 channels and 1.5 MiB. Both exclude original inputs and the exact output. The radix-2^27 path uses four signed wide products and three coefficients, with normalization outside the inner loop. Native INT64 is faster than CRT at every shape in the final combined experiment. The INT64/FP64 disparity is not evidence of a specific physical implementation or compiler defect.

## Decisions and remaining research

- Retain the explicit numerical contracts and the typed, allocation-free direct significand interface. Native INT64 is the preferred candidate on this adapter where supported; do not select arithmetic solely by API version or advertised precision. Keep the limb32 implementation for configurations with different capabilities.
- Blocking is workload- and backend-dependent. For 24-bit Vulkan, the 512-square case benefits, but small-output and long-K cases regress; D3D12 generally does not benefit from the tested blocked INT64 variant. Do not hardcode measured shape thresholds from one GPU.
- Packed integer dots and cooperative matrix fusion benefit narrow exact integer contractions. The former requires no global encoding planes; the latter avoids intermediate output planes but retains encoded operands. Keep the experimental controls rather than expose every variant as a separate public numerical API.
- CRT reduces contraction count and scratch growth relative to balanced bytes but encoding and reconstruction dominate some workloads. Revisit for wider-than-128-bit results, persistent residues, complex contractions, and accelerators with efficient narrow MACs but weak wide arithmetic. No universal CRT speedup is established.
- Actual exponent bounds, block scaling and representation retention are necessary to extend these results to general floating-point matrices. Significand contraction is not arbitrary FP64 GEMM; exact rounding, exponent variation and conversion costs must be qualified separately.
- Inspect generated DXIL, SPIR-V and machine ISA to establish the cause of the native INT64 API gap. Do not introduce compiler-specific workarounds without that evidence. AIE2/AIE2P arithmetic and accumulator characterization remains independent work.
- Resume general numerical primitives, sparse and dense composition, and native accelerator integration. Keep research instruments reproducible, without adding automatic strategy selection or speculative compatibility paths.
