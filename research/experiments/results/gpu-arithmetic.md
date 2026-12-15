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

## Dedicated compute queue recalibration

The 2026-12-15 Release repeat passes 209 stages across 17
campaigns, 741 campaign/configuration combinations and 11115
measured samples. Each campaign has five measured processes
with three samples per configuration, preceded by matching
warm-up processes. All 110 Vulkan benchmark and warm-up
processes select family 1, flags 14, 64-bit timestamps. Error
logs are empty. GPU and wall medians independently recomputed
from raw samples agree with the summaries. Hardware TDP is
not recorded in the manifests.

### Exact dot products

8388608 terms, spread exponents; median GPU milliseconds:

| API | Format | Ordinary | Exact retained | Exact + FP32 round |
| --- | --- | ---: | ---: | ---: |
| D3D12 | FP16 | 0.06216 | 0.08028 | 0.08100 |
| D3D12 | BF16 | 0.05912 | 0.09248 | 0.10480 |
| D3D12 | FP32 | 0.29268 | 0.43508 | 0.44644 |
| Vulkan | FP16 | 0.05724 | 0.06988 | 0.07168 |
| Vulkan | BF16 | 0.06012 | 0.09296 | 0.09900 |
| Vulkan | FP32 | 0.29500 | 0.41576 | 0.42736 |

All retained exact dot results have zero reported absolute
error. The largest spread FP32 ordinary error is 0.017731
on both APIs versus 0.013519 after correct rounding.
For this fixture exact retention costs 1.22–1.55 times the
ordinary Vulkan GPU interval. FP16 exact plus rounding
now takes 0.07168 ms rather than the historical 0.10324 ms.
The timing advantage of ordinary arithmetic does not permit
substitution where exact accumulation or rounding is required.

### Exact significand contraction

512 cubed, pattern 0, GPU milliseconds:

| Operand contract / method | D3D12 | Vulkan ordinary | Vulkan cooperative |
| --- | ---: | ---: | ---: |
| INT15 scalar | 0.17332 | 0.16220 | 0.16264 |
| INT15 packed dot4 / cooperative blocked fusion | 0.06140 | — | 0.05844 |
| INT15 CRT | 0.73196 | 0.65216 | 0.11940 |
| 24-bit limb32 | 0.73584 | 0.68176 | 0.68052 |
| 24-bit INT64 | 0.45292 | 0.10536 | 0.10480 |
| 24-bit blocked INT64 | 0.43656 | 0.08536 | 0.08504 |
| 24-bit FP64 partial + INT64 | 2.07180 | 2.28820 | 2.28908 |
| 24-bit byte decomposition | 2.27068 | 1.98496 | 0.29488 |
| 24-bit CRT | 1.23008 | 1.11052 | 0.20612 |
| 53-bit limb32 | 2.62200 | 1.75396 | 1.74188 |
| 53-bit INT64 | 1.80956 | 0.35620 | 0.34532 |
| 53-bit byte decomposition | 7.41052 | 6.49000 | 1.20724 |
| 53-bit CRT | 2.61548 | 2.32436 | 0.61456 |

The 24- and 53-bit rows use the combined native experiments.
Native INT64 wins all nine 53-bit shape/pattern cases in
each configuration and API. For 24-bit, the direct INT64
schedule wins seven and blocked INT64 wins two in each
configuration (512 cubed and 1024 by 1024 by 96). At
32 by 32 by 16384, blocking loses on both APIs.
Native 53-bit arithmetic remains approximately five times
faster on Vulkan than D3D12 at 512 cubed. The native methods
require no global scratch; cooperative CRT still reduces
scratch and arithmetic relative to byte decomposition.
Its 53-bit 512-cubed cost exceeds native INT64 by 1.78 times
in the same cooperative configuration. Re-evaluate retained
residues, wider outputs and targets with different arithmetic
resources rather than generalizing the current ranking.

The historical 53-bit native INT64 ordinary/cooperative
Vulkan ratio of 1.87 at 512 cubed falls to 1.032. Across all
matched native methods, ordinary/cooperative median ratios
are 0.987–1.010 (24-bit) and 0.989–1.032 (53-bit).
Cooperative byte and residue methods retain large benefits
from matrix execution, whereas general-compute native
methods no longer show the former configuration disparity.
The comparison is across separate campaigns, not a causal
isolation of queue selection from all other operating
conditions.

Forty-two of 741 campaign/configuration combinations have
process-median max/min ratios above 1.10. In particular,
53-bit limb32 at 1024 by 1024 by 96 retains separated
timing bands on Vulkan with and without cooperative support,
and substantial variability on D3D12. See the
[open timing investigations](gpu-foundation.md#open-execution-timing-investigations-after-queue-correction).
These observations supersede the historical cost calibration
without changing numerical contracts or establishing
device-independent selection thresholds.
