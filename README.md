# Mathurgy

Numerical computing and compilation for heterogeneous architectures.

Mathurgy separates numerical semantics from execution representations for scientific computing and graphics. AIE2 (XDNA1) and AIE2P (XDNA2) are initial accelerator targets. Architecture-specific execution is selected by capability; AIE2P optimizations need not be available on AIE2.

## Implemented

- Binary16, bfloat16, binary32, binary64 and binary80 format descriptors and canonical split encodings.
- Exact unsigned 64-bit significand multiplication using 16-bit limbs.
- Reference addition, subtraction, multiplication, fused multiply-add and interformat conversion with round-to-nearest-even, gradual underflow, signed zeros, infinities, canonical quiet NaNs and per-operation exception flags.
- AIE architecture capability selection for block-floating-point execution.

The reference implementation runs on the host. The host reference and device kernels are qualified separately. General numerical compiler lowering is not implemented.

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

## Physical AIE qualification

With a working AIE compiler and NPU runtime in the active Python environment:

```sh
python backends/aie/qualify.py --iterations 20
```

The experiment streams balanced INT8 residue channels through native matrix MACs, verifies every INT32 output against independent integer products, and reconstructs exact signed 64-bit operand matrix products on the host. It selects the native matrix geometry at kernel compilation for AIE2 and AIE2P. Output includes warm dispatch and readback timing; reconstruction and initial compilation are excluded from that measurement. Physical qualification requires an attached device.

## Research and experimental instruments

See [research](research/README.md) for numerical methods, literature and qualification requirements. [Experimental instruments](research/experiments/README.md) cover host CRT comparisons, platform collection, native AIE contractions, full-width INT16 matrix accumulation, copy and widening multiplication. Run the evidence collector with `python tools/qualify_hardware.py --target both` from the configured hardware environment.
