# Mathurgy

Numerical computing and compilation for heterogeneous architectures.

Mathurgy separates numerical semantics from execution representations for scientific computing and graphics. AIE2 (XDNA1) and AIE2P (XDNA2) are initial accelerator targets. Architecture-specific execution is selected by capability; AIE2P optimizations need not be available on AIE2.

## Implemented

- Binary16, bfloat16, binary32, binary64 and binary80 format descriptors and canonical split encodings.
- Exact unsigned 64-bit significand multiplication using 16-bit limbs.
- Reference addition, subtraction, multiplication, fused multiply-add and interformat conversion with round-to-nearest-even, gradual underflow, signed zeros, infinities, canonical quiet NaNs and per-operation exception flags.
- AIE architecture capability selection for block-floating-point execution.

The reference implementation runs on the host. Device execution and compiler lowering are not implemented.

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
