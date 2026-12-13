# Checkpoint qualification

The single-block graph optimizer accepts FP32 arrays in native row-major input-by-output layout. The offline exporter accepts a PyTorch parameter dictionary, or an explicitly selected dictionary within a checkpoint. It validates exact parameter names, shapes and finite values, transposes dense weights, and evaluates a CPU reference using framework operators. The fixture contains weights, CSR topology, initial history, gradient inputs and reference outputs. Native executables consume the fixture without a framework dependency.

```powershell
python tools/gpu/export_optimizer_fixture.py checkpoint.pt build-gpu/optimizer.bin --state-key network
.\build-gpu\Release\mathurgy-qualify-d3d12.exe build-gpu/shaders 0 build-gpu/optimizer.bin
.\build-gpu\Release\mathurgy-qualify-vulkan.exe build-gpu/shaders 0 build-gpu/optimizer.bin
```

Omit `--state-key` for a bare parameter dictionary. The exporter requires CPU PyTorch and NumPy. It accepts `--rows` and `--steps` to vary the trajectory size. The checkpoint must contain exactly the single-block parameter set: two input encoder linear layers, a projection, a 4x expansion/contraction MLP, three affine normalization layers and two two-layer output heads. Weights are converted to FP32 for both reference and device execution.

The trajectory accepts each proposed displacement as the next update history; the actual solver may accept a different displacement. The raw masked gradient must match exactly, log scale absolute error must not exceed 1e-4, and proposal absolute error divided by the reference step scale must not exceed 2e-4. All outputs must be finite. These are bounded-error inference checks, not bitwise equivalence or performance measurements.

The fixture is a qualification transport, not a production model format. Its little-endian layout is four magic bytes MGOP, four uint32 values (rows, width, edge count, steps), FP32 parameter arrays in the order specified by the exporter, uint32 row offsets, neighbor indices and pin mask, then FP32 previous gradient, previous update and three log scales. Each step contains gradient, expected raw gradient, expected proposal and three expected log scales.

## Resident execution timing

Append `--benchmark` after the fixture path to either native executable. After the final qualified step, the instrument repeats that step with fixed inputs and history: three warmups and 21 measured submissions. It reports minimum, median and maximum GPU timestamp intervals and host recording/submission/completion wall times, in milliseconds. Weights, topology and scratch storage remain resident. Input upload, output readback, pipeline creation and CPU reference evaluation are excluded; native barriers and query instrumentation remain included in the measured execution. The final replay must satisfy the same independent reference bounds as the qualified trajectory. This is a single-graph latency experiment, not a throughput benchmark.
