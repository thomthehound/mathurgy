# Nonblocking cross-workgroup completion

Each workgroup publishes one disjoint partial and advances a shared arrival counter. The last arrival gathers the partials, publishes the total and resets the counter for the next dispatch. Other groups finish without waiting. The counter is initialized once and successive dispatches must be ordered by the native runtime.

The DXIL implementation uses globally coherent storage, device memory barriers and an interlocked arrival. SPIR-V uses the Vulkan memory model, device-coherent storage and device-scope acquire-release atomic RMW operations. The publication protocol must be established separately for each backend; an atomic increment without publication ordering is insufficient. Every Vulkan producer publishes directly to the shader domain and the final reader acquires from that same domain; no multi-domain availability or visibility chain is required. The reset is ordered against the next use by the inter-dispatch dependency.

The probe retains all partials and verifies every one, the exact modulo-uint32 total, the reset counter and an untouched guard across eight consecutive uses of each allocation. Extents range from one value to 1,048,579 values (4,097 groups). Two final-gather schedules are exercised: the serial leader and a cooperative 128-lane gather. The latter broadcasts the elected group within the workgroup before any lane reads another producer's partial. Each mode executes eight times without reinitializing the counter between modes.

## Physical qualification

The Radeon 8060S (driver 26.11.2) passed all four extents on D3D12 and Vulkan. Each backend completed 32 reductions, including eight repetitions with 4,097 workgroups. Partial results, totals, reset counters and guards matched the independent references. The cooperative gather subsequently passed the same four extents on both APIs, with eight repetitions of each gather schedule per extent (64 dispatches per backend). The counter was reused across both schedules. Fused numerical controllers require separate qualification.

A completion join can combine a global reduction with a scalar continuation decision in the producer dispatch. It cannot launch a new ordinary compute grid. Measure the parallel final gather and fused numerical controllers before integrating the mechanism into production solvers. No inter-workgroup spin or residency assumption is permitted.

Build from a Windows x64 developer shell with Slang, DXC and the Vulkan SDK:

```powershell
cmake -S . -B build-completion -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DMATHURGY_GPU_QUALIFICATION=ON -DMATHURGY_COMPLETION_QUALIFICATION=ON
cmake --build build-completion --target mathurgy-qualify-d3d12 mathurgy-qualify-vk
& .\build-completion\mathurgy-qualify-d3d12.exe --completion .\build-completion\shaders 0
& .\build-completion\mathurgy-qualify-vk.exe --completion .\build-completion\shaders 0
```

For paired timing, run the same executables with `--bench-completion` in place of `--completion`. Six sizes from 1 to 8,388,608 elements compare the production hierarchical sum (variant 0), serial last-arrival gather (1), and cooperative last-arrival gather (2). Each records one warmup and three measured submissions, with the same resident input, no timed allocation or readback, and independent exact verification after every submission. The join variants additionally verify all partials, counter reuse and guards. The CSV uses the foundation timing fields; the benchmark is separate from the historical foundation matrix.

## Fused curvature

The optional scalar CSR CG/PCG curvature pipeline combines the matrix-vector product, global dot reduction and recurrence coefficient control. The existing row reduction and coefficient arithmetic are shared across schedules. The curvature dispatch consumes the row packet and may disable the separate update packet; the final controller retires the row packet on breakdown. One additional four-byte device counter is initialized by a fill dispatch at the start of each recurrence and reset by the elected workgroup; a single tile does not need an arrival operation. An active scalar CSR iteration records four dispatches instead of five. The update, convergence controller and direction passes are unchanged.

## Fused residual and convergence

The full completion schedule shares the existing residual update arithmetic and the curvature completion counter. PCG norm and rho partials occupy consecutive planes in one resource; curvature and independent residual evaluation reuse the first plane. The residual dispatch consumes the row packet, reads the prior state once per group, and joins the norm and preconditioned inner-product partials before publishing the next recurrence state. On convergence or breakdown it requests one direction group. That group retires the row packet without changing the direction. Subsequent terminal slots execute at most one cleanup group; ordinary indirect dispatch cannot retire its own argument allocation. Active iterations record three dispatches, and initialization is identical to the curvature-only schedule.

Run `--curvature` with the same shader directory and adapter to qualify both fused schedules against the ordinary solver, including a partial tile, 65,535 rows, an exact initial solution, zero budget, a single step, negative curvature, repeated terminal steps and restarting a terminal recurrence. Run `--bench-curvature` for paired complete solves and initial, active and terminal phases; variant 1 is ordinary scalar CSR, variant 2 fuses curvature, variant 3 fuses both controllers. These are separate from the foundation campaign.

Vulkan explicitly requires device-scope shader memory model features for this mode. Common kernels retain their existing requirements. Neither probe is installed with the production shader catalog.
