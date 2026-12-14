# Native device-driven numerical execution

The ordinary dispatch contract establishes global phase boundaries through command recording. A graph execution contract instead admits bounded tasks on the device. A task owns its output region and publishes completion before dependent tasks may execute. No workgroup waits for a different workgroup to become resident.

## Qualification

The D3D12 experiment exercises native graph entry, a grid-wide completion join, residual-dependent continuation, and termination at a supplied budget. Each round applies an exact unsigned recurrence to up to 32,768 values across up to 256 workgroups. The final group consumes all published partials, then enqueues the next round with a shift derived from the global residual or publishes the result. Thus later arithmetic depends on the entire preceding grid, not merely the local lane. The trace of completed rounds and untouched trailing slots are verified against an independent scalar reference. Repeated dispatches also exercise reuse of the driver-reported minimum graph backing allocation. A zero budget performs no rounds; the reported residual is then zero by the experiment's convention.

Build explicitly with Windows x64 SDK headers providing work graphs and a DXC compiler supporting library shader model 6.8:

```powershell
cmake -S . -B build-work-graph -A x64 -DBUILD_TESTING=OFF -DMATHURGY_WORK_GRAPH_QUALIFICATION=ON
cmake --build build-work-graph --config Release --target mathurgy-work-graph
& .\build-work-graph\Release\mathurgy-work-graph.exe .\build-work-graph\shaders\work_graph_recurrence.dxil 0
```

An unsupported adapter, state-object creation failure, or numerical mismatch fails qualification. The experiment builds independently of Slang, the production GPU runtimes and the common shader profile.

## Physical capability

On the Radeon 8060S, driver 32.0.32029.2010 (26.11.2), Windows build 26300, inbox runtime 10.0.26100.10068: the host and shader compiled, but the D3D12 work-graph tier was unsupported. The Vulkan driver did not advertise shader enqueue. Native graph execution remains unqualified on this adapter; ordinary compute qualification is independent.

## Extension to numerical execution

A reusable execution contract must describe the task domain, disjoint writes, dependency completion and bounded continuation. Graph-private payloads and backing memory remain native execution storage; matrix representation and numerical accuracy remain independent.

The next qualification target is a multistage recurrence with persistent vectors and globally reduced coefficients. A grid-wide join is not a barrier that all producer groups wait at: only the final producer schedules the continuation. D3D12 graph recursion permits bounded self-continuation; a sequence containing distinct phases needs explicit bounded graph topology or a phase carried in a self-recursive node. The bound must be established before dispatch.

Vulkan compute dispatch does not provide a portable device-side recursive enqueue contract. Shader enqueue is an optional provisional capability, and generated indirect commands are not a general data-dependent continuation mechanism. Do not substitute inter-workgroup spin barriers or assume simultaneous residency. Qualify any native graph mechanism independently before exposing it through a common numerical execution interface.
