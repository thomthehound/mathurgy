# Architecture

Mathurgy is a numerical computing and compilation library for heterogeneous systems. It provides reusable numerical algorithms without imposing a universal machine model.

## Contracts

- Separate mathematical semantics, numerical representation, storage layout and execution placement.
- Preserve exact, correctly rounded, bounded-error and relaxed contracts as distinct choices. Specify storage and accumulation precision independently.
- Direct3D 12 and Vulkan are peer GPU targets. AIE2, AIE2P and CPU targets have their own execution and scheduling models.
- Share algorithms and shader source where profitable. Backend-specific implementations, specialization and scheduling are permitted under the same contract.
- Resources have explicit device ownership, lifetime and visibility. Transfers, synchronization and representation conversion are explicit operations. Unified physical memory alone does not imply coherence or cross-device interoperability.
- Applications select the facilities they need. Computational primitives do not depend on tensor or neural-model abstractions.
- Qualify correctness independently of performance. Report physical device, driver, compiler, precision, workload, memory traffic and timing boundaries. Software execution is not physical GPU qualification.

## Library boundaries

| Facility | Responsibility |
| --- | --- |
| Core | Numerical formats, representation contracts and host reference arithmetic |
| Runtime | Native resource ownership, queues, command recording, synchronization and profiling |
| D3D12 / Vulkan | Native GPU execution and capabilities |
| AIE | Tile placement, local storage, DMA and accelerator compilation |
| Parallel | Reductions, scans, sorting, compaction, histograms and graph operations |
| Linear algebra | Dense, sparse and structured contractions, factorizations and solvers |
| Tensor | Multidimensional storage, views, layouts and operators |
| Neural | Model execution, differentiation, training and optimizers |
| Compiler | Numerical transformations, specialization, fusion and target-specific lowering |

These boundaries describe responsibilities, not a requirement to create separate targets before they have consumers. The existing numerical research and AIE qualification remain active.

## Implementation sequence

1. Establish equivalent physical GPU execution on both APIs using a shared FP32 contraction and independent host qualification. Compare generated code and native capabilities.
2. Establish persistent resources, explicit transfer and command recording, pipeline ownership and batched submission. Qualify dependent dispatches, synchronization and readback. Separate capability inventory from selected implementations.
3. Implement dense contractions, reductions, normalization, elementwise functions, CSR aggregation and tensor views. Qualify irregular dimensions and numerical error; measure memory and execution separately from compilation.
4. Execute a pretrained graph optimizer entirely on either GPU: normalized gradient/history features, dense encoder, neighbor mean, residual graph block, direction prediction, pooled scale controller and history update. Qualify intermediate and final outputs against independent reference data.
5. Extend primitives for physical energies and analytical gradients, spatial hashing, contact queries and device-produced dispatch arguments. Keep application physics and solver policy outside the library.
6. Add differentiation, batched graph operations and optimizer updates, including mixed precision and explicitly specified gradient transformations.
7. Integrate AIE execution and heterogeneous placement where measured end-to-end costs justify movement and synchronization.

Performance work proceeds alongside each stage. Neither GPU backend is a fallback for the other. Avoid unbounded framework construction: add a reusable facility when a concrete numerical workload requires it.

## GPU qualification

The initial contraction uses row-major FP32 matrices A[M,K] and B[K,N], with C[M,N] = A B. The shared shader uses 16-by-16 tiles and zero-fills out-of-range lanes. Every lane participates in the tile barriers. For finite bounded normal inputs, the reference compares against double-precision accumulation with a conservative FP32 rounding bound; binary-exact fixtures require exact output.

The native contraction libraries expose device-owned buffers, explicit staging copies, command recording and blocking submission. Buffers and pipelines persist across submissions; callers retain resources until completion. The two backends use native resource transitions and access dependencies. Vulkan recording capacity is explicit. Dependent contractions use device-local intermediate storage without host access. Qualification checks single contractions and repeated dependent contractions with persistent weights. The current libraries are contraction-specific; general pipeline binding, native profiling, asynchronous submission and optimized matrix instructions remain outstanding.

See [numerical research](../research/README.md) for precision contracts, experimental methods and accelerator representation studies.
