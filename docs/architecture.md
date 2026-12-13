# Architecture

Mathurgy is a numerical computing and compilation library for heterogeneous systems. It provides reusable numerical algorithms without imposing a universal machine model. Its research mission is to extend the practical computational capabilities of hardware beyond its native numerical instructions, while preserving specified accuracy and minimizing end-to-end cost.

## Contracts

- Separate mathematical semantics, numerical representation, storage layout and execution placement.
- Preserve exact, correctly rounded, bounded-error and relaxed contracts as distinct choices. Specify storage and accumulation precision independently.
- Direct3D 12 and Vulkan are peer GPU targets. AIE2, AIE2P and CPU targets have their own execution and scheduling models.
- Treat instruction sets, execution units, matrix engines, local memories and data-movement engines as candidate resources, regardless of age or conventional purpose. Distinguish exposed instructions from physically independent resources; establish actual availability, contention and numerical behavior.
- Share algorithms and shader source where profitable. Backend-specific implementations, specialization and scheduling are permitted under the same contract.
- Resources have explicit device ownership, lifetime and visibility. Transfers, synchronization and representation conversion are explicit operations. Unified physical memory alone does not imply coherence or cross-device interoperability.
- Applications control eligible devices, resource use and numerical requirements. Placement may use one resource or coordinate several; unused hardware alone does not justify additional work or transfers.
- Applications select the facilities they need. Computational primitives do not depend on tensor or neural-model abstractions.
- Distinguish build target, detected runtime capabilities and qualified implementation choices. Native builds can collect local capability evidence; cross-builds use explicit target specifications rather than host probes. Capability discovery occurs outside numerical hot paths.
- Qualify correctness independently of performance. Initial performance evidence establishes a floor; favor straightforward efficient execution while building complete numerical facilities, and optimize representative end-to-end workloads without compromising their contracts. Report physical device, driver, compiler, precision, workload, memory traffic and timing boundaries. Software execution is not physical GPU qualification.

## Research and engineering

- Investigate representation transformations, residue and limb arithmetic, block-scaled formats, floating expansions, mixed-precision refinement, accurate reductions and certified elementary functions.
- Develop new algorithms and evaluate current numerical and architectural research against explicit contracts. Native precision and instruction availability constrain implementation, not the mathematical interface.
- Select algorithms by workload size, distribution, representation, stability requirements, payload movement and target cost. For sorting, comparison networks, adaptive comparison methods, counting and radix are candidates, not a universal ordering policy.
- Compare competing approaches with identical numerical requirements, including conversion, reconstruction, memory traffic, synchronization and compilation costs. An operation count or theoretical throughput is not evidence of a speedup.
- Promote methods into reusable libraries when their numerical behavior and practical value are established. Maintain reference implementations and reproducible experiments independently of production kernels.

The baseline GPU runtime is a vehicle for this research as well as conventional computation. The [research program](../research/README.md) defines candidate methods and experimental gates.

## Parallel primitives

The initial exclusive scan uses work-efficient 256-element local trees and hierarchical scans of tile totals, followed by downward offset propagation. Unsigned 32-bit addition is modulo 2^32. The device produces the final total and the caller retains scratch across submissions. Stable compaction consumes binary predicates and their exclusive prefixes, writes into caller-owned capacity, and retains the selected count on the device. These operations support positive extents up to 65535 * 256 elements; all-rejected selections produce a zero count. Sorting and other collectives remain separate facilities.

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
| Compiler | Numerical transformations, specialization, fusion, resource-aware placement and target-specific lowering |

These boundaries describe responsibilities, not a requirement to create separate targets before they have consumers. Reusable facilities include device queues and events, transfer overlap, command graphs, asynchronous allocation and pooled storage, subgroup collectives, indirect dispatch, profiling and numerical libraries. Expose their native semantics and costs rather than reproduce another execution API. Add them against concrete workloads.

BF16 is a core representation alongside binary16 and wider formats. Storage, conversion, native arithmetic, dot products and matrix accumulation are distinct capabilities. Select formats by required range, precision, accumulation behavior and measured cost. Reduced-precision matrix engines may also implement wider arithmetic through decomposition and reconstruction. The existing numerical research and AIE qualification remain active.

## Implementation sequence

1. Establish equivalent physical GPU execution on both APIs using a shared FP32 contraction and independent host qualification. Compare generated code and native capabilities.
2. Establish persistent resources, explicit transfer and command recording, pipeline ownership and batched submission. Qualify dependent dispatches, synchronization and readback. Separate capability inventory from selected implementations.
3. Implement dense contractions, reductions, normalization, elementwise functions, CSR aggregation and tensor views. Qualify irregular dimensions and numerical error; measure memory and execution separately from compilation.
4. Execute a pretrained graph optimizer entirely on either GPU: normalized gradient/history features, dense encoder, neighbor mean, residual graph block, direction prediction, pooled scale controller and history update. Qualify intermediate and final outputs against independent reference data.
5. Extend primitives for physical energies and analytical gradients, spatial hashing, contact queries and device-produced dispatch arguments. Keep application physics and solver policy outside the library.
6. Add differentiation, batched graph operations and optimizer updates, including mixed precision and explicitly specified gradient transformations.
7. Extend resource-level capability and cost models across CPU scalar and vector arithmetic, GPU scalar/vector/matrix execution and AIE tiles. Integrate heterogeneous placement where measured end-to-end costs justify movement and synchronization.

Representation research and performance work proceed alongside each stage. Neither GPU backend is a fallback for the other. Avoid unbounded framework construction: add a reusable facility when a concrete numerical workload requires it.

## GPU qualification

The initial contraction uses row-major FP32 matrices A[M,K] and B[K,N], with C[M,N] = A B. The shared shader uses 16-by-16 tiles and zero-fills out-of-range lanes. Every lane participates in the tile barriers. For finite bounded normal inputs, the reference compares against double-precision accumulation with a conservative FP32 rounding bound; binary-exact fixtures require exact output.

The native compute libraries expose device-owned byte buffers (nonzero sizes divisible by four), explicit staging copies, persistent pipelines, command recording and blocking submission. Each pipeline declares its read-only and writable storage binding counts; Slang shaders use contiguous read bindings, then writable bindings, then a 16-byte constant block. D3D12 maps these to root SRVs, UAVs and constants; Vulkan maps them to descriptor sets and aligned uniform storage. Writable bindings are exclusive. Resources must outlive recorded uses; Vulkan recording capacities are explicit. The API owns memory dependencies but not numerical shapes, which belong to operators.

The FP32 operator set includes tiled contraction, two-pass population-variance normalization with optional learned scale and bias, column bias with identity/SiLU/erf-form GELU/tanh, bias plus residual addition and CSR neighbor mean. GELU evaluates the normal CDF using an erfc polynomial approximation rather than the tanh approximation. Activations operate on finite FP32 inputs with finite bias sums; numerical qualification covers bounded neural-network inputs and tails, not correctly rounded transcendental functions. CSR topology is validated at ingestion and immutable during execution; empty rows yield zero and repeated neighbors count with multiplicity. Entirely edgeless graphs are outside the current nonempty buffer contract. Qualification composes the operators into a residual graph block without intermediate host access. Masked RMS uses two reductions over peak-scaled squared magnitudes, excluding pinned rows and flooring the result at the smallest normal FP32 value. History features comprise nine soft-clipped channels; masked raw gradients are retained separately. Column mean uses tiled partial sums and a final reduction across tiles. The three-component scale controller produces new log scales and exponentiated scales once per graph; direction scaling is a separate device operation. Pooling includes every row, regardless of the gradient mask. The initial optimizer operators support one graph per dispatch sequence, with finite normal or zero inputs and bounded log scales; packed multi-graph execution remains outstanding. Offline checkpoint export provides parameter arrays and a CPU reference trajectory; native execution does not depend on the checkpoint framework. The resident single-block optimizer composes 20 dispatches per inference with fused contraction bias, activation and residual epilogues using immutable row-major parameter arrays and CSR topology, reusable scratch storage and caller-owned histories. Three consecutive deterministic and checkpoint-backed inferences passed on both physical APIs, including fused epilogues. The three-column contraction reduces each row across 32 lanes, and the single-row vector contraction reduces across eight lanes per output; these replace general tiled GEMM in the output heads and passed physical qualification through 16385 vertices. D3D12 dense contractions use 32-by-32 output tiles with four FP32 accumulators per invocation; Vulkan uses 16-by-16 tiles with one accumulator. Both geometries passed physical qualification, with backend selection based on measured execution cost. The target-specific shader build and dispatch geometry form one contract. The proposal and next log scale are outputs; the application determines accepted displacement.

Adapter capability reports distinguish supported arithmetic, subgroup operations and memory properties from cooperative matrix configurations. The Vulkan query enumerates advertised KHR matrix shapes and types; the D3D12 shader-model query alone does not establish LinAlg operation support. Capability reports do not enable optional features. The separate Vulkan matrix experiment explicitly requests FP16 storage/arithmetic, the Vulkan memory model, full 32-lane compute subgroups and a supported non-saturating 16-by-16-by-16 FP16/FP32 matrix configuration. Ordinary inference continues to use FP32 contractions. Explicit GPU packing and cropping bridge arbitrary logical matrix extents to complete cooperative tiles. FP16/BF16 encoding conversion uses integer bit operations on both GPU targets, independent of native narrow arithmetic availability. Round-to-nearest-even, gradual underflow, signed zeros, infinities and canonical quiet NaNs are the representation contract; per-element exception flags are not produced. Conversion, zero padding, and the contraction of rounded operands have separate numerical requirements; callers retain ownership of packed storage and geometry selection. Matrix arithmetic, packing and representation-conversion costs are qualified separately before adoption. Exact zero, identity, single-tile, multi-tile and multi-K cases compare independent Slang and GLSL shader implementations. Both cooperative implementations failed the exact contract. A separately requested bounded-error experiment uses a conventional FP32 componentwise dot-product envelope as a qualification criterion, not an assumed hardware guarantee. Both cooperative implementations passed the bounded fixtures, with up to 4.27x resident contraction acceleration over scalar FP32. This does not establish general FP32 accuracy or inference speed. Signed INT8/INT32 matrix execution passed exact qualification, including accumulation near the signed INT32 limits. Matrix performance work proceeds through operand reuse, accumulator register blocking, workgroup scheduling, memory layout and staging before mixed-precision model integration. The selected execution path must retain the requested numerical contract. Each requested contract must pass before timing; neither selects the other automatically. The reference GLSL shader is an experimental control, not an execution fallback.

Opt-in native batch timestamps measure device queue intervals independently of host recording and completion. Remaining runtime work includes asynchronous submission, buffer views and additional binding representations; optimized matrix instructions remain separate from baseline numerical qualification.

See [numerical research](../research/README.md) for precision contracts, experimental methods and accelerator representation studies.
