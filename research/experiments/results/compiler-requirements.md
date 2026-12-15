# Compiler requirements from native execution evidence

The numerical and execution library supplies the contracts and measured
alternatives for compiler development. These requirements identify information
that lowering and planning must preserve; they do not prescribe an IR,
scheduler implementation or device-independent cost model.

## Numerical semantics

| Evidence | Required distinction |
| --- | --- |
| [Exact and ordinary reductions](../../../docs/architecture.md#parallel-primitives): finite narrow and wide floating-point products can be accumulated exactly in integer representations. | Mathematical result, operand encoding, accumulator representation, final rounding and exception/domain contracts are independent. Do not lower an exact reduction to a conventional floating-point tree. |
| [Compensated contraction](gpu-foundation.md#native-and-compensated-contraction-precision) and [mixed-precision refinement](gpu-foundation.md#mixed-precision-spd-refinement): compensated FP32 recovers cancellation lost by ordinary FP32; FP32 factors with FP64 residuals and solution accumulation improve manufactured SPD forward errors. | Represent precision and rounding at individual operations and composition boundaries. Preserve the error-recovery arithmetic against reassociation or contraction that invalidates it; strict arithmetic need not extend to unrelated operations. Permit alternative internal arithmetic without silently changing the requested output representation or treating a bounded-error method as correctly rounded. |
| [Eigensystems and lattice dynamics](gpu-foundation.md#batched-eigensystems-and-lattice-dynamics): clustered projector errors differ across APIs; negative modes remain negative. | Preserve convergence status, spectral/subspace semantics and diagnostic outputs. Residual, forward error, orthogonality and subspace accuracy are distinct; a stopping criterion is not a universal accuracy guarantee. Do not insert clipping, regularization or correction. |
| [Resident solver restarts](gpu-foundation.md#batched-eigensystems-and-lattice-dynamics): zero-budget CG/PCG recomputes the residual from the current iterate, while a new recurrence can change the iteration history. | Distinguish recursive residuals, explicit residual evaluation, restart and continuation of an existing recurrence. Iteration budgets and counts have a defined scope; do not infer convergence from completion or replace a recurrence implicitly. |
| [Indexed vector sums](../../../docs/gpu-qualification.md#indexed-vector-sums): direct and tiled schedules pass their own bounds; neither consistently minimizes error. | Reduction ordering, reproducibility, exceptional-value policy and error bounds constrain schedule transformations. Equal reported error maxima do not imply bitwise equality. |
| [Periodic pair traversal](../../../docs/gpu-qualification.md#periodic-pair-traversal): symmetric pair evaluation does not remove the net force residual after separately rounded endpoint accumulations. | Distinguish exact algebraic invariants from rounded result guarantees. Conservation diagnostics may constrain whole compositions; independent local error bounds alone do not establish trajectory conservation. |
| [Indexed and periodic topology contracts](../../../include/mathurgy/gpu/indexed.hpp), [cell classification](../../../include/mathurgy/gpu/periodic_bins.hpp): binary32 extrema and fractional cell membership can use encoding/integer operations. | Value comparisons, tie breaking and discrete classification may require exact representation semantics even when associated numerical arithmetic is relaxed. Do not apply approximate arithmetic transformations to topology decisions. |

## Layout, dependency and storage planning

| Evidence | Required distinction |
| --- | --- |
| [Multidimensional Fourier scheduling](gpu-foundation.md#multidimensional-axis-and-layout-scheduling): all four 3D layout schedules win cases; fastest standalone forward and inverse differ in 11/32 matched cases per API. | Track logical axes and physical frequency order separately. Select compatible layouts across dependent operations; explicit permutations are candidates, not canonicalization requirements. |
| [Periodic spectral Poisson](gpu-foundation.md#resident-periodic-spectral-poisson-composition): isolated transform timings select different schedules from complete solves; spectral and finite-difference eigenvalues describe distinct operators. | Optimize the composed execution graph, preserving the actual mathematical operator and normalization. Isolated kernel costs are insufficient. |
| [Dense solver populations](gpu-foundation.md#dense-solver-populations): reusable QR reduces the resident solve interval by 4.32–9.93x in the tested populations. | Track coefficient, factor and RHS lifetimes independently; preparation, reuse and invalidation are explicit. |
| [Packed QR factors](../../../include/mathurgy/gpu/qr.hpp) and [Hermitian metric reduction](../../../include/mathurgy/gpu/hermitian_metric.hpp): reflector application and triangular solves avoid materialized orthogonal matrices and inverses; only the authoritative triangle defines a Hermitian operator. | Preserve structured operand semantics and partially defined storage, including packed factors, authoritative triangles and independent pitches. Do not introduce reads of unspecified elements, expand a structured operand, or form an inverse merely to express a solve. |
| [Batched QR and metric rejection](../../../include/mathurgy/gpu/qr.hpp), [eigensystem status](../../../include/mathurgy/gpu/eigen.hpp) and [refinement](../../../include/mathurgy/gpu/refinement.hpp): rejected members retain specified prior numerical outputs; exhausted eigensolver budgets can publish approximate results. | Represent per-member validity, conditional writes and status-dependent consumers independently of batch completion. Preserve unchanged storage on rejection, distinguish approximate publication from rejection, and propagate factor failure through dependent operations without treating the entire batch as failed. |
| [Sparse and indexed lifecycle](gpu-foundation.md#sparse-and-indexed-lifecycle): prepared representations can improve resident computation while losing after setup, refresh or storage expansion. | Distinguish immutable topology, mutable coefficients and device-produced topology. Account for preparation, conversion, refresh, capacity and reuse frequency rather than require one canonical sparse representation. |
| [Provisioned execution](gpu-foundation.md#provisioned-execution), [fused vector delivery](gpu-foundation.md#fused-vector-delivery): fewer live allocations and eliminated materialization reduce storage and may improve end-to-end time. | Eliminate unneeded intermediates before storage assignment. Preserve independent consumers, rounding boundaries, alias restrictions, placement and completion-dependent liveness. |
| [Bounded in-flight execution](gpu-foundation.md#bounded-in-flight-execution): two workspaces improve many small jobs; additional slots can greatly increase storage without improving delivery. | Track independent job state, live ranges through completion, queue dependencies, admission capacity and peak storage. Choose concurrency by useful throughput and resource cost. |

## Dynamic topology and execution selection

| Evidence | Required distinction |
| --- | --- |
| [Indexed reductions](gpu-foundation.md#indexed-reductions), [tiled reductions](gpu-foundation.md#tiled-indexed-reductions), [local aggregation](gpu-foundation.md#workgroup-local-indexed-aggregation): contention and list lengths change the winning schedule. | Shape alone is insufficient. Selection inputs include incidence distribution, destination cardinality, skew, collision semantics, partial storage and topology reuse. |
| [Periodic half topology](../../../docs/gpu-qualification.md#periodic-half-pair-topology-and-atomic-publication): changing positions at fixed particle count changes the larger fixture's pair population from 523776 to 51912. | Represent runtime-produced logical extents separately from allocated capacity. A count can feed device scheduling without host materialization. Provisioning failure must propagate to consumers, not publish a truncated result. |
| [Periodic pair traversal](../../../docs/gpu-qualification.md#periodic-pair-traversal): destination-owned execution and symmetric atomic publication implement the same physical law with different arithmetic multiplicity and write ownership. | Represent write effects and publication ownership. Compare recomputation, contended writes and incidence-based reduction, including topology construction and storage. No pair-schedule performance winner is established. |
| [Host-visible delivery](gpu-foundation.md#direct-host-visible-result-placement): removing a copy does not necessarily reduce complete result-delivery cost. | Placement, visibility, host caching, transfer, synchronization and consumption are separate costs and requirements. UMA is not a sufficient placement rule. |
| [Dense solver populations](gpu-foundation.md#dense-solver-populations) and [batched eigensystems](gpu-foundation.md#batched-eigensystems-and-lattice-dynamics): sweep counts and convergence histories are data-dependent, even at fixed matrix order and population. | Separate logical shape and iteration budget from realized numerical work. Compare schedules under matched acceptance criteria; do not infer arithmetic throughput from composed solver timing alone. |
| [Timing reproducibility](gpu-foundation.md#benchmark-reproducibility-and-unresolved-vulkan-execution-regimes), [precision campaigns](gpu-foundation.md#native-and-compensated-contraction-precision) and [dense solver populations](gpu-foundation.md#dense-solver-populations): warm-up pairing improves reproducibility without explaining distinct execution regimes on either API. | Keep target identity, capability, measured cost and uncertainty separate. Calibrate on complete matched workloads; do not derive fixed universal thresholds from single-adapter or unresolved timing data. |

## Initial lowering scope

Select a bounded, already qualified composition with multiple legitimate
execution schedules. A lowering path must preserve the mathematical and
numerical contract, logical indexing, representation, dependencies, mutation,
resource lifetimes and native execution requirements. Select placement,
materialization and scheduling before recording, with explicit resident
state and capacity. Evaluate the resulting plan against direct native
recording and independently qualified numerical results.

Open evidence requirements include pair-schedule performance and trajectory
conservation, temporal state retirement, nonlinear compositions, native
CPU/AIE execution, cross-target placement and unresolved timing regimes.
These are measurement or qualification tasks, not reasons to invent
unverified compiler machinery.
