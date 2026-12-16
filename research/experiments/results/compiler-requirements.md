# Compiler requirements from native execution evidence

The numerical and execution library supplies the contracts and measured
alternatives for compiler development. These requirements identify information
that lowering and planning must preserve; they do not prescribe an IR,
scheduler implementation or device-independent cost model.

## Numerical semantics

| Evidence | Required distinction |
| --- | --- |
| [Complex arithmetic contracts](../../../docs/architecture.md#complex-numerical-execution): bilinear products, Hermitian products and real squared norms have different semantics despite sharing interleaved complex storage. | Preserve conjugation, logical transpose/adjoint and result domain separately from physical layout and arithmetic representation. |
| [Real Fourier transforms](../../../include/mathurgy/core/fourier.hpp), [grid execution](../../../include/mathurgy/gpu/fourier_grid.hpp): adjacent even and odd signal lengths can have identical packed extents. | Preserve logical transform lengths, parity, packed axis, Hermitian symmetry, direction and normalization independently of stored extents and physical axis order. Shape inference from storage alone cannot recover the inverse contract. |
| [Exact and ordinary reductions](../../../docs/architecture.md#parallel-primitives): finite FP16, BF16 and FP32 dot products have exact integer accumulator implementations over their supported extents. | Mathematical result, operand encoding, accumulator representation, final rounding and exception/domain contracts are independent. Do not lower an exact reduction to a conventional floating-point tree. |
| [Compensated contraction](gpu-foundation.md#native-and-compensated-contraction-precision) and [mixed-precision refinement](gpu-foundation.md#mixed-precision-spd-refinement): compensated FP32 recovers cancellation lost by ordinary FP32; FP32 factors with FP64 residuals and solution accumulation improve manufactured SPD forward errors. | Represent precision and rounding at individual operations and composition boundaries. Preserve the error-recovery arithmetic against reassociation or contraction that invalidates it; strict arithmetic need not extend to unrelated operations. Permit alternative internal arithmetic without silently changing the requested output representation or treating a bounded-error method as correctly rounded. |
| [Eigensystems and lattice dynamics](gpu-foundation.md#batched-eigensystems-and-lattice-dynamics): clustered projector errors differ across APIs; negative modes remain negative. | Preserve convergence status, spectral/subspace semantics and diagnostic outputs. Residual, forward error, orthogonality and subspace accuracy are distinct; a stopping criterion is not a universal accuracy guarantee. Do not insert clipping, regularization or correction. |
| [Resident solver restarts](gpu-foundation.md#batched-eigensystems-and-lattice-dynamics) and [recurrence contracts](../../../include/mathurgy/gpu/conjugate_gradient.hpp): zero-budget CG/PCG recomputes the residual from the current iterate, while a new recurrence can change the iteration history. | Distinguish recursive residuals, explicit residual evaluation, restart and continuation of an existing recurrence. Iteration budgets and counts have a defined scope; do not infer convergence from completion or replace a recurrence implicitly. |
| [Integer spatial contraction and requantization](../../../include/mathurgy/gpu/spatial.hpp): exact INT32 accumulation and explicit nearest-even scaling, zero point and saturation form separate contracts. | Preserve rounding, saturation, logical packed extents and accumulator bounds through fusion; quantized storage alone does not specify computation or the output encoding. |
| [Indexed vector sums](../../../docs/gpu-qualification.md#indexed-vector-sums): direct and tiled schedules pass their own bounds; neither consistently minimizes error. | Reduction ordering, reproducibility, exceptional-value policy and error bounds constrain schedule transformations. Equal reported error maxima do not imply bitwise equality. |
| [Periodic incidence reduction](../../../docs/gpu-qualification.md#periodic-incidence-reduction): the clustered 1025-particle fixture has 18.9–20.1x smaller maximum force error with incidence reduction than full traversal, at unchanged FP32 precision; all schedules retain a nonzero net force residual. | Reduction decomposition and accumulation depth affect accuracy as well as cost. Distinguish exact algebraic invariants from rounded guarantees; preserve composition-level diagnostics. Neither local bounds nor pair antisymmetry establishes trajectory conservation. [Parallel traversal and integration](../../../docs/gpu-qualification.md#parallel-periodic-traversal-and-resident-integration) demonstrate 25.3–26.9x lower clustered force error and distinguish finite-step integration drift from FP32 trajectory error using an independent same-step FP64 reference. |
| [Indexed and periodic topology contracts](../../../include/mathurgy/gpu/indexed.hpp), [cell classification](../../../include/mathurgy/gpu/periodic_bins.hpp): binary32 extrema and fractional cell membership can use encoding/integer operations. | Value comparisons, tie breaking and discrete classification may require exact representation semantics even when associated numerical arithmetic is relaxed. Do not apply approximate arithmetic transformations to topology decisions. |
| [Interval-masked attention](../../../docs/gpu-qualification.md#interval-masked-attention): stable scaled softmax yields exact zero on masked entries and empty rows; independent value widths and pitched operands are supported. | Preserve the mask domain, empty-row identity, normalization and accumulation semantics. A probability matrix may have independent consumers; eliminating it is legal only when its lifetime and uses permit. The qualified online tile schedule preserves bounded accuracy without global probability storage; channel partitioning can recompute scores and normalization. Model mask-dependent work and recomputation separately from global intermediate size. [Matched attention timings](gpu-foundation.md#mask-density-and-resident-attention-schedules) favor materialization for every full/causal case and tiling for every window case. Query population and sequential key depth constrain available parallelism; scratch-free is not necessarily fastest. [Split-key attention](gpu-foundation.md#split-key-attention) improves single-query full delivery 1.87–2.06x over materialization by retaining only mergeable normalization state. Partition and merge algebra, partial storage, available parallelism and additional dispatch are independent decisions. |
| [RMS normalization and gated contractions](../../../docs/gpu-qualification.md#rms-normalization-positional-rotations-and-gated-contractions): peak scaling permits normalized rows at 1e20 and 1e-20; rotation accepts explicit coefficients; FP32 compositions pass independent FP64 checks. | Preserve epsilon placement, scaling and coefficient ownership independently of layout. Algebraically equivalent norm expressions need not have equivalent representable intermediates; qualify error over the intended magnitude range. |
| [Analytic decay derivatives and fitting](../../../docs/gpu-qualification.md#analytic-decay-derivatives-and-gaussnewton-steps): direct Jacobian action matches the materialized derivative contraction within the tested bounds; a singular factorization preserves parameters. | Represent derivative actions separately from Jacobian materialization and retain the primal state at which derivatives are evaluated. A solver status is a dependency of conditional publication, not merely a diagnostic. Iteration admission and solver policy remain explicit. |
| [Boys functions and Gaussian moments](../../../docs/gpu-qualification.md#boys-functions-and-screened-gaussian-moments): recurrence direction changes with the argument regime; the signed accumulation residual is about 4e-5 of the magnitude sum while errors are below 9e-8 of that sum. | Preserve argument domain, order, recurrence direction and regime-dependent accuracy. Condition-sensitive accumulation bounds require a contribution magnitude scale distinct from the final residual; relative output error alone is insufficient. [Mixed-representation composition](gpu-foundation.md#nonlinear-composition-performance) shows that narrower argument storage may have little effect on complete cost while materially changing high-order values; distinguish the rounded-input contract from original-domain accuracy, and account for the retained ladder. |
| [Periodic nonlinear conservation law](../../../docs/gpu-qualification.md#periodic-nonlinear-conservation-law): FP32 fused and materialized schedules reproduce the FP64 discrete evolution within 2.02e-7; continuum error decreases with grid refinement and dominates arithmetic error. | Preserve discretization, time-level dependencies, oriented interface flux semantics and admissible step bounds. Separate discretization, arithmetic, conservation diagnostics and representation errors. Flux materialization is optional only when its independent uses and shared-interface arithmetic permit. [Complete evolution timings](gpu-foundation.md#nonlinear-composition-performance) favor flux recomputation over storage for all three tested populations. |

## Layout, dependency and storage planning

| Evidence | Required distinction |
| --- | --- |
| [Complex population execution](gpu-foundation.md#complex-arithmetic-initial-physical-performance) and [split adjoint contraction](gpu-foundation.md#split-adjoint-contraction): population dispatch replaces hundreds of small dispatches; split adjoint GEMV gains up to 8.24x GPU time while losing for shallow reductions. | Express independent populations, reduction decomposition and partial lifetimes; permit both fusion and deliberate materialization. Select by complete cost including recording, reduction geometry and scratch. |
| [Real Fourier execution](gpu-foundation.md#real-fourier-execution-and-preparation) and [tiled Bluestein fusion](gpu-foundation.md#tiled-bluestein-fusion): half-length packing reduces convolution extent and scratch even when forward reconstruction adds a dispatch. | Select representation, algorithm decomposition, execution scope and storage together. Compare arithmetic, local memory, global traffic and synchronization; fewer dispatches alone do not establish a better plan. |
| [Multidimensional Fourier scheduling](gpu-foundation.md#multidimensional-axis-and-layout-scheduling): all four 3D layout schedules win cases; fastest standalone forward and inverse differ in 11/32 matched cases per API. | Track logical axes and physical frequency order separately. Compose rank-independent axis passes within target limits; eliminate singleton-axis work. Select compatible layouts across dependent operations; explicit permutations are candidates, not canonicalization requirements. |
| [Periodic spectral Poisson](gpu-foundation.md#resident-periodic-spectral-poisson-composition): isolated transform timings select different schedules from complete solves; spectral and finite-difference eigenvalues describe distinct operators. | Optimize the composed execution graph, preserving the operator, normalization, nullspace projection and solution gauge. Isolated kernel costs are insufficient. |
| [Fourier preparation](gpu-foundation.md#real-fourier-execution-and-preparation) and [spectral diagonals](../../../include/mathurgy/gpu/spectral.hpp): prepared coefficients can cost many resident invocations; spectral diagonals depend on the physical frequency order and domain. | Model prepared values and their defining dependencies independently of invocation storage. Reuse only while the defining geometry, representation, operator parameters and relevant layout remain compatible; include preparation and invalidation costs in plan selection. |
| [Staged Fourier storage contracts](../../../include/mathurgy/gpu/fourier.hpp): scratch can overwrite a coefficient needed by a later pass even when individual dispatch bindings are valid. | Determine alias legality and storage reuse from whole-plan read/write effects and value lifetimes, including retained inputs and prepared state across invocations. Per-dispatch binding checks are insufficient. |
| [Dense solver populations](gpu-foundation.md#dense-solver-populations): reusable QR reduces the resident solve interval by 4.32–9.93x in the tested populations. | Track coefficient, factor and RHS lifetimes independently; preparation, reuse and invalidation are explicit. |
| [Packed QR factors](../../../include/mathurgy/gpu/qr.hpp) and [Hermitian metric reduction](../../../include/mathurgy/gpu/hermitian_metric.hpp): reflector application and triangular solves avoid materialized orthogonal matrices and inverses; only the authoritative triangle defines a Hermitian operator. | Preserve structured operand semantics and partially defined storage, including packed factors, authoritative triangles and independent pitches. Do not introduce reads of unspecified elements, expand a structured operand, or form an inverse merely to express a solve. |
| [Batched QR and metric rejection](../../../include/mathurgy/gpu/qr.hpp), [eigensystem status](../../../include/mathurgy/gpu/eigen.hpp) and [refinement](../../../include/mathurgy/gpu/refinement.hpp): rejected members retain specified prior numerical outputs; exhausted eigensolver budgets can publish approximate results. | Represent per-member validity, conditional writes and status-dependent consumers independently of batch completion. Preserve unchanged storage on rejection, distinguish approximate publication from rejection, and propagate factor failure through dependent operations without treating the entire batch as failed. |
| [Structured field and spatial contracts](../../../docs/architecture.md#target-boundaries): pitched fields, axis basis actions, direct exterior sampling and materialized halos express equivalent accesses without compulsory packing or expanded patch matrices. | Preserve logical coordinates, per-axis boundary rules, strides, dilation and physical pitches. Halo materialization, local staging and direct indexing are schedule choices; retain an intermediate only where its lifetime and reuse justify it. |
| [Sparse and indexed lifecycle](gpu-foundation.md#sparse-and-indexed-lifecycle): prepared representations can improve resident computation while losing after setup, refresh or storage expansion. | Distinguish immutable topology, mutable coefficients and device-produced topology. Account for preparation, conversion, refresh, capacity and reuse frequency rather than require one canonical sparse representation. |
| [Provisioned execution](gpu-foundation.md#provisioned-execution), [fused vector delivery](gpu-foundation.md#fused-vector-delivery): fewer live allocations and eliminated materialization reduce storage and may improve end-to-end time. | Eliminate unneeded intermediates before storage assignment. Preserve independent consumers, rounding boundaries, alias restrictions, placement and completion-dependent liveness. |
| [Bounded in-flight execution](gpu-foundation.md#bounded-in-flight-execution): two workspaces improve many small jobs; additional slots can greatly increase storage without improving delivery. | Track independent job state, live ranges through completion, queue dependencies, admission capacity and peak storage. Choose concurrency by useful throughput and resource cost. |
| [Weighted overlap-add](../../../docs/gpu-qualification.md#weighted-overlap-add): a circular numerator/coverage accumulator needs one frame of state regardless of stream length; explicit retirement preserves uncovered samples and logical tails. | Represent temporal dependencies, valid coverage, finalization and retirement separately from allocation extent. Reuse retired slots only after their last consumer; do not require materializing the stream or shifting retained state. [Streaming delivery timings](gpu-foundation.md#bounded-overlap-add-stream-delivery) show different useful slot counts on the two APIs; host submission may dominate after explicit waits disappear. Model host consumption, input staging and admission alongside device work. |

## Dynamic topology and execution selection

| Evidence | Required distinction |
| --- | --- |
| [Indexed reductions](gpu-foundation.md#indexed-reductions), [tiled reductions](gpu-foundation.md#tiled-indexed-reductions), [local aggregation](gpu-foundation.md#workgroup-local-indexed-aggregation): contention and list lengths change the winning schedule. | Shape alone is insufficient. Selection inputs include incidence distribution, destination cardinality, skew, collision semantics, partial storage and topology reuse. |
| [Periodic half topology](../../../docs/gpu-qualification.md#periodic-half-pair-topology-and-atomic-publication): changing positions at fixed particle count changes the larger fixture's pair population from 523776 to 51912. | Represent runtime-produced logical extents separately from allocated capacity. A count can feed device scheduling without host materialization. Capacity rejection must propagate to consumers, not publish a truncated result. |
| [Periodic pair traversal](../../../docs/gpu-qualification.md#periodic-pair-traversal): destination-owned execution and symmetric atomic publication implement the same physical law with different arithmetic multiplicity and write ownership. | Represent write effects and publication ownership. Compare recomputation, contended writes and incidence-based reduction, including topology construction and storage. [Matched pair timings](gpu-foundation.md#periodic-pair-schedules) favor full traversal when rebuilding topology and usually incidence with retained topology; portable contended CAS is costly. Model preparation and pair-proportional storage, not arithmetic count alone. [Parallel traversal](gpu-foundation.md#parallel-destination-owned-periodic-traversal) improves every tested scalar comparison without changing topology or pair multiplicity. Parallelism within a destination is a separate schedule dimension from ownership and materialization. |
| [Host-visible delivery](gpu-foundation.md#direct-host-visible-result-placement): removing a copy does not necessarily reduce complete result-delivery cost. | Placement, visibility, host caching, transfer, synchronization and consumption are separate costs and requirements. UMA is not a sufficient placement rule. |
| [Dense solver populations](gpu-foundation.md#dense-solver-populations) and [batched eigensystems](gpu-foundation.md#batched-eigensystems-and-lattice-dynamics): sweep counts and convergence histories are data-dependent, even at fixed matrix order and population. | Separate logical shape and iteration budget from realized numerical work. Compare schedules under matched acceptance criteria; do not infer arithmetic throughput from composed solver timing alone. |
| [Timing reproducibility](gpu-foundation.md#benchmark-reproducibility-and-unresolved-vulkan-execution-regimes), [precision campaigns](gpu-foundation.md#native-and-compensated-contraction-precision) and [dense solver populations](gpu-foundation.md#dense-solver-populations): warm-up pairing improves reproducibility without explaining the spatial Vulkan timing regimes; other campaigns show substantial timing outliers on both APIs. | Keep target identity, capability, measured cost and uncertainty separate. Calibrate on complete matched workloads; do not derive fixed universal thresholds from single-adapter or unresolved timing data. [Isolated spatial probes](gpu-foundation.md#isolated-spatial-timing-regimes) reproduce a fast-to-slow Vulkan transition within the first warm-up process across three campaigns, including after reboot. Preserve chronological warm-up evidence separately from aggregate costs; static target identity and pipeline selection do not determine realized timing. [Cross-API priming](gpu-foundation.md#cross-api-primed-transition-sequences) recovers fast initial execution in both sequences, with a transition during conventional-only work and after idle in the tiled-prelude sequence. Tiled execution is not necessary for the transition. [Live-device recovery](gpu-foundation.md#live-device-cross-api-recovery) restores fast execution twice on the same Vulkan pipeline through external D3D12 activity; one second idle loses the benefit. Distinguish dynamic shared device state from mathematical schedule and static pipeline identity. The maximum platform TDP control reproduces both regimes with the OS scheme unchanged. Record platform profile separately from OS power scheme and do not infer clock behavior from the configured ceiling. [Minimal interventions](gpu-foundation.md#minimal-cross-api-intervention-results) establish that D3D12 context creation without submission suffices to recover the fast Vulkan regime. [Initialization boundary](gpu-foundation.md#initialization-boundary) narrows recovery to native compute queue creation; bare device creation does not restore the fast regime. [Queue-type isolation](gpu-foundation.md#native-queue-type-isolation) reproduces recovery only after compute queue creation, not direct or copy queue creation. [Queue lifetime](gpu-foundation.md#retained-compute-queue-lifetime) shows that retention alone does not sustain fast execution; both initialization and child teardown transiently restore it. [Isolated release](gpu-foundation.md#isolated-queue-release) establishes that compute queue reference release alone restores fast execution; later device release and process exit do not. [Periodic transitions](gpu-foundation.md#periodic-compute-queue-transitions) recover the fast regime throughout a matched active spatial sequence; wall time corroborates the GPU timing. [Continuous correlation](gpu-foundation.md#continuous-queue-transition-correlation) measures distinct recovery windows of approximately 200 ms after creation and 550 ms after release, and 55.3% complete throughput gain at a 500 ms pulse interval. External state can change realized cost without changing the mathematical schedule. Preserve time distributions, not just medians, and distinguish unprimed calibration from diagnostic interventions. [Independent engine telemetry](gpu-foundation.md#independent-engine-telemetry-control) reproduces both timing regimes at essentially identical reported 3D-node frequencies. Separate reported telemetry from effective execution cost; verify the active engine mapping. [Native queue-family comparison](gpu-foundation.md#native-vulkan-queue-family-comparison) establishes sustained fast execution on the graphics-free compute family without intervention; mirrored graphics-capable controls return to the slow regime. Include queue-family selection in target cost identity and recalibrate after changing it. Do not attribute recovery to sustained computation or assume a particular clock state. The physical mechanism remains unverified. |

## Cost calibration after native queue correction

The [corrected independent controls](gpu-foundation.md#dedicated-compute-queue-performance-baseline--independent-controls), [retained foundation](gpu-foundation.md#dedicated-compute-queue-performance-baseline--retained-foundation) and [numerical expansion](gpu-foundation.md#dedicated-compute-queue-performance-baseline--numerical-expansion) supersede earlier GPU cost observations for the measured configurations. Mathematical qualification remains separate.

| Evidence | Required distinction |
| --- | --- |
| Large GEMM improves substantially on the dedicated Vulkan compute family; large streaming operations remain similar across APIs. The 512-cubed GEMM tile preference nearly disappears while the 1024-cubed preference survives. | Cost calibration belongs to a specific native execution configuration and workload. Separate arithmetic, memory traffic and geometry; do not apply a uniform backend correction factor or assume a fixed tile crossover. |
| Full solver completion now wins all 18 matched GPU-budget comparisons per API. Corrected workgroup-local aggregation nearly halves Vulkan cost at large destination cardinality; prepared tiled gathering retains a resident advantage but may require thousands of reuses to amortize setup for skewed keys. | Recalibrate legal alternatives without conflating cost changes with semantic changes. Model useful iterations, terminal dispatch slots, topology lifetime, preparation and refresh separately. |
| Compensated FP32 remains cheaper than native FP64 for selected contractions, with different result encodings; packed narrow arguments do not substantially accelerate the complete high-order Boys moment composition. | Representation selection requires the complete numerical contract and composition cost, including conversion, retained intermediate precision and actual arithmetic. Neither narrower storage nor equivalent mathematical intent establishes equal numerical semantics or lower cost. |
| Parallel destination-owned pair traversal wins every scalar comparison; the corrected full/causal attention schedules still depend strongly on query population. Direct overlap-stream publication does not reliably beat staging. | Model execution parallelism, recomputation, ownership, materialization, placement and delivery jointly. Independent outputs and mergeable partial state can admit additional schedules without changing storage contracts. |
| [Open timing investigations](gpu-foundation.md#open-execution-timing-investigations-after-queue-correction): FFT, radix and eigensystem cases retain extreme timing spreads; one FP32 contraction shows nearly identical separated fast/slow bands on both APIs. Single-query split attention has a 9.43x GPU interval disparity but opposite synchronous wall ranking. | Preserve measured intervals, their boundaries, chronological samples, distributions and uncertainty independently of numerical plans. Separate GPU timestamps from resident repeated-work throughput, host recording, submission, completion and delivery. Do not infer a stable cost from a median that mixes execution regimes, attribute the discrepancy to a clock or API without controls, or encode an unresolved outlier as a selection threshold. |

The [exact arithmetic recalibration](gpu-arithmetic.md#dedicated-compute-queue-recalibration)
confirms that native INT64 is the fastest tested exact
53-bit significand method across the measured shapes on both
APIs, with shape-dependent blocking at 24 bits. Cooperative
matrix execution accelerates byte decomposition and CRT,
but does not now materially change general-compute native
INT64 timings. Separate available capabilities, enabled
device features, selected execution resources and numerical
representation. Model encoding, reconstruction, accumulation
bounds, scratch and reuse over a region, rather than choose
by contraction count. Exact significand results are not
general floating-point matrix results. Preserve exact
accumulation and final rounding as independent contracts.
The persistent limb32 timing modes remain an open cost
calibration problem, not a representation legality constraint.

The [execution and storage repeat](gpu-foundation.md#dedicated-compute-queue-performance-baseline--execution-and-storage)
confirms that grouped allocation and liveness-based reuse
reduce provisioning costs and capacity independently of
arithmetic cost. Two slots can suffice where four do not
improve delivery; fused direct publication reduces large
vector delivery time while host consumption remains costly.
Model these boundaries separately, and distinguish fixed
recorded terminal slots from useful solver iterations.
The [extended radix diagnostic](gpu-foundation.md#extended-radix-diagnostic-after-queue-correction)
shows separated timing populations on both APIs, corroborated
by wall intervals, with 58 of 59 slow full-sort samples
occurring after the first measured submission. Preserve
sequence and submission context in empirical calibration;
do not extrapolate isolated pass costs to composed execution
or assign a stable scalar cost to an unresolved multimodal
distribution. No runtime intervention or compiler state
predictor is established by these observations.

The [in-submission radix stage trace](gpu-foundation.md#in-submission-radix-stage-timing)
finds approximately four- to sixfold increases across all
rank/count, prefix and scatter intervals on both APIs,
including a roughly fivefold increase between adjacent
final timestamps without an intervening numerical dispatch.
Wall delivery corroborates the slow population. Costs of
successive operations can be correlated by execution
conditions, not independent samples of kernel performance.
Distinguish native command-boundary intervals from isolated
arithmetic costs; instrumentation and predecessor context
can alter the observed distribution. No physical cause or
runtime state-selection mechanism is yet qualified.

The [independent probe results](gpu-foundation.md#independent-probe-results)
reproduce slow arithmetic and transfer intervals before and
after sorting, and a separated slow population in submissions
containing only independent GEMM and copy operations. The
first sequence after host reference preparation is the
common observed context, not a proven trigger. Calibration
must distinguish command composition from host preparation,
predecessor work and idle duration. A workload label is
not evidence of a workload-specific execution cost.

The [host gap control](gpu-foundation.md#host-gap-results)
reproduces the slow execution population after host sleep
in roughly 99% of submissions on both APIs, without GPU
radix work. A subsequent output preparation submission
does not reliably restore fast execution. Requested sleep
durations differ substantially from actual elapsed gaps.
Record elapsed host inactivity and predecessor execution
when comparing short device-resident workloads; distinguish
idle-to-active latency from sustained execution cost.
The physical mechanism and transition threshold remain open.

The [fine host gap sweep](gpu-foundation.md#fine-host-gap-results)
reproduces the slow regime on both APIs with active CPU
busy waiting, with a sharp transition between 2 and 3 ms
of deliberate GPU inactivity on the measured platform.
CPU blocking is not necessary. Calibration should separate
continuous execution, idle restart, and host-mediated
dependency gaps; compare complete schedules without
assuming the measured threshold is a portable invariant.
Clock-policy controls are diagnostic, not normal runtime
requirements.

The [peak-policy reversal](gpu-foundation.md#peak-policy-and-cross-api-reversal)
eliminates the idle-dependent slow population on both APIs,
including an independent D3D12 process while a non-submitting
Vulkan device holds the clock policy. The slow population
returns after release. Clock policy can be a shared adapter
condition rather than a backend-local property. Preserve
default and controlled-clock profiles separately; do not
assume a peak calibration predicts normal execution.
The exact internal clock domain and sustained thermal and
power costs remain unqualified.

The [residual peak-policy composition disparity](gpu-foundation.md#residual-native-composition-disparity-under-peak-policy)
shows roughly twofold native endpoint differences despite
similar complete wall intervals. Native intermediate
timestamps attribute independent work differently across
the backends. Match measurement boundaries and retain
complete delivery cost; do not interpret checkpoint
intervals as isolated operation costs or infer universal
backend scaling factors.

Completion-stage endpoint timing supersedes the earlier
Vulkan top-of-pipe start convention. Historical native
intervals retain their original measurement boundaries;
wall delivery remains separately comparable under matched
conditions. The idle-entry transition does not establish
recovery duration: characterize sustained demand and
short-burst restart separately rather than assign a
universal wake-up penalty.

## Sustained useful-work delivery

The idle-entry and clock-policy reversal experiments establish
a substantial cost of intermittent delivery on the measured
platform. Deliberate gaps and synchronous benchmark validation
do not establish starvation in an application with resident
dependencies and bounded asynchronous admission.

Treat work availability and delivery as planning constraints
independent of kernel throughput. Distinguish ready work,
dependency-limited work, resource-limited admission and
exhausted work. Preserve the dependency graph and resource
lifetimes; keep independent ready work available to native
execution without unnecessary host completion or readback.
Device-produced counts and decisions should remain resident
when native mechanisms can express their consumers.

Compare batching, reuse of prepared state, independent
in-flight work and host/device overlap using equivalent
numerical work. Measure completed useful work per elapsed
wall interval, latency, submission and recording costs,
admission stalls and peak live storage. Attribute queue gaps
only with timing evidence that establishes the relevant
execution boundaries; command interval sums are not physical
engine occupancy. More queued work or higher utilization
alone does not establish a better schedule.

The [resident GEMM delivery campaign](gpu-foundation.md#sustained-resident-gemm-delivery-results)
measures 7.13x/37.94x Vulkan/D3D12 throughput gains for
independent small GEMMs and 2.19x/2.62x gains for larger
ones by changing submission size and admission depth.
A depth of four largely eliminates observed queue
drainage at single-job submission boundaries without
eliminating submission cost. Model these costs separately.
After the native synchronization corrections, the repeated
[delivery campaign](gpu-foundation.md#sustained-delivery-after-synchronization-correction)
achieves 32.07x/37.89x small-GEMM throughput gains and
2.36x/2.60x large-GEMM gains on Vulkan/D3D12 with full
batching. The small fully batched discrepancy no longer
persists. A 16-job batch trades some throughput for substantially
earlier first retirement. Completion observation is a minor
part of the submit interval; remaining finish-and-enqueue
cost motivates amortization rather than additional polling.
Batching decisions must respect downstream consumer readiness
and latency as well as throughput; the calibrated
batch and queue depth are workload- and target-dependent.

Optimize delivery under normal platform policy. Do not fill
genuine idle periods with artificial work, hold peak clocks
as a prerequisite, or treat a platform-specific idle threshold
as a scheduling invariant. A target may be legitimately idle
while another target executes the critical path.

## Platform survey and empirical calibration

A platform survey and benchmark tool supplies a persistent local
calibration profile to compilation and execution planning. Support
previously uncharacterized systems without requiring a hand-maintained
optimization table for every device or configuration.

Keep three kinds of information distinct:

- Declared capabilities and constraints determine legal execution:
  available CPU, GPU and accelerator targets, native arithmetic and
  memory features, queue topology, resource limits and placement.
- Qualified measurements characterize costs for a particular platform
  and execution context: arithmetic, movement, allocation, recording,
  synchronization, concurrency, preparation and reuse, composed
  execution, and idle-to-active behavior.
- Cost predictions rank legal alternatives for a particular workload.
  Predictions carry their calibration domain and uncertainty; they
  are not capability declarations or numerical guarantees.

Identify calibration by relevant hardware, driver, backend, enabled
features, queue and memory placement, measured operating conditions,
and the benchmark/kernel contract. Preserve measurement distributions
and sample context rather than a single aggregate. Distinguish
unknown or stale evidence from qualified measurements. Invalidate
affected records when their defining conditions change; a device
marketing name or adapter enumeration index is not sufficient identity.

Start with bounded representative measurements of execution resources,
memory paths and numerical primitive families. Sample shape, extent,
representation, layout and distribution where they change the relative
cost of schedules. Generate legal candidates from the numerical and
resource contracts, eliminate dominated choices where justified, and
use the measured costs to rank the remainder. Refine uncertain or
consequential decisions with targeted comparisons of actual candidate
plans; qualify results against the numerical contract before admitting
their performance evidence. Include preparation, expected reuse,
peak capacity, host participation and delivery in complete-plan cost.

Separate calibration from application execution. Do not require
exhaustive search, speculative runtime recovery, artificial GPU
keep-alives, vendor-specific system-management dependencies or a
particular clock policy. Permit explicit calibration
budgets and persistent reuse of compatible evidence. Without
calibration, retain legal portable execution without asserting
machine-specific optimality. Do not confuse local tuning evidence
with portability of the numerical program.

Prefer a lightweight serialized profile loaded directly into memory.
The representation and search strategy remain open pending concrete
consumers and cross-target qualification; no database engine is
required by the calibration contract.

Native synchronization cost depends on execution scope as well as
logical resource dependencies. Import completed device visibility once
at a submission boundary and distinguish completed work from pending
producers and readers. The qualified Vulkan correction improves small
resident GEMM throughput 4.97x at unchanged dispatch count.

Do not minimize dispatch count as an independent objective. Preserve
parallel ready work, express true dependency edges, and avoid ordering
unrelated work through broad execution scopes. Group compatible
dependencies where profitable; retain genuine memory dependencies and
explicit host publication. Dispatch decomposition, fusion, barrier
placement and submission boundaries are independent schedule choices.
Compare complete useful-work delivery, latency and storage costs;
neither fewer dispatches nor fewer barriers alone establish a better plan.
The dependency frontier comparison demonstrates nonmonotonic costs at
identical dispatch count and mathematical dependencies. Choose group
width jointly with locality, readiness and synchronization scope;
the paired coalesced read-dependency control improves small GPU
throughput 4.13x Vulkan and 3.67x D3D12 without reordering dispatches
or weakening memory dependencies. Expose validated numerical phases
and their dependent resource populations so native lowering can place
one dependency frontier ahead of ready consumers. Preserve the
interleaved path where latency or storage dominates.

The split-attention frontier qualifies this approach for an actual
two-phase numerical composition: grouping and batching improves
full-mask GPU throughput 5.07x Vulkan and 4.93x D3D12. Record
resource publication at the consumer boundary. For readback-only
storage, host visibility belongs after the last GPU write and before
completion, not after every transfer. Keep explicit host-visible
publication and actual GPU dependencies distinct. The qualified Vulkan
readback change improves the small GEMM population's
consumer cost 1.74x without modifying the copy count
or the numerical execution schedule.
Prepare the GPU read visibility of independent copy sources
at a shared transfer frontier when their consumers are ready.
The matched 64 MiB same-recording delivery control improves
GPU throughput 1.098x Vulkan and 1.091x D3D12 at unchanged
copy count, dispatch order, payload and storage. Smaller
populations show little benefit; selection depends on cost,
source readiness and destination effects, not a fixed rule.

The CSR transpose topology control coalesces dependencies of
the sorted-key offset producer and permutation-derived column
producer. At unchanged work and dispatch order, all 36 paired
GPU process medians improve; throughput gains range from
1.054x to 1.118x. Submission latency gains are smaller. Lower
ready consumers together when dependencies permit, and retain
distinct topology preparation and value-refresh lifetimes.

## Reusable execution and storage plan controls

Separate reusable numerical and binding decisions from
invocation-specific resource effects. Bind fixed views,
layout, launch geometry and immediate constants once where
their identities and extents are invariant. Preserve the
native synchronization and completion contract for every
invocation; prebound parameters are not a recorded native
command stream.

Whole-program scratch reuse requires the last consumer of
each logical value and the first producer of its replacement.
It may trade writable storage lifetime against additional
ordering constraints. Compare provisioned bytes and peak
live bytes, keeping retained coefficients, inputs and outputs
distinct from scratch. Include allocation and binding costs
in the reuse crossover.

The [branched execution control](gpu-foundation.md#reusable-branched-execution-plan-control)
compares these choices independently under a fixed six-dispatch
numerical program, with feedback, two producer frontiers and
identical numerical results required. The control is an
experimental manual lowering, not a compiler or native replay
implementation. Physical results remain outstanding.

## Initial lowering scope

Select a bounded, already qualified composition with multiple legitimate
execution schedules. A lowering path must preserve the mathematical and
numerical contract, logical indexing, representation, dependencies, mutation,
resource lifetimes and native execution requirements. Select placement,
materialization and scheduling before recording, with explicit resident
state and capacity. Evaluate the resulting plan against direct native
recording and independently qualified numerical results.

Open evidence requirements include dense and long-horizon trajectory
conservation, native CPU/AIE execution,
cross-target placement and unresolved timing regimes. Native heterogeneous
execution has its own [worklist](../../../docs/NATIVE_EXECUTION_WORKLIST.md).
These are measurement or qualification tasks, not reasons to invent
unverified compiler machinery.
