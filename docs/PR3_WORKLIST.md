# PR3 — Numerical expansion and compiler readiness

Temporary execution worklist. Complete each tranche with numerical, consumer and physical evidence before broadening scope. Remove this worklist at closeout; retain durable contracts and measured results in their respective documentation.

## Execution rules

- Preserve independently usable native libraries, explicit representation, placement, ownership, storage and completion contracts. D3D12 and Vulkan remain peer targets.
- Define mathematical domains, precision, accumulation, normalization, aliasing, empty extents, failure behavior and supported shapes before implementation. Validate at the authoritative boundary; do not insert implicit packing, allocation, transfer, synchronization or precision substitution.
- Use independent reference computations, adversarial cases, real dependent workloads and installed consumers. Measure resident and complete execution separately, including preparation, conversion, scratch, live bytes, recording, submission and delivery when relevant.
- Compare meaningful alternative schedules under matched numerical contracts and timing boundaries. Establish a competent baseline immediately; retain additional schedules only when evidence or distinct requirements justify them.
- At each checkpoint review the cumulative diff, numerical and performance evidence, consumer usability, remaining gaps and compiler implications. Remove unnecessary machinery. A failed required qualification prevents tranche closure. Report unavailable hardware and unsupported configurations explicitly.
- New workload families need not wait for unrelated optimization experiments. Move open research questions out of the active gate when they do not invalidate an implemented contract.

## T1 — Complex representation and arithmetic

- [x] Define an explicit interleaved complex FP32 storage contract with independently specified arithmetic precision. Reuse typed storage and borrowed views. Do not require one representation for all operators or targets.
- [x] Resident elementwise addition, subtraction, multiplication, conjugation, real and complex scaling; linear combinations where composition warrants.
- [x] Complex sum, squared norm, unconjugated and Hermitian dot products; hierarchical reduction with no expanded component arrays. Cover empty domains, cancellation, nontrivial imaginary components, offsets and partial tiles.
- [x] Pitched complex GEMV/GEMM, including transpose and adjoint semantics; reuse resident output in subsequent operations.
- [x] Qualify small batched contractions; compare direct complex contractions with materialized or real-component decompositions as justified.
- [x] Qualify and measure split adjoint GEMV against the direct schedule; retain only justified scheduling alternatives.
- [x] Qualify the final split workspace sizing and empty-domain contract, installed complex composition and retained real-arithmetic regression suite.
- [x] Qualify both GPU APIs against independent higher-precision references, exact cases, inner-product identities and installed consumer composition. Measure small/batched and large resident workloads, storage and recording.

## T2 — Fourier transforms

- [x] Explicit direction, normalization, length, batch count, layout, scratch, and aliasing contracts. Prepare reusable coefficients and schedules independently of invocation storage.
- [x] Workgroup-resident radix-2 complex transforms through length 1024.
- [x] Qualify staged radix-2 complex transforms through length 1048576.
- [x] Qualify local mixed-radix transforms for lengths with factors 2, 3 and 5.
- [x] Extend direct mixed-radix transforms beyond workgroup-local lengths.
- [x] Qualify prime and other non-smooth lengths through an explicit convolution-based algorithm.
- [x] Establish and record the initial resident Fourier performance campaign across six schedules.
- [x] Measure same-length local versus staged radix-2 and tiled staged access.
- [x] Qualify and measure four-pass fused Bluestein against seven-pass staging.
- [x] Evaluate tiled fusion and retire the superseded seven-pass Bluestein schedule.
- [x] Measure coefficient and convolution-spectrum preparation costs.
- [x] Qualify local real transforms with Hermitian half-spectrum storage, half-length complex packing for even smooth lengths, and direct odd smooth transforms.
- [x] Qualify staged even real transforms using half-length smooth FFTs.
- [x] Qualify odd staged smooth and real Bluestein transforms with fused Hermitian boundaries.
- [x] Qualify half-length packed Bluestein with independent and tiled convolution schedules.
- [x] Collect matched forward/inverse real-versus-complex and coefficient-preparation performance evidence; retain justified schedules.
- [x] Qualify rectangular batched 2D complex and real axis composition with an explicitly transposed resident spectrum.
- [x] Qualify strided and explicitly transposed 2D/3D complex and real schedules, including independent inverse, Parseval and pitched storage.
- [x] Qualify hybrid per-axis permutations and measure all four 3D schedules alongside both 2D schedules; retain justified execution/layout choices.
- [x] Qualify rank-independent prepared grid execution with representative higher-rank and singleton-axis cases.
- [x] Qualify direct DFT agreement, impulse and frequency fixtures, round trip, Parseval, conjugate symmetry, normalization, nontrivial pitches and repeat invocation. Measure coefficient preparation, transform throughput, global passes and workspace.
- [x] Qualify resident periodic Poisson solve: continuous negative Laplacian, mean projection, analytic manufactured solutions and reusable layout-aware diagonal.
- [x] Measure resident spectral Poisson composition.
- [x] Complete installed Fourier/spectral consumer qualification and close T2.

## T3 — Structured fields and spatial computation

- [x] Qualify x-contiguous pitched field views and anisotropic resident FP32 negative Laplacian on both GPUs, including periodic and zero exterior boundaries, partial tiles and storage guards.
- [x] Qualify centered-difference spectral Poisson reference and its resident spatial residual.
- [x] Qualify compact matrix-free field CG, including the mean-zero periodic subspace, mixed boundaries, true residual, iteration budget and terminal state.
- [x] Qualify matrix-free CG beyond 65535 unknowns, including partial reduction tiles and large periodic fields.
- [x] Measure matched continuous/discrete spectral Poisson, matrix-free CG and assembled CSR CG under fixed-domain grid refinement.
- [x] Qualify fused explicit diffusion, periodic conservation, exterior flux, and first-order temporal refinement.
- [x] Qualify rectangular separable field basis actions and explicit pass order.
- [x] Qualify rectangular block CSR contraction, coefficient refresh, empty rows, and dense/scalar CSR agreement.
- [x] Measure matched block CSR, dense and scalar CSR resident contraction, coefficient refresh, topology preparation and storage.
- [x] Qualify grouped and depthwise spatial cross-correlation with explicit window geometry and pitched channels.
- [x] Qualify packed signed INT8 spatial contraction and exact fixed-point requantization with rounding and saturation.
- [x] Qualify local-halo FP32 spatial contraction and fused INT8 contraction/requantization.
- [x] Measure direct, local halo, explicit global halo and separate/fused integer epilogues with exact results.

- [x] Establish only the multidimensional view, pitch, indexing, boundary and halo contracts required by field and transform workloads. Represent logical extents separately from allocation and storage layout.
- [x] Resident local stencils, periodic and explicit nonperiodic boundary conditions, separable basis actions, grouped/depthwise spatial contractions and quantized spatial contraction with stated accumulator, rounding and saturation behavior.
- [x] Block-sparse contraction with reusable topology and independently refreshed coefficients; compare directly against dense and scalar sparse representations including setup and memory costs.
- [x] Matrix-free elliptic operator and conservative field evolution; qualify manufactured solutions, assembled/reference operator agreement, grid/time refinement and conservation. Compare the periodic finite-difference elliptic solve against the continuous spectral solve under grid refinement. Exercise a quantized spatial block against an exact integer reference.
- [x] Measure direct indexing, local tiles, fused epilogues, halo materialization and intermediate lifetimes on both GPU APIs.
- [x] Complete installed structured-field and spatial consumer qualification and close T3.

## T4 — Dense numerical algebra and precision

- [x] Qualify batched FP32 Householder QR and resident Q/Q^T application, including rectangular and rank-deficient matrices, scaled columns, pitches, orthogonality and reconstruction.
- [x] Qualify batched multiple-RHS QR least squares, explicit diagonal rejection, orthogonal residual coordinates and independent batch status.
- [x] Qualify batched real symmetric eigensystems, independent sweep budgets and convergence, eigenpair residuals, orthogonality and clustered subspaces.
- [x] Qualify native complex Hermitian eigensystems with phase-aware unitary rotations and clustered subspaces.
- [x] Qualify generalized Hermitian-definite eigensystems through batched Cholesky, triangular congruence and back-transformation, including indefinite metrics and metric orthogonality.
- [x] Qualify native real and complex FP64 GEMM, exact dyadic products, transpose/adjoint, pitched storage and cancellation beyond FP32 resolution.
- [x] Qualify compensated binary32 contraction with independently corrected product and accumulation rounding, cancellation and general dyadic reference cases.
- [x] Compare resident real FP32, blocked FP32, compensated FP32 and native FP64 contraction timings and error against matched exact binary64 references.
- [x] Qualify mixed-precision SPD refinement using a reused FP32 Cholesky factor and FP64 residual/solution on dense manufactured systems with known condition numbers and rejected factors.
- [x] Qualify resident mass-weighted lattice dynamical matrices and Hermitian eigensystems against analytic dispersion, acoustic subspaces and unstable modes.
- [x] Qualify explicit residual replacement and continuation of resident batched CG/PCG on nontridiagonal systems with independent convergence counts.
- [x] Measure dense factorization and eigensystem compositions across representative orders and populations; qualify installed dense numerical consumers.

- [x] Batched small/medium dense contractions, factorizations and multiple-RHS solves. Implement QR/orthogonalization and real symmetric/complex Hermitian eigensystems for explicit supported domains; include a generalized Hermitian-definite problem through a composed solve.
- [x] Qualify ill-conditioned and nontridiagonal solver fixtures, true residuals, breakdown, residual replacement/refinement and independently converging batches. Do not silently regularize or reduce precision.
- [x] Establish selected FP64 real and complex operations on capable hardware and a native or representation-based higher-accuracy comparison for a contraction or solver. Distinguish native capability, numerical correctness and speed; retain exact and bounded-error contracts separately.
- [x] Measure backward error, forward error where meaningful, orthogonality, clustered eigenspaces and subspace residuals. Compose a lattice dynamical matrix and verify acoustic modes, dispersion and negative eigenvalues without clipping.

## T5 — Indexed and temporal computation

- [x] Qualify FP32 indexed min/max with exact non-NaN ordering, signed zeros, subnormals, infinities and empty identities in direct and tiled schedules.
- [x] Qualify FP32 indexed value and argument extrema, lowest original source index ties, empty argument sentinel and direct/tiled agreement.
- [x] Qualify pitched FP32 vector sums, direct and tiled schedules, repeated sources, coefficient refresh, guards and bounded rounding.
- [x] Qualify resident periodic bin keys, exact fractional boundaries, stable sorting and CSR incidence rebuilt across changing positions with a dependent vector reduction.
- [x] Qualify destination-owned periodic pair force, energy and virial from resident bins, including wrapped aliases, coincidence, cutoff and momentum.
- [x] Qualify resident half-pair count/scan/emission, exact unordered topology, guarded capacity and overflow rejection.
- [x] Qualify half-pair FP32 atomic force, energy and virial publication from resident topology, including capacity rejection and momentum residual.
- [x] Qualify half-pair evaluation with resident endpoint incidence and destination-owned FP32 reduction, including capacity rejection and momentum residual.
- [x] Measure matched full, atomic and incidence schedules with retained and rebuilt resident topology; compare provisioned storage and distribution sensitivity.
- [x] Measure parallel destination-owned traversal against scalar traversal, retaining the same resident bins without pair storage; all timed numerical checks pass.
- [x] Qualify the parallel traversal's edge cases and resident periodic velocity-Verlet trajectory with changing topology, independent FP64 reference and conservation checks.
- [x] Qualify bounded weighted overlap-add with circular state, varying coefficients, coverage, explicit tail retirement and independent interleaved streams.
- [x] Measure bounded asynchronous overlap-add delivery with staged and direct output, explicit retirement, input transfers and CPU consumption.
- [x] Verify corrected native placement reporting on both physical APIs; original Vulkan placement metadata is invalid, not inferred from capabilities.

- [x] Extend prepared incidence and indexed reductions to FP32 scalar extrema, value/argument extrema and pitched vector sums, with explicit tie, non-NaN domain, identity, ordering and collision semantics. Separate immutable topology, mutable coefficients and changing topology.
- [x] Implement periodic spatial binning and neighbor-based pair interactions as a composition. Compare half-list accumulation, incidence gather and full-list computation including topology preparation and storage; check force symmetry, momentum, virial and energy drift in the specified fixtures.
- [x] Resident scatter/gather composition and bounded weighted overlap-add with explicit coverage, normalization, tails, retirement and placement. Preserve independent state across in-flight jobs.
- [x] Exercise changing distributions and bounded streams. Measure contention-sensitive schedules, preparation/reuse economics, provisioned logical storage, transfer volume and complete delivery cost. Dense and long-horizon trajectory conservation and native allocation overhead remain outside the tested scope.

## T6 — Nonlinear mathematics and compositions

- [x] Qualify materialized FP32 attention with stable interval-masked softmax, pitched operands, empty rows and independent probability/output references.
- [x] Qualify bounded-memory tiled attention with online normalization, independent output pitches and cross-tile extrema.
- [x] Measure materialized and tiled attention under matched full, causal and windowed masks, rectangular populations and multiple value-channel tiles.
- [x] Measure split-key attention with bounded partial state and stable cross-partition normalization, against both retained controls; timed output verification passed.
- [x] Confirm split-key edge-case qualification, including inactive partials and guards.
- [x] Qualify pitched RMS normalization, pairwise positional rotations and gated contraction composition against independent FP64.
- [x] Qualify analytic decay residual/Jacobian, direct and materialized Jacobian actions, and resident Gauss–Newton step including failed-factor publication.
- [x] Qualify a bounded Boys-function ladder and signed screened Gaussian moment accumulation, including derivative identity, recurrence boundary and cancellation.
- [x] Qualify periodic Burgers evolution with explicit interface fluxes and fused flux evaluation, independent FP64 evolution, conservation and grid convergence.
- [x] Measure resident Burgers evolution and Boys moment composition with FP32, packed FP16 and packed BF16 argument storage, checking decoded-domain arithmetic and original-domain representation error separately.

- [x] Stable masked attention, positional rotations, normalization and gated contractions with explicit accumulation, empty-row and mask semantics. Compare tiled/fused execution against a separately materialized reference; avoid compulsory quadratic intermediate storage.
- [x] Analytic derivative and Jacobian-action composition, resident nonlinear least-squares/optimization step and representative special-function recurrence with specified range and accuracy. Keep solver policies above primitive arithmetic; general automatic differentiation lowering belongs to later compiler work.
- [x] Qualify a screened integral/accumulation proxy and a nonlinear conservative field evolution or equivalent independently specified scientific composition. Test derivative agreement, cancellation, extreme inputs, conservation and convergence.
- [x] Measure complete compositions and retained state, not just their constituent kernels. Establish low-precision storage and higher-precision accumulation choices using the same explicit numerical contract.

## T7 — Closeout and compiler readiness

- [x] Establish reproducible spatial benchmark measurements using five measured processes, each preceded by a matching warm-up process; retain chronological timing evidence.
- [x] Investigate the Vulkan spatial timing discrepancy with predecessor and batch-depth controls and coarse system counters. Measured processes reproduce the slower regime; corrected trace collection passes. All three initial warm-up processes contain the fast-to-slow transition near the tiled prelude.
- [x] Characterize the [dynamic Vulkan timing transition](../research/experiments/results/gpu-foundation.md#continuous-queue-transition-correlation): compute queue creation and release transiently recover the fast regime, with distinct recovery windows and a measured sustained throughput gain. Keep external intervention separate from unprimed qualification. Platform remediation and causal investigation are tracked separately.
- [x] Qualify asymmetric compute-queue intervention on the continuous spatial fixture: 150/450 ms sustains fast execution in all 10486 batches, including transition overlaps, with 78.8% complete throughput gain against the original unprimed control.
- [x] Compare independent node 0 telemetry with and without the asymmetric intervention: both regimes reproduce at essentially identical reported 3D-node frequency; sampling alone does not restore performance.
- [x] Identify the Vulkan process execution node: Windows GPU Engine counters report physical adapter 0, engine 0, type 3D, matching the sampled node.
- [x] Compare independent GEMM and streaming bandwidth: the 1024-square GEMM accelerates 1.636 times, smaller fill/scale/sum cases benefit, and the largest streaming cases do not systematically improve.
- [x] Compare adapter memory telemetry: reported memory frequency changes by 1.72%, relative power rises 48.4%, and both execution regimes reproduce.
- [x] Compare native Vulkan queue families without external intervention: dedicated compute sustains the fast spatial regime in the mirrored comparison. Prefer timestamp-capable graphics-free compute in the native runtime.
- [x] Requalify the Vulkan default queue selection: Release build, host numerical test, ordinary native suite (including indirect dispatch), asynchronous submissions and host-visible qualification pass on family 1.
- [x] Establish independent workload costs on the new default; repeat the retained PR2 and numerical expansion benchmark campaigns on both APIs (62550 measured samples across controls, foundation and expansion). Keep the [open timing investigations](../research/experiments/results/gpu-foundation.md#open-execution-timing-investigations-after-queue-correction) separate from the native queue-selection correction.
- [x] Repeat the earlier GPU arithmetic and representation campaigns on the corrected default (11115 measured samples across 17 campaigns). Compare matched numerical contracts and complete costs; supersede historical calibration without discarding the original observations.
- [x] Repeat provisioned and in-flight execution, placement, fusion, completion and extended radix diagnostics (8820 measured samples across 14 campaigns).
- [x] Compare completion-stage timestamp boundaries, independent and dependent compositions, idle recovery, and single-query versus batched split attention. Preserve the single-query D3D12 timestamp anomaly as a separate measured limitation; batched attention and complete wall delivery show near-parity.
- [x] Qualify sustained useful-work delivery under default clock policy on both GPU APIs. The [sustained delivery repeat](../research/experiments/results/gpu-foundation.md#sustained-delivery-after-synchronization-correction) passes all 936 measured samples; full batching improves small resident throughput 32.07x Vulkan and 37.89x D3D12 against synchronous single-job delivery. The completed-prefix timeline and readback publication corrections pass native physical qualification. Grouped GEMM and split-attention dependencies improve throughput at unchanged dispatch count. Completion probes contribute at most 0.54%/4.21% of median submission time; amortize the remaining finish-and-enqueue cost according to readiness, latency and storage. Retain the single-query timing discrepancy as a separate investigation; do not require peak clocks or artificial keep-alives.
- [ ] Review the numerical schedules and native execution paths for decisions justified primarily by minimizing dispatch or barrier count. Reevaluate fusion, decomposition, batching, dependency placement and memory publication across dense, sparse, spectral, reduction, ordering and iterative workloads. Retain measured wins; correct avoidable serialization and any sacrifices of available parallelism, occupancy, locality or latency. Compare equivalent numerical work, genuine dependency scope, useful-work delivery and storage before selecting changes. Complete this review before closing PR3. Start with existing matched schedule comparisons and inspect native recording boundaries; retain alternate decompositions where the measured workload-dependent crossover warrants them. The graph optimizer records its independent direction contraction and column-mean partials before their consumers with a combined read frontier. The matched `graph-heads` comparison passes all 648 measured samples; coalescing improves median GPU throughput in every grouped comparison with unchanged mathematical work and dispatch order. Retain the graph-head schedule and qualify the complete model. The `copy-frontier` comparison passes all 288 measured samples; the 64 MiB population improves complete submission throughput 1.085x Vulkan and 1.079x D3D12 at unchanged work. Retain the explicit source frontier and qualify its asynchronous reader/overwrite and installed consumer contracts. The numerical schedule audit records retention decisions across dense, sparse, ordering, spectral, iterative and nonlinear paths. Compare the independent CSR transpose finalizers in `csr-topology-frontier` and qualify the complete topology/value consumer before closing the audit.
- [ ] Repeat installed core and GPU native consumers and remaining physical qualification. Investigate material reproducible regressions; preserve unresolved timing variability separately from numerical qualification and compiler cost thresholds.
- [ ] Qualify composed workloads across dense, sparse, complex/spectral, structured, irregular and nonlinear domains. Cover static and device-produced extents, reused topology, independent output consumers, aliasing, in-flight state and explicit completion.
- [ ] Demonstrate equivalent mathematical work with different representations, schedules and physical placements. Compare manually prepared reusable execution and storage plans against direct native recording, including binding, scratch, preparation and repeated execution costs.
- [ ] Consolidate and verify the [compiler requirements record](../research/experiments/results/compiler-requirements.md) against the complete tranche evidence: numerical semantics and error contracts; logical shape and indexing; representation and layout; dependencies, mutation and effects; storage liveness, placement and capacity; dynamic extents; target capabilities and costs; native lowering boundaries.
- [ ] Retain concise architecture and qualification evidence, review the cumulative implementation and remove this worklist. Identify remaining algorithm research separately from compiler blockers.

## Scope boundary

PR3 is a numerical and execution expansion, not a complete scientific application suite or a universal implementation of every algorithm. Establish the stated representative capabilities, independent numerical contracts, real native execution and measured limitations. Exact complex modular contraction, additional precision formats, arbitrary tensor layouts, general-purpose automatic differentiation, exhaustive eigensolver and FFT specialization, and full coverage on every target remain extensions unless required to meet a stated gate.

Native CPU/AIE execution and cross-target partitioning belong to the [native heterogeneous execution worklist](NATIVE_EXECUTION_WORKLIST.md), beginning in PR4. PR3 closes GPU numerical expansion and its compiler-readiness evidence. Compiler development follows the native execution work, starting with a complete lowering path for a bounded mathematical program with explicit representation, dependencies and storage planning. Select initial programs from qualified compositions; neither exhaustive numerical-library coverage nor a universal intermediate representation is a prerequisite.
