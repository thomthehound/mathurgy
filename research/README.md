# Numerical and architectural research

Mathurgy separates numerical semantics from execution representation and physical placement. This record identifies candidate algorithms, analytical constraints and experimental decisions. Published results and mathematical bounds do not establish performance on Mathurgy's targets.

## Numerical contracts

Support binary16, bfloat16, binary32, binary64 and binary80 independently of host ABI. Keep wider internal precision available. Distinguish operation-level rounding, exact reductions, reproducibility, bounded error and explicitly relaxed computation. A single rounded exact dot product is not equivalent to sequential rounded FMAs. Delay normalization or representation conversion only when the numerical contract permits it.

For scaled integer operands bounded by Amax and Bmax, a contraction of length K requires pairwise coprime moduli with product P > 2 K Amax Bmax for unique signed CRT reconstruction. For signed residue radius r and w-bit accumulator, K r² <= 2^(w-1)-1 is a sufficient accumulation bound. Fixed-point conversion errors remain even when the integer contraction is exact:

    |Atilde Btilde - AB| <= |A||Delta B| + |Delta A||B| + |Delta A||Delta B|.

Select scales jointly, accounting for operand correlation and cancellation. Candidate representations include binary limbs, redundant digits, carry-save, floating expansions, fixed point, residues, block floating point and exact/binned accumulators.

## Residue systems and reconstruction

Compare prime and general coprime bases, near-power-of-two moduli, mixed widths and asymmetric digit decompositions. Basis selection must minimize total encoding, matrix execution, reduction, reconstruction and movement cost, not simply channel count. Retain residue representations across compatible regions; base extension, rescaling and range checks are required. Never reconstruct from an insufficient modulus product.

For P_i=P/m_i, centered t_i=(r_i/P_i) mod m_i (modular inverse), S=sum(t_i P_i), and x=S-qP:

- Direct weighted CRT and Garner mixed radix are baselines.
- Approximate quotient: estimate S/P using sum(t_i floor(2^F/m_i))/2^F. Error <= sum(abs(t_i))/2^F. With error < 1/2, round to an integer and apply at most one exact centered-range correction.
- Redundant modulus m_r coprime to P: recover q=(S-r_r) inverse(P,m_r) mod m_r if the known q interval is narrower than m_r. With odd primary moduli and m_r=256, only the lowest radix-256 coefficient of S is needed.
- Matrix reconstruction: express P_i in signed radix-256 digits, multiply a batch of centered t_i by the constant digit matrix, normalize and correct. Compare with vector MAC and direct reconstruction, including layout cost. This is a candidate, not a demonstrated speedup.

The existing 18-prime example has 138-bit capacity for signed 64-bit operand products at K=256. An additional residue channel adds 1/18 to contraction count, not necessarily runtime. At K=16384 and p-bit magnitudes bounded by 2^p-1, use P > 2K(2^p-1)^2. A finite modulus list that cannot satisfy this is invalid.

## Complex contractions and transforms

For odd m with s²=-1 mod m, compute A±=Ar±sAi and B±=Br±sBi, then two modular real matrix products C±. Recover Cr=(C+ + C-)/2 and Ci=(C+ - C-)/(2s) with modular inverses. Eligible odd moduli have all prime factors congruent to 1 mod 4. Other moduli can use modular 3M. Both signed components need P > 4K(2^p-1)^2. Greedy hybrid 2M/3M selection is not globally optimal; candidate basis search must compare complete costs.

A prior analytical comparison at K=16384 gave 48 vs 34 real byte contractions for 53-bit magnitudes (3M vs 2M); 57 vs 42 at 64 bits. These are contraction counts, not floating-point error guarantees or hardware speedups.

Investigate native complex integer FFT stages, spatial pipelines, block scaling, high-precision twiddles, Stockham and Cooley–Tukey layouts, and batched small DFTs. A unitary stage with operator error delta and local arithmetic error rho obeys E_next <= (1+delta)E + delta||x||₂ + rho. Allocate precision by stage. For exact integer convolution, NTT prime moduli need N | (m-1); a GEMM basis cannot be reused indiscriminately. NTT is not a general complex FFT.

## Wide arithmetic and reductions

For radix 2^b and L partial products, unsigned coefficient <= L(2^b-1)^2. Compare 8-, 16-, 22- and 32-bit limbs, signed digits, carry-save and operand layouts. Native 32×32 multiplication may itself require smaller operations. Model multiplier inputs independently, including signedness and non-power-of-two hardware widths such as 18-bit and 27-bit operands. For a signed asymmetric 27×18 unit, one unsigned 24-bit significand fits on the wide input and a 17+7-bit decomposition fits on the narrow input in two products. A signed 27×24 unit admits a 23+1-bit decomposition. Accumulator width and contraction length constrain how long partial products can remain unnormalized. Compare these with symmetric decompositions and three 24×8-bit products on uint32 execution units; multiplication counts alone are not performance evidence.

For ordinary limb sums s_i, define generate g_i=[s_i>=B] and propagate p_i=[s_i=B-1]. Pack flags G,P. With zero incoming carry, carry-in mask C=((P|G)+G)^P. Compare scalar-mask transfer, parallel prefix and lane-local carry. Preserve redundant representations when subsequent operations can consume them.

A sufficient full finite-range signed exact dot-product width is

    W = 2(emax-emin+p) + 1 + ceil(log2(K)).

At K=16384 this is 95, 537, 569, 4211 and 65673 bits for FP16, BF16, FP32, FP64 and FP80 respectively. Use actual exponent bounds rather than allocating worst-case storage per lane. Band products by their combined exponents e: k=floor(e/b), r=e-bk; accumulate S_k=sum(mn 2^r), then reconstruct sum(S_k 2^(bk)). Joint exponent analysis may sharply reduce width; dense matrix utilization remains a separate issue.

## BFP and elementary functions

A shared power-of-two step Delta with ideal non-clipping nearest quantization bounds absolute error by Delta/2. With smallest non-clipping power-of-two step and exact residual formation, successive ideal signed-byte BFP components reduce blockwise residual norm by at least a factor 127 per component. This is conditional on scale range and quantizer behavior, not an AIE2P hardware guarantee. An eight-term signed-byte dot product has absolute integer bound 2^17; a common power-of-two scaling can be exactly representable in binary32, but internal accumulation and cross-block alignment require qualification.

Compare native BF16, BFP expansion, fixed-point slices and RNS. AIE2 must not depend on BFP.

Division: for candidate quotient q at the selected integer scale, compute r=n-qd; correct to 0<=r<d and compare 2r with d for nearest-even. Square root: given floor root q, compare 4n with (2q+1)^2. Rational scaling, signed rounding, exponent boundaries and special values require separate handling. Compare Newton, Goldschmidt and digit recurrence; establish a bounded seed error before selecting correction depth.

Generate certified polynomial approximations. Compare Horner, Estrin, spatial pipelining, shared powers and table-assisted evaluation. For exact reduced x, Horner stage error E_j <= |x| E_(j+1)+E_coeff+E_eval. Include argument reduction error separately. FP80 trigonometric reduction needs exponent-indexed high-precision constants extending well beyond FP64 range. Refine uncertain results only when certified interval endpoints fail to round identically; account for compaction and latency.

## Complete scientific algorithms

Mixed-precision iterative refinement separates low-precision factorization, accurate residual and solution update. Exact residuals cannot repair an inadequate correction solve. Evaluate condition estimates, backward/forward error, convergence and precision escalation. Gram formation squares the condition number; exact products rounded to insufficient precision may lose positive definiteness. Preserve wider representations through factorization where permitted. For Hermitian eigensystems evaluate residual, orthogonality, spectral gap and invariant-subspace accuracy rather than requiring an arbitrary basis for a degenerate eigenspace.

Structured sparse integer acceleration requires legal encoded groups, not just global density. Any four-element group can be decomposed into two groups containing at most two nonzeros, but two sparse contractions may lose to one dense contraction. Compare dense, structured sparse, irregular sparse and skipped blocks; never prune values without an explicit approximation contract. RNS preserves structural zeros. Evaluate coefficient precision using componentwise bounds sum(e_ij |x_j|). Investigate block Krylov and communication-avoiding algorithms with basis-conditioning safeguards.

### Clustering and partitioning

Planned numerical extension: Lloyd, exponential-moving-average mini-batch (e-means), spherical and population-balanced clustering. Provide reusable nearest-centroid and top-k assignment, per-cluster counts and vector reductions, weighted sufficient-statistic updates, and explicit empty-cluster revival and final-assignment semantics. Balanced assignment uses dual bias updates; approximate balance and hard capacity constraints are distinct contracts.

Compare materialized, tiled and split-centroid assignment with independent reference distances and explicit tie, accumulation and representation semantics. Avoid compulsory point-by-centroid storage; qualify cancellation-sensitive distances, degenerate clusters and uneven populations. Measure time to matched distortion and balance, including initialization, assignment, updates, final relabeling and workspace. Retain clustering as a candidate composed workload for native execution and compiler planning, not a prerequisite for either.

## Device execution and contention

AIE2 and AIE2P document different native matrix shapes and vector memory widths. Relevant byte shapes are 4×8×8 and 8×8×8 respectively; actual instruction count and throughput must be measured. GPU capabilities are driver/API-specific: enumerate cooperative matrix combinations, integer and floating-point features, float controls and subgroup properties. Hardware instruction availability is not proof of API exposure or correct numerical semantics.

CPU candidates include x87 extended precision, scalar integer and floating-point instructions, MMX, 3DNow!, SSE-family and AVX-family operations where exposed by the processor and supported execution environment. Arm candidates include scalar arithmetic, Advanced SIMD (Neon), SVE/SVE2, SME and specialized integer/matrix operations when exposed. Arm execution is a research target, not part of the current physical qualification matrix. GPU candidates include scalar, vector, matrix and specialized arithmetic units. Enumerate processor, OS and API capabilities separately from physical execution resources. Distinct instruction sets can share register files, issue ports and pipelines; an unused ISA does not establish idle independent hardware. Measure instruction throughput and latency, mode transitions, simultaneous execution, register pressure, cache and memory contention, power and frequency effects. Compare single-resource and combined execution under identical numerical contracts. Retain older or specialized methods when they offer a demonstrated numerical or performance advantage, not merely because the instructions exist.

Shared physical memory does not establish shared allocation, cache coherence or fence interoperability. Linux DMA-BUF import is a candidate for GPU/NPU sharing; installed support must be tested. Windows cross-device sharing is unresolved. Prove visibility and ownership in both directions with repeated distinct patterns, range checks and explicit synchronization. Measure staged transfers separately.

For an independent output partition with GPU fraction f, an optimistic overlap model is

    T(f) = max(Lg + f Tg, Ln + (1-f) Tn, (f Dg + (1-f) Dn)/B) + J

with zero launch for inactive devices and zero join overhead at endpoints. D is traffic, B aggregate available bandwidth. This ignores nonlinear rates, power, thermal effects and imperfect overlap. Actual measurements determine placement. For a 4096-square 16-channel residue GEMM, unreduced INT32 result planes alone occupy 1 GiB; writing and reading them at a hypothetical 160 GB/s costs 13.42 ms. Avoid unnecessary materialization. Initial scheduling should be coarse-grained and measured.

## Experimental gate

| ID | Experiment | Evidence required |
|---|---|---|
| H1 | Platform inventory and native INT8 contraction | Physical device, exact results, toolchain identity |
| H2 | Copy, widening multiplication, accumulator, shift/mask/permute and DMA | Raw samples, generated instruction analysis, measured cycles |
| H3 | Residue/digit/mixed-width encoding and CRT | Equal numerical contract, end-to-end component costs |
| H4 | Wide normalization and layout | Cost by width and batch, exact references, spills |
| H5 | Native BFP and asymmetric arithmetic | Conversion/accumulation semantics, error and throughput |
| H6 | Exact reduction and banded contraction | Cancellation, dynamic range, spatial utilization |
| H7 | Division and square root | Proven seed bounds, bounded correction, independent reference |
| H8 | Elementary functions | Certified intervals, small-format exhaustive and hard rounding tests |
| H9 | FFT and convolution | Twiddle/stage error, permutation cost, size crossover |
| H10 | CPU and GPU resource capabilities and equivalent execution kernels | Enumerated features, independently verified physical execution, resource contention and utilization |
| H11 | Sharing and contention | Visibility, data traffic, simultaneous throughput and tails |
| H12 | Representation IR and execution planning | Legal conversions and evidence-backed costs |

Initial instruments cover platform inventory, single-tile byte contraction, full-width INT16 matrix contraction, copy, signed widening multiplication and host CRT comparison. They do not yet establish physical throughput, BFP semantics, cross-device sharing, or a production compiler architecture. Compare algorithms under identical numerical contracts and input sets. Preserve raw results, software versions and device identities locally; distinguish host arithmetic timing, device call/readback, kernel cycles and end-to-end execution. The experimental gate remains open until physical correctness and competing end-to-end costs are established.

## GPU arithmetic campaign

The December 2026 GPU arithmetic campaign established exact finite narrow and FP32 dot products, native and decomposed significand contractions, and measured tradeoffs between limb arithmetic, byte decomposition and residues. See [results and decisions](experiments/results/gpu-arithmetic.md). Further precision and representation experiments are deferred in favor of general numerical facilities; retain the existing instruments for subsequent hardware and workload studies.

## Literature

The bibliography includes papers inspected at varying levels of detail; a citation is not a claim that every theorem has been independently reviewed.

### Contractions, residue systems, and numerical analysis

- [FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have](https://arxiv.org/abs/2609.37693)
- [Ozaki Scheme II](https://arxiv.org/abs/2504.08009)
- [Error Analysis of Matrix Multiplication Emulation Using Ozaki-II Scheme](https://arxiv.org/abs/2602.02549)
- [Analysis of Floating-Point Matrix Multiplication Computed via Integer Arithmetic](https://doi.org/10.1137/25M1768539)
- [Providing Accuracy Guarantees for the Fixed-Point Emulation of Matrix Multiplication](https://arxiv.org/abs/2611.19008)
- [You Only Convert Twice: Ozaki Scheme II for Chained Tensor Mode Products](https://arxiv.org/abs/2610.05059)
- [Emulating DGEMM and ZGEMM with INT8 Matrix Engines on Intel Arc GPUs](https://arxiv.org/abs/2610.26945)
- [The 2M Multiplication Algorithm for Complex Matrices](https://arxiv.org/abs/2609.05419)
- [Stability of a Method for Multiplying Complex Matrices with Three Real Matrix Multiplications](https://doi.org/10.1137/0613043)
- [Shenoy–Kumaresan base extension](https://digitalcommons.uri.edu/ele_facpubs/710)
- [CRT-based power-of-two scaling](https://doi.org/10.3390/e24121824)
- [Ozaki Scheme II Is Fast on CPUs Too](https://arxiv.org/abs/2609.27831)
- [Accelerating Multiple-Precision LU Decomposition with Ozaki Scheme II](https://arxiv.org/abs/2609.29554)
- [Matrix Multiplication in Multiword Arithmetic](https://doi.org/10.1137/21M1465032)
- [Fast and accurate algorithms for matrix multiplication using FMA](https://doi.org/10.1007/s13160-026-00816-8)

### Wide arithmetic, precision, and elementary functions

- [Block Format Error Bounds and Optimal Block Size Selection](https://arxiv.org/abs/2210.05470)
- [Efficient Additions and Montgomery Reductions of Large Integers for SIMD](https://arxiv.org/abs/2308.16432)
- [DigitsOnTurbo](https://arxiv.org/abs/2604.21566)
- [High-Performance Elliptic Curve Point Addition on Versal AI Engine](https://doi.org/10.1109/MM.2026.3669947)
- [Fast Exact Summation Using Small and Large Superaccumulators](https://arxiv.org/abs/1505.05571)
- [Rigorous Floating-Point Mixed-Precision Tuning](https://soarlab.org/publications/2017_popl_cbbsgr/)
- [Inexactness and Correction of Floating-Point Reciprocal, Division and Square Root](https://arxiv.org/abs/2404.00387)
- [RLIBM-ALL](https://arxiv.org/abs/2108.06756)
- [RLIBM-MultiRound](https://arxiv.org/abs/2504.07409)
- [Ziv: A Language for Correctly Rounded Math Libraries](https://arxiv.org/abs/2611.30346)
- [Accuracy of the Discrete Fourier Transform and the Fast Fourier Transform](https://doi.org/10.1137/S1064827593247023)
- [Error Analysis of Some Operations Involved in the Cooley-Tukey Fast Fourier Transform](https://doi.org/10.1145/3368619)
- [An FFT Optimal Scaling Vector Search Scheme Based on Dynamic Programming](https://doi.org/10.1049/cds2/5773930)

### Scientific algorithms

- [Accelerating the Solution of Linear Systems by Iterative Refinement in Three Precisions](https://doi.org/10.1137/17M1140819)
- [A New Analysis of Iterative Refinement and Its Application to Accurate Solution of Ill-Conditioned Sparse Linear Systems](https://doi.org/10.1137/17M1122918)
- [Five-Precision GMRES-Based Iterative Refinement](https://doi.org/10.1137/23M1549079)
- [Mixed precision strategies for preconditioned GMRES](https://doi.org/10.1093/imanum/drag071)
- [Adaptive Precision Sparse Matrix–Vector Product and Its Application to Krylov Solvers](https://doi.org/10.1137/22M1522619)
- [A Numerically Stable Communication-Avoiding s-Step GMRES Algorithm](https://doi.org/10.1137/23M1577109)
- [Mixed-Precision Cholesky QR Factorization](https://doi.org/10.1137/14M0973773)
- [Numerically Stable Cholesky-QR on GPU via Mixed-Precision Randomized Preconditioning](https://arxiv.org/abs/2606.18411)
- [Three mixed-precision preconditioners for CholeskyQR](https://arxiv.org/abs/2611.32915)
- [Iterative refinement for symmetric eigenvalue decomposition](https://doi.org/10.1007/s13160-018-0310-3)
- [Iterative refinement for symmetric eigenvalue decomposition II: clustered eigenvalues](https://doi.org/10.1007/s13160-019-00348-4)
- [Mixed-Precision Orthogonalization-Free Projection Methods for Eigenvalue and Singular Value Problems](https://doi.org/10.1137/25M1756922)
- [A survey of numerical linear algebra methods utilizing mixed-precision arithmetic](https://doi.org/10.1177/10943420211003313)
- [Acc-SpMM](https://arxiv.org/abs/2501.09251), [cuTeSpMM](https://arxiv.org/abs/2504.06443), [AsyncSparse](https://arxiv.org/abs/2604.17834), [BlockSmith](https://doi.org/10.1145/3828547)

### Architecture and scheduling

- [Architecture-Aware Models of AI Engines for High-Performance Matrix Matrix Multiplication](https://doi.org/10.1145/3754598.3754612)
- [Roofline Analysis of Tightly-Coupled CPU-GPU Superchips](https://doi.org/10.1145/3731599.3767497)
- [Heterogeneous task scheduling](https://doi.org/10.1002/cpe.1631)
- [Hierarchical task scheduling](https://doi.org/10.1002/cpe.7811)

## Reproducible host studies

See [experiment commands](experiments/README.md) and [reference output](experiments/results/) for the complex, rounding, scientific and placement studies.
