# Single-reduction CG/PCG

The conventional recurrence computes the curvature directly, p^T A p. With z = M^-1 r and w = A z, a single-reduction recurrence instead computes rho = r^T z and delta = z^T w together. For subsequent steps:

```
beta = rho / rho_previous
curvature = delta - beta * rho / alpha_previous
alpha = rho / curvature
p = z + beta * p_previous
q = w + beta * q_previous
x = x + alpha * p
r = r - alpha * q
```

The first step uses curvature = delta, p = z and q = w. The transformed recurrence is equivalent in exact arithmetic for SPD A and a fixed SPD preconditioner. It introduces a subtractive curvature estimate and a recursive A*p vector. A scalar CSR implementation could combine matvec, dot products and controller in one dispatch and update the vectors in another. This needs an additional persistent vector for w (and z for preconditioning if retained separately). An exact completed-step status also needs a norm observation after the final update; reporting convergence at the next producer changes that publication contract.

## Host experiment

```powershell
python research/experiments/single_reduction_cg.py
```

Six stored SPD tridiagonal/diagonal systems, CG and Jacobi PCG, two relative recursive-residual targets and four arithmetic schedules give 96 cases. All resident vectors and matrix products use FP32; ordinary and single use FP32 dot products and coefficients, single-scalar64 widens only scalar calculations, single-wide also widens dot products. Coefficients used in vector updates remain FP32. The reductions follow the scalar GPU tile grouping, but the host uses separate rounded operations rather than modelling target-dependent FMA contraction. No host timing is used to predict GPU performance. The true residual and forward error use the stored matrix and RHS with an independent FP64 banded solve. Converged denotes recursive-residual convergence, not certification of the independently recomputed residual.

Representative unpreconditioned results at target 1e-6 (NumPy 2.3.5, SciPy 1.17.0):

| System | Condition number | Ordinary steps | Single steps | Single scalar64 steps | Single wide steps |
|---|---:|---:|---:|---:|---:|
| Dominant | 3.258 | 10 | 10 | 10 | 10 |
| Shifted | 1.019e4 | 103 | 103 | 103 | 103 |
| Poisson | 4.258e5 | 82 | 82 | 82 | 82 |
| Scaled | 4.191e5 | 67 | 89 | 92 | 73 |
| Diagonal | 1.000e4 | 366 | 379 | 375 | 371 |
| Cancellation | 6.711e7 | 3 | Breakdown after 1 | Breakdown after 1 | Breakdown after 3 |

The cancellation case uses A = diag(1, 2^26), b = (1,1), x = 0. Ordinary CG returns the exact stored solution within three iterations at the looser target. The FP32 single-reduction curvature estimate becomes zero on the second step; scalar64 alone does not restore the lost information. With wide dot products and FP32 vector state the recurrence still breaks down, with a relative true residual of 6.708. Jacobi preconditioning solves this diagonal case in one step under all four schedules. The counterexample establishes that widened coefficients alone do not make the transformed FP32-vector recurrence interchangeable with ordinary CG.

At target 1e-8 on the scaled system, ordinary CG requires 174 steps and single CG 245; the minimum estimated curvature/delta ratio for the latter is 6.702e-4. True relative residuals are 3.342e-7 and 3.440e-7 respectively. Even ordinary CG can report recursive convergence well below its independently recomputed residual; e.g. Poisson at target 1e-8 has true residual 6.124e-7 after 731 ordinary steps. No schedule is qualified for certified true-residual convergence by this experiment.

## Decision

Do not substitute the single-reduction recurrence for conventional CG/PCG under its existing contract. Retain the direct-curvature completion schedules for physical measurement. A distinct recurrence would require an explicit numerical contract and independent conditioning, breakdown and residual-gap qualification. Wider scalar arithmetic is not sufficient, and a heuristic fallback would reintroduce global dependencies without a defined acceptance contract.
