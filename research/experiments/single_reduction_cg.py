"""Host study of single-reduction CG/PCG with FP32 resident vectors."""
import numpy as np
from scipy.linalg import eigvalsh_tridiagonal, solveh_banded


def dot(a, b, dtype):
    # Same 256-element tiles and binary-tree grouping as the scalar GPU solver.
    terms = a.astype(dtype, copy=False) * b.astype(dtype, copy=False)
    padded = np.zeros(((len(a) + 255) // 256, 256), dtype=dtype)
    padded.ravel()[:len(a)] = terms
    partial = padded[:, :128] + padded[:, 128:]
    for stride in (64, 32, 16, 8, 4, 2, 1):
        partial = partial[:, :stride] + partial[:, stride:2*stride]
    final = np.zeros(256, dtype=dtype)
    final[:len(partial)] = partial[:, 0]
    final = final[:128] + final[128:]
    for stride in (64, 32, 16, 8, 4, 2, 1):
        final = final[:stride] + final[stride:2*stride]
    return final[0]


def multiply(d, e, x):
    out = np.zeros_like(x)
    out[1:] = e*x[:-1]
    out += d*x
    out[:-1] += e*x[1:]
    return out


def solve(d, e, b, inverse, tolerance, budget, method):
    x = np.zeros_like(b)
    r = b.copy()
    z = inverse*r
    p = z.copy()
    q = np.zeros_like(b)
    dtype = np.float64 if method in ('single-scalar64', 'single-wide') else np.float32
    dot_dtype = np.float64 if method == 'single-wide' else np.float32
    rho_old = alpha_old = None
    completed = 0
    retention = 1.0
    while True:
        norm = dot(r, r, np.float32)
        if not np.isfinite(norm):
            status = 'breakdown'
            break
        if norm <= tolerance:
            status = 'converged'
            break
        if completed == budget:
            status = 'budget'
            break
        rho = dtype(dot(r, z, dot_dtype))
        if not np.isfinite(rho) or rho <= 0:
            status = 'breakdown'
            break
        beta = dtype(0) if rho_old is None else rho/rho_old
        if rho_old is not None and (not np.isfinite(np.float32(beta)) or np.float32(beta) < np.finfo(np.float32).tiny):
            status = 'breakdown'
            break
        if method == 'ordinary':
            if rho_old is not None:
                p = z + np.float32(beta)*p
            q = multiply(d, e, p)
            curvature = dot(p, q, dot_dtype)
        else:
            w = multiply(d, e, z)
            delta = dtype(dot(z, w, dot_dtype))
            if not np.isfinite(delta) or delta <= 0:
                status = 'breakdown'
                break
            curvature = delta if rho_old is None else delta - beta*rho/alpha_old
            retention = min(retention, float(curvature/delta))
            if rho_old is None:
                q = w
            else:
                p = z + np.float32(beta)*p
                q = w + np.float32(beta)*q
        if not np.isfinite(curvature) or curvature <= 0:
            status = 'breakdown'
            break
        alpha = np.float32(rho/curvature)
        if not np.isfinite(alpha) or alpha < np.finfo(np.float32).tiny:
            status = 'breakdown'
            break
        x += alpha*p
        r -= alpha*q
        z = inverse*r
        completed += 1
        rho_old, alpha_old = rho, dtype(alpha)
    return x, r, status, completed, retention


def fixtures():
    n = 257
    yield 'dominant', np.where(np.arange(n)%3==0, 8., 4.).astype(np.float32), -np.ones(n-1,np.float32)
    yield 'shifted', np.full(n, 2+2**-12, np.float32), -np.ones(n-1,np.float32)
    n = 1024
    yield 'poisson', np.full(n, 2., np.float32), -np.ones(n-1,np.float32)
    n = 257
    scale = np.exp2((np.arange(n)%7)-3).astype(np.float32)
    yield 'scaled', np.float32(2+2**-8)*scale*scale, -scale[:-1]*scale[1:]
    yield 'diagonal', np.geomspace(1., 1e4, n).astype(np.float32), np.zeros(n-1,np.float32)
    yield 'cancellation', np.array([1., 2.**26], np.float32), np.zeros(1,np.float32)


def main():
    print('case condition preconditioner target method status steps recursive true gap forward retention')
    for name, d, e in fixtures():
        n = len(d)
        d64, e64 = d.astype(np.float64), e.astype(np.float64)
        eig = eigvalsh_tridiagonal(d64,e64)
        assert eig[0] > 0
        expected = ((np.arange(n)*17 % 29)-14)/16
        b = (np.ones(n, np.float32) if name == 'cancellation' else
             multiply(d64,e64,expected).astype(np.float32))
        b64 = b.astype(np.float64)
        band = np.zeros((2,n)); band[0] = d64; band[1,:-1] = e64
        reference = solveh_banded(band,b64,lower=True)
        bnorm = np.linalg.norm(b64)
        for pcg in (False,True):
            inverse = np.float32(1)/d if pcg else np.ones(n,np.float32)
            for target in (1e-6,1e-8):
                tolerance = np.float32((target*bnorm)**2)
                for method in ('ordinary','single','single-scalar64','single-wide'):
                    x,r,status,steps,retention = solve(d,e,b,inverse,tolerance,4*n,method)
                    actual = b64-multiply(d64,e64,x.astype(np.float64))
                    recursive = np.linalg.norm(r.astype(np.float64))/bnorm
                    true = np.linalg.norm(actual)/bnorm
                    gap = np.linalg.norm(actual-r.astype(np.float64))/bnorm
                    forward = np.linalg.norm(x-reference)/np.linalg.norm(reference)
                    print(f'{name} {eig[-1]/eig[0]:.3e} {"jacobi" if pcg else "none"} {target:.0e} {method} {status} {steps} {recursive:.3e} {true:.3e} {gap:.3e} {forward:.3e} {retention:.3e}')


if __name__ == '__main__':
    main()
