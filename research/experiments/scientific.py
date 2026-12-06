"""Host experiments for iterative refinement, Gram precision and sparse products."""
from fractions import Fraction as F
from math import comb
import warnings
import numpy as np
from scipy.linalg import lu_factor, lu_solve, LinAlgWarning
import mpmath as mp

mp.mp.dps = 100

def exact_residual(a, x, b):
    xf = [F(float(t)) for t in x]
    return np.array([float(bi - sum(ai * xi for ai, xi in zip(row, xf)))
                     for row, bi in zip(a, b)])

def mpval(x):
    return mp.mpf(x.numerator) / x.denominator

def refinement():
    print('REFINEMENT: n=24, FP32 factor/solve, FP64 update, 12 corrections')
    print('Reference solves the actual stored FP64 A,b at 100 decimal digits.')
    print('Exact residual computes b-Ax over exact dyadic input values, then rounds to FP64.')
    print('target_cond actual_cond residual_mode initial_forward final_forward best_forward final_backward corrections')
    rng = np.random.default_rng(20261206)
    n = 24
    q = np.linalg.qr(rng.standard_normal((n,n)))[0]
    v = np.linalg.qr(rng.standard_normal((n,n)))[0]
    truth = rng.standard_normal(n)
    for target in (1e2, 1e5, 1e7, 1e9):
        a = (q * np.geomspace(1, 1/target, n)) @ v.T
        b = a @ truth
        af = [[F(float(z)) for z in row] for row in a]
        bf = [F(float(z)) for z in b]
        reference = mp.lu_solve(mp.matrix([[mpval(z) for z in row] for row in af]),
                                mp.matrix([mpval(z) for z in bf]))
        refnorm = max(abs(z) for z in reference)
        def err(x):
            return float(max(abs(mp.mpf(float(z))-r) for z,r in zip(x,reference))/refnorm)
        def backward(x):
            return np.linalg.norm(exact_residual(af,x,bf),np.inf)/(np.linalg.norm(a,np.inf)*np.linalg.norm(x,np.inf)+np.linalg.norm(b,np.inf))
        with warnings.catch_warnings():
            warnings.simplefilter('error',LinAlgWarning)
            try:
                lu,piv = lu_factor(a.astype(np.float32))
                initial = lu_solve((lu,piv),b.astype(np.float32)).astype(np.float64)
            except LinAlgWarning:
                print(target, 'singular FP32 factors'); continue
        for mode in ('fp64','exact'):
            x = initial.copy()
            errors = [err(x)]
            steps = 0
            for _ in range(12):
                r = b-a@x if mode == 'fp64' else exact_residual(af,x,bf)
                d = lu_solve((lu,piv),r.astype(np.float32)).astype(np.float64)
                xnew = x+d
                if not np.all(np.isfinite(xnew)):
                    break
                steps += 1
                errors.append(err(xnew))
                same = np.array_equal(xnew,x)
                x = xnew
                if same: break
            print(f'{target:.0e} {np.linalg.cond(a):.3e} {mode:5} {errors[0]:.3e} {errors[-1]:.3e} {min(errors):.3e} {backward(x):.3e} {steps}')


def gram():
    print('\nGRAM: A columns (1,1), (1+2^-k,1-2^-k); exact Gram then round once.')
    print('k cond2_approx positive_definite_at_p53,p64,p106')
    for k in (20,26,27,31,32,33,40,52):
        eps=F(1,1<<k)
        a,b=(F(1),F(1)),(1+eps,1-eps)
        g00=sum(x*x for x in a); g01=sum(x*y for x,y in zip(a,b)); g11=sum(x*x for x in b)
        assert g00*g11-g01*g01 == 4*eps*eps
        outcomes=[]
        for p in (53,64,106):
            with mp.workprec(p):
                x,y,z=map(mpval,(g00,g01,g11))
                outcomes.append('yes' if x*z-y*y>0 else 'no')
        print(k, f'{2**(k+1):.3e}', *outcomes)


def sparse():
    print('\nSPARSE: probability IID nonzero Bernoulli(d) group of four has at most two nonzeros.')
    print('density eligible_group eligible_128_group_tile expected_min_passes_per_group')
    for d in (.05,.10,.20,.25,.50,.75):
        eligible=sum(comb(4,k)*d**k*(1-d)**(4-k) for k in range(3))
        passes=sum(((k+1)//2)*comb(4,k)*d**k*(1-d)**(4-k) for k in range(5))
        print(f'{d:.2f} {eligible:.9f} {eligible**128:.9e} {passes:.6f}')
    # Lossless split into two legal 2:4 streams, including arbitrary dense groups.
    rng=np.random.default_rng(6)
    for _ in range(100):
        b=rng.integers(-128,128,(64,16),dtype=np.int64)
        b[rng.random(b.shape)<.5]=0
        a=rng.integers(-128,128,(8,64),dtype=np.int64)
        parts=np.zeros((2,*b.shape),dtype=np.int64)
        for j in range(b.shape[1]):
            for i in range(0,b.shape[0],4):
                idx=np.flatnonzero(b[i:i+4,j])+i
                for rank, row in enumerate(idx): parts[rank//2,row,j]=b[row,j]
        assert all(np.all(np.count_nonzero(z.reshape(16,4,16),axis=1)<=2) for z in parts)
        assert np.array_equal(a@b, a@parts[0]+a@parts[1])
    print('Lossless split: 100/100 exact integer matrix products, at most 2 nonzeros per group in each stream.')

if __name__=='__main__':
    print('NumPy',np.__version__,'mpmath',mp.__version__)
    refinement(); gram(); sparse()
