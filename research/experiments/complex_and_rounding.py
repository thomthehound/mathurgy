"""Exact modular complex contraction and integer rounding correction."""
from math import gcd, log2, isqrt
from random import Random


def root_minus_one(m):
    if m % 2 == 0:
        return None
    return next((s for s in range(1,m) if s*s % m == m-1),None)


def choose(bound, strategy):
    candidates = [(m, root_minus_one(m)) for m in range(3,257)]
    if strategy == '2M-only':
        candidates = [(m,s) for m,s in candidates if s is not None]
    def cost(s):
        return 3 if strategy == '3M-only' or s is None else 2
    candidates.sort(key=lambda t: (log2(t[0])/cost(t[1]),t[0]),reverse=True)
    basis=[]; capacity=1; work=0
    for m,s in candidates:
        if gcd(capacity,m)!=1:
            continue
        basis.append((m,s if strategy != '3M-only' else None)); capacity*=m; work+=cost(s)
        if capacity>2*bound:
            break
    return basis,capacity,work,capacity>2*bound


def crt(rs,basis):
    P=1
    for m,_ in basis: P*=m
    x=sum(r*(P//m)*pow(P//m,-1,m) for r,(m,_) in zip(rs,basis))%P
    return x-P if 2*x>P else x


def balanced(x,m):
    return (x+m//2)%m-m//2


def native_dot(a,b,m):
    x=[balanced(v,m) for v in a]; y=[balanced(v,m) for v in b]
    assert all(-128<=v<=127 for v in x+y)
    c=sum(u*v for u,v in zip(x,y))
    assert -(1<<31)<=c<(1<<31)
    return c%m


def complex_dot(a,b,basis):
    rr=[]; ii=[]
    for m,s in basis:
        if s is not None:
            cp=native_dot([x+s*y for x,y in a],[u+s*v for u,v in b],m)
            cm=native_dot([x-s*y for x,y in a],[u-s*v for u,v in b],m)
            rr.append((cp+cm)*pow(2,-1,m)%m)
            ii.append((cp-cm)*pow(2*s,-1,m)%m)
        else:
            ac=native_dot([x for x,y in a],[u for u,v in b],m)
            bd=native_dot([y for x,y in a],[v for u,v in b],m)
            cross=native_dot([x+y for x,y in a],[u+v for u,v in b],m)
            rr.append((ac-bd)%m); ii.append((cross-ac-bd)%m)
    return crt(rr,basis),crt(ii,basis)


def round_div(n,d):
    q,r=divmod(n,d)
    return q+int(2*r>d or (2*r==d and q%2==1))


def correct_div(n,d,q):
    # Exact residual; q need not be a correctly rounded seed.
    r=n-q*d
    while r<0: q-=1; r+=d
    while r>=d: q+=1; r-=d
    return q+int(2*r>d or (2*r==d and q%2==1))


def correct_sqrt(n,q):
    while q*q>n: q-=1
    while (q+1)*(q+1)<=n: q+=1
    return q+int(4*n>(2*q+1)**2)


def main():
    k=16384
    for p in [8,11,24,53,64,113]:
        bound=2*k*((1<<p)-1)**2
        print('p=',p, 'range_bits=',(2*bound).bit_length())
        for strategy in ['3M-only','2M-only','hybrid']:
            b,P,w,ok=choose(bound,strategy)
            print(strategy,len(b),w,round(log2(P),3),ok,[m for m,_ in b])
    rng=Random(42); k=64; p=64; mx=(1<<p)-1; bound=2*k*mx*mx
    basis,P,w,ok=choose(bound,'hybrid'); assert ok
    mixed,P,w,ok=choose(2*16384*mx*mx,'hybrid'); assert ok
    assert all(s is not None for m,s in basis)
    assert any(s is None for m,s in mixed)
    for i in range(1000):
        a=[(rng.randint(-mx,mx),rng.randint(-mx,mx)) for _ in range(k)]
        b=[(rng.randint(-mx,mx),rng.randint(-mx,mx)) for _ in range(k)]
        exact=(sum(x*u-y*v for (x,y),(u,v) in zip(a,b)),sum(x*v+y*u for (x,y),(u,v) in zip(a,b)))
        assert complex_dot(a,b,basis)==exact
        assert complex_dot(a,b,mixed)==exact
    print('complex dot products: 1000 passed for each of pure 2M and mixed 2M/3M; K=64, p=64; basis',basis)
    for i in range(20000):
        n=rng.getrandbits(128); d=rng.randint(1,1<<64)
        floor=n//d; q=max(0,floor+rng.randint(-3,3))
        assert correct_div(n,d,q)==round_div(n,d)
        floor=isqrt(n); q=max(0,floor+rng.randint(-3,3))
        assert correct_sqrt(n,q)==floor+int(n-floor*floor>floor)
    print('integer division residual correction and square-root midpoint: 20000 cases each passed (synthetic seeds)')

if __name__=='__main__': main()
