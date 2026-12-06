"""Compare exact CRT reconstruction methods using common centered residues."""
import argparse
import json
from math import gcd, prod
from random import Random
from statistics import median
from time import perf_counter_ns


def centered(x,m):
    return (x+m//2)%m-m//2


def basis_for(bound):
    basis = []
    capacity = 1
    for m in range(255,2,-2):
        if gcd(m,capacity) != 1:
            continue
        basis.append(m)
        capacity *= m
        if capacity > 2*bound:
            return tuple(basis)
    raise ValueError("insufficient odd byte modulus capacity")


def digits(x):
    out = []
    while x:
        limb = centered(x,256)
        out.append(limb)
        x = (x-limb)//256
    return out


class CRT:
    def __init__(self,moduli):
        self.moduli = moduli
        self.P = prod(moduli)
        self.weights = [self.P//m for m in moduli]
        self.inv = [pow(w,-1,m) for w,m in zip(self.weights,moduli)]
        self.qbits = 16
        self.qweights = [(1<<self.qbits)//m for m in moduli]
        if sum(m//2 for m in moduli) >= 1<<(self.qbits-1):
            raise ValueError("quotient bound insufficient")
        if gcd(self.P,256)!=1 or len(moduli)>=256:
            raise ValueError("redundant modulus incompatible")
        self.redundant_inv = pow(self.P,-1,256)
        self.prefix = [prod(moduli[:i]) for i in range(len(moduli))]
        self.garner_inv = [pow(p,-1,m) for p,m in zip(self.prefix,moduli)]
        limbs = [digits(w) for w in self.weights]
        self.columns = [tuple(row[i] if i<len(row) else 0 for row in limbs)
                        for i in range(max(map(len,limbs)))]

    def coefficients(self,r):
        return [centered(x*v,m) for x,v,m in zip(r,self.inv,self.moduli)]

    def direct(self,r,rr):
        return centered(sum(t*w for t,w in zip(self.coefficients(r),self.weights)),self.P)

    def garner(self,r,rr):
        x = 0
        for v,m,p,inv in zip(r,self.moduli,self.prefix,self.garner_inv):
            x += ((v-x)*inv%m)*p
        return centered(x,self.P)

    def approximate(self,r,rr):
        t = self.coefficients(r)
        s = sum(a*b for a,b in zip(t,self.weights))
        estimate = sum(a*b for a,b in zip(t,self.qweights))
        q = (estimate+(1<<(self.qbits-1)))>>self.qbits
        x = s-q*self.P
        if x > self.P//2:
            x -= self.P
        elif x < -(self.P//2):
            x += self.P
        return x

    def matrix_redundant(self,r,rr):
        t = self.coefficients(r)
        coeff = [sum(a*b for a,b in zip(t,col)) for col in self.columns]
        if any(not -(1<<31)<=v<(1<<31) for v in coeff):
            raise OverflowError("matrix coefficient exceeds signed INT32")
        q = centered((coeff[0]-rr)*self.redundant_inv,256)
        return sum(v<<(8*i) for i,v in enumerate(coeff))-q*self.P


def run(samples,iterations):
    rng = Random(42)
    result = []
    for precision in (8,11,24,53,64):
        bound = 16384*((1<<precision)-1)**2
        crt = CRT(basis_for(bound))
        half = crt.P//2
        values = [0,1,-1,half,-half,bound,-bound]
        values.extend(rng.randint(-half,half) for _ in range(samples))
        inputs = [(tuple(centered(x,m) for m in crt.moduli),centered(x,256))
                  for x in values]
        methods = {}
        for name in ("direct","garner","approximate","matrix_redundant"):
            fn = getattr(crt,name)
            times = []
            for _ in range(iterations):
                start = perf_counter_ns()
                actual = [fn(r,rr) for r,rr in inputs]
                times.append(perf_counter_ns()-start)
                if actual != values:
                    raise AssertionError(f"{name}: reconstruction mismatch")
            methods[name] = {"median_ns_per_value":median(times)/len(values),
                             "samples":len(values)}
        result.append({"precision":precision,"moduli":crt.moduli,
                       "capacity_bits":crt.P.bit_length(),
                       "radix256_columns":len(crt.columns),"methods":methods})
    return {"execution":"host Python integer arithmetic","results":result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=int,default=1000)
    parser.add_argument("--iterations",type=int,default=3)
    args = parser.parse_args()
    if args.samples < 0 or args.iterations < 1:
        parser.error("invalid sample or iteration count")
    print(json.dumps(run(args.samples,args.iterations),indent=2))


if __name__ == "__main__":
    main()
