"""Balanced INT8 residue representation and exact signed reconstruction."""
from math import gcd, isqrt


def moduli_for_bound(bound):
    """Select the largest available prime channels until P > 2*bound."""
    if not isinstance(bound, int) or bound < 0:
        raise ValueError("bound must be a nonnegative integer")
    selected = []
    capacity = 1
    for m in range(251, 2, -2):
        if any(m % d == 0 for d in range(3, isqrt(m)+1, 2)):
            continue
        selected.append(m)
        capacity *= m
        if capacity > 2*bound:
            return tuple(selected)
    raise OverflowError("insufficient INT8 residue capacity")


def balanced(value, modulus):
    return (int(value) + modulus//2) % modulus - modulus//2


class Reconstruction:
    def __init__(self, moduli, bound):
        self.moduli = tuple(moduli)
        if not isinstance(bound, int) or bound < 0 or not self.moduli:
            raise ValueError("invalid reconstruction bound")
        prefix = 1
        for m in self.moduli:
            if not 3 <= m <= 255 or m % 2 == 0 or gcd(prefix, m) != 1:
                raise ValueError("moduli must be odd, pairwise coprime and fit balanced INT8")
            prefix *= m
        self.capacity = prefix
        if self.capacity <= 2*bound:
            raise ValueError("insufficient reconstruction capacity")
        self.bound = bound
        self.weights = tuple((prefix//m)*pow(prefix//m,-1,m) for m in self.moduli)

    def __call__(self, residues):
        if len(residues) != len(self.moduli):
            raise ValueError("residue count mismatch")
        result = sum(int(r)*w for r,w in zip(residues,self.weights)) % self.capacity
        if result > self.capacity//2:
            result -= self.capacity
        if abs(result) > self.bound:
            raise ArithmeticError("reconstruction exceeds declared bound")
        return result
