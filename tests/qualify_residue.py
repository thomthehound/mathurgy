import sys
from pathlib import Path
from random import Random

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "backends" / "aie"))
import residue as core

bound = 256*(1 << 126)
moduli = core.moduli_for_bound(bound)
r = core.Reconstruction(moduli,bound)
rng = Random(42)
for x in [0,1,-1,bound,-bound] + [rng.randint(-bound,bound) for _ in range(1000)]:
    residues = [core.balanced(x,m) for m in moduli]
    if any(not -128 <= v <= 127 for v in residues) or r(residues) != x:
        raise AssertionError("balanced residue reconstruction")
for _ in range(16):
    a = [rng.randrange(-(1 << 63),1 << 63) for _ in range(256)]
    b = [rng.randrange(-(1 << 63),1 << 63) for _ in range(256)]
    residues = [sum(core.balanced(x,m)*core.balanced(y,m) for x,y in zip(a,b))
                for m in moduli]
    if r(residues) != sum(x*y for x,y in zip(a,b)):
        raise AssertionError("exact dot product")
for args in [((251,251),1),((251,),126),((257,),1)]:
    try:
        core.Reconstruction(*args)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid reconstruction accepted")
print("Residue qualification passed")
