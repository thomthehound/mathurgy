"""Analytical split-work lower-bound model; no device measurements."""
from dataclasses import dataclass
from itertools import product

@dataclass(frozen=True)
class Case:
    name: str
    gpu_ms: float
    npu_ms: float
    gpu_mb: float
    npu_mb: float
    bandwidth_gbs: float
    gpu_launch_ms: float = .05
    npu_launch_ms: float = .15
    split_join_ms: float = .10


def estimate(case, gpu_fraction, concurrent=True):
    g = gpu_fraction
    n = 1-g
    # MB / (GB/s) = ms with decimal units. Device compute and DRAM
    # transfers are assumed fully overlapped, with constant rates.
    tg = case.gpu_launch_ms+g*case.gpu_ms if g else 0
    tn = case.npu_launch_ms+n*case.npu_ms if n else 0
    bg = g*case.gpu_mb/case.bandwidth_gbs
    bn = n*case.npu_mb/case.bandwidth_gbs
    join = case.split_join_ms if g and n else 0
    if concurrent:
        return max(tg,tn,bg+bn)+join
    return max(tg,bg)+max(tn,bn)+join


def optimal(case):
    return min((estimate(case,i/1000),i/1000) for i in range(1001))


def main():
    cases = [
        Case('compute dominated',8,12,80,80,160),
        Case('bandwidth dominated',8,12,1600,1600,160),
        Case('NPU representation traffic',8,12,320,1600,160),
        Case('background bandwidth demand',8,12,320,1600,40),
        Case('small dispatch dominated',.08,.12,.8,.8,160),
    ]
    print('Synthetic analytical model; not hardware timings.\n')
    print(f'{"case":32s} {"GPU only":>9s} {"NPU only":>9s} {"best ms":>9s} {"GPU share":>9s} {"speedup":>8s}')
    for c in cases:
        t,g=optimal(c)
        gpu,npu=estimate(c,1),estimate(c,0)
        assert t <= min(gpu,npu)+1e-12
        print(f'{c.name:32s} {gpu:9.3f} {npu:9.3f} {t:9.3f} {g:9.1%} {min(gpu,npu)/t:8.3f}')
    # A resource-independent lower bound cannot exceed the serial schedule.
    for c,g in product(cases,(i/100 for i in range(101))):
        assert estimate(c,g) <= estimate(c,g,False)+1e-12
    print('\nModel consistency checks passed (505 split configurations).')

    print('\nFP64 4096x4096 GEMM, 16 INT8 residue channels, K=4096:')
    n=4096; s=16; native_ops=2*n**3*s
    for label,traffic in [('Original FP64 A,B and C',3*n*n*8),
                          ('Encoded INT8 A,B',2*n*n*s),
                          ('Unreduced INT32 C channels',n*n*s*4),
                          ('Reduced INT8 C channels',n*n*s)]:
        print(f'{label:32s} {traffic/2**20:8.0f} MiB; {traffic/160e9*1000:7.3f} ms one traversal at 160 GB/s')
    print(f'Contraction arithmetic ceiling time at nominal 51.3 TOPS: {native_ops/51.3e12*1000:.3f} ms')
    print('Traffic figures count one traversal of each object; not additive end-to-end predictions.')

if __name__ == '__main__':
    main()
