"""Physical qualification of native INT8 contractions and signed residue GEMM."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from statistics import median

import numpy as np
import aie.iron as iron
from aie.iron import ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_

from residue import Reconstruction, moduli_for_bound

M = N = 8
K = 256
INPUT = (M+N)*K
OUTPUT = M*N
BOUND = K*(1 << 126)
MODULI = moduli_for_bound(BOUND)
CASES = 3
BATCH = 1 + CASES*len(MODULI)
SOURCE = str(Path(__file__).resolve().parent / "kernels" / "residue_gemm.cc")


@iron.jit
def contractions(inputs: In, outputs: Out):
    in_tile = np.ndarray[(INPUT,), np.dtype[np.int8]]
    out_tile = np.ndarray[(OUTPUT,), np.dtype[np.int32]]
    in_full = np.ndarray[(BATCH*INPUT,), np.dtype[np.int8]]
    out_full = np.ndarray[(BATCH*OUTPUT,), np.dtype[np.int32]]
    kernel = ExternalFunction("mathurgy_residue_gemm", source_file=SOURCE,
                              arg_types=[in_tile, out_tile])
    operands = ObjectFifo(in_tile, name="operands")
    results = ObjectFifo(out_tile, name="results")

    def execute(src, dst, compute):
        for _ in range_(BATCH):
            x = src.acquire(1)
            y = dst.acquire(1)
            compute(x, y)
            dst.release(1)
            src.release(1)

    worker = Worker(execute, [operands.cons(), results.prod(), kernel])

    def transfer(a, c, tx, rx):
        tx.fill(a)
        rx.drain(c, wait=True)

    runtime = Runtime(transfer, [in_full, out_full, operands.prod(), results.cons()])
    return Program(iron.get_current_device(), runtime, workers=[worker]).resolve_program()


def pack(a, b):
    # Each consecutive K microtile contains an 8x8 row-major operand.
    return np.concatenate((a.reshape(M,K//8,8).transpose(1,0,2).ravel(),
                           b.reshape(K//8,8,N).ravel())).astype(np.int8)


def fixtures(seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(-128,128,(M,K),dtype=np.int8)
    b = rng.integers(-128,128,(K,N),dtype=np.int8)
    a[0,:] = -128
    b[:,0] = -128
    packed = [pack(a,b)]
    raw = [a.astype(np.int32) @ b.astype(np.int32)]
    lo, hi = -(1 << 63), (1 << 63)-1
    pairs = [
        (rng.bit_generator.random_raw(M*K).view(np.int64).reshape(M,K),
         rng.bit_generator.random_raw(K*N).view(np.int64).reshape(K,N)),
        (np.full((M,K),lo,dtype=np.int64),np.full((K,N),lo,dtype=np.int64)),
        (np.full((M,K),lo,dtype=np.int64),np.full((K,N),hi,dtype=np.int64)),
    ]
    exact = []
    for a,b in pairs:
        exact.append(a.astype(object) @ b.astype(object))
        for m in MODULI:
            ar = ((a % m + m//2) % m - m//2).astype(np.int8)
            br = ((b % m + m//2) % m - m//2).astype(np.int8)
            packed.append(pack(ar,br))
            raw.append(ar.astype(np.int32) @ br.astype(np.int32))
    return np.concatenate(packed), np.stack(raw), np.stack(exact)


def verify(output, raw, exact):
    actual = output.reshape(BATCH,M,N)
    np.testing.assert_array_equal(actual,raw)
    reconstruct = Reconstruction(MODULI,BOUND)
    for case in range(CASES):
        channels = actual[1+case*len(MODULI):1+(case+1)*len(MODULI)]
        result = np.empty((M,N),dtype=object)
        for i in range(M):
            for j in range(N):
                result[i,j] = reconstruct(channels[:,i,j])
        np.testing.assert_array_equal(result,exact[case])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations",type=int,default=20)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.iterations <= 0:
        parser.error("iterations must be positive")
    cases = [fixtures(seed) for seed in (42,43)]
    if np.array_equal(cases[0][1],cases[1][1]):
        raise AssertionError("identical reference outputs")
    sources = [iron.tensor(p,dtype=np.int8,device="npu") for p,_,_ in cases]
    dst = iron.zeros(BATCH*OUTPUT,dtype=np.int32,device="npu")
    timings = []
    checks = []
    for i in range(args.iterations+2):
        index = i%2
        start = perf_counter()
        contractions(sources[index],dst)
        output = dst.numpy()
        elapsed = perf_counter()-start
        start = perf_counter()
        verify(output,cases[index][1],cases[index][2])
        check = perf_counter()-start
        if i == 0:
            first = elapsed
            first_check = check
        elif i >= 2:
            timings.append(elapsed)
            checks.append(check)
    elapsed = median(timings)
    report = {
        "device": str(iron.get_current_device()),
        "matrix_shape": [M,K,N],
        "residue_channels": len(MODULI),
        "moduli": MODULI,
        "modulus_product_bits": Reconstruction(MODULI,BOUND).capacity.bit_length(),
        "native_macs_per_dispatch": BATCH*M*N*K,
        "logical_input_output_bytes": BATCH*(INPUT+4*OUTPUT),
        "first_call_readback_s": first,
        "first_verification_s": first_check,
        "warm_dispatch_readback_s": timings,
        "warm_host_verification_s": checks,
        "warm_dispatch_readback_median_s": elapsed,
        "native_gmac_per_s_including_dispatch_readback": BATCH*M*N*K/elapsed/1e9,
        "iterations": args.iterations,
        "qualified": True,
    }
    rendered = json.dumps(report,indent=2)
    if args.output:
        args.output.write_text(rendered+"\n",encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
