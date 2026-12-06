"""Signed INT16 matrix contraction with full-width accumulator extraction."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import aie.iron as iron
from aie.iron import ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_

M,K,N = 4,256,8
INPUT = (M+N)*K
OUTPUT = 2*M*N
SOURCE = str(Path(__file__).resolve().parent / "kernels" / "gemm16.cc")


@iron.jit
def contractions(inputs: In, outputs: Out):
    blocks = inputs.shape[0]//INPUT
    if inputs.shape[0] != blocks*INPUT or outputs.shape[0] != blocks*OUTPUT:
        raise ValueError("incomplete contraction block")
    in_tile = np.ndarray[(INPUT,),np.dtype[np.int16]]
    out_tile = np.ndarray[(OUTPUT,),np.dtype[np.int32]]
    kernel = ExternalFunction("mathurgy_gemm16",source_file=SOURCE,arg_types=[in_tile,out_tile])
    operands = ObjectFifo(in_tile,name="operands")
    results = ObjectFifo(out_tile,name="results")

    def execute(src,dst,compute):
        for _ in range_(blocks):
            x = src.acquire(1)
            y = dst.acquire(1)
            compute(x,y)
            dst.release(1)
            src.release(1)

    worker = Worker(execute,[operands.cons(),results.prod(),kernel])

    def transfer(a,c,tx,rx):
        tx.fill(a)
        rx.drain(c,wait=True)

    runtime = Runtime(transfer,[inputs.ndarray_type,outputs.ndarray_type,
                                 operands.prod(),results.cons()])
    return Program(iron.get_current_device(),runtime,workers=[worker]).resolve_program()


def fixture(blocks,seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(-32768,32768,(blocks,M,K),dtype=np.int16)
    b = rng.integers(-32768,32768,(blocks,K,N),dtype=np.int16)
    a[:,0,:] = -32768
    a[:,1,:] = 32767
    b[:,:,0] = -32768
    b[:,:,1] = 32767
    expected = a.astype(np.int64) @ b.astype(np.int64)
    pa = a.reshape(blocks,M,K//4,4).transpose(0,2,1,3).reshape(blocks,-1)
    pb = b.reshape(blocks,-1)
    return np.concatenate((pa,pb),axis=1).ravel(),expected


def verify(output,expected):
    words = output.reshape(-1,2,M,N)
    actual = ((words[:,1].astype(np.int64)<<32) |
              words[:,0].astype(np.uint32).astype(np.int64))
    np.testing.assert_array_equal(actual,expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks",type=int,default=64)
    parser.add_argument("--iterations",type=int,default=20)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.blocks < 1 or args.iterations < 1:
        parser.error("blocks and iterations must be positive")
    cases = [fixture(args.blocks,seed) for seed in (42,43)]
    sources = [iron.tensor(p,dtype=np.int16,device="npu") for p,_ in cases]
    dst = iron.zeros(args.blocks*OUTPUT,dtype=np.int32,device="npu")
    samples = []
    checks = []
    for i in range(args.iterations+2):
        index = i%2
        start = perf_counter_ns()
        contractions(sources[index],dst)
        output = dst.numpy()
        elapsed = perf_counter_ns()-start
        start = perf_counter_ns()
        verify(output,cases[index][1])
        check = perf_counter_ns()-start
        if i == 0:
            first = elapsed
        elif i >= 2:
            samples.append(elapsed)
            checks.append(check)
    duration = median(samples)
    report = {
        "device":str(iron.get_current_device()),"matrix_shape":[M,K,N],
        "api_microtile":[4,4,8],"accumulator_bits_requested":64,
        "blocks":args.blocks,"iterations":args.iterations,
        "first_call_readback_ns":first,"warm_call_readback_ns":samples,
        "warm_host_verification_ns":checks,"median_ns":duration,
        "logical_input_output_bytes":args.blocks*(2*INPUT+4*OUTPUT),
        "macs_per_dispatch":args.blocks*M*K*N,
        "gmac_s_including_dispatch_readback":args.blocks*M*K*N/duration,
        "qualified":True,
    }
    rendered = json.dumps(report,indent=2)
    if args.output:
        args.output.write_text(rendered+"\n",encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
