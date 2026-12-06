"""Single-tile copy and exact signed widening multiplication experiments."""
import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import aie.iron as iron
from aie.iron import ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_

SOURCE = str(Path(__file__).resolve().parent / "kernels" / "characterize.cc")
INPUT_COUNT = 2048
BYTES_PER_DIRECTION = 4096


def design(inputs, outputs, symbol, output_count, output_dtype):
    if inputs.shape[0] % INPUT_COUNT:
        raise ValueError("input must contain complete blocks")
    blocks = inputs.shape[0] // INPUT_COUNT
    if outputs.shape[0] != blocks*output_count:
        raise ValueError("output shape mismatch")
    in_tile = np.ndarray[(INPUT_COUNT,), np.dtype[np.int16]]
    out_tile = np.ndarray[(output_count,), np.dtype[output_dtype]]
    source = ObjectFifo(in_tile, name="operands")
    sink = ObjectFifo(out_tile, name="results")
    kernel = ExternalFunction(symbol, source_file=SOURCE, arg_types=[in_tile,out_tile])

    def work(src,dst,fn):
        for _ in range_(blocks):
            x = src.acquire(1)
            y = dst.acquire(1)
            fn(x,y)
            dst.release(1)
            src.release(1)

    worker = Worker(work,[source.cons(),sink.prod(),kernel])

    def transfer(a,b,tx,rx):
        tx.fill(a)
        rx.drain(b,wait=True)

    runtime = Runtime(transfer,[inputs.ndarray_type,outputs.ndarray_type,
                                 source.prod(),sink.cons()])
    return Program(iron.get_current_device(),runtime,workers=[worker]).resolve_program()


@iron.jit
def copy_blocks(inputs: In, outputs: Out):
    return design(inputs,outputs,"mathurgy_copy",2048,np.int16)


@iron.jit
def multiply_blocks(inputs: In, outputs: Out):
    return design(inputs,outputs,"mathurgy_mul16",1024,np.int32)


def fixture(blocks,seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(-32768,32768,(blocks,INPUT_COUNT),dtype=np.int16)
    edges = np.array([-32768,-32767,-1,0,1,32766,32767],dtype=np.int16)
    x[:, :49] = np.repeat(edges,7)
    x[:, 1024:1073] = np.tile(edges,7)
    product = x[:,:1024].astype(np.int32)*x[:,1024:].astype(np.int32)
    return x.ravel(),product.ravel()


def measure(blocks,iterations,mode):
    fixtures = [fixture(blocks,42),fixture(blocks,43)]
    sources = [iron.tensor(x,dtype=np.int16,device="npu") for x,_ in fixtures]
    if mode == "copy":
        fn,dtype,count = copy_blocks,np.int16,2048
        expected = [x for x,_ in fixtures]
    else:
        fn,dtype,count = multiply_blocks,np.int32,1024
        expected = [p for _,p in fixtures]
    output = iron.zeros(blocks*count,dtype=dtype,device="npu")
    samples = []
    for i in range(iterations+2):
        index = i%2
        start = perf_counter_ns()
        fn(sources[index],output)
        result = output.numpy()
        elapsed = perf_counter_ns()-start
        np.testing.assert_array_equal(result,expected[index])
        if i == 0:
            first = elapsed
        elif i >= 2:
            samples.append(elapsed)
    duration = median(samples)
    ordered = sorted(samples)
    report = {
        "mode":mode,"blocks":blocks,"iterations":iterations,
        "first_call_readback_ns":first,
        "warm_call_readback_ns":samples,
        "median_ns":duration,"min_ns":ordered[0],
        "p95_ns":ordered[(95*len(ordered)+99)//100-1],
        "logical_input_output_bytes":2*blocks*BYTES_PER_DIRECTION,
        "logical_gb_s_including_dispatch_readback":2*blocks*BYTES_PER_DIRECTION/duration,
        "qualified":True,
    }
    if mode == "mul16":
        report["products"] = blocks*1024
        report["gproducts_s_including_dispatch_readback"] = blocks*1024/duration
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks",nargs="+",type=int,default=[1,16,64,256])
    parser.add_argument("--iterations",type=int,default=20)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--mode",choices=["copy","mul16","both"],default="both")
    args = parser.parse_args()
    if args.iterations < 1 or any(b < 1 for b in args.blocks):
        parser.error("blocks and iterations must be positive")
    modes = ["copy","mul16"] if args.mode == "both" else [args.mode]
    rendered = json.dumps({"device":str(iron.get_current_device()),
                      "host":platform.platform(),"numpy":np.__version__,
                      "results":[measure(b,args.iterations,m)
                                 for b in args.blocks for m in modes]},indent=2)
    if args.output:
        args.output.write_text(rendered+"\n",encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
