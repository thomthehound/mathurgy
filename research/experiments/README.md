# Experimental instruments

From the repository root:

```sh
python research/experiments/crt.py --samples 1000 --iterations 3
python tools/collect_platform.py --target both --output build-evidence/platform.json
python backends/aie/qualify.py --iterations 20
python backends/aie/characterize.py --blocks 1 16 64 256 --iterations 20
```

CRT is a host comparison of mathematical algorithms; Python timing does not predict accelerator performance. Platform collection requires the selected report utilities on PATH. The AIE programs require a working device compiler and runtime, NumPy and a physical NPU. The characterizer uses alternating input buffers, independently verifies every returned value, and emits individual call/readback samples and median/tail summaries. Copy and multiply transfer equal logical bytes. The timings include runtime dispatch and readback and cannot be interpreted as instruction throughput or physical DRAM bandwidth. First invocation includes any compilation/setup not already cached.

Keep platform and timing output in a local evidence directory. Record the compiler and runtime versions, installed driver, power profile and device architecture with each run. Repeat on AIE2 and AIE2P independently. No host substitution is supported.

## Numerical studies

```sh
python research/experiments/complex_and_rounding.py
python research/experiments/scientific.py
python research/experiments/placement_model.py
```

The scientific study requires NumPy, SciPy and mpmath. The other two require only Python. Reference output is under [results](results/). These are host mathematical and analytical experiments, not accelerator benchmarks. The solver results may vary with host math-library behavior; they illustrate four individual systems rather than a statistical convergence study. The unsuccessful refinement at condition number 1e9 and loss of positive definiteness after Gram rounding are important numerical constraints.
