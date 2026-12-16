"""Build and measure resident GPU numerical operations; retain raw and summarized evidence."""
import argparse
import csv
import itertools
import json
import math
import os
import platform
import statistics
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from qualify_hardware import ROOT, run_stage, write_json

FIELDS = "operation,format,count,distribution,method,sample,gpu_ms,wall_ms,abs_error,reference,abs_product_sum".split(",")
CASES = set(itertools.product(
    ("fp16", "bf16", "fp32"), (1024, 65536, 1048576, 8388608),
    ("concentrated", "spread"), ("ordinary", "exact", "exact_round", "round_only")))
SAMPLES = 3
FOUNDATION_FIELDS = "operation,rows,cols,inner,variant,sample,gpu_ms,record_ms,submit_wait_ms,wall_ms,iterations".split(",")
FOUNDATION_CASES = {
    (op, n, 1, 0, 0) for op in ("axpby", "dot") for n in (1024, 65536, 1048576, 8388608)
} | {
    ("scan", n, 1, 0, 0) for n in (1024, 65536, 1048576)
} | {
    ("radix", n, 1, 0, bits) for n in (1024, 65536, 1048576) for bits in (8, 16, 32)
} | {
    ("gemm", m, n, k, 0) for m, n, k in (
        (32, 32, 32), (128, 128, 128), (512, 512, 512), (1024, 1024, 1024), (64, 1024, 128))
} | {
    ("gemv", m, n, 0, orientation) for m, n in (
        (32, 128), (256, 4096), (4096, 256), (2048, 2048)) for orientation in (0, 1)
} | {
    ("spmv", n, n, width, lanes) for n in (1024, 32768, 65535)
    for width in (3, 17, 129) for lanes in (1, 8, 32, 128)
} | {
    ("spmm", 1024, cols, width, 0) for cols in (16, 129, 257) for width in (3, 17)
}
FOUNDATION_CASES |= {
    (op, n, n, 32, lanes) for op in ("cg", "pcg") for n in (1024, 32768, 65535)
    for lanes in (1, 8, 128)
} | {
    (op, 1024, 1024, 32, 0) for op in ("cg", "pcg")
} | {
    ("cholesky", n, n, 0, 0) for n in (64, 256, 1024)
} | {
    ("cholesky_solve", n, cols, 0, 0) for n in (64, 256, 1024) for cols in (1, 32, 128)
}

ITERATIVE_PHASE_CASES = {
    (f"{op}_{phase}", rows, cols, budget, variant)
    for op, rows, cols, _, variant in FOUNDATION_CASES if op in ("cg", "pcg")
    for phase, budget in (("init", 0), ("step", 1), ("terminal", 32))
}

IRREGULAR_CASES = {
    ("spmv_irregular", n, n, pattern, lanes) for n in (32768, 65535)
    for pattern in (0, 1, 2) for lanes in (0, 1, 8, 32, 128)
}

SEGMENTED_SCHEDULE_CASES = {
    (op, 1048576, 1048576 // width, width, variant)
    for op in ("segmented_uint_sum", "segmented_fp32_sum", "segmented_scan")
    for width in (32, 256, 4096) for variant in ((0,) if op == "segmented_scan" else (0, 2))
}

# Prior campaigns included these now-retired subgroup schedules.
RETIRED_SUBGROUP_CASES = {
    (op, 1048576, 1048576 // width, width, 1)
    for op in ("segmented_uint_sum", "segmented_fp32_sum", "segmented_scan")
    for width in (32, 256, 4096)
}
BANDWIDTH_CASES = {
    (f"bandwidth_{op}", n, 1, 0, 0)
    for op in ("copy", "fill", "scale", "axpby", "fused", "sum", "dot")
    for n in (65536, 1048576, 8388608, 65535*256)
}

def fourier_blue_case(n, batches):
    m = 1 << (2*n - 2).bit_length()
    return ("fft_bluestein_local" if m <= 1024 else "fft_bluestein_fused", n, batches, m, 0)


FOURIER_CASES = {
    (op, n, batches, 0, 0)
    for n in (32, 256, 512, 1024)
    for batches in (1, 64)
    for op in ("fft_radix2_local", "fft_mixed_local")
} | {
    ("fft_mixed_local", n, batches, 0, 0)
    for n in (60, 125, 243, 625, 900, 1000)
    for batches in (1, 64)
} | {
    fourier_blue_case(n, batches)
    for n in (32, 256, 512, 1024, 60, 125, 243, 625, 900, 1000)
    for batches in (1, 64)
} | {
    ("fft_mixed_staged", n, batches, first, 0)
    for n, factors in ((2700, (45, 60)), (10125, (81, 125)), (96000, (256, 375)),
                       (2048, (32,)), (65536, (256,)))
    for batches in (1, 8) for first in factors
} | {
    (op, n, batches, first, 0)
    for n, first in ((32, 4), (256, 16), (512, 16), (1024, 32))
    for batches in (1, 64)
    for op in ("fft_radix2_staged", "fft_radix2_tiled")
} | {
    (op, n, batches, first, 0)
    for n, first in ((2048, 32), (65536, 256)) for batches in (1, 8)
    for op in ("fft_radix2_staged", "fft_radix2_tiled")
} | {
    fourier_blue_case(n, batches)
    for n in (2700, 10125, 96000, 127, 509, 521, 2053, 65521)
    for batches in (1, 8)
} | {
    ("fft_mixed_staged", 1000000, 1, 1000, 0),
    ("fft_mixed_staged", 1048576, 1, 1024, 0),
    ("fft_radix2_staged", 1048576, 1, 1024, 0),
    ("fft_radix2_tiled", 1048576, 1, 1024, 0),
    fourier_blue_case(524287, 1)
} | {
    ("fft_bluestein_fused", n, batches, 1 << (2*n - 2).bit_length(), 0)
    for n in (32, 60, 125, 243, 256, 512) for batches in (1, 64)
} | {
    ("fft_bluestein_fused", n, batches, 1 << (2*n - 2).bit_length(), 0)
    for n in (127, 509) for batches in (1, 8)
}

FOURIER_CASES |= {
    ("fft_bluestein_fused_tiled", n, batches, m, variant)
    for op, n, batches, m, variant in FOURIER_CASES
    if op == "fft_bluestein_fused"
}

# Variant 0 is unnormalized forward; variant 1 is length-normalized inverse.
# Preparation cases time generation, upload and (for Bluestein) spectrum FFT.
REAL_FOURIER_CASES = set()
for n in (60, 256, 625, 1000):
    REAL_FOURIER_CASES.add(("fft_prepare_full_roots", n, 1, 0, 0))
    for batches in (1, 64):
        for op in ("realbench_complex_local", "realbench_real_local"):
            for direction in (0, 1):
                REAL_FOURIER_CASES.add((op, n, batches, 0, direction))
for n, full, packed in ((5400, 60, 45), (65536, 256, 128), (192000, 384, 256),
                        (3375, 45, 0), (10125, 81, 0)):
    REAL_FOURIER_CASES.add(("fft_prepare_full_roots", n, 1, full, 0))
    for batches in (1, 8):
        for direction in (0, 1):
            REAL_FOURIER_CASES.add(("realbench_complex_staged", n, batches, full, direction))
            REAL_FOURIER_CASES.add(("realbench_real_staged" if packed else "realbench_real_odd",
                                    n, batches, packed or full, direction))
for n in (127, 254, 509, 521, 1018, 1034, 4106, 65521, 131042, 524286, 524287):
    m = 1 << (2*n - 2).bit_length()
    REAL_FOURIER_CASES.add(("fft_prepare_bluestein", n, 1, m, 0))
    for batches in ((1,) if n >= 524286 else (1, 8)):
        for direction in (0, 1):
            for domain in ("complex", "real"):
                REAL_FOURIER_CASES.add((f"realbench_{domain}_blue_staged", n, batches, m, direction))
                if m <= 1024:
                    REAL_FOURIER_CASES.add((f"realbench_{domain}_blue_local", n, batches, m, direction))
            if n % 2 == 0:
                h = 1 << (n - 2).bit_length()
                REAL_FOURIER_CASES.add(("fft_prepare_packed_blue", n, 1, h, 0))
                for schedule in ("staged", "tiled"):
                    REAL_FOURIER_CASES.add((f"realbench_packed_blue_{schedule}", n, batches, h, direction))
                if h <= 1024:
                    REAL_FOURIER_CASES.add(("realbench_packed_blue_local", n, batches, h, direction))

# Variant encodes 8*batches + 4*direction + permutation mask.
ND_FOURIER_CASES = {
    (op, nz, ny, nx, 8*batches + 4*direction + schedule)
    for nz, ny, nx, batches in (
        (1,16,32,1),(1,16,32,64),(1,60,125,1),(1,60,125,8),
        (1,256,256,1),(1,256,256,8),(1,1000,1024,1),
        (8,12,15,1),(8,12,15,8),(32,40,60,1),(32,40,60,8),
        (64,64,64,1),(64,64,64,4),(96,100,120,1),(96,100,120,2),(128,128,128,1)
    )
    for op in ("nd_fft_real", "nd_fft_complex")
    for direction in (0,1)
    for schedule in range(2 if nz == 1 else 4)
}

# Match the real forward grid matrix, timing a complete solve.
POISSON_CASES = {
    ("periodic_poisson", nz, ny, nx, 4*(variant//8)+variant%4)
    for op,nz,ny,nx,variant in ND_FOURIER_CASES
    if op == "nd_fft_real" and variant%8 < 4
}

PERIODIC_PAIR_CASES = {
    (op, n, 10, n*(n-1)//2, variant)
    for n in (64, 257, 1025) for variant in range(4)
    for op in ("periodic_full", "periodic_atomic", "periodic_incidence")
}

SPATIAL_REGIME_CASES = {("spatial_regime", 192, 256, 16, variant) for variant in range(12)}
SPATIAL_RECOVERY_CASES = {("spatial_recovery_probe",192,256,16,phase) for phase in range(9)}
SPATIAL_MINIMAL_RECOVERY_CASES = {("spatial_recovery_minimal_probe",192,256,16,phase) for phase in range(10)}
SPATIAL_CONTEXT_RECOVERY_CASES = {("spatial_recovery_context_probe",192,256,16,phase) for phase in range(12)}
SPATIAL_QUEUE_MODES = ("device", "queue", "queue-direct", "queue-copy", "device",
                       "queue-copy", "queue-direct", "queue", "device")
SPATIAL_QUEUE_RECOVERY_CASES = {("spatial_recovery_queues_probe",192,256,16,phase)
                                for phase in range(2*len(SPATIAL_QUEUE_MODES))}
SPATIAL_LIFETIME_MODES = ("device", "queue", "queue", "device")
SPATIAL_LIFETIME_RECOVERY_CASES = {("spatial_recovery_lifetime_probe",192,256,16,phase)
                                   for phase in range(6*len(SPATIAL_LIFETIME_MODES))}
SPATIAL_RELEASE_MODES = ("device-split", "queue-split", "queue-split", "device-split")
SPATIAL_RELEASE_RECOVERY_CASES = {("spatial_recovery_release_probe",192,256,16,phase)
                                  for phase in range(9*len(SPATIAL_RELEASE_MODES))}
SPATIAL_TRANSITION_DEPTHS = (0, 1, 8, *(32 for _ in range(10)), 0, 0, 0)
SPATIAL_TRANSITION_CASES = {
    "spatial-transition-" + kind: {
        ("spatial_transition_probe", 192, 256, 16, phase)
        for phase in range(len(SPATIAL_TRANSITION_DEPTHS))
    } | {
        ("spatial_transition_" + kind, 192, 256, depth, phase)
        for phase, depth in enumerate(SPATIAL_TRANSITION_DEPTHS) if depth
    }
    for kind in ("direct", "tiled")
}

NONLINEAR_CASES = {
    ("boys_moments", n, order+1, 1, representation)
    for n in (257, 4096, 65536) for order in (0, 8, 16)
    for representation in range(3)
} | {
    ("burgers_evolution", n, 1, 32, schedule)
    for n in (257, 4096, 65536) for schedule in range(2)
}


ATTENTION_CASES = {
    (op, rows, keys, width, 4*channels+mask)
    for rows, keys, width, channels in ((1, 4096, 64, 64), (64, 1024, 64, 64),
                                        (256, 1024, 64, 64), (512, 512, 64, 64),
                                        (1024, 1024, 64, 64), (257, 513, 33, 131))
    for mask in range(3)
    for op in ("attention_materialized", "attention_tiled", "attention_split")
}


ATTENTION_SINGLE_CASES = {case for case in ATTENTION_CASES if case[1] == 1} | {
    ("attention_split_batch", 1, 4096, 8, 256+mask) for mask in range(3)
}

ATTENTION_FRONTIER_CASES = {
    (op, 1, 4096, 8, 256+mask)
    for op in ("attention_frontier_interleaved", "attention_frontier_grouped", "attention_frontier_batched")
    for mask in range(3)
}

CSR_TOPOLOGY_FRONTIER_CASES = {("csr_topology_frontier", rows, cols, entries, variant)
                               for rows, cols, entries in ((17, 33, 255), (97, 257, 4097), (513, 1025, 65537))
                               for variant in range(2)}

COPY_FRONTIER_CASES = {("copy_frontier", elements, jobs, 0, variant)
                       for elements in (4096, 262144) for jobs in (8, 64) for variant in range(2)}

GRAPH_HEAD_CASES = {("graph_heads", rows, width, 3, order)
                    for rows in (17, 257, 4096) for width in (32, 96) for order in range(3)}

PERIODIC_FULL_CASES = {
    ("periodic_full_parallel", n, 10, n*(n-1)//2, variant)
    for n in (64, 257, 1025) for variant in range(4)
}

DENSE_SOLVER_CASES = {
    (op, 4*n, n, count, 5)
    for n in (8,16,32) for count in (1,32,256)
    for op in ("dense_qr_solve", "dense_qr_reuse")
} | {
    (op, n, n, count, 0)
    for n in (8,16,32) for count in (1,32,256)
    for op in ("dense_symmetric", "dense_hermitian", "dense_generalized")
}

PRECISION_CASES = {
    (op, m, n, k, pattern)
    for m,n,k in ((64,64,257), (192,128,1024), (512,512,256))
    for pattern in (0,1)
    for op in ("precision_fp32", "precision_fp32_blocked", "precision_compensated", "precision_fp64")
}

SPATIAL_CASES = {
    (op, ny, nx, 16, groups*2+boundary)
    for nx,ny in ((63,47), (256,192))
    for groups in (1,4,16) for boundary in (0,1)
    for op in ("spatial_halo", "spatial_direct", "spatial_tiled", "spatial_prepared",
               "spatial_materialized", "spatial_i32", "spatial_quantize",
               "spatial_quantized", "spatial_fused")
}

BLOCK_SPARSE_CASES = {
    (op + suffix, m, n, m, 100*side+density)
    for m,n in ((512, 32), (1024, 128))
    for side in (4, 16) for density in (4, 16)
    for op in ("block_dense", "block_csr_scalar", "block_csr_packed", "block_sparse")
    for suffix in ("", "_refresh")
}

FIELD_POISSON_CASES = {
    (op, n, n, n, variant)
    for n in (16, 32, 64, 128)
    for op in ("field_poisson_continuous", "field_poisson_discrete")
    for variant in (0, 3)
} | {
    ("field_poisson_cg", n, n, n, 32) for n in (16, 32, 64, 128)
} | {
    ("field_poisson_csr", n, n, n, 32) for n in (16, 32)
}

COMPLEX_CASES = {
    (op, n, 1, 0, variant)
    for n in (1024, 65536, 1048576, 8388608)
    for op in ("complex_sum", "complex_dot", "complex_dotc", "complex_norm_squared")
    for variant in ((0, 1) if op == "complex_dot" else (0,))
} | {
    ("complex_gemm", n, n, n, 0) for n in (32, 128, 512, 1024)
} | {
    ("complex_gemv", m, n, 0, variant)
    for m, n in ((32, 128), (256, 4096), (4096, 256), (2048, 2048))
    for variant in (0, 1, 2)
} | {
    ("complex_gemm_batch", n, batches, n, variant)
    for n in (4, 8, 16) for batches in (1, 32, 256) for variant in (0, 1)
}

RADIX_DIAGNOSTIC_CASES = {
    ("radix_repeat", 65536, 1, rotation, bits)
    for rotation in range(3) for bits in (8, 16, 32)
} | {
    ("radix_pass", 65536, 1, shift, 16) for shift in (0, 4, 8, 12)
}

RADIX_TRACE_CASES = {
    (op, 65536, 1, rotation, bits)
    for op in ("radix_repeat", "radix_trace")
    for rotation in range(3) for bits in (8, 16, 32)
}

RADIX_PROBE_CASES = {
    (op, 65536, bits, rotation, variant)
    for op in ("radix_probe", "radix_probe_trace")
    for rotation in range(3) for bits in (8, 16, 32) for variant in range(3)
}

PROBE_GAP_CASES = {
    (op, 65536, gap, bits, position)
    for op in ("probe_gap", "probe_gap_trace")
    for gap, bits in ((0, 0), (100, 0), (1000, 0), (4000, 0), (16000, 0),
                      (64000, 0), (0, 8), (0, 16), (0, 32))
    for position in (0, 1)
}

PROBE_GAP_FINE_CASES = {
    (op, 65536, gap, method, position)
    for op in ("probe_gap", "probe_gap_trace")
    for gap in (100, 500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 32000)
    for method in (1, 2) for position in (0, 1)
}

PROBE_CLOCK_CASES = {case for case in PROBE_GAP_FINE_CASES
                     if case[2] in (1000, 2000, 3000, 8000) and case[3] == 1}

PROBE_COMPOSITION_CASES = {
    ("probe_composition", 128, 262144, count, mode)
    for count in (2, 16, 64) for mode in range(5)
} | {
    ("probe_recovery", 512, gap, count, 0)
    for count in (1, 8, 32) for gap in (0, 8000)
} | {
    ("probe_recovery_trace", 512, gap, 32, 0) for gap in (0, 8000)
}

DEPENDENCY_FRONTIER_CASES = {
    (op, side, side, 64, width)
    for op in ("dependency_frontier", "dependency_frontier_batched")
    for side in (128, 512) for width in (1, 8, 64)
}

CONTRACTION_SCHEDULE_CASES = {
    ("gemm_schedule", m, n, k, tile) for op, m, n, k, _ in FOUNDATION_CASES
    if op == "gemm" for tile in (32, 64)
} | {
    (op, m, n, 0, variant) for op in ("gemv_column_schedule", "matrix_column_schedule")
    for operation, m, n, _, orientation in FOUNDATION_CASES
    if operation == "gemv" and orientation == 1
    for variant in (0, 1)
}

# Retired comparison cases retained only to read earlier campaign evidence.
RETIRED_FACTOR_CASES = {
    ("cholesky_schedule", n, n, 0, width) for n in (64, 256, 1024) for width in (16, 32)
}

RESIDENT_SOLVER_CASES = {
    (op, n, n, 32, variant) for op in ("cg_resident", "pcg_resident")
    for n in (64, 129, 256) for variant in (0, 1)
}

BATCHED_SOLVER_CASES = {
    (op, n, count, 32, 0) for op in ("cg_batch", "pcg_batch")
    for n in (64, 129, 256) for count in (1, 32, 256)
}

INDEXED_CASES = {
    (op, n, destinations, pattern, variant)
    for n in (1024, 65536, 1048576) for destinations in (64, 4096)
    for pattern in (0, 1, 2) for op in ("indexed_sum", "indexed_min", "indexed_max")
    for variant in (0, 1, 2, 3, 4, 5)
} | {
    ("indexed_fp32_sum", n, destinations, pattern, variant)
    for n in (1024, 65536, 1048576) for destinations in (64, 4096)
    for pattern in (0, 1, 2) for variant in (1, 3)
}

PREPARED_SPARSE_CASES = {
    ("spmv_prepared", n, n, pattern, variant)
    for n in (1024, 32768, 65535) for pattern in range(4)
    for variant in (0, 1, 8, 32, 128, 256)
} | {
    (op, n, n, pattern, variant)
    for op in ("sliced_pack", "spmv_pack_sliced")
    for n in (1024, 32768, 65535) for pattern in range(4)
    for variant in (0, 1)
}

# Completion experiments use explicit device-scope publication and their
# own case matrices; ordinary foundation comparisons remain unchanged.
COMPLETION_CASES = {
    "solver-completion": {
        (op, n, n, budget, variant)
        for n in (1024, 32768, 65535) for solver in ("cg", "pcg")
        for op, budget in ((solver, 32), (solver + "_init", 0),
                           (solver + "_step", 1), (solver + "_terminal", 32))
        for variant in (1, 2, 3)
    },
    "solver-closeout": {
        (op, n, n, budget, variant)
        for op in ("cg_budget", "pcg_budget") for n in (1024, 32768, 65535)
        for budget in (16, 32, 64) for variant in (1, 3)
    } | {
        ("cg_residual", n, n, 0, variant)
        for n in (1024, 32768, 65535) for variant in (1, 8, 128)
    } | {("cg_residual", 1024, 1024, 0, 0)},
    "reduction-completion": {
        ("completion_sum", n, (n + 255) // 256, 0, variant)
        for n in (1, 257, 1024, 65535, 1048579, 8388608)
        for variant in (0, 1, 2)
    },
}

COMPLETION_MODES = {
    "solver-completion": ("curvature", "curvature"),
    "solver-closeout": ("curvature", "curvature-closeout"),
    "reduction-completion": ("completion", "completion"),
}

FOUNDATION_SUITES = {
    "all": {case[0] for case in FOUNDATION_CASES},
    "vector": {"axpby", "dot"},
    "ordering": {"scan", "radix"},
    "gemm": {"gemm"},
    "gemv": {"gemv"},
    "sparse": {"spmv", "spmm"},
    "sparse-irregular": {"spmv_irregular"},
    "prepared-sparse": {"spmv_prepared", "sliced_pack", "spmv_pack_sliced"},
    "segmented-schedules": {case[0] for case in SEGMENTED_SCHEDULE_CASES},
    "radix-diagnostic": {case[0] for case in RADIX_DIAGNOSTIC_CASES},
    "radix-trace": {case[0] for case in RADIX_TRACE_CASES},
    "radix-probe": {case[0] for case in RADIX_PROBE_CASES},
    "probe-gap": {case[0] for case in PROBE_GAP_CASES},
    "probe-gap-fine": {case[0] for case in PROBE_GAP_FINE_CASES},
    "probe-clock": {case[0] for case in PROBE_CLOCK_CASES},
    "probe-clock-profiling": {case[0] for case in PROBE_CLOCK_CASES},
    "probe-clock-peak": {case[0] for case in PROBE_CLOCK_CASES},
    "probe-composition": {case[0] for case in PROBE_COMPOSITION_CASES},
    "dependency-frontier": {case[0] for case in DEPENDENCY_FRONTIER_CASES},
    "copy-frontier": {case[0] for case in COPY_FRONTIER_CASES},
    "csr-topology-frontier": {case[0] for case in CSR_TOPOLOGY_FRONTIER_CASES},
    "bandwidth": {case[0] for case in BANDWIDTH_CASES},
    "complex": {case[0] for case in COMPLEX_CASES},
    "fourier": {case[0] for case in FOURIER_CASES},
    "real-fourier": {case[0] for case in REAL_FOURIER_CASES},
    "nd-fourier": {case[0] for case in ND_FOURIER_CASES},
    "poisson": {case[0] for case in POISSON_CASES},
    "field-poisson": {case[0] for case in FIELD_POISSON_CASES},
    "block-sparse": {case[0] for case in BLOCK_SPARSE_CASES},
    "spatial": {case[0] for case in SPATIAL_CASES},
    "precision": {case[0] for case in PRECISION_CASES},
    "dense-solvers": {case[0] for case in DENSE_SOLVER_CASES},
    "periodic-pairs": {case[0] for case in PERIODIC_PAIR_CASES},
    "periodic-full-schedules": {"periodic_full", "periodic_full_parallel"},
    "attention": {case[0] for case in ATTENTION_CASES},
    "attention-single": {case[0] for case in ATTENTION_SINGLE_CASES},
    "attention-frontier": {case[0] for case in ATTENTION_FRONTIER_CASES},
    "graph-heads": {case[0] for case in GRAPH_HEAD_CASES},
    "nonlinear": {case[0] for case in NONLINEAR_CASES},
    "spatial-regime": {"spatial_regime"},
    "spatial-recovery": {"spatial_recovery_probe"},
    "spatial-recovery-minimal": {"spatial_recovery_minimal_probe"},
    "spatial-recovery-context": {"spatial_recovery_context_probe"},
    "spatial-recovery-queues": {"spatial_recovery_queues_probe"},
    "spatial-recovery-lifetime": {"spatial_recovery_lifetime_probe"},
    "spatial-recovery-release": {"spatial_recovery_release_probe"},
    "contraction-schedules": {case[0] for case in CONTRACTION_SCHEDULE_CASES},
    "iterative": {"cg", "pcg"},
    "iterative-phases": {case[0] for case in ITERATIVE_PHASE_CASES},
    "direct": {"cholesky", "cholesky_solve"},
    "resident-solvers": {"cg_resident", "pcg_resident"},
    "batched-solvers": {"cg_batch", "pcg_batch"},
    "indexed-reductions": {case[0] for case in INDEXED_CASES},
}


CAMPAIGN_SUITES = ("all", "iterative-phases", "sparse-irregular", "segmented-schedules", "contraction-schedules", "resident-solvers")
FOUNDATION_SUITES["campaign"] = set.union(*(FOUNDATION_SUITES[suite] for suite in CAMPAIGN_SUITES))
FOUNDATION_SUITES.update({suite: {case[0] for case in cases} for suite, cases in COMPLETION_CASES.items()})


FOUNDATION_SUITES.update({suite: {case[0] for case in cases}
                          for suite, cases in SPATIAL_TRANSITION_CASES.items()})


def foundation_cases(suite):
    if suite == "radix-trace":
        return RADIX_TRACE_CASES
    if suite == "radix-probe":
        return RADIX_PROBE_CASES
    if suite == "probe-gap":
        return PROBE_GAP_CASES
    if suite == "probe-gap-fine":
        return PROBE_GAP_FINE_CASES
    if suite in ("probe-clock", "probe-clock-profiling", "probe-clock-peak"):
        return PROBE_CLOCK_CASES
    if suite == "probe-composition":
        return PROBE_COMPOSITION_CASES
    if suite == "dependency-frontier":
        return DEPENDENCY_FRONTIER_CASES
    if suite == "copy-frontier":
        return COPY_FRONTIER_CASES
    if suite == "csr-topology-frontier":
        return CSR_TOPOLOGY_FRONTIER_CASES
    if suite == "attention-single":
        return ATTENTION_SINGLE_CASES
    if suite == "attention-frontier":
        return ATTENTION_FRONTIER_CASES
    if suite == "graph-heads":
        return GRAPH_HEAD_CASES
    if suite in SPATIAL_TRANSITION_CASES:
        return SPATIAL_TRANSITION_CASES[suite]
    if suite in COMPLETION_CASES:
        return COMPLETION_CASES[suite]
    cases = FOUNDATION_CASES | ITERATIVE_PHASE_CASES | IRREGULAR_CASES | SEGMENTED_SCHEDULE_CASES | CONTRACTION_SCHEDULE_CASES | RESIDENT_SOLVER_CASES | PREPARED_SPARSE_CASES | BATCHED_SOLVER_CASES | INDEXED_CASES | RADIX_DIAGNOSTIC_CASES | BANDWIDTH_CASES | COMPLEX_CASES | FOURIER_CASES | REAL_FOURIER_CASES | ND_FOURIER_CASES | POISSON_CASES | FIELD_POISSON_CASES | BLOCK_SPARSE_CASES | SPATIAL_CASES | PRECISION_CASES | DENSE_SOLVER_CASES | PERIODIC_PAIR_CASES | PERIODIC_FULL_CASES | ATTENTION_CASES | NONLINEAR_CASES | SPATIAL_REGIME_CASES | SPATIAL_RECOVERY_CASES | SPATIAL_MINIMAL_RECOVERY_CASES | SPATIAL_CONTEXT_RECOVERY_CASES | SPATIAL_QUEUE_RECOVERY_CASES | SPATIAL_LIFETIME_RECOVERY_CASES | SPATIAL_RELEASE_RECOVERY_CASES
    return {case for case in cases if case[0] in FOUNDATION_SUITES[suite]}


MATRIX_FIELDS = "operation,rows,cols,inner,pattern,method,channels,scratch_bytes,sample,gpu_ms,wall_ms".split(",")
MATRIX_CASES = set()
SIGNIFICAND_CASES = set()
SIGNIFICAND53_CASES = set()
SIGNIFICAND53_NATIVE_CASES = set()
NATIVE_CASES = set()
FUSED_CASES = set()
DOT4_CASES = set()
for rows, cols, inner, pattern in (
        *((32, 32, 128, p) for p in range(4)),
        (64, 96, 128, 0), (256, 256, 512, 0), (512, 512, 512, 0),
        (1024, 1024, 96, 0), (32, 32, 16384, 0)):
    inputs = (rows + cols) * inner
    plane = 4 * rows * cols
    product = 1
    for channels, modulus in enumerate((251, 241, 239, 233, 229, 227), 1):
        product *= modulus
        if product > 2 * inner * 16384**2:
            break
    for method in ("digits_fused", "digits_fused_blocked"):
        FUSED_CASES.add((rows, cols, inner, pattern, method, 4, 2*inputs))
    for method in ("packed_dot4", "packed_dot4_blocked"):
        DOT4_CASES.add((rows, cols, inner, pattern, method, 4, 0))
    for method, count, scratch in (("scalar", 1, 0), ("digits", 4, 2*inputs+plane),
                                    ("crt", channels, inputs+plane)):
        MATRIX_CASES.add((rows, cols, inner, pattern, method, count, scratch))
    product = 1
    for channels, modulus in enumerate((255, 253, 251, 247, 241, 239, 233, 229), 1):
        product *= modulus
        if product > 2 * inner * 0xffffff**2:
            break
    for method, count, scratch in (("scalar", 1, 0), ("digits", 16, 4*inputs+plane),
                                    ("crt", channels, inputs+plane)):
        SIGNIFICAND_CASES.add((rows, cols, inner, pattern, method, count, scratch))
    product = 1
    for channels, modulus in enumerate((251,241,239,233,229,227,223,211,199,197,193,191,181,179,173,167), 1):
        product *= modulus
        if product >= 1 << (107 + (inner - 1).bit_length()):
            break
    for method, count, scratch in (("scalar", 1, 0), ("digits", 49, 7*inputs+plane),
                                    ("crt", channels, inputs+plane)):
        SIGNIFICAND53_CASES.add((rows, cols, inner, pattern, method, count, scratch))
    SIGNIFICAND53_NATIVE_CASES.add((rows, cols, inner, pattern, "native_int64", 1, 0))
    for method in ("native_int64", "native_int64_blocked", "native_fp64_int64"):
        NATIVE_CASES.add((rows, cols, inner, pattern, method, 1, 0))


def summarize(stdout, directory, backend, matrix=False, matrix_cases=()):
    fields = MATRIX_FIELDS if matrix else FIELDS
    cases = matrix_cases if matrix else CASES
    lines = stdout.read_text(encoding="utf-8").splitlines()
    header = ",".join(fields)
    start = lines.index(header)
    if lines.count(header) != 1:
        raise ValueError("duplicate benchmark header")
    reader = csv.DictReader(lines[start:])
    groups = {}
    for row in reader:
        if None in row or None in row.values() or row["operation"] != ("gemm" if matrix else "dot"):
            raise ValueError("malformed benchmark row")
        if matrix:
            key = (*(int(row[f]) for f in fields[1:5]), row["method"],
                   int(row["channels"]), int(row["scratch_bytes"]))
            values = [float(row["gpu_ms"]), float(row["wall_ms"])]
        else:
            key = (row["format"], int(row["count"]), row["distribution"], row["method"])
            values = [float(row[field]) for field in FIELDS[6:]]
        sample = int(row["sample"])
        if key not in cases or not 0 <= sample < SAMPLES or not all(map(math.isfinite, values)):
            raise ValueError("invalid benchmark sample")
        if values[0] <= 0 or values[1] <= 0:
            raise ValueError("invalid benchmark timing")
        if not matrix and (values[2] < 0 or values[4] < 0 or (key[-1] == "exact" and values[2] != 0)):
            raise ValueError("invalid benchmark error")
        samples = groups.setdefault(key, {})
        if sample in samples:
            raise ValueError("duplicate benchmark sample")
        samples[sample] = values
    if set(groups) != cases or any(len(samples) != SAMPLES for samples in groups.values()):
        raise ValueError("incomplete benchmark matrix")

    (directory / (backend + ".csv")).write_text("\n".join(lines[start:]) + "\n", encoding="utf-8")
    summarize_runs(directory, backend, [groups], matrix)
    return groups


def summarize_runs(directory, backend, runs, matrix=False):
    with (directory / (backend + ".summary.csv")).open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        keys = MATRIX_FIELDS[1:8] if matrix else FIELDS[1:5]
        writer.writerow((*keys, "runs", "samples",
                         "gpu_median_ms", "gpu_run_median_min_ms", "gpu_run_median_max_ms",
                         "gpu_sample_min_ms", "gpu_sample_max_ms", "wall_median_ms",
                         "gproducts_per_s", *(() if matrix else ("max_abs_error",))))
        for key in sorted(runs[0]):
            groups = [list(run[key].values()) for run in runs]
            gpu = [statistics.median(v[0] for v in group) for group in groups]
            wall = [statistics.median(v[1] for v in group) for group in groups]
            median = statistics.median(gpu)
            samples = [v for group in groups for v in group]
            writer.writerow((*key, len(runs), len(samples), median, min(gpu), max(gpu),
                             min(v[0] for v in samples), max(v[0] for v in samples),
                             statistics.median(wall),
                             math.prod(key[:3]) / (median * 1e6) if matrix else
                             "" if key[-1] == "round_only" else key[1] / (median * 1e6),
                             *(() if matrix else (max(v[2] for v in samples),))))


def read_foundation(stdout, cases):
    lines = stdout.read_text(encoding="utf-8").splitlines()
    header = ",".join(FOUNDATION_FIELDS)
    if lines.count(header) != 1:
        raise ValueError("missing or duplicate foundation benchmark header")
    data = lines[lines.index(header):]
    groups = {}
    for row in csv.DictReader(data):
        if None in row or None in row.values():
            raise ValueError("malformed foundation sample")
        key = (row["operation"], *(int(row[f]) for f in FOUNDATION_FIELDS[1:5]))
        sample = int(row["sample"])
        timings = tuple(float(row[f]) for f in FOUNDATION_FIELDS[6:10])
        iterations = int(row["iterations"])
        gpu, record, submit, wall = timings
        expected_iterations = (
            1 <= iterations <= key[3] if key[0] in ("cg", "pcg", "cg_resident", "pcg_resident", "cg_budget", "pcg_budget")
            else 1 <= iterations <= key[4] if key[0] in ("field_poisson_cg", "field_poisson_csr")
            else key[2] <= iterations <= key[2] * key[3] if key[0] in ("cg_batch", "pcg_batch")
            else key[3] <= iterations <= 32 * key[3] if key[0] in ("dense_symmetric", "dense_hermitian", "dense_generalized")
            else iterations == (1 if key[0] in ("cg_step", "pcg_step") else 0))
        if (key not in cases or not 0 <= sample < SAMPLES
                or not all(map(math.isfinite, timings))
                or not expected_iterations
                or gpu <= 0 or record < 0 or submit <= 0 or wall <= 0
                or not math.isclose(record + submit, wall, rel_tol=1e-9, abs_tol=1e-9)):
            raise ValueError("invalid foundation sample")
        samples = groups.setdefault(key, {})
        if sample in samples:
            raise ValueError("duplicate foundation sample")
        samples[sample] = (*timings, iterations)
    if set(groups) != cases or any(len(s) != SAMPLES for s in groups.values()):
        raise ValueError("incomplete foundation benchmark matrix")
    return groups, data


def summarize_foundation(stdout, directory, name, cases):
    groups, data = read_foundation(stdout, cases)
    (directory / (name + ".csv")).write_text("\n".join(data) + "\n", encoding="utf-8")
    summarize_foundation_runs(directory, name, [groups])
    return groups


def validate_radix_trace(stderr, groups, suite):
    probe = suite == "radix-probe"
    prefix = "radix_probe_intervals," if probe else "radix_trace_intervals,"
    if probe:
        expected = {
            (rotation, bits, variant, sample): (
                ("radix_probe_trace", 65536, bits, rotation, variant),
                4 + 4 * (variant != 0) + (3 * (bits // 4) if variant != 2 else 0))
            for rotation in range(3) for bits in (8, 16, 32)
            for variant in range(3) for sample in range(-1, SAMPLES)}
        key_size = 4
    else:
        expected = {
            (rotation, bits, sample): (
                ("radix_trace", 65536, 1, rotation, bits), 3 * (bits // 4) + 1)
            for rotation in range(3) for bits in (8, 16, 32)
            for sample in range(-1, SAMPLES)}
        key_size = 3
    for line in stderr.read_text(encoding="utf-8").splitlines():
        if not line.startswith(prefix):
            continue
        fields = line.split(",")
        key = tuple(map(int, fields[1:1 + key_size]))
        total, *intervals = map(float, fields[1 + key_size:])
        if key not in expected:
            raise ValueError("unexpected or duplicate radix timestamp trace")
        case, count = expected.pop(key)
        if (len(intervals) != count or not math.isfinite(total) or total <= 0
                or not all(math.isfinite(t) and t >= 0 for t in intervals)
                or not math.isclose(sum(intervals), total, rel_tol=1e-9, abs_tol=1e-9)):
            raise ValueError("invalid radix timestamp trace")
        if key[-1] >= 0 and not math.isclose(
                total, groups[case][key[-1]][0], rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("radix trace differs from measured interval")
    if expected:
        raise ValueError("incomplete radix timestamp trace")


def validate_probe_gap(stderr, groups, cases):
    expected = {(case, sample) for case in cases for sample in range(-1, SAMPLES)}
    for line in stderr.read_text(encoding="utf-8").splitlines():
        if not line.startswith("probe_gap_intervals,"):
            continue
        fields = line.split(",")
        gap, bits, position, traced, sample = map(int, fields[1:6])
        preceding, actual_gap, prepare, total, *intervals = map(float, fields[6:])
        case = ("probe_gap_trace" if traced else "probe_gap", 65536, gap, bits, position)
        key = (case, sample)
        if (traced not in (0, 1) or key not in expected
                or not all(math.isfinite(t) and t >= 0 for t in (preceding, actual_gap, prepare, *intervals))
                or not math.isfinite(total) or total <= 0
                or len(intervals) != (8 if traced else 0)
                or (traced and not math.isclose(sum(intervals), total, rel_tol=1e-9, abs_tol=1e-9))):
            raise ValueError("invalid probe-gap timing")
        if sample >= 0 and not math.isclose(
                total, groups[case][sample][0], rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("probe-gap total differs from measured interval")
        expected.remove(key)
    if expected:
        raise ValueError("incomplete probe-gap timing")


def validate_probe_recovery(stderr, groups):
    expected = {(gap, 32, sample) for gap in (0, 8000) for sample in range(-1, SAMPLES)}
    for line in stderr.read_text(encoding="utf-8").splitlines():
        if not line.startswith("probe_recovery_intervals,"):
            continue
        fields = line.split(",")
        gap, count, sample = map(int, fields[1:4])
        actual_gap, total, *intervals = map(float, fields[4:])
        key = (gap, count, sample)
        if (key not in expected or not math.isfinite(actual_gap) or actual_gap < gap / 1000
                or not math.isfinite(total) or total <= 0
                or len(intervals) != 7 or not all(math.isfinite(t) and t >= 0 for t in intervals)
                or not math.isclose(sum(intervals), total, rel_tol=1e-9, abs_tol=1e-9)):
            raise ValueError("invalid recovery trace")
        case = ("probe_recovery_trace", 512, gap, count, 0)
        if sample >= 0 and not math.isclose(total, groups[case][sample][0], rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("recovery trace differs from measured interval")
        expected.remove(key)
    if expected:
        raise ValueError("incomplete recovery trace")


def summarize_foundation_runs(directory, name, runs):
    with (directory / (name + ".summary.csv")).open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow((*FOUNDATION_FIELDS[:5], "runs", "samples", "gpu_median_ms",
                         "gpu_run_median_min_ms", "gpu_run_median_max_ms", "gpu_sample_min_ms",
                         "gpu_sample_max_ms", "record_median_ms", "submit_wait_median_ms", "wall_median_ms",
                         "iterations_min", "iterations_max"))
        for key in sorted(runs[0]):
            groups = [list(run[key].values()) for run in runs]
            medians = [tuple(statistics.median(v[i] for v in group) for i in range(4)) for group in groups]
            all_samples = [v for group in groups for v in group]
            gpu = [m[0] for m in medians]
            writer.writerow((*key, len(runs), len(all_samples), statistics.median(gpu), min(gpu), max(gpu),
                             min(v[0] for v in all_samples), max(v[0] for v in all_samples),
                             *(statistics.median(m[i] for m in medians) for i in (1, 2, 3)),
                             min(v[4] for v in all_samples), max(v[4] for v in all_samples)))


def write_foundation_run_order(directory, manifest, groups_by_stage):
    with (directory / "foundation-run-order.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("stage_order", "backend", "phase", "run", "started_utc", "process_wall_s",
                         "case_order", *FOUNDATION_FIELDS[:5],
                         "gpu_median_ms", "record_median_ms", "submit_wait_median_ms",
                         "wall_median_ms", "gpu_sample_min_ms", "gpu_sample_max_ms"))
        for ordinal, stage in enumerate(manifest["stages"], 1):
            name = stage["name"]
            if name not in groups_by_stage:
                continue
            backend, phase, run = name.split("-")
            groups = groups_by_stage[name]
            for case_order, (key, samples) in enumerate(groups.items(), 1):
                timings = list(samples.values())
                writer.writerow((ordinal, backend, phase, int(run), stage["started_utc"], stage["wall_s"],
                                 case_order, *key,
                                 *(statistics.median(v[i] for v in timings) for i in range(4)),
                                 min(v[0] for v in timings), max(v[0] for v in timings)))


@contextmanager
def performance_trace(directory, command):
    if command is None:
        yield None
        return
    stop = directory / "performance-counters.stop"
    trace = directory / "performance-counters.jsonl"
    stderr = directory / "performance-counters.stderr.log"
    command = [*command, str(stop)]
    result = {"name": "performance-trace", "command": command, "stdout": trace.name,
              "stderr": stderr.name, "passed": False}
    with trace.open("wb") as out, stderr.open("wb") as err:
        process = subprocess.Popen(command, stdout=out, stderr=err)
        try:
            yield result
        finally:
            stop.touch()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                result["error"] = "performance counter collection failed to stop"
            finally:
                stop.unlink()
            result["returncode"] = process.returncode
    if "error" not in result:
        result["passed"] = process.returncode == 0 and trace.stat().st_size > 0
        if not result["passed"]:
            result["error"] = "performance counter collection failed; see trace logs"


def compare_foundation(directory, baseline, backend, manifest, runs):
    previous = json.loads((baseline / "manifest.json").read_text(encoding="utf-8"))
    if not previous["complete"] or not previous["passed"] or previous["experiment"] != "foundation":
        raise ValueError("baseline is not a successful foundation campaign")
    for field in ("host", "configuration", "adapter", "warmup_submissions_per_case", "measured_submissions_per_case"):
        if previous[field] != manifest[field]:
            raise ValueError("baseline configuration mismatch: " + field)
    if previous.get("warmup_processes_per_run", 0) != manifest.get("warmup_processes_per_run", 0):
        raise ValueError("baseline process warm-up policy differs")
    if backend == "vk" and previous.get("gpu_timestamp_boundaries", {}).get(backend) != manifest["gpu_timestamp_boundaries"][backend]:
        raise ValueError("baseline Vulkan timestamp boundary convention differs")
    capabilities = backend + "-capabilities.stdout.log"
    if (baseline / capabilities).read_text(encoding="utf-8") != (directory / capabilities).read_text(encoding="utf-8"):
        raise ValueError("baseline capability report differs: " + backend)
    if "cases" in previous:
        cases = {tuple(case) for case in previous["cases"]}
    elif previous.get("suite") == "campaign":
        cases = {case for case in foundation_cases("campaign")
                 if not (case in SEGMENTED_SCHEDULE_CASES and case[4] == 2)}
        cases |= RETIRED_FACTOR_CASES | RETIRED_SUBGROUP_CASES
    else:
        cases = foundation_cases(previous.get("suite", "all"))
    keys = FOUNDATION_CASES if manifest.get("suite") == "campaign" else set(runs[0])
    if not keys <= cases or not keys <= set(runs[0]):
        raise ValueError("baseline does not cover requested cases")
    old_runs = [read_foundation(baseline / f"{backend}-run-{i+1}.csv", cases)[0]
                for i in range(previous["runs"])]
    if not old_runs:
        raise ValueError("empty baseline campaign")

    def median(runs, key, field):
        return statistics.median(statistics.median(v[field] for v in run[key].values()) for run in runs)

    with (directory / (backend + ".comparison.csv")).open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow((*FOUNDATION_FIELDS[:5], "baseline_gpu_ms", "gpu_ms", "gpu_speedup",
                         "baseline_record_ms", "record_ms", "baseline_wall_ms", "wall_ms", "wall_speedup",
                         "baseline_iterations_min", "baseline_iterations_max", "iterations_min", "iterations_max"))
        for key in sorted(keys):
            old_gpu, gpu = median(old_runs,key,0), median(runs,key,0)
            old_wall, wall = median(old_runs,key,3), median(runs,key,3)
            old_iterations = [v[4] for run in old_runs for v in run[key].values()]
            iterations = [v[4] for run in runs for v in run[key].values()]
            writer.writerow((*key, old_gpu, gpu, old_gpu/gpu, median(old_runs,key,1), median(runs,key,1),
                             old_wall, wall, old_wall/wall, min(old_iterations), max(old_iterations),
                             min(iterations), max(iterations)))


LIFECYCLE_FIELDS = "operation,rows,cols,pattern,variant,sample,bytes,scratch_bytes,prepare_ms,device_alloc_ms,upload_alloc_ms,staging_write_ms,copy_gpu_ms,copy_record_ms,copy_submit_wait_ms".split(",")
LIFECYCLE_CASES = {
    ("indexed_topology", n, d, pattern, variant)
    for n in (1024, 65536, 1048576) for d in (64, 4096)
    for pattern in range(3) for variant in (0, 1, 3)
} | {
    (op, n, n, pattern, variant)
    for op in ("csr_topology", "csr_coefficients")
    for n in (1024, 32768, 65535) for pattern in range(4) for variant in (0, 1)
}


def read_lifecycle(stdout):
    lines = stdout.read_text(encoding="utf-8").splitlines()
    header = ",".join(LIFECYCLE_FIELDS)
    if lines.count(header) != 1:
        raise ValueError("missing or duplicate lifecycle header")
    data = lines[lines.index(header):]
    groups = {}
    for row in csv.DictReader(data):
        if None in row or None in row.values():
            raise ValueError("malformed lifecycle sample")
        key = (row["operation"], *(int(row[f]) for f in LIFECYCLE_FIELDS[1:5]))
        sample = int(row["sample"])
        sizes = tuple(int(row[f]) for f in LIFECYCLE_FIELDS[6:8])
        times = tuple(float(row[f]) for f in LIFECYCLE_FIELDS[8:])
        tiled = key[0] == "indexed_topology" and key[4] == 3
        if (key not in LIFECYCLE_CASES or not 0 <= sample < SAMPLES
                or sizes[0] <= 0 or sizes[0] % 4 or sizes[1] < 0 or sizes[1] % 4
                or bool(sizes[1]) != tiled or not all(math.isfinite(v) and v >= 0 for v in times)
                or times[4] <= 0 or times[6] <= 0):
            raise ValueError("invalid lifecycle sample")
        samples = groups.setdefault(key, {})
        if sample in samples or any(v[:2] != sizes for v in samples.values()):
            raise ValueError("duplicate sample or inconsistent lifecycle storage")
        samples[sample] = (*sizes, *times)
    if set(groups) != LIFECYCLE_CASES or any(len(s) != SAMPLES for s in groups.values()):
        raise ValueError("incomplete lifecycle matrix")
    return groups, data


def summarize_phase_runs(directory, name, runs, fields, size_count):
    with (directory / (name + ".summary.csv")).open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        first_time = 6 + size_count
        writer.writerow((*fields[:5], "runs", "samples", *fields[6:first_time],
                         *(f"{field}_{stat}" for field in fields[first_time:]
                           for stat in ("median", "run_median_min", "run_median_max"))))
        for key in sorted(runs[0]):
            groups = [list(run[key].values()) for run in runs]
            sizes = groups[0][0][:size_count]
            if any(v[:size_count] != sizes for group in groups for v in group):
                raise ValueError("inconsistent storage across processes")
            medians = [[statistics.median(v[i] for v in group) for group in groups]
                       for i in range(size_count, len(fields)-6)]
            writer.writerow((*key, len(runs), sum(map(len, groups)), *sizes,
                             *(x for values in medians for x in
                               (statistics.median(values), min(values), max(values)))))


def summarize_lifecycle_runs(directory, name, runs):
    summarize_phase_runs(directory, name, runs, LIFECYCLE_FIELDS, 2)


def summarize_lifecycle(stdout, directory, name):
    groups, data = read_lifecycle(stdout)
    (directory / (name + ".csv")).write_text("\n".join(data) + "\n", encoding="utf-8")
    summarize_lifecycle_runs(directory, name, [groups])
    return groups


PROVISION_FIELDS = "operation,rows,cols,inner,variant,sample,device_bytes,upload_bytes,readback_bytes,live_bytes,device_alloc_ms,host_alloc_ms,staging_write_ms,placement_ms,gpu_ms,record_ms,submit_wait_ms,wall_ms".split(",")
PROVISION_CASES = {
    (op, n, n if op == "matrix_chain" else 1, batches, variant)
    for op, extents in (("vector_chain", (65536, 1048576, 8388608)),
                        ("matrix_chain", (128, 512, 1024)))
    for n in extents for batches in (1, 8, 32) for variant in (0, 1, 2)
}


def read_provisioned(stdout):
    lines = stdout.read_text(encoding="utf-8").splitlines()
    header = ",".join(PROVISION_FIELDS)
    if lines.count(header) != 1:
        raise ValueError("missing or duplicate provisioned header")
    data = lines[lines.index(header):]
    groups = {}
    for row in csv.DictReader(data):
        if None in row or None in row.values():
            raise ValueError("malformed provisioned sample")
        key = (row["operation"], *(int(row[f]) for f in PROVISION_FIELDS[1:5]))
        sample = int(row["sample"])
        sizes = tuple(int(row[f]) for f in PROVISION_FIELDS[6:10])
        times = tuple(float(row[f]) for f in PROVISION_FIELDS[10:])
        size = key[1]*key[2]*4
        if (key not in PROVISION_CASES or not 0 <= sample < SAMPLES
                or sizes != ((5 if key[4] == 2 else 7)*size, 3*size, size, 5*size)
                or not all(math.isfinite(v) and v >= 0 for v in times)
                or times[4] <= 0 or times[6] <= 0 or times[7] <= 0
                or not math.isclose(times[7], times[5]+times[6], rel_tol=1e-6, abs_tol=1e-8)):
            raise ValueError("invalid provisioned sample")
        samples = groups.setdefault(key, {})
        if sample in samples:
            raise ValueError("duplicate provisioned sample")
        samples[sample] = (*sizes, *times)
    if set(groups) != PROVISION_CASES or any(len(s) != SAMPLES for s in groups.values()):
        raise ValueError("incomplete provisioned matrix")
    return groups, data


def summarize_provisioned(stdout, directory, name):
    groups, data = read_provisioned(stdout)
    (directory / (name + ".csv")).write_text("\n".join(data) + "\n", encoding="utf-8")
    summarize_phase_runs(directory, name, [groups], PROVISION_FIELDS, 4)
    return groups


PLAN_FIELDS = "operation,rows,cols,inner,variant,sample,scratch_bytes,live_scratch_bytes,scratch_alloc_ms,bind_ms,gpu_ms,record_ms,submit_wait_ms,wall_ms,readback_ms".split(",")
PLAN_CASES = {("branched_contraction", rows, width, repeats, variant)
              for rows, width in ((17, 48), (257, 96), (1024, 256))
              for repeats in (1, 8, 32) for variant in range(4)}


def read_execution_plan(stdout):
    lines = stdout.read_text(encoding="utf-8").splitlines()
    header = ",".join(PLAN_FIELDS)
    if lines.count(header) != 1:
        raise ValueError("missing or duplicate execution plan header")
    data = lines[lines.index(header):]
    groups = {}
    for row in csv.DictReader(data):
        if None in row or None in row.values():
            raise ValueError("malformed execution plan sample")
        key = (row["operation"], *(int(row[f]) for f in PLAN_FIELDS[1:5]))
        sample = int(row["sample"])
        sizes = tuple(int(row[f]) for f in PLAN_FIELDS[6:8])
        times = tuple(float(row[f]) for f in PLAN_FIELDS[8:])
        size = key[1]*key[2]*4
        if (key not in PLAN_CASES or not 0 <= sample < SAMPLES
                or sizes != ((3 if key[4] & 1 else 5)*size, 3*size)
                or not all(math.isfinite(v) and v >= 0 for v in times)
                or not (times[0] > 0 and times[2] > 0 and times[4] > 0 and times[6] > 0)
                or (not key[4] & 2 and times[1] != 0)
                or not math.isclose(times[5], times[3]+times[4], rel_tol=1e-6, abs_tol=1e-8)):
            raise ValueError("invalid execution plan sample")
        samples = groups.setdefault(key, {})
        if sample in samples:
            raise ValueError("duplicate execution plan sample")
        samples[sample] = (*sizes, *times)
    if set(groups) != PLAN_CASES or any(len(s) != SAMPLES for s in groups.values()):
        raise ValueError("incomplete execution plan matrix")
    return groups, data


def summarize_execution_plan(stdout, directory, name):
    groups, data = read_execution_plan(stdout)
    (directory / (name + ".csv")).write_text("\n".join(data) + "\n", encoding="utf-8")
    summarize_phase_runs(directory, name, [groups], PLAN_FIELDS, 2)
    return groups


INFLIGHT_FIELDS = "operation,rows,cols,inner,variant,sample,device_bytes,host_result_bytes,copy_bytes,host_result_placement,record_ms,submit_ms,wait_ms,wall_ms,host_read_ms".split(",")
INFLIGHT_CASES = {
    (op, n, n if op == "matrix_chain" else 1, 8, capacity)
    for op, extents in (("vector_chain", (65536, 1048576, 8388608)),
                        ("matrix_chain", (128, 512, 1024)))
    for n in extents for capacity in (1, 2, 4)
}


INFLIGHT_PLACEMENT_CASES = INFLIGHT_CASES | {
    (op + "_direct", *shape) for op, *shape in INFLIGHT_CASES
}


INFLIGHT_FUSION_CASES = {
    ("vector_chain" + suffix, n, 1, 8, capacity)
    for n in (65536, 1048576, 8388608) for capacity in (1, 2, 4)
    for suffix in ("_direct", "_fused_direct")
}


OVERLAP_STREAM_CASES = {
    (op, length, length//4, 128, capacity)
    for length in (256, 4096, 65536) for capacity in (1, 2, 4)
    for op in ("overlap_stream", "overlap_stream_direct")
}


SUSTAINED_FIELDS = INFLIGHT_FIELDS + ["readback_ms", "first_retirement_ms", "drained_submissions",
                                     "ready_probe_ms", "submit_call_ms"]
SUSTAINED_CASES = {
    ("sustained_gemm", n, n, batch, capacity)
    for n in (128, 512) for batch in (1, 4, 16, 128)
    for capacity in (1, 2, 4, 8) if capacity <= 128//batch
}


GEMM_PREPARATION_FIELDS = SUSTAINED_FIELDS + ["prepare_ms"]
GEMM_PREPARATION_CASES = {
    (op, n, n, batch, capacity)
    for op in ("sustained_gemm", "sustained_gemm_transfer")
    for n in (128, 512) for batch, capacity in ((1, 4), (16, 4), (128, 1))
}


def read_inflight(stdout, cases, backend, fields=INFLIGHT_FIELDS):
    lines = stdout.read_text(encoding="utf-8").splitlines()
    header = ",".join(fields)
    if lines.count(header) != 1:
        raise ValueError("missing or duplicate in-flight header")
    data = lines[lines.index(header):]
    groups = {}
    for row in csv.DictReader(data):
        if None in row or None in row.values():
            raise ValueError("malformed in-flight sample")
        key = (row["operation"], *(int(row[f]) for f in fields[1:5]))
        if key not in cases:
            raise ValueError("unexpected in-flight case")
        sample = int(row["sample"])
        sizes = tuple(int(row[f]) for f in fields[6:9])
        placement = row["host_result_placement"]
        direct = key[0].endswith("_direct")
        slots = 1 if key[0].endswith("_fused_direct") else 2
        if backend == "vk":
            if not placement.startswith("vk:") or not 0 <= int(placement[3:]) < 32:
                raise ValueError("invalid Vulkan memory type")
        elif backend != "d3d12" or placement != ("d3d12:write_back" if direct else "d3d12:readback"):
            raise ValueError("invalid host result placement")
        times = tuple(float(row[f]) for f in fields[10:])
        if key[0] in ("sustained_gemm", "sustained_gemm_transfer"):
            size = key[1]*key[2]*4
            preparation = fields == GEMM_PREPARATION_FIELDS
            expected_sizes = ((130+int(preparation))*size, 128*size, 128*size)
            submissions = 128//key[3]
            if (not times[5] > 0 or not 0 < times[6] <= times[3]
                    or not times[7].is_integer() or not 0 <= times[7] < submissions
                    or (key[4] == 1 and times[7] != submissions-1)
                    or (submissions == 1 and times[8] != 0)
                    or times[9] <= 0 or not math.isclose(times[8]+times[9], times[1],
                                                        rel_tol=1e-9, abs_tol=1e-9)
                    or (preparation and times[10] <= 0)):
                raise ValueError("invalid sustained GEMM admission evidence")
        elif key[0] in ("overlap_stream", "overlap_stream_direct"):
            length, hop, frames, capacity = key[1:]
            frame_bytes, result_bytes = 8*length, 8*hop
            expected_sizes = (2*frame_bytes + capacity*(frame_bytes + (0 if direct else result_bytes)),
                              capacity*result_bytes,
                              2*frames*frame_bytes + (0 if direct else 2*(frames+3)*result_bytes))
        else:
            size = key[1]*key[2]*4
            expected_sizes = ((3+slots*key[4])*size, 8*size, 0 if direct else 8*size)
        if (not 0 <= sample < SAMPLES
                or sizes != expected_sizes
                or not all(math.isfinite(v) and v >= 0 for v in times)
                or times[3] <= 0 or sum(times[:3]) > times[3]+1e-8
                or (key[0].startswith("overlap_stream") and sum(times[:3])+times[4] > times[3]+1e-8)):
            raise ValueError("invalid in-flight sample")
        samples = groups.setdefault(key, {})
        if sample in samples:
            raise ValueError("duplicate in-flight sample")
        if any(v[3] != placement for v in samples.values()):
            raise ValueError("inconsistent in-flight placement")
        samples[sample] = (*sizes, placement, *times)
    if set(groups) != cases or any(len(s) != SAMPLES for s in groups.values()):
        raise ValueError("incomplete in-flight matrix")
    return groups, data


def summarize_inflight(stdout, directory, name, cases, backend, fields=INFLIGHT_FIELDS):
    groups, data = read_inflight(stdout, cases, backend, fields)
    (directory / (name + ".csv")).write_text("\n".join(data) + "\n", encoding="utf-8")
    summarize_phase_runs(directory, name, [groups], fields, 4)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build-gpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--experiment", choices=("foundation", "sparse-lifecycle", "provisioned-execution", "execution-plan", "inflight-execution", "inflight-placement", "inflight-fusion", "overlap-stream", "sustained-gemm", "gemm-preparation", "dot", "wide-matrix", "wide-matrix-cooperative",
                                                "significand-matrix", "significand-matrix-cooperative",
                                                "significand-matrix-native", "significand-matrix-native-cooperative",
                                                "significand53-matrix", "significand53-matrix-cooperative",
                                                "significand53-matrix-native", "significand53-matrix-native-cooperative"), default="dot")
    parser.add_argument("--backend", choices=("d3d12", "vk", "both"))
    parser.add_argument("--adapter", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--no-run-warmup", action="store_true", help="omit the matching warm-up process before each collected run")
    parser.add_argument("--trace", action="store_true", help="diagnostic Windows GPU engine and CPU counter sampling")
    parser.add_argument("--prime-d3d12", action="store_true", help="run two D3D12 spatial-regime processes immediately before each Vulkan spatial transition sequence")
    parser.add_argument("--suite", choices=FOUNDATION_SUITES, default="all", help="foundation workload group")
    parser.add_argument("--baseline", type=Path, help="successful foundation evidence directory to compare")
    args = parser.parse_args()
    if args.adapter < 0 or args.timeout < 1 or args.runs < 1:
        parser.error("adapter must be nonnegative; timeout and runs must be positive")
    if args.trace and os.name != "nt":
        parser.error("--trace requires Windows performance counters")
    foundation = args.experiment == "foundation"
    if not foundation and (args.suite != "all" or args.baseline):
        parser.error("--suite and --baseline require the foundation experiment")
    completion, completion_benchmark = COMPLETION_MODES.get(args.suite, (None, None)) if foundation else (None, None)
    selected_cases = foundation_cases(args.suite) if foundation else set()
    lifecycle = args.experiment == "sparse-lifecycle"
    provisioned = args.experiment == "provisioned-execution"
    plan = args.experiment == "execution-plan"
    inflight_studies = {"inflight-execution": INFLIGHT_CASES,
                        "inflight-placement": INFLIGHT_PLACEMENT_CASES,
                        "inflight-fusion": INFLIGHT_FUSION_CASES,
                        "overlap-stream": OVERLAP_STREAM_CASES,
                        "sustained-gemm": SUSTAINED_CASES,
                        "gemm-preparation": GEMM_PREPARATION_CASES}
    inflight = args.experiment in inflight_studies
    inflight_cases = inflight_studies.get(args.experiment)
    inflight_fields = {"sustained-gemm": SUSTAINED_FIELDS,
                       "gemm-preparation": GEMM_PREPARATION_FIELDS}.get(args.experiment, INFLIGHT_FIELDS)
    matrix = not (foundation or lifecycle or provisioned or plan or inflight or args.experiment == "dot")
    cooperative = args.experiment.endswith("-cooperative")
    full = args.experiment.startswith("significand-")
    wide = args.experiment.startswith("significand53-")
    native = args.experiment.endswith(("-native", "-native-cooperative"))
    args.backend = args.backend or ("vk" if cooperative else "both")
    if foundation and args.suite in ("probe-clock-profiling", "probe-clock-peak") and args.backend != "vk":
        parser.error("clock override suites require --backend vk")
    if args.prime_d3d12 and (not foundation or args.suite not in SPATIAL_TRANSITION_CASES or
                             args.backend != "vk" or not args.no_run_warmup or args.baseline):
        parser.error("--prime-d3d12 requires a Vulkan spatial transition suite, --no-run-warmup and no baseline")
    recovery = foundation and args.suite in ("spatial-recovery", "spatial-recovery-minimal",
                                             "spatial-recovery-context", "spatial-recovery-queues", "spatial-recovery-lifetime",
                                             "spatial-recovery-release")
    recovery_modes = {
        "spatial-recovery-minimal": ("context", "empty", "setup", "dispatch"),
        "spatial-recovery-context": ("process", "factory", "adapter", "device", "queue", "context"),
        "spatial-recovery-queues": SPATIAL_QUEUE_MODES,
        "spatial-recovery-lifetime": SPATIAL_LIFETIME_MODES,
        "spatial-recovery-release": SPATIAL_RELEASE_MODES,
    }.get(args.suite, ())
    sustained_primes = {"spatial-recovery": 4, "spatial-recovery-minimal": 2}.get(args.suite, 0)
    if recovery and (os.name != "nt" or args.backend != "vk" or not args.no_run_warmup or args.baseline):
        parser.error("spatial-recovery requires Windows, --backend vk, --no-run-warmup and no baseline")
    if cooperative and args.backend != "vk":
        parser.error("cooperative matrix experiments require Vulkan cooperative INT8")
    build = args.build_dir.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = (args.output or ROOT / "build-evidence" / (args.experiment + "-" + stamp)).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout
    manifest = {"started_utc": stamp, "revision": revision, "worktree_changes": dirty,
                "host": platform.platform(), "build_directory": str(build), "configuration": "Release",
                "adapter": args.adapter, "backend": args.backend, "experiment": args.experiment, "runs": args.runs,
                "warmup_processes_per_run": int(not args.no_run_warmup),
                "warmup_submissions_per_case": 0 if recovery or foundation and args.suite in SPATIAL_TRANSITION_CASES else 1,
                "measured_submissions_per_case": SAMPLES,
                "gpu_timestamp_boundaries": {"vk": "all_commands/all_commands", "d3d12": "end_query/end_query"},
                "stages": [], "complete": False, "performance_trace": args.trace}
    if foundation:
        manifest["suite"] = args.suite
        if args.suite in SPATIAL_TRANSITION_CASES:
            manifest["d3d12_prime_processes_per_run"] = 2 if args.prime_d3d12 else 0
        manifest["cases"] = sorted(selected_cases)
        if args.baseline:
            manifest["baseline"] = str(args.baseline.resolve())
    if lifecycle:
        manifest["cases"] = sorted(LIFECYCLE_CASES)
    if provisioned:
        manifest["cases"] = sorted(PROVISION_CASES)
    if plan:
        manifest["cases"] = sorted(PLAN_CASES)
        manifest["warmup_recordings_per_sample"] = 1
    if inflight:
        manifest["cases"] = sorted(inflight_cases)
    manifest_path = directory / "manifest.json"
    write_json(manifest_path, manifest)
    print("Evidence:", directory, flush=True)

    def stage(name, command, benchmark=False, matrix_cases=(), backend=None, foundation_case_set=None):
        groups = None
        result = run_stage(name, command, directory, args.timeout, os.environ.copy())
        if benchmark and result["passed"]:
            try:
                groups = (summarize_foundation(directory / result["stdout"], directory, name,
                                               selected_cases if foundation_case_set is None else foundation_case_set) if foundation else
                          summarize_lifecycle(directory / result["stdout"], directory, name) if lifecycle else
                          summarize_provisioned(directory / result["stdout"], directory, name) if provisioned else
                          summarize_execution_plan(directory / result["stdout"], directory, name) if plan else
                          summarize_inflight(directory / result["stdout"], directory, name, inflight_cases, backend, inflight_fields) if inflight else
                          summarize(directory / result["stdout"], directory, name, matrix, matrix_cases))
                if foundation and args.suite in ("radix-trace", "radix-probe"):
                    validate_radix_trace(directory / result["stderr"], groups, args.suite)
                if foundation and args.suite in ("probe-gap", "probe-gap-fine", "probe-clock", "probe-clock-profiling", "probe-clock-peak"):
                    validate_probe_gap(directory / result["stderr"], groups, selected_cases)
                if foundation and args.suite == "probe-composition":
                    validate_probe_recovery(directory / result["stderr"], groups)
                result["samples"] = name + ".csv"
                result["summary"] = name + ".summary.csv"
            except (OSError, ValueError, KeyError) as exc:
                result["passed"] = False
                result["error"] = str(exc)
        manifest["stages"].append(result)
        write_json(manifest_path, manifest)
        print(name + (": PASS" if result["passed"] else ": FAIL (see logs)"), flush=True)
        return result["passed"], groups

    configured = True
    if cooperative or completion:
        option = "MATHURGY_COMPLETION_QUALIFICATION" if completion else "MATHURGY_COOPERATIVE_MATRIX_QUALIFICATION"
        configured = stage("configure", ["cmake", "-S", str(ROOT), "-B", str(build), f"-D{option}=ON"])[0]
    if configured and stage("build", ["cmake", "--build", str(build), "--config", "Release", "--parallel"])[0]:
        backends = ("d3d12", "vk") if args.backend == "both" else (args.backend,)
        executables = {b: str(build / "Release" / ("mathurgy-qualify-" + b + ".exe"))
                       for b in backends}
        results = {b: [] for b in backends}
        groups_by_stage = {}
        for backend in backends:
            stage(backend + "-capabilities", [executables[backend], "--capabilities", str(args.adapter)])
        if args.prime_d3d12 or recovery:
            prime_exe = str(build / "Release" / "mathurgy-qualify-d3d12.exe")
            if not stage("d3d12-capabilities", [prime_exe, "--capabilities", str(args.adapter)])[0]:
                manifest.update(complete=True, passed=False)
                write_json(manifest_path, manifest)
                raise SystemExit("D3D12 prime capability probe failed; see " + str(manifest_path))
        if recovery and not stage("power-plan", ["powercfg.exe", "/getactivescheme"])[0]:
            manifest.update(complete=True, passed=False)
            write_json(manifest_path, manifest)
            raise SystemExit("Power plan query failed; see " + str(manifest_path))
        if completion:
            for backend in backends:
                stage(backend + "-qualify-" + completion,
                      [executables[backend], "--" + completion, str(build / "shaders"), str(args.adapter)])
            if not all(s["passed"] for s in manifest["stages"]):
                manifest.update(complete=True, passed=False)
                write_json(manifest_path, manifest)
                raise SystemExit("Completion qualification failed; see " + str(manifest_path))
        if foundation and args.suite == "campaign":
            for backend in backends:
                stage(backend + "-qualify", [executables[backend], str(build / "shaders"), str(args.adapter)])
                stage(backend + "-async", [executables[backend], "--async", str(build / "shaders"), str(args.adapter)])
            if not all(s["passed"] for s in manifest["stages"]):
                manifest.update(complete=True, passed=False)
                write_json(manifest_path, manifest)
                raise SystemExit("Physical qualification failed; see " + str(manifest_path))
        trace_command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-File",
                         str(ROOT / "tools/trace_gpu.ps1"), "-StopFile"] if args.trace else None
        with performance_trace(directory, trace_command) as trace_result:
            for run in range(args.runs):
                if args.prime_d3d12:
                    for prime in range(2):
                        name = f"d3d12-prime-{2*run+prime+1}"
                        passed, groups = stage(name, [prime_exe, "--bench-foundation",
                            str(build / "shaders"), str(args.adapter), "spatial-regime"],
                            True, backend="d3d12", foundation_case_set=SPATIAL_REGIME_CASES)
                        if not passed:
                            manifest.update(complete=True, passed=False)
                            write_json(manifest_path, manifest)
                            raise SystemExit("D3D12 prime failed; see " + str(manifest_path))
                        groups_by_stage[name] = groups
                order = backends if run % 2 == 0 else backends[::-1]
                for backend in order:
                    cases = SIGNIFICAND53_CASES.union(SIGNIFICAND53_NATIVE_CASES if native else ()) if wide else SIGNIFICAND_CASES.union(NATIVE_CASES if native else ()) if full else MATRIX_CASES.union(
                        FUSED_CASES if cooperative else DOT4_CASES if matrix and backend == "d3d12" else ())
                    command = [executables[backend], "--bench-" + (completion_benchmark or args.experiment),
                               str(build / "shaders"), str(args.adapter), *([args.suite] if foundation and not completion else [])]
                    if not args.no_run_warmup:
                        name = f"{backend}-warmup-{run + 1}"
                        passed, groups = stage(name, command, True, cases, backend)
                        if not passed:
                            manifest.update(complete=True, passed=False)
                            write_json(manifest_path, manifest)
                            raise SystemExit("Benchmark warm-up failed; see " + str(manifest_path))
                        if foundation:
                            groups_by_stage[name] = groups
                    name = f"{backend}-run-{run + 1}"
                    if recovery:
                        intervention_dir = directory / (name + "-interventions")
                        intervention_dir.mkdir()
                        command = [executables[backend], "--bench-" + args.suite,
                                   str(build / "shaders"), str(args.adapter), str(intervention_dir)]
                    passed, groups = stage(name, command, True, cases, backend)
                    if recovery and passed:
                        result = {"name": name + "-interventions", "passed": True}
                        try:
                            for i, mode in enumerate(recovery_modes, 1):
                                log = intervention_dir / f"d3d12-prime-{i}.stdout.log"
                                expected = [f"spatial prime,{mode},PASS"]
                                if mode in SPATIAL_RELEASE_MODES:
                                    expected[:0] = ["spatial split,queue,PASS", "spatial split,device,PASS"]
                                if log.read_text(encoding="utf-8").splitlines()[-len(expected):] != expected:
                                    raise ValueError("missing successful spatial intervention: " + mode)
                            for i in range(len(recovery_modes)+1, len(recovery_modes)+sustained_primes+1):
                                prime_name = f"d3d12-prime-{i}"
                                summarize_foundation(intervention_dir / (prime_name + ".stdout.log"),
                                                     intervention_dir, prime_name, SPATIAL_REGIME_CASES)
                            with (intervention_dir / "interventions.csv").open(newline="", encoding="utf-8") as stream:
                                rows = list(csv.DictReader(stream))
                            if ([int(row["cycle"]) for row in rows] != list(range(len(recovery_modes)+sustained_primes//2)) or
                                not all(math.isfinite(float(row["wall_ms"])) and float(row["wall_ms"]) > 0 for row in rows)):
                                raise ValueError("invalid spatial recovery intervention timings")
                            result["directory"] = intervention_dir.name
                        except (OSError, ValueError, KeyError) as exc:
                            result.update(passed=False, error=str(exc))
                            passed = False
                        manifest["stages"].append(result)
                        write_json(manifest_path, manifest)
                        print(result["name"] + (": PASS" if passed else ": FAIL (see manifest)"), flush=True)
                    if passed:
                        results[backend].append(groups)
                        if foundation:
                            groups_by_stage[name] = groups
        if trace_result is not None:
            manifest["stages"].append(trace_result)
            write_json(manifest_path, manifest)
            print("performance-trace: " + ("PASS" if trace_result["passed"] else "FAIL (see trace logs)"), flush=True)
        if foundation and groups_by_stage:
            write_foundation_run_order(directory, manifest, groups_by_stage)
        for backend, runs in results.items():
            if len(runs) == args.runs:
                if foundation:
                    summarize_foundation_runs(directory, backend, runs)
                    if args.baseline:
                        result = {"name": backend + "-comparison", "passed": True}
                        try:
                            compare_foundation(directory, args.baseline.resolve(), backend, manifest, runs)
                        except (OSError, ValueError, KeyError) as exc:
                            result.update(passed=False, error=str(exc))
                        manifest["stages"].append(result)
                        print(result["name"] + (": PASS" if result["passed"] else ": FAIL (see manifest)"), flush=True)
                elif lifecycle:
                    summarize_lifecycle_runs(directory, backend, runs)
                elif provisioned:
                    summarize_phase_runs(directory, backend, runs, PROVISION_FIELDS, 4)
                elif plan:
                    summarize_phase_runs(directory, backend, runs, PLAN_FIELDS, 2)
                elif inflight:
                    summarize_phase_runs(directory, backend, runs, inflight_fields, 4)
                else:
                    summarize_runs(directory, backend, runs, matrix)
    manifest["complete"] = True
    manifest["passed"] = all(s["passed"] for s in manifest["stages"])
    write_json(manifest_path, manifest)
    if not manifest["passed"]:
        raise SystemExit("Benchmark failed; see " + str(manifest_path))


if __name__ == "__main__":
    main()
