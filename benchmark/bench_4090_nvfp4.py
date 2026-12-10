"""Narrow four-bit weight-only GEMV on the 4090: accuracy and speed.

Compares the packed weight against the wide weight it was produced from, then
times it next to the wide linear product at sizes where the weight no longer
fits in cache, which is the shape a decode step actually meets.
"""

import argparse
import sys
import time

import numpy as np

sys.path.insert(0, "/root/tensorplay")

import tensorplay as tp
from tensorplay import nvfp4


def bench_tp(fn, warmup=3, inner=5, rounds=15):
    for _ in range(warmup):
        fn()
    tp.cuda.synchronize()
    best = float("inf")
    for _ in range(rounds):
        start = tp.cuda.Event(enable_timing=True)
        end = tp.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        end.synchronize()
        best = min(best, start.elapsed_time(end) / inner)
    return best * 1000.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--out-features", default="4096,16384")
    parser.add_argument("--rows", default="1,2,4,8")
    args = parser.parse_args()
    shapes = [int(v) for v in str(args.out_features).split(",")]
    row_counts = [int(v) for v in str(args.rows).split(",")]

    for n in shapes:
        k = args.k
        print(f"== n={n} k={k}  (weight bf16 {n*k*2/2**20:.0f} MiB, "
              f"narrow {n*k*0.5/2**20:.0f} MiB) ==", flush=True)
        weight = tp.randn(n, k, dtype=tp.bfloat16, device="cuda")
        start = time.time()
        packed, scales, global_scale = nvfp4.pack_weight(weight)
        print(f"   pack {time.time()-start:.1f}s", flush=True)

        narrow_bytes = n * k * 0.5 + n * (k // 16)
        wide_bytes = n * k * 2
        for rows in row_counts:
            x = tp.randn(rows, k, dtype=tp.bfloat16, device="cuda")
            out = nvfp4.gemv(x, packed, scales, global_scale)
            tp.cuda.synchronize()
            reference = tp.matmul(x, weight.t()).float().cpu().numpy()
            got = out.float().cpu().numpy()
            rel = np.linalg.norm(got - reference) / np.linalg.norm(reference)
            narrow_us = bench_tp(lambda: nvfp4.gemv(x, packed, scales, global_scale))
            wide_us = bench_tp(lambda: tp.matmul(x, weight.t()))
            print(f"   rows={rows}  narrow {narrow_us:7.2f} us "
                  f"({narrow_bytes/(narrow_us*1e-6)/1e9:5.0f} GB/s)   "
                  f"wide {wide_us:8.2f} us   {wide_us/narrow_us:4.1f}x   rel {rel:.3f}",
                  flush=True)
        del weight, packed, scales


if __name__ == "__main__":
    main()
