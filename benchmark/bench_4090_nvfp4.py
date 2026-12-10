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
    args = parser.parse_args()
    shapes = [int(v) for v in str(args.out_features).split(",")]

    for n in shapes:
        k = args.k
        print(f"== n={n} k={k}  (weight bf16 {n*k*2/2**20:.0f} MiB, "
              f"narrow {n*k*0.5/2**20:.0f} MiB) ==", flush=True)
        weight = tp.randn(n, k, dtype=tp.bfloat16, device="cuda")
        start = time.time()
        packed, scales, global_scale = nvfp4.pack_weight(weight)
        print(f"   pack {time.time()-start:.1f}s", flush=True)

        rows = 1
        x = tp.randn(rows, k, dtype=tp.bfloat16, device="cuda")
        out = nvfp4.gemv(x, packed, scales, global_scale)
        tp.cuda.synchronize()
        reference = tp.matmul(x, weight.t()).float().cpu().numpy()[0]
        got = out.float().cpu().numpy()[0]
        rel = np.linalg.norm(got - reference) / np.linalg.norm(reference)
        print(f"   rows=1 relative error vs wide product: {rel:.4f}", flush=True)

        wide_bytes = n * k * 2
        narrow_bytes = n * k * 0.5 + n * (k // 16)
        fp8_w = weight.to(tp.float8_e4m3fn)
        one = tp.ones(1, dtype=tp.float32, device="cuda")
        cases = [
            ("narrow 4-bit gemv", narrow_bytes,
             lambda: nvfp4.gemv(x, packed, scales, global_scale)),
            ("wide bf16 matmul", wide_bytes,
             lambda: tp.matmul(x, weight.t())),
            ("eight-bit mm", n * k, 
             lambda: tp._scaled_mm(x.to(tp.float8_e4m3fn), fp8_w.t(), one, one,
                                   None, None, tp.bfloat16, False)),
        ]
        for name, weight_bytes, fn in cases:
            us = bench_tp(fn)
            print(f"   {name:20s} {us:8.2f} us   {weight_bytes/(us*1e-6)/1e9:7.1f} GB/s",
                  flush=True)
        del weight, packed, scales, fp8_w


if __name__ == "__main__":
    main()
