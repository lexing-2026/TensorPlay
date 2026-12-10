"""Eight-bit weight-only matmul on the RTX 4090: narrow batch versus wide.

Two questions: what does keeping the weight in E4M3 buy over a bf16 weight at a
decode batch, and where does the eight-bit tensor-core path take over as the
batch grows. Every row is timed against the wide bf16 product of the same shape,
so the ratio is what a caller actually experiences.
"""

import argparse
import statistics
import time

import numpy as np
import torch
import tensorplay as tp


def sync():
    torch.cuda.synchronize()
    tp.cuda.synchronize()


def measure(fn, reps=50):
    fn()
    sync()
    samples = []
    for _ in range(3):
        sync()
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        sync()
        samples.append((time.perf_counter() - start) / reps)
    return statistics.median(samples)


def to_tp(x):
    return tp.tensor(x.detach().float().cpu().numpy(), dtype=tp.bfloat16).cuda()


def bench_shape(k, n, rows_list):
    weight = torch.randn(k, n, dtype=torch.bfloat16, device="cuda") * 0.02
    pweight = to_tp(weight)
    fweight = pweight.to(tp.float8_e4m3fn)
    scale = tp.ones(1, dtype=tp.float32, device="cuda")
    exact = fweight.float().cpu().numpy()
    weight_bytes = k * n
    print(f"== k={k} n={n}  (bf16 weight {k * n * 2 / 2**20:.0f} MiB, "
          f"narrow {k * n / 2**20:.0f} MiB) ==", flush=True)
    for rows in rows_list:
        act = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
        pact = to_tp(act)
        fact = pact.to(tp.float8_e4m3fn)
        out = tp._scaled_mm(fact, fweight, scale, scale, out_dtype=tp.bfloat16)
        reference = fact.float().cpu().numpy() @ exact
        error = np.linalg.norm(out.float().cpu().numpy() - reference) / np.linalg.norm(reference)
        narrow = measure(lambda: tp._scaled_mm(fact, fweight, scale, scale,
                                               out_dtype=tp.bfloat16))
        wide = measure(lambda: pact @ pweight)
        moved = weight_bytes + rows * n * 2
        print(f"  rows={rows:<5d} narrow {narrow * 1e6:8.2f} us "
              f"({moved / narrow / 1e9:6.0f} GB/s)   wide {wide * 1e6:8.2f} us "
              f"({moved / wide / 1e9:6.0f} GB/s)   x{wide / narrow:5.2f}   "
              f"rel {error:.3f}", flush=True)
        del act, pact, fact
        torch.cuda.empty_cache()
    del weight, pweight, fweight
    torch.cuda.empty_cache()


def bench_prefill(k, n, rows_list):
    weight = torch.randn(k, n, dtype=torch.bfloat16, device="cuda") * 0.02
    pweight = to_tp(weight)
    fweight = pweight.to(tp.float8_e4m3fn)
    scale = tp.ones(1, dtype=tp.float32, device="cuda")
    print(f"== prefill k={k} n={n} ==", flush=True)
    for rows in rows_list:
        act = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
        pact = to_tp(act)
        fact = pact.to(tp.float8_e4m3fn)
        narrow = measure(lambda: tp._scaled_mm(fact, fweight, scale, scale,
                                               out_dtype=tp.bfloat16), reps=20)
        wide = measure(lambda: pact @ pweight, reps=20)
        flops = 2.0 * rows * n * k
        print(f"  rows={rows:<5d} narrow {narrow * 1e6:8.2f} us "
              f"({flops / narrow / 1e12:6.1f} TF/s)   wide {wide * 1e3:8.2f} us "
              f"({flops / wide / 1e12:6.1f} TF/s)   x{wide / narrow:5.2f}", flush=True)
        del act, pact, fact
        torch.cuda.empty_cache()
    del weight, pweight, fweight
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=0)
    parser.add_argument("--out-features", type=int, default=0)
    parser.add_argument("--rows", type=str, default="1,2,4,8")
    args = parser.parse_args()
    rows = [int(part) for part in args.rows.split(",")]
    shapes = [(4096, 4096), (4096, 16384), (11008, 4096)]
    if args.k and args.out_features:
        shapes = [(args.k, args.out_features)]
    for k, n in shapes:
        bench_shape(k, n, rows)
    bench_prefill(4096, 4096, [64, 128, 512, 1024, 4096])


if __name__ == "__main__":
    main()
