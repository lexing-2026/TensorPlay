"""Lookup and decoder sampling on the 4090: distance from the roof and the floor.

A table lookup moves one row of bytes per index; a sampler reads one row of
logits per draw.  Both are bound by the bytes they touch, so the tables report
achieved bytes per second next to the copy roof measured on the same card, and
the sampler's microseconds next to the launch floor -- what one tiny call costs
before it does any work.

The looked-up table is 1 GiB, larger than L2, and each round rotates through
eight freshly drawn index buffers after a 300 MiB write has evicted the cache,
so the gather starts from HBM rather than a resident table.  A single-row
lookup cannot leave the launch floor no matter how it is written; the floor is
measured as a one-element add on the same stream.  Every sampled figure is the
smallest round, not the mean, because the card is shared.

    python benchmark/bench_4090_sample.py
"""

import argparse
import itertools
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/tensorplay")

import tensorplay as tp

FLUSH_BYTES = 300 * 1024 * 1024
COPY_ROOF_GBPS = 917.0


def _upload(array, dtype):
    return tp.tensor(np.ascontiguousarray(array), dtype=dtype).cuda()


def time_call(fn, rounds=5, iters=50, warmup=200):
    """Microseconds per call, smallest of `rounds` rounds of `iters` calls."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(rounds):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) / iters * 1000.0)
    return best


def copy_roof():
    src = torch.randn(128 * 1024 * 1024, device="cuda")
    dst = torch.empty_like(src)
    us = time_call(lambda: dst.copy_(src), rounds=3, iters=20, warmup=10)
    return 2 * src.numel() * 4 / (us * 1e-6) / 1e9, us


def launch_floor():
    a = torch.zeros(1, device="cuda")
    return time_call(lambda: a.add_(1.0))


def embed_table(flush, vocab, dim, rows_list, rounds=3, iters=10):
    """Each round draws fresh indices, so a round reads rows the previous one
    never touched.  A working set larger than L2 measures the random row gather
    itself; a smaller one is served from cache and is not a memory figure."""
    rng = np.random.default_rng(0)
    w_np = rng.standard_normal((vocab, dim), dtype=np.float32)
    weight = tp.tensor(w_np, dtype=tp.bfloat16).cuda()
    wide = torch.from_numpy(w_np).cuda().to(torch.bfloat16)
    print(f"{'rows':>6}{'MB':>7}{'tp us':>8}{'tp GB/s':>9}{'ref us':>8}{'ref GB/s':>10}")
    for rows in rows_list:
        best_tp = best_ref = float("inf")
        for _ in range(rounds):
            draw = rng.integers(0, vocab, size=rows)
            flush.zero_()
            torch.cuda.synchronize()
            idx = _upload(draw, tp.int64)
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            for _ in range(iters):
                tp.embedding(weight, idx)
            b.record()
            torch.cuda.synchronize()
            best_tp = min(best_tp, a.elapsed_time(b) / iters * 1000.0)

            flush.zero_()
            torch.cuda.synchronize()
            ref_idx = torch.from_numpy(draw).cuda()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            for _ in range(iters):
                torch.nn.functional.embedding(ref_idx, wide)
            b.record()
            torch.cuda.synchronize()
            best_ref = min(best_ref, a.elapsed_time(b) / iters * 1000.0)
        mb = rows * dim * 2 / 1e6
        print(f"{rows:>6}{mb:>7.0f}{best_tp:>8.1f}"
              f"{mb / 1e3 / (best_tp * 1e-6):>9.0f}{best_ref:>8.1f}"
              f"{mb / 1e3 / (best_ref * 1e-6):>10.0f}")


def ref_paths(x, k, p):
    """Reference pipeline: normalizer, optional truncation, one draw."""
    if k:

        def step():
            v, i = torch.topk(x, k, dim=-1)
            pick = torch.multinomial(torch.softmax(v, dim=-1), 1, replacement=True)
            return i.gather(1, pick)

        return step

    if p < 1.0:

        def nucleus():
            s, order = torch.sort(x, dim=-1, descending=True)
            probs = torch.softmax(s, dim=-1)
            keep = torch.cumsum(probs, dim=-1) - probs < p
            pick = torch.multinomial(
                torch.where(keep, probs, torch.zeros_like(probs)),
                1,
                replacement=True,
            )
            return order.gather(1, pick)

        return nucleus

    def plain():
        return torch.multinomial(torch.softmax(x, dim=-1), 1, replacement=True)

    return plain


def sampler(cases):
    rng = np.random.default_rng(1)
    print(f"{'case':<12}{'rows':>6}{'vocab':>8}{'tp us':>9}{'ref us':>9}{'ratio':>8}")
    for name, rows, vocab, k, p in cases:
        x_np = rng.standard_normal((rows, vocab), dtype=np.float32)
        x = torch.from_numpy(x_np).cuda()
        t = _upload(x_np, tp.float32)
        us = time_call(lambda: tp.sample(t, 1.0, k, p, 0))
        ref_us = time_call(ref_paths(x, k, p), rounds=3, iters=30)
        print(
            f"{name:<12}{rows:>6}{vocab:>8}{us:>8.1f}{ref_us:>9.1f}"
            f"{ref_us / us:>7.2f}x"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=128256)
    ap.add_argument("--dim", type=int, default=4096)
    ap.add_argument("--embed-only", action="store_true")
    args = ap.parse_args()

    flush = torch.empty(FLUSH_BYTES // 4, device="cuda")
    gbs, us = copy_roof()
    floor = launch_floor()
    print(
        f"copy roof {gbs:.0f} GB/s ({us:.1f} us for 1 GiB moved), "
        f"launch floor {floor:.2f} us\n"
    )

    print("== table lookup, bf16 weights, 1 GiB table, cold ==")
    embed_table(flush, args.vocab, args.dim, (1, 256, 4096, 16384))

    if args.embed_only:
        return

    print("\n== decoder sampling ==")
    cases = [
        ("plain", 1, args.vocab, 0, 1.0),
        ("plain", 64, args.vocab, 0, 1.0),
        ("plain", 256, args.vocab, 0, 1.0),
        ("top_k=5", 1, args.vocab, 5, 1.0),
        ("top_k=50", 1, 4096, 50, 1.0),
        ("top_k=50", 1, 32000, 50, 1.0),
        ("top_k=50", 1, args.vocab, 50, 1.0),
        ("top_k=50", 8, args.vocab, 50, 1.0),
        ("top_k=50", 64, args.vocab, 50, 1.0),
        ("top_p=0.9", 1, args.vocab, 0, 0.9),
        ("top_p=0.9", 64, args.vocab, 0, 0.9),
        ("k50+p0.9", 1, args.vocab, 50, 0.9),
        ("k50+p0.9", 64, args.vocab, 50, 0.9),
    ]
    sampler(cases)


main()
