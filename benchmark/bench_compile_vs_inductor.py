"""Compiled-call benchmarks against the traced compiler on the same machine.

Each case is built twice -- once for this runtime and once for the reference
framework -- over the same weights, shared through dlpack, so both sides run the
same arithmetic on the same device.  A case feeds a pool of fresh tensors, which
is the loop a training step actually runs: the shapes repeat while the objects
do not.

Timing is interleaved: every round measures both sides back to back, and the
reported number is the median round.  A machine that is busy with something else
moves both sides together instead of biasing whichever ran first.

Usage:
  python3 benchmark/bench_compile_vs_inductor.py [--rounds N] [--burst N]
"""
import argparse
import statistics
import time

import torch

import tensorplay as tp

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def to_tp(tensor):
    return tp.from_dlpack(torch.utils.dlpack.to_dlpack(tensor))


def from_tp(tensor):
    return torch.utils.dlpack.from_dlpack(tp.to_dlpack(tensor))


def build(kind, device):
    """Both sides of one case: the shape and two closures over shared weights."""

    if kind == "pointwise":
        shape = (1024, 1024)

        def torch_fn(x):
            return (x * 2.0 + 1.0).relu().sin()

        def tp_fn(x):
            return (x * 2.0 + 1.0).relu().sin()

        return shape, torch_fn, tp_fn
    if kind == "matmul_block":
        shape = (512, 1024)
        w1 = torch.randn(1024, 512, device=device) * 0.02
        w2 = torch.randn(512, 1024, device=device) * 0.02
        t1, t2 = to_tp(w1), to_tp(w2)

        def torch_fn(x):
            return (x @ w1).relu() @ w2

        def tp_fn(x):
            return (x @ t1).relu() @ t2

        return shape, torch_fn, tp_fn
    if kind == "reduce":
        shape = (256, 256)

        def torch_fn(x):
            return (x * 2.0).relu().sum()

        def tp_fn(x):
            return (x * 2.0).relu().sum()

        return shape, torch_fn, tp_fn
    raise ValueError(f"unknown case {kind!r}")


def burst(fn, pool, calls, device):
    started = time.perf_counter()
    for index in range(calls):
        fn(pool[index % len(pool)])
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - started) / calls * 1e6


def run_case(kind, *, rounds, calls, pool_size, device):
    shape, torch_fn, tp_fn = build(kind, device)
    traced = torch.compile(torch_fn)
    compiled = tp.compile(tp_fn, strict_native=True)
    torch_pool = [torch.randn(*shape, device=device) for _ in range(pool_size)]
    tp_pool = [to_tp(tensor) for tensor in torch_pool]

    expected = traced(torch_pool[0])
    produced = from_tp(compiled(tp_pool[0]))
    error = float((expected.float() - produced.float()).abs().max())
    scale = float(expected.float().abs().max()) + 1e-12

    traced_us, tp_us = [], []
    tp_eager_us, torch_eager_us = [], []
    for _ in range(rounds):
        traced_us.append(burst(traced, torch_pool, calls, device))
        tp_us.append(burst(compiled, tp_pool, calls, device))
        tp_eager_us.append(burst(tp_fn, tp_pool, calls, device))
        torch_eager_us.append(burst(torch_fn, torch_pool, calls, device))

    traced_median = statistics.median(traced_us)
    tp_median = statistics.median(tp_us)
    print(
        f"{kind:14s} traced {traced_median:8.2f}us  compiled {tp_median:8.2f}us  "
        f"ratio {tp_median / traced_median:5.2f}  "
        f"(eager: {statistics.median(tp_eager_us):7.2f} / "
        f"{statistics.median(torch_eager_us):7.2f})  "
        f"relerr {error / scale:.1e}",
        flush=True,
    )
    return tp_median / traced_median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--calls", type=int, default=60, help="calls per round")
    parser.add_argument("--pool", type=int, default=16, help="fresh tensors per case")
    parser.add_argument(
        "--cases",
        default="pointwise,matmul_block,reduce",
        help="comma separated case names",
    )
    args = parser.parse_args()

    print(f"device {DEVICE}, {args.rounds} rounds x {args.calls} calls")
    ratios = [
        run_case(
            kind,
            rounds=args.rounds,
            calls=args.calls,
            pool_size=args.pool,
            device=DEVICE,
        )
        for kind in args.cases.split(",")
    ]
    print(f"mean ratio {statistics.mean(ratios):.2f} (lower is faster than traced)")


if __name__ == "__main__":
    main()
