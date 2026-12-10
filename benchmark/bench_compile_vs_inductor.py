"""Compiled-call benchmarks against the traced compiler on the same machine.

Each case is built twice -- once for this runtime and once for the reference
framework -- over the same weights, shared through dlpack, so both sides run the
same arithmetic on the same device.  A case feeds a pool of fresh tensors, which
is the loop a training step actually runs: the shapes repeat while the objects
do not.

Timing charges each side a burst of calls with one synchronisation at its end,
so a call carries the GPU work it queued.  The two sides alternate which runs
first between rounds, so a machine that is busy with something else, or a cache
that a first run warms, cannot favour one of them; the reported number is the
median round.

Usage:
  python3 benchmark/bench_compile_vs_inductor.py [--rounds N] [--calls N]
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
    """Both sides of one case: the shape, two closures and their fixed arguments."""

    if kind == "pointwise":
        shape = (1024, 1024)

        def torch_fn(x):
            return (x * 2.0 + 1.0).relu().sin()

        def tp_fn(x):
            return (x * 2.0 + 1.0).relu().sin()

        return shape, torch_fn, tp_fn, (), ()
    if kind == "matmul_block":
        shape = (512, 1024)
        w1 = torch.randn(1024, 512, device=device) * 0.02
        w2 = torch.randn(512, 1024, device=device) * 0.02
        t1, t2 = to_tp(w1), to_tp(w2)

        def torch_fn(x):
            return (x @ w1).relu() @ w2

        def tp_fn(x):
            return (x @ t1).relu() @ t2

        return shape, torch_fn, tp_fn, (), ()
    if kind == "reduce":
        shape = (256, 256)

        def torch_fn(x):
            return (x * 2.0).relu().sum()

        def tp_fn(x):
            return (x * 2.0).relu().sum()

        return shape, torch_fn, tp_fn, (), ()
    if kind == "train_mlp":
        # Two layers whose weights are the same objects on both sides, so the
        # call every round makes is a forward against a fresh batch followed by
        # the backward that consumes it.
        shape = (256, 512)
        w1 = torch.randn(512, 64, device=device) * 0.02
        w2 = torch.randn(64, 512, device=device) * 0.02
        w1.requires_grad_(True)
        w2.requires_grad_(True)
        t1, t2 = to_tp(w1), to_tp(w2)
        t1.requires_grad_(True)
        t2.requires_grad_(True)

        def torch_fn(x, a, b):
            return ((x @ a).relu() @ b).pow(2).mean()

        def tp_fn(x, a, b):
            return ((x @ a).relu() @ b).pow(2).mean()

        return shape, torch_fn, tp_fn, (w1, w2), (t1, t2)
    raise ValueError(f"unknown case {kind!r}")


def step(fn, argument, fixed, backward):
    """One call, plus the backward the caller would run on its result."""

    loss = fn(argument, *fixed)
    if backward:
        loss.backward()
        # The step the caller would take: gradients are read and dropped, so
        # every call accumulates into a fresh buffer.
        for parameter in fixed:
            if parameter.requires_grad:
                parameter.grad = None


def feeder(fn, pool, fixed, backward):
    """A callable that runs the case on the next fresh argument each time."""

    counter = [0]

    def run():
        index = counter[0] % len(pool)
        counter[0] += 1
        step(fn, pool[index], fixed, backward)

    return run


def burst(run, calls, device):
    """Run the case ``calls`` times and divide; one sync covers the whole burst.

    Dividing a burst charges each call the GPU work it queued, which is what a
    training loop's throughput is made of.  Charging single calls separately
    would leave the queue's drain out of the count.
    """

    started = time.perf_counter()
    for _ in range(calls):
        run()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - started) / calls * 1e6


def round_of(steps, calls, device, reverse):
    """One round: every side runs a burst, in the given or reversed order.

    Whichever side runs second in a round inherits a warmer machine, so the
    order alternates between rounds and each side sees both positions.
    """

    order = list(steps)
    if reverse:
        order.reverse()
    return {name: burst(run, calls, device) for name, run in order}


def run_case(kind, *, rounds, calls, pool_size, device):
    shape, torch_fn, tp_fn, torch_fixed, tp_fixed = build(kind, device)
    backward = kind.startswith("train_")
    traced = torch.compile(torch_fn)
    compiled = tp.compile(tp_fn, strict_native=True)
    torch_pool = [torch.randn(*shape, device=device) for _ in range(pool_size)]
    tp_pool = [to_tp(tensor) for tensor in torch_pool]

    expected = traced(torch_pool[0], *torch_fixed)
    produced = from_tp(compiled(tp_pool[0], *tp_fixed))
    error = float((expected.detach().float() - produced.detach().float()).abs().max())
    scale = float(expected.detach().float().abs().max()) + 1e-12

    compiled_steps = [
        ("traced", feeder(traced, torch_pool, torch_fixed, backward)),
        ("compiled", feeder(compiled, tp_pool, tp_fixed, backward)),
    ]
    eager_steps = [
        ("compiled-eager", feeder(tp_fn, tp_pool, tp_fixed, backward)),
        ("traced-eager", feeder(torch_fn, torch_pool, torch_fixed, backward)),
    ]

    samples = {"traced": [], "compiled": [], "compiled-eager": [], "traced-eager": []}
    for round_index in range(rounds):
        for name, measured in round_of(
            compiled_steps, calls, device, round_index % 2 == 1
        ).items():
            samples[name].append(measured)
        for name, measured in round_of(
            eager_steps, calls, device, round_index % 2 == 1
        ).items():
            samples[name].append(measured)

    medians = {name: statistics.median(values) for name, values in samples.items()}
    # A machine shared with other work slows one round at a time, and which
    # side lands in the slow round is luck; the median of the per-round ratios
    # answers how the two sides compare in the round they both ran, while the
    # ratio of medians answers it for the rounds each side saw.  Both are
    # reported so a drifting machine cannot hide behind a single number.
    per_round = [
        compiled / traced
        for compiled, traced in zip(samples["compiled"], samples["traced"])
    ]
    print(
        f"{kind:14s} traced {medians['traced']:8.2f}us  "
        f"compiled {medians['compiled']:8.2f}us  "
        f"ratio {medians['compiled'] / medians['traced']:5.2f}  "
        f"paired {statistics.median(per_round):5.2f}  "
        f"(eager: {medians['compiled-eager']:7.2f} / "
        f"{medians['traced-eager']:7.2f})  "
        f"relerr {error / scale:.1e}",
        flush=True,
    )
    return medians["compiled"] / medians["traced"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--calls", type=int, default=60, help="calls per round")
    parser.add_argument("--pool", type=int, default=16, help="fresh tensors per case")
    parser.add_argument(
        "--cases",
        default="pointwise,matmul_block,reduce,train_mlp",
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
