"""RTX 4090 hot-path benchmark: LLM operators against the reference framework.

The table prints one row per case as soon as that case is done, so a slow case
never hides the ones behind it.  Repetition counts are derived from a single
timed call instead of being fixed, which keeps each row at roughly the same
wall-clock cost whether the op takes 3 microseconds or 3 milliseconds.

Usage:
  python3 benchmark/bench_4090_llm.py [--dtype bf16] [--only matmul,attn]
                                      [--budget 0.05]
"""

import argparse
import statistics
import time

import torch
import torch.nn.functional as tF

import tensorplay as tp
import tensorplay.nn.functional as pF

# AD102: 128 SMs, 512 tensor cores, 1008 GB/s at spec clocks.
PEAK_BF16 = 330.3
PEAK_HBM = 1008.0

DT = {
    "bf16": (torch.bfloat16, lambda: tp.bfloat16),
    "fp16": (torch.float16, lambda: tp.float16),
}


def sync():
    torch.cuda.synchronize()
    tp.cuda.synchronize()


def to_tp(x, dtype):
    """Hand a torch tensor to the native runtime through host memory."""
    return tp.tensor(x.detach().float().cpu().numpy(), dtype=dtype).cuda()


def measure(fn, budget=0.05, max_reps=200):
    """Median seconds per call, with the repetition count fitted to `budget`."""
    fn()
    sync()
    start = time.perf_counter()
    fn()
    sync()
    single = max(time.perf_counter() - start, 1e-6)
    reps = max(3, min(max_reps, int(budget / single)))
    rounds = 3 if single > 0.05 else 1
    samples = []
    for _ in range(rounds):
        sync()
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        sync()
        samples.append((time.perf_counter() - start) / reps)
    return statistics.median(samples), single


def compare(name, fn_tp, fn_torch, flops=0, nbytes=0, budget=0.05):
    torch_s, torch_cold = measure(fn_torch, budget)
    tp_s, tp_cold = measure(fn_tp, budget)
    if flops:
        a, b, unit = flops / tp_s / 1e12, flops / torch_s / 1e12, "TF/s"
    else:
        a, b, unit = nbytes / tp_s / 1e9, nbytes / torch_s / 1e9, "GB/s"
    cold = max(torch_cold, tp_cold)
    flag = f"  cold {cold * 1e3:.0f}ms" if cold > 0.02 else ""
    print(
        f"{name:34s} tp {tp_s * 1e3:8.3f}ms {a:7.1f}{unit}   "
        f"torch {torch_s * 1e3:8.3f}ms {b:7.1f}{unit}   x{torch_s / tp_s:5.2f}{flag}",
        flush=True,
    )


def bench_matmul(dtype, budget):
    td = DT[dtype][0]
    pd = DT[dtype][1]()
    shapes = [(1, 4096, 4096), (16, 4096, 4096), (512, 4096, 4096),
              (2048, 4096, 4096), (4096, 4096, 4096), (4096, 11008, 4096)]
    for m, n, k in shapes:
        a = torch.randn(m, k, dtype=td, device="cuda")
        b = torch.randn(k, n, dtype=td, device="cuda")
        pa, pb = to_tp(a, pd), to_tp(b, pd)
        compare(f"matmul {m}x{n}x{k}", lambda: pa @ pb, lambda: a @ b,
                2.0 * m * n * k, 0, budget)
        del a, b, pa, pb


def bench_attn(dtype, budget):
    td = DT[dtype][0]
    pd = DT[dtype][1]()
    for s in (512, 2048, 4096):
        q = torch.randn(1, 32, s, 128, dtype=td, device="cuda")
        k = torch.randn(1, 32, s, 128, dtype=td, device="cuda")
        v = torch.randn(1, 32, s, 128, dtype=td, device="cuda")
        pq, pk, pv = to_tp(q, pd), to_tp(k, pd), to_tp(v, pd)
        compare(
            f"sdpa prefill T={s} H=32 D=128",
            lambda: pF.scaled_dot_product_attention(pq, pk, pv, is_causal=True),
            lambda: tF.scaled_dot_product_attention(q, k, v, is_causal=True),
            4.0 * 32 * s * s * 128, 0, budget)
        del q, k, v, pq, pk, pv

    for tk in (1024, 4096):
        q = torch.randn(1, 32, 1, 128, dtype=td, device="cuda")
        k = torch.randn(1, 8, tk, 128, dtype=td, device="cuda")
        v = torch.randn(1, 8, tk, 128, dtype=td, device="cuda")
        pq, pk, pv = to_tp(q, pd), to_tp(k, pd), to_tp(v, pd)
        compare(
            f"sdpa decode GQA 32q/8kv Tk={tk}",
            lambda: pF.scaled_dot_product_attention(pq, pk, pv, enable_gqa=True),
            lambda: tF.scaled_dot_product_attention(q, k, v, enable_gqa=True),
            0, 2 * 8 * tk * 128 * q.element_size(), budget)
        del q, k, v, pq, pk, pv


def bench_norm(dtype, budget):
    td = DT[dtype][0]
    pd = DT[dtype][1]()
    for rows, hidden in ((8192, 4096), (8192, 11008)):
        x = torch.randn(rows, hidden, dtype=td, device="cuda")
        w = torch.randn(hidden, dtype=td, device="cuda")
        px, pw = to_tp(x, pd), to_tp(w, pd)
        compare(f"rms_norm {rows}x{hidden}",
                lambda: pF.rms_norm(px, (hidden,), pw),
                lambda: tF.rms_norm(x, (hidden,), w),
                0, rows * hidden * x.element_size() * 2, budget)
        del x, w, px, pw


def bench_elementwise(dtype, budget):
    td = DT[dtype][0]
    pd = DT[dtype][1]()
    rows, hidden = 8192, 4096
    g = torch.randn(rows, 2 * hidden, dtype=td, device="cuda")
    u = torch.randn(rows, hidden, dtype=td, device="cuda")
    pg, pu = to_tp(g, pd), to_tp(u, pd)

    def t_swiglu():
        a, b = g.split(hidden, dim=-1)
        return tF.silu(a) * b * u

    def p_swiglu():
        a, b = pg.split(hidden, dim=-1)
        return pF.silu(a) * b * pu

    compare(f"swiglu {rows}x{hidden}", p_swiglu, t_swiglu,
            0, rows * 3 * hidden * g.element_size() * 2, budget)

    # Both branches of a gated MLP arrive as two contiguous projections, so the
    # fused kernel is timed on that shape and against the two-kernel chain the
    # reference framework can offer for it.
    gate = torch.randn(rows, hidden, dtype=td, device="cuda")
    up = torch.randn(rows, hidden, dtype=td, device="cuda")
    pgate, pup = to_tp(gate, pd), to_tp(up, pd)

    compare(f"swiglu fused {rows}x{hidden}",
            lambda: tp.functional.fused_swiglu(pgate, pup),
            lambda: tF.silu(gate) * up,
            0, rows * 3 * hidden * gate.element_size(), budget)

    def _t_packed():
        gate_view, up_view = g.split(hidden, dim=-1)
        return tF.silu(gate_view) * up_view

    compare(f"silu_and_mul packed {rows}x{hidden}",
            lambda: tp.functional.silu_and_mul(pg),
            _t_packed,
            0, rows * 3 * hidden * gate.element_size(), budget)


FAMILIES = {
    "matmul": bench_matmul,
    "attn": bench_attn,
    "norm": bench_norm,
    "elem": bench_elementwise,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--only", default="", help="comma separated families")
    parser.add_argument("--budget", type=float, default=0.05,
                        help="target seconds of repeated work per case")
    args = parser.parse_args()

    print(f"device: {torch.cuda.get_device_name(0)}  dtype: {args.dtype}  "
          f"spec peak bf16 {PEAK_BF16} TF/s, HBM {PEAK_HBM} GB/s", flush=True)
    wanted = [f.strip() for f in args.only.split(",") if f.strip()] or list(FAMILIES)
    started = time.perf_counter()
    for family in wanted:
        print(f"\n[{family}]", flush=True)
        FAMILIES[family](args.dtype, args.budget)
    print(f"\ntotal {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
