"""RTX 4090 weight-only quantized matmul: native kernels against the reference.

Both runtimes take the same packed weights, the same per-group scale/zero table
and the same activations, so the table isolates kernel quality from packing
quality.  Small M is the decode regime (bandwidth bound); large M is prefill
(compute bound).

Usage:
  python3 benchmark/bench_4090_quant.py [--dtype bf16] [--reps 20]
"""

import argparse
import statistics

import torch

import tensorplay as tp


def _tf(name):
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[name]


def _pf(name):
    return {"bf16": tp.bfloat16, "fp16": tp.float16}[name]


def _time(fn, reps):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    tp.cuda.synchronize()
    samples = []
    for _ in range(reps):
        torch.cuda.synchronize()
        tp.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        tp.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples) * 1e-3


def _pack_pair(w_int32, inner):
    torch_packed = torch.ops.aten._convert_weight_to_int4pack(w_int32, inner)
    tp_packed = tp._convert_weight_to_int4pack(tp.tensor(w_int32.cpu().numpy()), inner)
    return torch_packed, tp_packed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--group", type=int, default=128)
    args = parser.parse_args()

    group = args.group
    inner = 8
    td, pd = _tf(args.dtype), _pf(args.dtype)
    print(f"device: {torch.cuda.get_device_name(0)} dtype: {args.dtype} group: {group}")
    print(f"{'shape':28s} {'tp ms':>9s} {'torch ms':>9s} {'tp GB/s':>9s} {'speedup':>8s}")
    print("-" * 68)

    for n, k in ((4096, 4096), (11008, 4096), (4096, 11008)):
        codes = torch.randint(-8, 8, (n, k), dtype=torch.int32, device="cuda")
        scale = torch.rand(k // group, n, dtype=torch.float32, device="cuda") * 0.01 + 0.001
        zero = torch.randint(-8, 8, (k // group, n), dtype=torch.float32, device="cuda")
        sz = torch.stack([scale, zero], dim=-1).to(td).contiguous()
        sz_tp = tp.tensor(sz.cpu().numpy(), dtype=pd)

        torch_packed, tp_packed = _pack_pair(codes, inner)

        for m in (1, 8, 64, 512, 4096):
            x = torch.randn(m, k, dtype=td, device="cuda")
            px = tp.tensor(x.detach().float().cpu().numpy(), dtype=pd)

            torch_s = _time(
                lambda: torch._weight_int4pack_mm(x, torch_packed, group, sz), args.reps
            )
            tp_s = _time(
                lambda: tp._weight_int4pack_mm(px, tp_packed, group, sz_tp), args.reps
            )
            # The kernel must stream the packed weight at least once.
            nbytes = n * k / 2.0
            bw = nbytes / tp_s / 1e9 if tp_s else 0.0
            speedup = torch_s / tp_s if tp_s else 0.0
            print(
                f"int4 m={m:<5d} n={n:<6d} k={k:<6d} {tp_s * 1e3:9.3f} "
                f"{torch_s * 1e3:9.3f} {bw:9.0f} {speedup:7.2f}x"
            )


if __name__ == "__main__":
    main()
