"""Decode attention over an E4M3 key/value cache on the 4090: accuracy and speed.

A decode step reads the whole cache once and does two products per byte, so the
call is bound by cache bytes.  The table therefore reports achieved bytes per
second next to the microseconds, and compares against the same attention over a
half-precision cache -- the arrangement the narrow cache replaces -- at the same
byte count of narrow cache, which shows the ceiling a pure read reaches.

Every timed call is preceded by a write large enough to evict the cache from L2,
because at the lengths that fit in cache the reading of the cache is not the
thing being measured.  Each figure is the smallest of the rounds, not the mean.
Both columns carry the same per-call overhead of the binding, so the ratio is
what a layer sees and the byte rates are what the kernels reach.
"""

import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/tensorplay")

import tensorplay as tp

WIDTH = 128
GROUP = 4
FLUSH_BYTES = 300 * 1024 * 1024


def _upload(array, dtype):
    return tp.tensor(np.ascontiguousarray(array), dtype=dtype).cuda()


def _narrow(wide):
    """One E4M3 scale for the whole sequence of a head, as the kernel reads it."""
    peak = np.max(np.abs(wide), axis=(-1, -2), keepdims=True)
    scale = np.maximum(peak / 448.0, np.finfo(np.float32).tiny)
    return (wide / scale).astype(np.float32), scale.reshape(wide.shape[:2])


def make_case(seq, batch=1, cache_heads=8, seed=0):
    heads = cache_heads * GROUP
    rng = np.random.default_rng(seed)
    query = rng.standard_normal((batch, heads, 1, WIDTH)).astype(np.float32)
    key = rng.standard_normal((batch, cache_heads, seq, WIDTH)).astype(np.float32)
    value = rng.standard_normal((batch, cache_heads, seq, WIDTH)).astype(np.float32)
    key_bytes, k_scale = _narrow(key)
    value_bytes, v_scale = _narrow(value)
    operands = {
        "query": _upload(query, tp.bfloat16),
        "key": _upload(key_bytes, tp.float8_e4m3fn),
        "value": _upload(value_bytes, tp.float8_e4m3fn),
        "k_scale": _upload(k_scale, tp.float32),
        "v_scale": _upload(v_scale, tp.float32),
    }
    # Both sides start from the bytes the cache actually holds.
    wide = {
        "query": torch.from_numpy(query).cuda().to(torch.bfloat16),
        "key": (torch.from_numpy(operands["key"].float().cpu().numpy()).cuda()
                * torch.from_numpy(k_scale).cuda()[..., None, None]).to(torch.bfloat16),
        "value": (torch.from_numpy(operands["value"].float().cpu().numpy()).cuda()
                  * torch.from_numpy(v_scale).cuda()[..., None, None]).to(torch.bfloat16),
    }
    return operands, wide


def narrow_call(operands):
    scale = float(1.0 / np.sqrt(WIDTH))
    return lambda: tp._C._fp8_kv_attention(
        operands["query"], operands["key"], operands["value"],
        operands["k_scale"], operands["v_scale"], scale)


def wide_call(wide):
    scale = 1.0 / np.sqrt(WIDTH)
    return lambda: torch.nn.functional.scaled_dot_product_attention(
        wide["query"], wide["key"], wide["value"], scale=scale, enable_gqa=True)


def time_us(fn, flush, rounds=15, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(rounds):
        flush()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end))
    return best * 1e3


def accuracy(operands, wide):
    got = torch.from_numpy(narrow_call(operands)()[0].float().cpu().numpy())
    want = wide_call(wide)().float().cpu()
    return (got - want).abs().max().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", type=int, nargs="+",
                        default=[1024, 4096, 8192, 16384, 32768])
    parser.add_argument("--rounds", type=int, default=15)
    args = parser.parse_args()

    flush_buffer = torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device="cuda")
    flush = lambda: flush_buffer.zero_()

    print(f"{'seq':>7} {'narrow us':>10} {'GB/s':>7} {'wide us':>8} {'GB/s':>7} "
          f"{'ratio':>6} {'err':>8}")
    for seq in args.seq:
        operands, wide = make_case(seq)
        err = accuracy(operands, wide)
        narrow_bytes = 2 * 8 * seq * WIDTH
        us = time_us(narrow_call(operands), flush, args.rounds)
        wide_us = time_us(wide_call(wide), flush, args.rounds)
        print(f"{seq:>7} {us:>10.1f} {narrow_bytes / us / 1e3:>7.0f} "
              f"{wide_us:>8.1f} {2 * narrow_bytes / wide_us / 1e3:>7.0f} "
              f"{wide_us / us:>6.2f} {err:>8.4f}")


if __name__ == "__main__":
    main()
