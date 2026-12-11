"""A whole decoder layer on the RTX 4090: bf16 against eight-bit and four-bit
weights, stage by stage.

The operator tables answer "is this kernel ahead"; this one answers what a
serving loop actually sees, because a layer is a chain of norm, matmul, gated
activation and attention with different bottlenecks. Decode batches (1, 8, 16
rows) are memory bound and prefill batches (512, 2048 rows) are compute bound,
so both ends are measured.

  python3 benchmark/bench_4090_layer.py [--budget 1.0]
"""

import argparse
import statistics
import time

import torch
import torch.nn.functional as tF

import tensorplay as tp
import tensorplay.functional as pF

HIDDEN = 4096
HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
INTERMEDIATE = 11008
CACHE = 4096


def sync():
    torch.cuda.synchronize()
    tp.cuda.synchronize()


def measure(fn, reps=20):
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
    return min(samples)


def to_tp(x, dtype=tp.bfloat16):
    return tp.tensor(x.detach().float().cpu().numpy(), dtype=dtype).cuda()


class Torch(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        g = torch.Generator(device="cuda").manual_seed(0)
        mk = lambda a, b: (torch.randn(a, b, device="cuda", dtype=dtype, generator=g) * 0.02)
        self.norm_in = mk(1, HIDDEN).squeeze(0)
        self.norm_post = mk(1, HIDDEN).squeeze(0)
        self.wq = mk(HIDDEN, HEADS * HEAD_DIM)
        self.wk = mk(HIDDEN, KV_HEADS * HEAD_DIM)
        self.wv = mk(HIDDEN, KV_HEADS * HEAD_DIM)
        self.wo = mk(HEADS * HEAD_DIM, HIDDEN)
        self.wgu = mk(HIDDEN, 2 * INTERMEDIATE)
        self.wd = mk(INTERMEDIATE, HIDDEN)

    def forward(self, x, kc, vc, cos, sin):
        h = tF.rms_norm(x, (HIDDEN,), self.norm_in)
        q = h @ self.wq
        k = h @ self.wk
        v = h @ self.wv
        q = q.view(-1, HEADS, HEAD_DIM)
        k = k.view(-1, KV_HEADS, HEAD_DIM)
        v = v.view(-1, KV_HEADS, HEAD_DIM)
        q = _rope(q, cos, sin)
        k = _rope(k, cos, sin)
        tokens = q.shape[0]
        kc[:, :, -tokens:, :] = k.transpose(0, 1)
        vc[:, :, -tokens:, :] = v.transpose(0, 1)
        a = tF.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), kc, vc, enable_gqa=True)
        o = a.squeeze(0).transpose(0, 1).reshape(-1, HEADS * HEAD_DIM) @ self.wo
        h2 = tF.rms_norm(o, (HIDDEN,), self.norm_post)
        gu = h2 @ self.wgu
        gate, up = gu.chunk(2, dim=-1)
        return (tF.silu(gate) * up) @ self.wd


def _rope(x, cos, sin):
    pair = x.unflatten(-1, (-1, 2))
    even, odd = pair[..., 0], pair[..., 1]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin),
                       dim=-1).flatten(-2)


class Play(torch.nn.Module):
    def __init__(self, dtype, weight_kind="bf16"):
        super().__init__()
        g = torch.Generator(device="cuda").manual_seed(0)
        mk = lambda a, b: (torch.randn(a, b, device="cuda", dtype=dtype, generator=g) * 0.02)
        self.weight_kind = weight_kind
        self.norm_in = to_tp(mk(1, HIDDEN).squeeze(0))
        self.norm_post = to_tp(mk(1, HIDDEN).squeeze(0))
        for name, a, b in (("wq", HIDDEN, HEADS * HEAD_DIM),
                           ("wk", HIDDEN, KV_HEADS * HEAD_DIM),
                           ("wv", HIDDEN, KV_HEADS * HEAD_DIM),
                           ("wo", HEADS * HEAD_DIM, HIDDEN),
                           ("wgu", HIDDEN, 2 * INTERMEDIATE),
                           ("wd", INTERMEDIATE, HIDDEN)):
            w = mk(a, b)
            if weight_kind == "fp8":
                setattr(self, name, to_tp(w, tp.float8_e4m3fn))
            elif weight_kind == "fp8c":
                # Output features first, so the operand reaches the matrix pipe
                # in the order it accepts; a row-major weight has to be
                # transposed whole before every call.
                setattr(self, name, to_tp(w.t().contiguous(), tp.float8_e4m3fn))
            elif weight_kind == "nvfp4":
                import tensorplay.nvfp4 as nvfp4
                setattr(self, name, nvfp4.pack_weight(w.t().contiguous()))
            elif weight_kind == "fp8":
                setattr(self, name, to_tp(w, tp.float8_e4m3fn))
            else:
                setattr(self, name, to_tp(w))
        self.one = to_tp(torch.ones(1, device="cuda"), tp.float32)

    def linear(self, x, name):
        w = getattr(self, name)
        if self.weight_kind == "fp8c":
            narrow = x.to(tp.float8_e4m3fn)
            return tp.functional._scaled_mm(narrow, w.t(), self.one, self.one,
                                            out_dtype=tp.bfloat16)
        if self.weight_kind == "fp8":
            # Dynamic per-tensor activation quantisation in front of the product:
            # scale one keeps this a measurement of the pipeline, and the range
            # of these activations stays inside E4M3.
            narrow = x.to(tp.float8_e4m3fn)
            return tp.functional._scaled_mm(narrow, w, self.one, self.one,
                                            out_dtype=tp.bfloat16)
        if self.weight_kind == "nvfp4":
            import tensorplay.nvfp4 as nvfp4
            packed, scales, global_scale = w
            return nvfp4.gemv(x, packed, scales, global_scale)
        return x @ w

    def forward(self, x, kc, vc, cos, sin):
        h = pF.rms_norm(x, (HIDDEN,), self.norm_in)
        q = self.linear(h, "wq").view(-1, HEADS, HEAD_DIM)
        k = self.linear(h, "wk").view(-1, KV_HEADS, HEAD_DIM)
        v = self.linear(h, "wv").view(-1, KV_HEADS, HEAD_DIM)
        q = pF.rotary_embedding(q, cos, sin)
        k = pF.rotary_embedding(k, cos, sin)
        tokens = q.shape[0]
        kc[:, :, -tokens:, :] = k.transpose(0, 1)
        vc[:, :, -tokens:, :] = v.transpose(0, 1)
        a = pF.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), kc, vc, enable_gqa=True)
        o = self.linear(a.squeeze(0).transpose(0, 1).reshape(-1, HEADS * HEAD_DIM), "wo")
        h2 = pF.rms_norm(o, (HIDDEN,), self.norm_post)
        gu = self.linear(h2, "wgu")
        act = pF.silu_and_mul(gu)
        return self.linear(act, "wd")


def run(rows, budget, dtype):
    torch_rows = min(rows, 16)
    x = torch.randn(rows, HIDDEN, device="cuda", dtype=dtype) * 0.5
    kc = torch.randn(1, KV_HEADS, CACHE, HEAD_DIM, device="cuda", dtype=dtype) * 0.2
    vc = torch.randn(1, KV_HEADS, CACHE, HEAD_DIM, device="cuda", dtype=dtype) * 0.2
    cos = torch.rand(HEAD_DIM // 2, device="cuda", dtype=dtype) * 6
    sin = torch.rand(HEAD_DIM // 2, device="cuda", dtype=dtype) * 6

    ref = Torch(dtype)
    tmodel = ref
    pk = to_tp(kc)
    pv = to_tp(vc)
    pcos = to_tp(cos)
    psin = to_tp(sin)
    px = to_tp(x)

    torch_fn = lambda: tmodel(x, kc, vc, cos, sin)
    lines = []
    lines.append(("bf16 whole layer (torch)", measure(torch_fn, 10), None))

    bf16 = Play(dtype)
    lines.append(("bf16 whole layer (ours)",
                  measure(lambda: bf16(px, pk, pv, pcos, psin), 10), None))
    del bf16

    for kind in ("fp8", "fp8c", "nvfp4"):
        label = {"fp8": "fp8 weight layer (ours)",
                 "fp8c": "fp8 col-major weight layer (ours)",
                 "nvfp4": "nvfp4 weight layer (ours)"}[kind]
        try:
            model = Play(dtype, kind)
            server = measure(lambda: model(px, pk, pv, pcos, psin), 10)
            lines.append((label, server, None))
            del model
        except Exception as exc:  # pragma: no cover - shape guards
            lines.append((f"{kind} weight layer (ours)", None, str(exc)[:80]))
        torch.cuda.empty_cache()

    print(f"== rows={rows} ==", flush=True)
    base = lines[0][1]
    for name, value, err in lines:
        if value is None:
            print(f"  {name:34s} -- {err}", flush=True)
            continue
        print(f"  {name:34s} {value * 1e3:7.3f} ms   x {base / value:5.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, default=1.0)
    args = parser.parse_args()
    print(f"hidden={HIDDEN} heads={HEADS}/{KV_HEADS} d={HEAD_DIM} "
          f"intermediate={INTERMEDIATE} cache={CACHE}", flush=True)
    for rows in (1, 8, 16):
        run(rows, args.budget, torch.bfloat16)
    for rows in (512, 2048):
        run(rows, args.budget, torch.bfloat16)


if __name__ == "__main__":
    main()
