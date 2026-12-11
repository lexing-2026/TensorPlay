"""Sweep the operator library against the reference framework on one card.

Every case prints as it finishes, and the summary sorts them worst-first, which
is the order worth optimizing in.  Bandwidth is derived from the bytes the
operation has to move (read its inputs, write its output); anything far below
the copy roof is either compute bound or losing time to its own kernel shape.

Usage:
  python3 benchmark/bench_4090_sweep.py [--only family,...] [--budget 0.02]
"""

import argparse
import statistics
import sys
import time

import torch
import torch.nn.functional as tF

import tensorplay as tp
import tensorplay.nn.functional as pF

COPY_ROOF = 915.0

DT = {
    "bf16": (torch.bfloat16, lambda: tp.bfloat16),
    "fp16": (torch.float16, lambda: tp.float16),
    "fp32": (torch.float32, lambda: tp.float32),
}

RESULTS = []


def sync():
    torch.cuda.synchronize()
    tp.cuda.synchronize()


def to_tp(x, dtype):
    return tp.tensor(x.detach().float().cpu().numpy(), dtype=dtype).cuda()


def measure(fn, budget=0.02, max_reps=200):
    fn()
    sync()
    start = time.perf_counter()
    fn()
    sync()
    single = max(time.perf_counter() - start, 1e-6)
    reps = max(3, min(max_reps, int(budget / single)))
    rounds = 3 if single > 0.03 else 1
    samples = []
    for _ in range(rounds):
        sync()
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        sync()
        samples.append((time.perf_counter() - start) / reps)
    return statistics.median(samples)


def case(family, name, fn_tp, fn_torch, nbytes=0, flops=0, budget=0.02):
    try:
        torch_s = measure(fn_torch, budget)
        tp_s = measure(fn_tp, budget)
    except Exception as exc:  # noqa: BLE001 - a missing op is data, not a crash
        print(f"{name:44s} SKIP {type(exc).__name__}: {exc}"[:160], flush=True)
        return
    ratio = torch_s / tp_s
    rate = flops / tp_s / 1e12 if flops else nbytes / tp_s / 1e9
    unit = "TF/s" if flops else "GB/s"
    RESULTS.append((ratio, family, name, tp_s, torch_s, rate, unit))
    print(f"{name:44s} tp {tp_s * 1e3:8.3f}ms {rate:7.1f}{unit}   "
          f"torch {torch_s * 1e3:8.3f}ms   x{ratio:5.2f}", flush=True)


def bw(elements, itemsize, reads=1, writes=1):
    return elements * itemsize * (reads + writes)


def family_elementwise(dtype, budget):
    td, pd = DT[dtype][0], DT[dtype][1]()
    rows, hidden = 8192, 4096
    es = torch.tensor([], dtype=td).element_size()
    x = torch.randn(rows, hidden, dtype=td, device="cuda")
    y = torch.randn(rows, hidden, dtype=td, device="cuda")
    px, py = to_tp(x, pd), to_tp(y, pd)
    n = rows * hidden

    case("elem", f"add {rows}x{hidden}", lambda: px + py, lambda: x + y,
         bw(n, es), budget=budget)
    case("elem", f"mul {rows}x{hidden}", lambda: px * py, lambda: x * y,
         bw(n, es), budget=budget)
    case("elem", f"add scalar {rows}x{hidden}", lambda: px + 1.5,
         lambda: x + 1.5, bw(n, es), budget=budget)
    case("elem", f"remainder scalar {rows}x{hidden}", lambda: tp.remainder(px, 3.0),
         lambda: torch.remainder(x, 3.0), bw(n, es), budget=budget)
    case("elem", f"atan2 {rows}x{hidden}", lambda: tp.atan2(px, py),
         lambda: torch.atan2(x, y), bw(n, es, 2), budget=budget)

    for name, f_tp, f_t in (
        ("relu", tp.relu, torch.relu),
        ("gelu tanh", lambda t: pF.gelu(t, approximate="tanh"),
         lambda t: tF.gelu(t, approximate="tanh")),
        ("silu", tp.nn.functional.silu, torch.nn.functional.silu),
        ("sigmoid", tp.sigmoid, torch.sigmoid),
        ("tanh", tp.tanh, torch.tanh),
        ("exp", tp.exp, torch.exp),
        ("rsqrt", tp.rsqrt, torch.rsqrt),
        ("reciprocal", tp.reciprocal, torch.reciprocal),
        ("neg", tp.neg, torch.neg),
        ("abs", tp.abs, torch.abs),
        ("sqrt", tp.sqrt, torch.sqrt),
    ):
        case("elem", f"{name} {rows}x{hidden}", lambda f=f_tp: f(px),
             lambda f=f_t: f(x), bw(n, es), budget=budget)

    case("elem", f"clamp {rows}x{hidden}", lambda: tp.clamp(px, -1.0, 1.0),
         lambda: torch.clamp(x, -1.0, 1.0), bw(n, es), budget=budget)
    mask = torch.rand(rows, hidden, device="cuda") < 0.5
    pmask = to_tp(mask.float(), tp.bool)
    case("elem", f"masked_fill {rows}x{hidden}",
         lambda: px.masked_fill(pmask, 0.0), lambda: x.masked_fill(mask, 0.0),
         bw(n, es, 2), budget=budget)
    case("elem", f"where {rows}x{hidden}", lambda: tp.where(pmask, px, py),
         lambda: torch.where(mask, x, y), bw(n, es, 2), budget=budget)
    case("elem", f"addcmul {rows}x{hidden}", lambda: px.addcmul(py, py, value=2.0),
         lambda: x.addcmul(y, y, value=2.0), bw(n, es, 3), budget=budget)
    del x, y, px, py, mask, pmask
    torch.cuda.empty_cache()


def family_reduce(dtype, budget):
    td, pd = DT[dtype][0], DT[dtype][1]()
    rows, hidden = 8192, 4096
    es = torch.tensor([], dtype=td).element_size()
    x = torch.randn(rows, hidden, dtype=td, device="cuda")
    px = to_tp(x, pd)
    n = rows * hidden

    case("reduce", f"sum all {rows}x{hidden}", lambda: px.sum(),
         lambda: x.sum(), bw(n, es), budget=budget)
    case("reduce", f"sum dim=-1 {rows}x{hidden}", lambda: px.sum(-1),
         lambda: x.sum(-1), bw(n, es), budget=budget)
    case("reduce", f"amax dim=-1 {rows}x{hidden}", lambda: px.amax(-1),
         lambda: x.amax(-1), bw(n, es), budget=budget)
    case("reduce", f"argmax dim=-1 {rows}x{hidden}", lambda: px.argmax(-1),
         lambda: x.argmax(-1), bw(n, es), budget=budget)
    case("reduce", f"softmax dim=-1 {rows}x{hidden}",
         lambda: pF.softmax(px, dim=-1), lambda: tF.softmax(x, dim=-1),
         bw(n, es, 1, 1), budget=budget)
    case("reduce", f"log_softmax dim=-1 {rows}x{hidden}",
         lambda: pF.log_softmax(px, dim=-1), lambda: tF.log_softmax(x, dim=-1),
         bw(n, es), budget=budget)
    case("reduce", f"cumsum dim=-1 {rows}x{hidden}",
         lambda: tp.cumsum(px, -1), lambda: torch.cumsum(x, -1),
         bw(n, es), budget=budget)
    case("reduce", f"var dim=-1 {rows}x{hidden}", lambda: px.var(-1),
         lambda: x.var(-1), bw(n, es), budget=budget)
    del x, px
    torch.cuda.empty_cache()

    small = torch.randn(2048, 32000, dtype=td, device="cuda")
    psmall = to_tp(small, pd)
    case("reduce", "softmax vocab 2048x32000",
         lambda: pF.softmax(psmall, dim=-1),
         lambda: tF.softmax(small, dim=-1), bw(2048 * 32000, es), budget=budget)
    del small, psmall
    torch.cuda.empty_cache()


def family_norm(dtype, budget):
    td, pd = DT[dtype][0], DT[dtype][1]()
    es = torch.tensor([], dtype=td).element_size()
    for rows, hidden in ((8192, 4096), (8192, 11008), (1, 4096)):
        x = torch.randn(rows, hidden, dtype=td, device="cuda")
        w = torch.randn(hidden, dtype=td, device="cuda")
        b = torch.randn(hidden, dtype=td, device="cuda")
        px, pw, pb = to_tp(x, pd), to_tp(w, pd), to_tp(b, pd)
        n = rows * hidden
        case("norm", f"layer_norm {rows}x{hidden}",
             lambda: pF.layer_norm(px, (hidden,), pw, pb),
             lambda: tF.layer_norm(x, (hidden,), w, b), bw(n, es, 3, 1),
             budget=budget)
        del x, w, b, px, pw, pb
        torch.cuda.empty_cache()

    x = torch.randn(2048, 256, 56, 56, dtype=td, device="cuda")
    g = torch.randn(256, dtype=td, device="cuda")
    bb = torch.randn(256, dtype=td, device="cuda")
    px, pg, pb = to_tp(x, pd), to_tp(g, pd), to_tp(bb, pd)
    case("norm", "batch_norm 2048x256x56x56",
         lambda: pF.batch_norm(px, None, None, pg, pb, True, 0.1, 1e-5),
         lambda: tF.batch_norm(x, None, None, g, bb, True, 0.1, 1e-5),
         bw(x.numel(), es, 2, 1), budget=budget)
    case("norm", "group_norm 2048x256x56x56",
         lambda: pF.group_norm(px, 32, pg, pb),
         lambda: tF.group_norm(x, 32, g, bb), bw(x.numel(), es), budget=budget)
    del x, g, bb, px, pg, pb
    torch.cuda.empty_cache()


def family_conv(dtype, budget):
    td, pd = DT[dtype][0], DT[dtype][1]()
    es = torch.tensor([], dtype=td).element_size()
    x = torch.randn(64, 256, 56, 56, dtype=td, device="cuda")
    w = torch.randn(256, 256, 3, 3, dtype=td, device="cuda")
    px, pw = to_tp(x, pd), to_tp(w, pd)
    flops = 2 * 64 * 256 * 256 * 56 * 56 * 9
    case("conv", "conv2d 3x3 64x256x56x56", lambda: pF.conv2d(px, pw, None, 1, 1),
         lambda: tF.conv2d(x, w, None, 1, 1), flops=flops, budget=budget)
    del x, w, px, pw
    torch.cuda.empty_cache()

    x = torch.randn(64, 512, 28, 28, dtype=td, device="cuda")
    w = torch.randn(512, 512, 1, 1, dtype=td, device="cuda")
    px, pw = to_tp(x, pd), to_tp(w, pd)
    case("conv", "conv2d 1x1 64x512x28x28", lambda: pF.conv2d(px, pw, None, 1, 1),
         lambda: tF.conv2d(x, w, None, 1, 1), flops=2 * 64 * 512 * 512 * 28 * 28,
         budget=budget)
    del x, w, px, pw
    torch.cuda.empty_cache()

    x = torch.randn(16, 128, 56, 56, dtype=td, device="cuda")
    px = to_tp(x, pd)
    case("conv", "max_pool2d 16x128x56x56",
         lambda: pF.max_pool2d(px, 2, 2), lambda: tF.max_pool2d(x, 2, 2),
         bw(x.numel(), es, 1, 1), budget=budget)
    case("conv", "adaptive_avg_pool2d 16x128x56x56",
         lambda: pF.adaptive_avg_pool2d(px, (1, 1)),
         lambda: tF.adaptive_avg_pool2d(x, (1, 1)), bw(x.numel(), es, 1, 1),
         budget=budget)
    del x, px
    torch.cuda.empty_cache()


def family_index(dtype, budget):
    td, pd = DT[dtype][0], DT[dtype][1]()
    es = torch.tensor([], dtype=td).element_size()
    rows, hidden = 8192, 4096
    vocab = 32000
    table = torch.randn(vocab, hidden, dtype=td, device="cuda")
    idx = torch.randint(0, vocab, (rows,), device="cuda")
    ptable, pidx = to_tp(table, pd), to_tp(idx, tp.int64)
    case("index", "embedding 8192x4096 vocab 32000",
         lambda: pF.embedding(pidx, ptable),
         lambda: tF.embedding(idx, table),
         bw(rows * hidden, es), budget=budget)
    del table, ptable
    torch.cuda.empty_cache()

    x = torch.randn(rows, hidden, dtype=td, device="cuda")
    px = to_tp(x, pd)
    idx2 = torch.randint(0, hidden, (rows * 4,), device="cuda")
    pidx2 = to_tp(idx2, tp.int64)
    case("index", "index_select 32768 from 4096",
         lambda: px.index_select(1, pidx2),
         lambda: torch.index_select(x, 1, idx2), bw(rows * 4 * es * 2),
         budget=budget)
    case("index", "gather dim=-1 8192x4096",
         lambda: px.gather(-1, pidx2.reshape(rows, 4)),
         lambda: x.gather(-1, idx2.reshape(rows, 4)), bw(rows * 4 * es * 2),
         budget=budget)
    del x, px
    torch.cuda.empty_cache()


def family_move(dtype, budget):
    td, pd = DT[dtype][0], DT[dtype][1]()
    es = torch.tensor([], dtype=td).element_size()
    rows, hidden = 8192, 4096
    x = torch.randn(rows, hidden, dtype=td, device="cuda")
    px = to_tp(x, pd)
    n = rows * hidden
    case("move", f"clone {rows}x{hidden}", lambda: px.clone(), lambda: x.clone(),
         bw(n, es), budget=budget)
    y = torch.randn(rows, hidden, dtype=td, device="cuda")
    py = to_tp(y, pd)
    case("move", f"copy_ {rows}x{hidden}", lambda: py.copy_(px),
         lambda: y.copy_(x), bw(n, es), budget=budget)
    case("move", f"transpose+contiguous {rows}x{hidden}",
         lambda: px.t().contiguous(), lambda: x.t().contiguous(),
         bw(n, es), budget=budget)
    case("move", f"cat 2x {rows}x{hidden}", lambda: tp.cat([px, py], 0),
         lambda: torch.cat([x, y], 0), bw(n, es, 2, 2), budget=budget)
    case("move", f"pad {rows}x{hidden}", lambda: pF.pad(px, (0, 0, 1, 1)),
         lambda: tF.pad(x, (0, 0, 1, 1)), bw(n, es), budget=budget)
    del x, y, px, py
    torch.cuda.empty_cache()


def family_loss(dtype, budget):
    td, pd = DT[dtype][0], DT[dtype][1]()
    rows, classes = 8192, 32000
    x = torch.randn(rows, classes, dtype=td, device="cuda")
    t = torch.randint(0, classes, (rows,), device="cuda")
    px, pt = to_tp(x, pd), to_tp(t, tp.int64)
    case("loss", "cross_entropy 8192x32000",
         lambda: pF.cross_entropy(px, pt), lambda: tF.cross_entropy(x, t),
         bw(rows * classes, torch.tensor([], dtype=td).element_size()),
         budget=budget)
    case("loss", "nll_loss 8192x32000", lambda: pF.nll_loss(px, pt),
         lambda: tF.nll_loss(x, t),
         bw(rows * classes, torch.tensor([], dtype=td).element_size()),
         budget=budget)
    del x, t, px, pt
    torch.cuda.empty_cache()

    a = torch.randn(4096, 4096, dtype=td, device="cuda")
    b = torch.randn(4096, 4096, dtype=td, device="cuda")
    pa, pb = to_tp(a, pd), to_tp(b, pd)
    es = torch.tensor([], dtype=td).element_size()
    case("loss", "mse_loss 4096x4096", lambda: pF.mse_loss(pa, pb),
         lambda: tF.mse_loss(a, b), bw(a.numel(), es, 2, 0), budget=budget)
    del a, b, pa, pb
    torch.cuda.empty_cache()


def family_sort(dtype, budget):
    td, pd = DT[dtype][0], DT[dtype][1]()
    es = torch.tensor([], dtype=td).element_size()
    rows, hidden = 8192, 4096
    n = rows * hidden
    x = torch.randn(rows, hidden, dtype=td, device="cuda")
    px = to_tp(x, pd)
    keys = n * (es + 8)
    case("sort", f"sort dim=-1 {rows}x{hidden}",
         lambda: tp.sort(px, -1)[0], lambda: torch.sort(x, -1)[0],
         bw(n, es, 1, 1) + keys, budget=budget)
    case("sort", f"sort desc {rows}x{hidden}",
         lambda: tp.sort(px, -1, descending=True)[0],
         lambda: torch.sort(x, -1, descending=True)[0],
         bw(n, es, 1, 1) + keys, budget=budget)
    case("sort", f"argsort {rows}x{hidden}",
         lambda: tp.argsort(px, -1), lambda: torch.argsort(x, -1),
         bw(n, es) + keys, budget=budget)
    case("sort", f"topk k=64 {rows}x{hidden}",
         lambda: tp.topk(px, 64, -1)[0], lambda: torch.topk(x, 64, -1)[0],
         bw(n, es) + rows * 64 * (es + 8), budget=budget)
    case("sort", f"kthvalue k=64 {rows}x{hidden}",
         lambda: tp.kthvalue(px, 64, -1)[0],
         lambda: torch.kthvalue(x, 64, -1)[0], bw(n, es, 1, 0), budget=budget)
    case("sort", f"median dim=-1 {rows}x{hidden}",
         lambda: tp.median(px, -1)[0], lambda: torch.median(x, -1)[0],
         bw(n, es, 1, 0), budget=budget)
    del x, px
    torch.cuda.empty_cache()

    # A small vocabulary is what a unique call is actually used for; a plane of
    # random floats makes every element distinct and turns the call into a sort.
    vocab = torch.randint(0, 4096, (2_000_000,), device="cuda").to(td)
    pvocab = to_tp(vocab, pd)
    case("sort", "unique 2M values, 4096 distinct",
         lambda: tp.unique(pvocab), lambda: torch.unique(vocab),
         bw(2_000_000, es), budget=budget)
    del vocab, pvocab
    torch.cuda.empty_cache()

    small = torch.randint(0, 100000, (1 << 20,), device="cuda")
    psmall = to_tp(small.float(), tp.int64)
    sample = torch.sort(small)[0]
    psample = to_tp(sample.float(), tp.int64)
    case("sort", "searchsorted 1M into 1M",
         lambda: tp.searchsorted(psample, psmall), lambda: torch.searchsorted(sample, small),
         bw(1 << 20, 8, 2, 0), budget=budget)
    del small, psmall, sample, psample
    torch.cuda.empty_cache()

    bins = torch.randint(0, 1024, (1 << 20,), device="cuda")
    pbins = to_tp(bins.float(), tp.int64)
    case("sort", "bincount 1M, 1024 bins", lambda: tp.bincount(pbins),
         lambda: torch.bincount(bins), bw(1 << 20, 8), budget=budget)
    del bins, pbins
    torch.cuda.empty_cache()


def family_mask(dtype, budget):
    td, pd = DT[dtype][0], DT[dtype][1]()
    es = torch.tensor([], dtype=td).element_size()
    rows, hidden = 8192, 4096
    n = rows * hidden
    x = torch.randn(rows, hidden, dtype=td, device="cuda")
    px = to_tp(x, pd)
    mask = torch.rand(rows, hidden, device="cuda") < 0.5
    pmask = to_tp(mask.float(), tp.bool)
    case("mask", f"masked_select 50% {rows}x{hidden}",
         lambda: px.masked_select(pmask), lambda: x.masked_select(mask),
         bw(n, es, 1, 0) + n, budget=budget)
    case("mask", f"where mask {rows}x{hidden}",
         lambda: tp.where(pmask, px, px), lambda: torch.where(mask, x, x),
         bw(n, es, 2, 1) + n, budget=budget)
    case("mask", f"masked_fill {rows}x{hidden}",
         lambda: px.masked_fill(pmask, 0.0), lambda: x.masked_fill(mask, 0.0),
         bw(n, es, 1, 1) + n, budget=budget)
    del mask, pmask
    torch.cuda.empty_cache()

    touches = rows // 4
    idx = torch.randint(0, rows, (touches,), device="cuda")
    pidx = to_tp(idx.float(), tp.int64)
    src = torch.randn(touches, hidden, dtype=td, device="cuda")
    psrc = to_tp(src, pd)
    case("mask", f"index_copy {touches} rows",
         lambda: px.index_copy(0, pidx, psrc),
         lambda: x.index_copy(0, idx, src), bw(n, es, 1, 1), budget=budget)
    case("mask", f"index_add {touches} rows",
         lambda: px.index_add(0, pidx, psrc), lambda: x.index_add(0, idx, src),
         bw(n, es, 1, 1), budget=budget)
    del idx, pidx, src, psrc
    torch.cuda.empty_cache()

    case("mask", f"roll {rows}x{hidden}", lambda: tp.roll(px, 7, -1),
         lambda: torch.roll(x, 7, -1), bw(n, es, 1, 1), budget=budget)
    case("mask", f"flip {rows}x{hidden}", lambda: tp.flip(px, [-1]),
         lambda: torch.flip(x, [-1]), bw(n, es, 1, 1), budget=budget)
    case("mask", f"repeat_interleave 2 {rows}x{hidden}",
         lambda: tp.repeat_interleave(px, 2, 0),
         lambda: torch.repeat_interleave(x, 2, 0), bw(n, es, 1, 2),
         budget=budget)
    case("mask", f"nonzero {rows}x{hidden}",
         lambda: tp.nonzero(px > 0), lambda: torch.nonzero(x > 0),
         bw(n, es) , budget=budget)
    del x, px
    torch.cuda.empty_cache()


def family_pool2(dtype, budget):
    td, pd = DT[dtype][0], DT[dtype][1]()
    es = torch.tensor([], dtype=td).element_size()
    x = torch.randn(16, 128, 56, 56, dtype=td, device="cuda")
    px = to_tp(x, pd)
    case("pool2", "avg_pool2d 3x3 s2 16x128x56x56",
         lambda: pF.avg_pool2d(px, 3, 2), lambda: tF.avg_pool2d(x, 3, 2),
         bw(x.numel(), es, 1, 0), budget=budget)
    case("pool2", "adaptive_max_pool2d 16x128x56x56 -> 7x7",
         lambda: pF.adaptive_max_pool2d(px, (7, 7)),
         lambda: tF.adaptive_max_pool2d(x, (7, 7)),
         bw(x.numel(), es, 1, 0), budget=budget)
    case("pool2", "adaptive_avg_pool2d 16x128x56x56 -> 7x7",
         lambda: pF.adaptive_avg_pool2d(px, (7, 7)),
         lambda: tF.adaptive_avg_pool2d(x, (7, 7)),
         bw(x.numel(), es, 1, 0), budget=budget)
    case("pool2", "max_pool2d 3x3 s2 16x128x56x56",
         lambda: pF.max_pool2d(px, 3, 2), lambda: tF.max_pool2d(x, 3, 2),
         bw(x.numel(), es, 1, 0), budget=budget)
    del x, px
    torch.cuda.empty_cache()

    x = torch.randn(16, 128, 56, 56, dtype=td, device="cuda")
    px = to_tp(x, pd)
    xf = x.float()
    pxf = to_tp(xf, tp.float32)
    case("pool2", "interpolate bilinear 56->112",
         lambda: pF.interpolate(pxf, size=(112, 112), mode="bilinear"),
         lambda: tF.interpolate(xf, size=(112, 112), mode="bilinear"),
         bw(x.numel(), 4, 1, 4), budget=budget)
    case("pool2", "interpolate nearest 56->112",
         lambda: pF.interpolate(px, size=(112, 112), mode="nearest"),
         lambda: tF.interpolate(x, size=(112, 112), mode="nearest"),
         bw(x.numel(), es, 1, 4), budget=budget)
    del x, px
    torch.cuda.empty_cache()


def family_reduce2(dtype, budget):
    td, pd = DT[dtype][0], DT[dtype][1]()
    es = torch.tensor([], dtype=td).element_size()
    rows, hidden = 8192, 4096
    n = rows * hidden
    x = torch.randn(rows, hidden, dtype=td, device="cuda")
    px = to_tp(x, pd)
    case("red2", f"logsumexp dim=-1 {rows}x{hidden}",
         lambda: tp.logsumexp(px, -1), lambda: torch.logsumexp(x, -1),
         bw(n, es, 1, 0), budget=budget)
    case("red2", f"std dim=-1 {rows}x{hidden}", lambda: px.std(-1),
         lambda: x.std(-1), bw(n, es, 1, 0), budget=budget)
    case("red2", f"norm all {rows}x{hidden}", lambda: tp.norm(px),
         lambda: torch.norm(x), bw(n, es, 1, 0), budget=budget)
    case("red2", f"prod dim=-1 {rows}x{hidden}", lambda: px.prod(-1),
         lambda: x.prod(-1), bw(n, es, 1, 0), budget=budget)
    case("red2", f"cumprod dim=-1 {rows}x{hidden}", lambda: tp.cumprod(px, -1),
         lambda: torch.cumprod(x, -1), bw(n, es, 1, 1), budget=budget)
    xf = x.float()
    pxf = to_tp(xf, tp.float32)
    case("red2", f"quantile q=0.5 {rows}x{hidden}",
         lambda: tp.quantile(pxf.flatten()[: 1 << 20], 0.5),
         lambda: torch.quantile(xf.flatten()[: 1 << 20], 0.5),
         bw(1 << 20, 4, 1, 0), budget=budget)
    del x, px
    torch.cuda.empty_cache()


def family_bmm(dtype, budget):
    td, pd = DT[dtype][0], DT[dtype][1]()
    for b, m, n, k in ((8, 1, 4096, 4096), (32, 128, 128, 128),
                       (16, 512, 512, 512), (4, 1024, 1024, 1024)):
        a = torch.randn(b, m, k, dtype=td, device="cuda")
        w = torch.randn(b, k, n, dtype=td, device="cuda")
        pa, pw = to_tp(a, pd), to_tp(w, pd)
        case("bmm", f"bmm {b}x{m}x{n}x{k}", lambda: pa @ pw, lambda: a @ w,
             flops=2 * b * m * n * k, budget=budget)
        del a, w, pa, pw
        torch.cuda.empty_cache()


FAMILIES = {
    "elem": family_elementwise,
    "reduce": family_reduce,
    "norm": family_norm,
    "conv": family_conv,
    "index": family_index,
    "move": family_move,
    "loss": family_loss,
    "sort": family_sort,
    "mask": family_mask,
    "pool2": family_pool2,
    "red2": family_reduce2,
    "bmm": family_bmm,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", default="bf16", choices=list(DT))
    parser.add_argument("--only", default="")
    parser.add_argument("--budget", type=float, default=0.02)
    args = parser.parse_args()
    wanted = [f.strip() for f in args.only.split(",") if f.strip()] or list(FAMILIES)
    print(f"device: {torch.cuda.get_device_name(0)}  dtype: {args.dtype}  "
          f"copy roof {COPY_ROOF} GB/s", flush=True)
    started = time.perf_counter()
    for family in wanted:
        print(f"\n[{family}]", flush=True)
        try:
            FAMILIES[family](args.dtype, args.budget)
        except Exception as exc:  # noqa: BLE001
            print(f"  family failed: {type(exc).__name__}: {exc}", flush=True)
    print(f"\n=== worst first ({len(RESULTS)} cases) ===")
    for ratio, family, name, tp_s, torch_s, rate, unit in sorted(RESULTS):
        print(f"x{ratio:5.2f}  {family:7s} {name:44s} tp {tp_s * 1e3:7.3f}ms "
              f"torch {torch_s * 1e3:7.3f}ms {rate:7.1f}{unit}")
    print(f"\ntotal {time.perf_counter() - started:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
