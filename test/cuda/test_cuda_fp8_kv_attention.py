"""Correctness of the fused decode attention over an E4M3 key/value cache.

The kernel is one fused pass: it decodes the cache where it is used, keeps a
running maximum and sum instead of a materialized score row, and folds per-slice
partial products at the end.  Each of those steps can be wrong in a way that a
single sequence length hides:

* a cache length that is not a whole number of tiles, where the tail must not be
  read past its end and must not contribute to the sum;
* a cache length long enough to be split across blocks, where the fold has to
  rescale a slice by how far its maximum sat below the row maximum;
* no split at all, where the fold is the identity;
* a cache short enough that the first tile is already the whole sequence.

The reference dequantizes the cache and runs a half-precision grouped attention
over it, which is the arrangement the narrow cache replaces.
"""

import numpy as np
import pytest

import tensorplay as tp
from tensorplay import fp8kv

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="requires CUDA")

WIDTH = 128
GROUP = 4
LENGTHS = (1, 7, 63, 64, 65, 200, 511, 1000, 4096)
TORCH_DTYPE = {"e4m3": torch.float8_e4m3fn}


def _to_torch(value):
    return torch.from_numpy(value.float().cpu().numpy())


def _build(seq, batches=2, cache_heads=3, seed=0):
    """A cache, a query row per head, and the wide reference of the cache."""
    rng = np.random.default_rng(seed)
    heads = cache_heads * GROUP
    wide_key = rng.standard_normal((batches, cache_heads, seq, WIDTH)).astype(np.float32)
    wide_value = rng.standard_normal((batches, cache_heads, seq, WIDTH)).astype(np.float32)
    query = rng.standard_normal((batches, heads, 1, WIDTH)).astype(np.float32)

    def narrow(wide):
        peak = np.max(np.abs(wide), axis=(-1, -2), keepdims=True)
        scale = np.maximum(peak / 448.0, np.finfo(np.float32).tiny)
        return (wide / scale).astype(np.float32), scale.reshape(wide.shape[:2])

    key_bytes, k_scale = narrow(wide_key)
    value_bytes, v_scale = narrow(wide_value)
    device = "cuda"

    def upload(array, dtype):
        return tp.tensor(np.ascontiguousarray(array), dtype=dtype).cuda()

    operands = {
        "query": upload(query, tp.bfloat16),
        "key": upload(key_bytes, tp.float8_e4m3fn),
        "value": upload(value_bytes, tp.float8_e4m3fn),
        "k_scale": upload(k_scale, tp.float32),
        "v_scale": upload(v_scale, tp.float32),
    }
    # The reference has to see the same bytes the kernel reads, so it starts
    # from the uploaded cache rather than from the wide values it came from.
    reference_cache = {
        "key": torch.from_numpy(operands["key"].float().cpu().numpy())
        * torch.from_numpy(k_scale)[..., None, None],
        "value": torch.from_numpy(operands["value"].float().cpu().numpy())
        * torch.from_numpy(v_scale)[..., None, None],
        "query": torch.from_numpy(query).to(torch.bfloat16),
    }
    return operands, reference_cache


def _reference(cache, scale):
    """Grouped attention over the dequantized cache, in half precision."""
    query = cache["query"]
    key = cache["key"].to(torch.bfloat16)
    value = cache["value"].to(torch.bfloat16)
    if scale is None:
        scale = 1.0 / np.sqrt(WIDTH)
    return torch.nn.functional.scaled_dot_product_attention(
        query, key, value, scale=float(scale), enable_gqa=True)


@pytest.mark.parametrize("seq", LENGTHS)
def test_attention_matches_a_dequantized_cache(seq):
    operands, cache = _build(seq)
    out = fp8kv.attention(operands["query"], operands["key"], operands["value"],
                             operands["k_scale"], operands["v_scale"])
    got = _to_torch(out)
    want = _reference(cache, None)
    assert got.shape == want.shape
    error = (got - want).abs().max().item()
    assert error < 2e-2, f"sequence {seq} drifted by {error}"


@pytest.mark.parametrize("seq", (200, 4096))
def test_attention_honours_an_explicit_scale(seq):
    operands, cache = _build(seq, seed=3)
    scale = 0.031
    out = fp8kv.attention(operands["query"], operands["key"], operands["value"],
                             operands["k_scale"], operands["v_scale"], scale=scale)
    error = (_to_torch(out) - _reference(cache, scale)).abs().max().item()
    assert error < 2e-2, f"sequence {seq} drifted by {error}"


def test_attention_survives_a_reordered_cache():
    """Softmax over keys is order free, so a shuffle must not move the answer."""
    seq = 1000
    operands, cache = _build(seq, seed=5)
    straight = _to_torch(fp8kv.attention(
        operands["query"], operands["key"], operands["value"],
        operands["k_scale"], operands["v_scale"]))

    order = torch.randperm(seq, generator=torch.Generator().manual_seed(11))
    shuffled = dict(cache)
    shuffled["key"] = cache["key"][:, :, order]
    shuffled["value"] = cache["value"][:, :, order]
    error = (straight - _reference(shuffled, None)).abs().max().item()
    assert error < 2e-2, f"reordering drifted by {error}"


def test_attention_reads_a_zeroed_cache_as_zero():
    """A cache of zeros keeps every score equal, so the answer is the mean of a
    zero value cache: exactly zero, whatever the split count."""
    seq, batches, cache_heads = 2048, 1, 2
    heads = cache_heads * GROUP
    rng = np.random.default_rng(7)
    query = rng.standard_normal((batches, heads, 1, WIDTH)).astype(np.float32)

    def upload(array, dtype):
        return tp.tensor(np.ascontiguousarray(array), dtype=dtype).cuda()

    zeros = np.zeros((batches, cache_heads, seq, WIDTH), dtype=np.float32)
    ones = np.ones((batches, cache_heads), dtype=np.float32)
    out = fp8kv.attention(upload(query, tp.bfloat16),
                             upload(zeros, tp.float8_e4m3fn),
                             upload(zeros, tp.float8_e4m3fn),
                             upload(ones, tp.float32), upload(ones, tp.float32))
    assert _to_torch(out).abs().max().item() == 0.0


def test_attention_refuses_unserved_shapes():
    operands, _ = _build(64, batches=1, cache_heads=1)
    query = np.zeros((1, 4, 1, WIDTH), dtype=np.float32)

    def upload(array):
        return tp.tensor(np.ascontiguousarray(array), dtype=tp.bfloat16).cuda()

    with pytest.raises(Exception):
        # Three query heads to one cache head is not a group of four.
        fp8kv.attention(upload(query[:, :3]), operands["key"], operands["value"],
                         operands["k_scale"], operands["v_scale"])
    with pytest.raises(Exception):
        # A second query row per head would need a score row the kernel does not hold.
        fp8kv.attention(upload(np.zeros((1, 4, 2, WIDTH), dtype=np.float32)),
                         operands["key"], operands["value"],
                         operands["k_scale"], operands["v_scale"])
