"""Grouped-query attention through the public scaled-dot-product entry point.

The contract is that a key head serves a contiguous run of query heads.  The
fused entry takes the key head count as its own parameter and indexes the key
head from the query head, so the call reaches the kernel without the caller
repeating the key and value up to the query head count.  These check that the
grouped call answers exactly what the explicitly repeated operands answer, on
the decode shape (one query row against a long context) and on a prefill shape
where the causality bound is what decides the visible keys.
"""

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F

pytestmark = pytest.mark.skipif(not tp.cuda.is_available(), reason="needs CUDA")


def _expanded(query, key, value):
    """The grouped operands written out, as a caller would build them."""
    groups = query.size(1) // key.size(1)
    return (key.repeat_interleave(groups, dim=1), value.repeat_interleave(groups, dim=1))


def _relative_error(got, want):
    scale = want.float().abs().max().item() + 1e-6
    return (got.float() - want.float()).abs().max().item() / scale


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize(
    "query_heads,key_heads,query_len,key_len,causal",
    [
        (32, 8, 1, 512, False),   # decode: one query row, long context
        (32, 8, 1, 2048, False),
        (32, 8, 64, 64, True),    # prefill with the causal bound
        (8, 2, 16, 512, False),   # cross attention
    ],
)
def test_grouped_call_matches_the_repeated_operands(
        dtype, query_heads, key_heads, query_len, key_len, causal):
    generator = tp.Generator()
    generator.manual_seed(7)
    shape_q = [1, query_heads, query_len, 64]
    shape_kv = [1, key_heads, key_len, 64]
    q = tp.randn(shape_q, generator=generator, device="cuda", dtype=dtype)
    k = tp.randn(shape_kv, generator=generator, device="cuda", dtype=dtype)
    v = tp.randn(shape_kv, generator=generator, device="cuda", dtype=dtype)

    got = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
    repeated_k, repeated_v = _expanded(q, k, v)
    want = F.scaled_dot_product_attention(q, repeated_k, repeated_v, is_causal=causal)

    # Both routes run the same fused kernel over the same numbers, so the only
    # difference is the reduction order of a wider accumulation.
    tolerance = 3e-2 if dtype == tp.bfloat16 else 5e-3
    assert _relative_error(got, want) <= tolerance


def test_grouped_gradients_reach_the_key_and_value_once_per_query_head():
    """A repeated key head collects the sum over the query heads it serves."""
    generator = tp.Generator()
    generator.manual_seed(11)
    dtype = tp.bfloat16
    q = tp.randn([1, 8, 4, 32], generator=generator, device="cuda", dtype=dtype)
    k = tp.randn([1, 2, 16, 32], generator=generator, device="cuda", dtype=dtype)
    v = tp.randn([1, 2, 16, 32], generator=generator, device="cuda", dtype=dtype)

    grouped = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    out = F.scaled_dot_product_attention(
        grouped[0], grouped[1], grouped[2], is_causal=True, enable_gqa=True)
    seed = tp.randn(out.shape, generator=generator, device="cuda", dtype=dtype)
    out.backward(seed)

    repeated = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    repeated_k, repeated_v = _expanded(q, k, v)
    repeated[1] = repeated_k.requires_grad_(True)
    repeated[2] = repeated_v.requires_grad_(True)
    want = F.scaled_dot_product_attention(
        repeated[0], repeated[1], repeated[2], is_causal=True)
    want.backward(seed)

    assert grouped[0].grad.shape == q.shape
    assert grouped[1].grad.shape == k.shape
    assert grouped[2].grad.shape == v.shape

    def collapsed(grad, query_heads, key_heads):
        # The repeated key head sums the runs of query heads that serve it.
        shape = list(grad.shape)
        shape[1] = key_heads
        shape.insert(2, query_heads // key_heads)
        return grad.reshape(shape).sum(2)

    for name, got, expect in (
            ("query", grouped[0].grad, repeated[0].grad),
            ("key", grouped[1].grad, collapsed(repeated_k.grad, q.size(1), k.size(1))),
            ("value", grouped[2].grad, collapsed(repeated_v.grad, q.size(1), k.size(1)))):
        tolerance = 3e-2
        assert _relative_error(got, expect) <= tolerance, name