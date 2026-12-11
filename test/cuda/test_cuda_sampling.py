"""CUDA sampler: temperature, top-k and top-p selection.

The sampler's cumsum is exercised both directly, through the multinomial draw
that shares it, and through the end-to-end decode entry point.  The cases that
matter are odd top-k values (the selection scratch space is 64-bit), vocab
sizes above one block, a temperature low enough to collapse the distribution
to the argmax, and rows whose probabilities are all zero or all negative.
"""

import numpy as np
import pytest

import tensorplay as tp

pytestmark = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")


def _logits(array):
    return tp.tensor(np.ascontiguousarray(array), dtype=tp.float32).to(tp.device("cuda"))


def _cpu_ints(t):
    return np.asarray(t.to(tp.device("cpu")).tolist(), dtype=np.int64)


def _draw(logits, temperature=1.0, top_k=0, top_p=1.0, impl=0):
    return _cpu_ints(tp.sample(logits, temperature, top_k, top_p, impl))


def _peaked(rng, rows, vocab):
    x = rng.randn(rows, vocab).astype(np.float32)
    peaks = rng.randint(0, vocab, size=rows)
    x[np.arange(rows), peaks] += 20.0
    return x, peaks


@pytest.mark.parametrize("vocab", [32000, 128256])
@pytest.mark.parametrize("top_k", [1, 3, 5, 17])
def test_odd_top_k_is_stable(vocab, top_k):
    rng = np.random.RandomState(7)
    x = rng.randn(4, vocab).astype(np.float32)
    out = _draw(_logits(x), 1.0, top_k, 1.0)
    assert out.shape == (4,)
    assert np.all((out >= 0) & (out < vocab))


@pytest.mark.parametrize("vocab", [4096, 32000, 128256])
@pytest.mark.parametrize("top_k", [0, 1, 3])
def test_low_temperature_selects_the_peak(vocab, top_k):
    rng = np.random.RandomState(11)
    x, peaks = _peaked(rng, 4, vocab)
    assert np.array_equal(_draw(_logits(x), 0.001, top_k, 1.0), peaks)


@pytest.mark.parametrize("vocab", [4096, 32000])
@pytest.mark.parametrize("top_k", [1, 3, 50])
def test_top_k_membership(vocab, top_k):
    rng = np.random.RandomState(13)
    x = rng.randn(4, vocab).astype(np.float32)
    allowed = np.argsort(-x, axis=1)[:, :top_k]
    out = _draw(_logits(x), 1.0, top_k, 1.0)
    for row in range(4):
        assert out[row] in allowed[row]


@pytest.mark.parametrize("top_p", [0.3, 0.9])
def test_top_p_membership(top_p):
    vocab = 32000
    rng = np.random.RandomState(17)
    x = rng.randn(4, vocab).astype(np.float32)
    p = np.exp(x - x.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    out = _draw(_logits(x), 1.0, 0, top_p)
    for row in range(4):
        order = np.argsort(-p[row])
        cum = np.cumsum(p[row][order])
        keep = int(np.searchsorted(cum, top_p)) + 1
        assert out[row] in set(order[:keep].tolist())


@pytest.mark.parametrize("vocab", [4096, 32000])
def test_sampling_follows_the_weights(vocab):
    weights = np.full((1, vocab), -30.0, dtype=np.float32)
    weights[0, :3] = np.log([0.2, 0.3, 0.5])  # logits, so softmax is the target
    logits = _logits(weights)
    counts = np.zeros(3)
    n = 2000
    for _ in range(n):
        idx = int(_draw(logits)[0])
        if idx < 3:
            counts[idx] += 1
    np.testing.assert_allclose(counts / n, [0.2, 0.3, 0.5], atol=0.05)


def test_multinomial_prefix_sum():
    vocab = 32000
    p = np.zeros((1, vocab), dtype=np.float32)
    p[0, :3] = [0.2, 0.3, 0.5]
    out = tp.multinomial(_logits(p), 20000, True)
    draws = _cpu_ints(out).reshape(-1)
    freq = np.bincount(draws, minlength=3)[:3] / draws.size
    np.testing.assert_allclose(freq, [0.2, 0.3, 0.5], atol=0.02)


def test_batch_rows_are_independent():
    rng = np.random.RandomState(19)
    x, peaks = _peaked(rng, 8, 32000)
    assert np.array_equal(_draw(_logits(x), 0.001, 3, 1.0), peaks)


@pytest.mark.parametrize("vocab", [4096, 32000])
def test_degenerate_rows(vocab):
    zeros = tp.zeros((2, vocab), dtype=tp.float32, device="cuda")
    assert _draw(zeros).shape == (2,)
    neg_inf = tp.full((2, vocab), float("-inf"), dtype=tp.float32, device="cuda")
    assert _draw(neg_inf).shape == (2,)


@pytest.mark.parametrize("vocab", [32000])
@pytest.mark.parametrize("top_k,top_p", [(5, 0.9), (50, 0.3), (3, 0.99)])
def test_top_k_and_top_p_compose(vocab, top_k, top_p):
    rng = np.random.RandomState(29)
    x = rng.randn(4, vocab).astype(np.float32)
    probs = np.exp(x - x.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    top = np.argsort(-x, axis=1)[:, :top_k]
    out = _draw(_logits(x), 1.0, top_k, top_p)
    for row in range(4):
        order = np.argsort(-probs[row])
        cum = np.cumsum(probs[row][order])
        keep = int(np.searchsorted(cum, top_p)) + 1
        assert out[row] in set(order[:keep].tolist()) & set(top[row].tolist())


@pytest.mark.parametrize("top_k", [1024, 20000])
def test_wide_top_k_membership(top_k):
    vocab = 32000
    rng = np.random.RandomState(31)
    x = rng.randn(2, vocab).astype(np.float32)
    allowed = np.argsort(-x, axis=1)[:, :top_k]
    out = _draw(_logits(x), 1.0, top_k, 1.0)
    for row in range(2):
        assert out[row] in allowed[row]


def test_fused_impl_small_vocab():
    rng = np.random.RandomState(23)
    x, peaks = _peaked(rng, 4, 4096)
    assert np.array_equal(_draw(_logits(x), 0.001, 0, 1.0, 1), peaks)
    x = rng.randn(4, 4096).astype(np.float32)
    allowed = np.argsort(-x, axis=1)[:, :3]
    out = _draw(_logits(x), 1.0, 3, 1.0, 1)
    for row in range(4):
        assert out[row] in allowed[row]
