"""Three-dimensional convolution on cpu: the answer and the cached weight copy.

``conv3d`` walks an activation of shape ``(n, c_in, d, h, w)`` against a kernel
of shape ``(c_out, c_in, kd, kh, kw)``.  The forward keeps a blocked copy of
the weight between calls so that a training loop does not pay for it on every
step, and refreshes that copy when the parameter changes.  A stale copy shows
up as a wrong answer on a later call with the same weight, so the checks here
repeat the call, re-check after an in-place parameter update, and compare
against a direct evaluation of the definition.
"""

import numpy as np
import pytest

import tensorplay as tp


def _reference(x, w, bias=None):
    n, c_in, d, h, wd = x.shape
    c_out, _, kd, kh, kw = w.shape
    out = np.zeros((n, c_out, d - kd + 1, h - kh + 1, wd - kw + 1),
                   dtype=np.float64)
    for ni in range(n):
        for co in range(c_out):
            for od in range(out.shape[2]):
                for oh in range(out.shape[3]):
                    for ow in range(out.shape[4]):
                        patch = x[ni, :, od:od + kd, oh:oh + kh, ow:ow + kw]
                        out[ni, co, od, oh, ow] = (
                            patch.astype(np.float64) * w[co].astype(np.float64)
                        ).sum()
    if bias is not None:
        out += bias.astype(np.float64)[None, :, None, None, None]
    return out


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def test_the_answer_matches_a_direct_evaluation():
    rng = np.random.default_rng(3)
    x = tp.tensor(rng.standard_normal((1, 2, 3, 3, 3)).astype(np.float32))
    w = tp.tensor(rng.standard_normal((3, 2, 2, 2, 2)).astype(np.float32))

    got = tp.conv3d(x, w, None, [1, 1, 1], [0, 0, 0], [1, 1, 1], 1)

    np.testing.assert_allclose(_numpy(got), _reference(_numpy(x), _numpy(w)),
                               rtol=1e-4, atol=1e-4)


def test_a_bias_is_added_to_every_output_element():
    rng = np.random.default_rng(4)
    x = tp.tensor(rng.standard_normal((2, 1, 3, 3, 3)).astype(np.float32))
    w = tp.tensor(rng.standard_normal((2, 1, 2, 2, 2)).astype(np.float32))
    b = tp.tensor(np.array([0.5, -1.25], dtype=np.float32))

    got = tp.conv3d(x, w, b, [1, 1, 1], [0, 0, 0], [1, 1, 1], 1)

    np.testing.assert_allclose(
        _numpy(got), _reference(_numpy(x), _numpy(w), _numpy(b)),
        rtol=1e-4, atol=1e-4)


def test_repeating_the_same_call_keeps_the_answer():
    rng = np.random.default_rng(5)
    x = tp.tensor(rng.standard_normal((1, 2, 3, 3, 3)).astype(np.float32))
    w = tp.tensor(rng.standard_normal((3, 2, 2, 2, 2)).astype(np.float32))
    want = _reference(_numpy(x), _numpy(w))

    for _ in range(4):
        got = tp.conv3d(x, w, None, [1, 1, 1], [0, 0, 0], [1, 1, 1], 1)
        np.testing.assert_allclose(_numpy(got), want, rtol=1e-4, atol=1e-4)
        # A fresh allocation between calls reuses the region the previous
        # blocked copy lived in, which exposes a copy that points at a dead
        # buffer.
        filler = tp.zeros(1 << 16)
        del filler


def test_an_in_place_weight_update_is_picked_up():
    rng = np.random.default_rng(6)
    x = tp.tensor(rng.standard_normal((1, 1, 3, 3, 3)).astype(np.float32))
    w = tp.tensor(rng.standard_normal((1, 1, 2, 2, 2)).astype(np.float32))
    tp.conv3d(x, w, None, [1, 1, 1], [0, 0, 0], [1, 1, 1], 1)

    w.add_(0.75)

    got = tp.conv3d(x, w, None, [1, 1, 1], [0, 0, 0], [1, 1, 1], 1)
    np.testing.assert_allclose(_numpy(got), _reference(_numpy(x), _numpy(w)),
                               rtol=1e-4, atol=1e-4)


def test_the_slow_spelling_agrees_with_the_plain_one():
    rng = np.random.default_rng(7)
    x = tp.tensor(rng.standard_normal((1, 1, 3, 3, 3)).astype(np.float32))
    w = tp.tensor(rng.standard_normal((1, 1, 2, 2, 2)).astype(np.float32))

    slow = tp.slow_conv3d(x, w, [2, 2, 2], None, [1, 1, 1], [0, 0, 0])
    plain = tp.conv3d(x, w, None, [1, 1, 1], [0, 0, 0], [1, 1, 1], 1)

    np.testing.assert_allclose(_numpy(slow), _numpy(plain),
                               rtol=1e-4, atol=1e-4)
