"""The steady state certifies a call in C instead of rebuilding its signature.

A compiled call that passes new tensors with the metadata the last resolution
saw is answered from the recorded certificate: one C pass over the arguments
replaces walking every shape, layout, element type and device in Python, and a
recorded call without a caller-side state plan is replayed through the native
entry.  The first test pins the certificate's own answers; the rest pin what the
compiled wrapper does with them.
"""

import numpy as np
import pytest
import tensorplay as tp
from tensorplay.compiler._core import api


def _compiled(fn, **kwargs):
    return tp.compile(fn, strict_native=True, **kwargs)


def test_fingerprint_levels_distinguish_identity_metadata_and_mismatch():
    f = _compiled(lambda x: (x * 2.0).relu())
    x = tp.randn(8, 6)
    f(x)
    # The recorded call is the call itself once the same objects come back.
    f.tpx_fingerprint_store(x)
    assert f.tpx_fingerprint_level(x) == 2
    # A different tensor that describes itself the same way is level 1, not 2.
    assert f.tpx_fingerprint_level(tp.randn(8, 6)) == 1
    # Anything a lowering would read differently is not described at all.
    assert f.tpx_fingerprint_level(tp.randn(6, 8)) == 0
    assert f.tpx_fingerprint_level(tp.randn(8, 6, dtype=tp.float64)) == 0


def test_fingerprint_sees_layout_and_offset():
    f = _compiled(lambda x: (x * 2.0).relu())
    base = tp.randn(8, 12)
    f(base[:, :6])
    f.tpx_fingerprint_store(base[:, :6])
    # Same extents and element type, different strides: the recorded lowering
    # read the layout, so this is not the same description.
    assert f.tpx_fingerprint_level(tp.randn(8, 6)) == 0
    # A view starting later describes the same values at another offset.
    bigger = tp.randn(8, 7)
    f(bigger[:, 1:])
    f.tpx_fingerprint_store(bigger[:, 1:])
    assert f.tpx_fingerprint_level(bigger[:, 2:]) == 0


def test_steady_state_does_not_rebuild_the_signature(monkeypatch):
    calls = {"n": 0}
    original = api._quick_input_signature

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "_quick_input_signature", counted)
    f = _compiled(lambda x: (x * 2.0).relu())
    f(tp.randn(4, 4))
    calls["n"] = 0
    for _ in range(5):
        f(tp.randn(4, 4))
    assert calls["n"] == 0


def test_steady_state_matches_eager_for_fresh_tensors():
    f = _compiled(lambda x: (x * 2.0 + 1.0).relu().sum())
    for scale in (1.0, 3.0, 0.5):
        data = np.random.default_rng(0).standard_normal((5, 7)).astype(np.float32) * scale
        out = float(f(tp.tensor(data)))
        expected = float(tp.tensor(data).mul(2.0).add(1.0).relu().sum())
        assert out == pytest.approx(expected, rel=1e-6)


def test_steady_state_leaves_a_changed_module_state_alone():
    class Scaled(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.factor = tp.nn.Parameter(tp.tensor([2.0]))

        def forward(self, x):
            return (x * self.factor).sum()

    module = Scaled()
    f = _compiled(module)
    x = tp.randn(4, 4)
    first = float(f(x))
    with tp.no_grad():
        module.factor.mul_(1.5)
    assert float(f(x)) == pytest.approx(first * 1.5, rel=1e-5)


def test_steady_state_keeps_gradients_on_the_autograd_route():
    f = _compiled(lambda x: (x * 2.0).relu().sum())
    plain = tp.randn(4, 4)
    f(plain)
    tracked = tp.randn(4, 4)
    tracked.requires_grad_(True)
    out = f(tracked)
    assert out.requires_grad
    out.backward()
    assert tracked.grad is not None
    expected = tp.full((4, 4), 2.0)
    expected[(tracked * 2.0) <= 0] = 0.0
    assert bool((tracked.grad == expected).all())


def test_steady_state_answers_keyword_calls_the_long_way():
    f = _compiled(lambda x, k=2.0: (x * k).sum())
    x = tp.randn(3, 3)
    assert float(f(x, k=3.0)) == pytest.approx(float(f(x, k=1.0)) * 3.0, rel=1e-6)


def test_training_steady_state_does_not_resolve_in_python(monkeypatch):
    calls = {"n": 0}
    original = api._module_state_component

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "_module_state_component", counted)
    f = _compiled(lambda x, w: (x @ w).relu().sum())
    weight = tp.randn(4, 4, requires_grad=True)
    f(tp.randn(6, 4), weight).backward()
    weight.grad = None
    calls["n"] = 0
    for _ in range(5):
        f(tp.randn(6, 4), weight).backward()
        weight.grad = None
    # A call whose arguments the entry certified never reaches the wrapper:
    # the whole resolution -- state read, guard, key -- is skipped, not sped up.
    assert calls["n"] == 0


def test_training_steady_state_accumulates_gradients_over_fresh_batches():
    rng = np.random.default_rng(11)
    values = rng.standard_normal((6, 6)).astype(np.float32)
    batches = [rng.standard_normal((4, 6)).astype(np.float32) for _ in range(3)]
    compiled_weight = tp.tensor(values.copy(), requires_grad=True)
    eager_weight = tp.tensor(values.copy(), requires_grad=True)
    f = _compiled(lambda x, w: (x @ w).relu().sum())

    for batch in batches:
        f(tp.tensor(batch), compiled_weight).backward()
    for batch in batches:
        (tp.tensor(batch) @ eager_weight).relu().sum().backward()

    np.testing.assert_allclose(
        compiled_weight.grad.numpy(), eager_weight.grad.numpy(), rtol=1e-6, atol=1e-6
    )


def test_training_region_keeps_refusing_second_order():
    f = _compiled(lambda x: x.sin())
    value = tp.tensor([0.3, 0.7], requires_grad=True)
    tangent = tp.tensor([0.5, 1.5])
    actual, = tp.autograd.grad(f(value), value, tangent, create_graph=True)
    assert actual.requires_grad
    with pytest.raises(RuntimeError, match="do not support second-order gradients"):
        tp.autograd.grad(actual.sum(), value, retain_graph=True)
