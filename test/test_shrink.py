"""hardshrink / softshrink: forward, native backward, autograd and modules.

Every expectation is the closed-form definition of the operator itself:

    hardshrink(x, lambd) = 0            if |x| <= lambd else x
    softshrink(x, lambd) = 0            if |x| <= lambd else sign(x)*(|x| - lambd)

The derivative of both is 1 outside the zero band and 0 inside it.  NaN and
infinities fall outside the band (``|nan| <= lambd`` is false), so both pass
through unchanged.  The suite is therefore self-contained: nothing outside
this package is consulted.
"""
import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tensorplay as tp
import tensorplay.nn.functional as F


def _devices():
    devices = ["cpu"]
    if tp.cuda.is_available():
        devices.append("cuda")
    return devices


def _to_np(tensor):
    return tensor.detach().cpu().numpy()


def _np_hardshrink(x, lambd):
    return np.where(np.abs(x) <= lambd, 0.0, x)


def _np_softshrink(x, lambd):
    magnitude = np.abs(x)
    return np.where(magnitude <= lambd, 0.0, np.sign(x) * (magnitude - lambd))


def _np_backward(grad, x, lambd):
    # Both shrinks have the same derivative: the indicator of the nonzero band.
    return np.where(np.abs(x) > lambd, grad, 0.0)


def _assert_close(got, ref, msg):
    np.testing.assert_allclose(
        _to_np(got), np.asarray(ref), rtol=1e-5, atol=1e-6,
        equal_nan=True, err_msg=msg)


def _with_boundaries(arr, lambd, rng):
    out = np.array(arr, dtype=np.float64, copy=True)
    flat = out.reshape(-1)
    flat[::7] = lambd          # upper edge of the zero band
    flat[::11] = -lambd        # lower edge
    flat[::13] = 0.0
    return out


class TestShrinkForward(unittest.TestCase):
    def test_configs(self):
        for dev in _devices():
            for lambd in (0.5, 0.3, 1.0):
                for shape in ((16,), (3, 5), (2, 3, 4)):
                    rng = np.random.default_rng(3)
                    raw = rng.standard_normal(shape)
                    x_np = _with_boundaries(raw, lambd, rng)
                    x = tp.tensor(x_np).to(dev)
                    for name, tp_fn, ref_fn in (
                            ("hardshrink", F.hardshrink, _np_hardshrink),
                            ("softshrink", F.softshrink, _np_softshrink)):
                        got = tp_fn(x, lambd)
                        _assert_close(
                            got, ref_fn(x_np, lambd),
                            msg=f"{name} shape={shape} lambd={lambd} ({dev})")

    def test_nan_inf_passthrough(self):
        vals = np.array([np.nan, np.inf, -np.inf, 0.3, -0.3, 0.5, -0.5],
                        dtype=np.float64)
        for dev in _devices():
            x = tp.tensor(vals).to(dev)
            for name, tp_fn, ref_fn in (
                    ("hardshrink", F.hardshrink, _np_hardshrink),
                    ("softshrink", F.softshrink, _np_softshrink)):
                _assert_close(tp_fn(x, 0.5), ref_fn(vals, 0.5),
                              msg=f"{name} nan/inf ({dev})")

    def test_interior_is_zero(self):
        # Values strictly inside the band collapse to zero for both operators.
        vals = np.array([-0.4, -0.1, 0.0, 0.1, 0.4], dtype=np.float64)
        for dev in _devices():
            x = tp.tensor(vals).to(dev)
            for tp_fn in (F.hardshrink, F.softshrink):
                np.testing.assert_array_equal(_to_np(tp_fn(x, 0.5)),
                                              np.zeros_like(vals))


class TestShrinkBackwardNative(unittest.TestCase):
    def _run(self, shape, lambd, dev, seed, name):
        from tensorplay import _C
        rng = np.random.default_rng(seed)
        grad_np = rng.standard_normal(shape)
        x_np = _with_boundaries(rng.standard_normal(shape), lambd, rng)
        got = getattr(_C, name)(tp.tensor(grad_np).to(dev),
                                tp.tensor(x_np).to(dev), lambd)
        _assert_close(got, _np_backward(grad_np, x_np, lambd),
                      msg=f"{name} shape={shape} lambd={lambd} ({dev})")

    def test_configs(self):
        for dev in _devices():
            for lambd in (0.5, 0.3, 1.0):
                for shape in ((16,), (3, 5), (2, 3, 4)):
                    self._run(shape, lambd, dev, 11, "hardshrink_backward")
                    self._run(shape, lambd, dev, 12, "softshrink_backward")

    def test_broadcast(self):
        from tensorplay import _C
        rng = np.random.default_rng(5)
        grad_np = rng.standard_normal((4, 1))
        x_np = rng.standard_normal((4, 5))
        for dev in _devices():
            for name in ("hardshrink_backward", "softshrink_backward"):
                got = getattr(_C, name)(tp.tensor(grad_np).to(dev),
                                        tp.tensor(x_np).to(dev), 0.5)
                _assert_close(got, _np_backward(grad_np, x_np, 0.5),
                              msg=f"{name} broadcast ({dev})")


class TestShrinkAutograd(unittest.TestCase):
    def _run(self, shape, lambd, dev, seed, tp_fn, ref_fn):
        rng = np.random.default_rng(seed)
        x_np = _with_boundaries(rng.standard_normal(shape), lambd, rng)
        grad_np = rng.standard_normal(shape)

        x = tp.tensor(x_np).to(dev)
        x.requires_grad_(True)
        out = tp_fn(x, lambd)
        out.backward(tp.tensor(grad_np).to(dev))

        _assert_close(out, ref_fn(x_np, lambd),
                      msg=f"{tp_fn.__name__} fwd shape={shape} lambd={lambd} ({dev})")
        _assert_close(x.grad, _np_backward(grad_np, x_np, lambd),
                      msg=f"{tp_fn.__name__} grad shape={shape} lambd={lambd} ({dev})")

    def test_configs(self):
        for dev in _devices():
            for lambd in (0.5, 0.3, 1.0):
                for shape in ((16,), (3, 5), (2, 3, 4)):
                    self._run(shape, lambd, dev, 21, F.hardshrink,
                              _np_hardshrink)
                    self._run(shape, lambd, dev, 22, F.softshrink,
                              _np_softshrink)

    def test_negative_grad_sign(self):
        # The gradient must keep the sign of the incoming grad on the negative
        # side; a sign(self) factor would wrongly flip it.
        vals = np.array([-2.0, -0.7, -0.3, 0.0, 0.3, 0.7, 2.0])
        grad_np = np.ones_like(vals)
        for dev in _devices():
            x = tp.tensor(vals).to(dev)
            x.requires_grad_(True)
            out = F.softshrink(x, lambd=0.5)
            out.backward(tp.tensor(grad_np).to(dev))
            _assert_close(x.grad, _np_backward(grad_np, vals, 0.5),
                          msg=f"softshrink negative-side grad ({dev})")


class TestShrinkModules(unittest.TestCase):
    def test_modules(self):
        rng = np.random.default_rng(31)
        x_np = rng.standard_normal((4, 6))
        grad_np = rng.standard_normal((4, 6))
        for dev in _devices():
            for mod_cls, lambd, ref_fn in (
                    (tp.nn.Hardshrink, 0.5, _np_hardshrink),
                    (tp.nn.Softshrink, 0.7, _np_softshrink)):
                module = mod_cls(lambd=lambd)
                x = tp.tensor(x_np).to(dev)
                x.requires_grad_(True)
                out = module(x)
                out.backward(tp.tensor(grad_np).to(dev))
                _assert_close(out, ref_fn(x_np, lambd),
                              msg=f"{mod_cls.__name__} fwd ({dev})")
                _assert_close(x.grad, _np_backward(grad_np, x_np, lambd),
                              msg=f"{mod_cls.__name__} grad ({dev})")


if __name__ == "__main__":
    unittest.main(verbosity=2)
