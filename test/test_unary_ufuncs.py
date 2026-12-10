"""Elementwise unary operators.

The suite walks the unary family of the operator database and checks each
operator against its closed-form NumPy definition, then adds the properties
the definition alone does not pin down: output dtype, layout independence,
NaN propagation and first-order gradients.
"""

import numpy as np

import tensorplay as tp
from tensorplay.autograd.gradcheck import gradcheck
from tensorplay.testing._internal.common_device_type import (
    OpDTypes,
    instantiate_device_type_tests,
    ops,
)
from tensorplay.testing._internal.common_methods_invocations import unary_ufuncs
from tensorplay.testing._internal.common_utils import TestCase


def _to_np(tensor):
    return tensor.detach().cpu().numpy()


def _suffix(dtype):
    return str(dtype).split(".")[-1]


def _tol(dtype):
    name = _suffix(dtype)
    if name == "float64":
        return {"rtol": 1e-6, "atol": 1e-6}
    if name == "float16":
        return {"rtol": 1e-2, "atol": 1e-2}
    return {"rtol": 1e-4, "atol": 1e-4}


class TestUnaryUfuncs(TestCase):
    @ops(unary_ufuncs, dtypes=OpDTypes.supported)
    def test_value(self, device, dtype, op):
        self.assertIsNotNone(op.ref, msg=f"{op.name} has no reference")
        for sample in op.sample_inputs(device, dtype):
            got = op.get_op()(sample.input, *sample.args, **sample.kwargs)
            expected = np.asarray(op.ref(_to_np(sample.input), *sample.args,
                                         **sample.kwargs))
            np.testing.assert_allclose(
                _to_np(got), expected, **_tol(dtype),
                err_msg=f"{op.name} on {device}/{_suffix(dtype)}")

    @ops(unary_ufuncs, dtypes=OpDTypes.supported)
    def test_dtype(self, device, dtype, op):
        for sample in op.sample_inputs(device, dtype):
            got = op.get_op()(sample.input, *sample.args, **sample.kwargs)
            self.assertEqual(_suffix(got.dtype), _suffix(dtype),
                             msg=f"{op.name} dtype on {device}")

    @ops(unary_ufuncs, dtypes=OpDTypes.supported)
    def test_noncontiguous_matches_contiguous(self, device, dtype, op):
        # Sampling in [0.2, 1.0) keeps every registered operator inside the
        # real branch (log, sqrt and reciprocal are the ones that care).
        base = tp.rand(6, 5, device=device, dtype=dtype) * 0.8 + 0.2
        noncontiguous = base.t()
        self.assertFalse(noncontiguous.is_contiguous())
        got = op.get_op()(noncontiguous)
        expected = op.get_op()(noncontiguous.contiguous())
        self.assertEqual(got.shape, expected.shape)
        np.testing.assert_allclose(
            _to_np(got), _to_np(expected), **_tol(dtype),
            err_msg=f"{op.name} noncontiguous on {device}")

    @ops(unary_ufuncs, dtypes=OpDTypes.any_one)
    def test_nan_propagates(self, device, dtype, op):
        nan = tp.tensor([float("nan")], device=device, dtype=dtype)
        got = _to_np(op.get_op()(nan))
        self.assertTrue(np.isnan(got).all(),
                        msg=f"{op.name} dropped NaN on {device}")

    @ops([o for o in unary_ufuncs if o.supports_gradcheck],
         dtypes=OpDTypes.any_one)
    def test_gradcheck(self, device, dtype, op):
        for sample in op.sample_inputs(device, tp.float64,
                                       requires_grad=True):
            self.assertTrue(
                gradcheck(
                    lambda t: op.get_op()(t, *sample.args, **sample.kwargs),
                    sample.input),
                msg=f"gradcheck failed for {op.name} on {device}")

    def test_relu_inplace_preserves_dtype_and_layout(self, device):
        # relu_ must accept every dtype the out-of-place relu accepts and keep
        # the operand's dtype (the DNN primitive alone rejects bfloat16/int).
        for dtype in (tp.float16, tp.bfloat16, tp.float32,
                      tp.int32, tp.int64):
            x = tp.tensor([-2.0, 0.0, 3.0], device=device,
                          dtype=tp.float32).to(dtype)
            expected = tp.relu(x.clone())
            out = x.clone()
            out.relu_()
            self.assertEqual(str(out.dtype), str(x.dtype))
            np.testing.assert_allclose(
                _to_np(out), _to_np(expected), rtol=1e-3, atol=1e-3,
                err_msg=f"relu_ on {device}/{_suffix(dtype)}")

    def test_relu_inplace_nan_and_noncontiguous(self, device):
        nan = tp.tensor([float("nan")], device=device)
        nan.relu_()
        self.assertTrue(np.isnan(_to_np(nan)).all(),
                        msg=f"relu_ dropped NaN on {device}")

        # A non-contiguous operand must be written back, not left untouched.
        base = tp.rand(5, 4, device=device)
        view = base.t()
        self.assertFalse(view.is_contiguous())
        expected = tp.relu(view.clone())
        view.relu_()
        np.testing.assert_allclose(
            _to_np(view), _to_np(expected),
            err_msg=f"relu_ noncontiguous on {device}")


instantiate_device_type_tests(TestUnaryUfuncs, globals())


if __name__ == "__main__":
    import unittest
    unittest.main()
