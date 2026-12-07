"""The sign operator.

For real inputs ``sgn`` is the sign of the value: +1 above zero, -1 below it
and 0 at zero.  NaN is neither positive nor negative, so it also maps to 0.
Complex inputs keep their angle and are scaled to unit magnitude, and the
origin stays at zero.
"""

import numpy as np
import pytest

import tensorplay as tp


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


REAL_VALUES = [-np.inf, -3.5, -1.0, -0.0, 0.0, 1.0, 3.5, np.inf, np.nan]


def test_real_sgn_matches_sign():
    values = tp.tensor(REAL_VALUES, dtype=tp.float64)

    np.testing.assert_array_equal(_numpy(tp.sgn(values)), _numpy(tp.sign(values)))


def test_real_sgn_maps_nan_to_zero():
    got = tp.sgn(tp.tensor([np.nan], dtype=tp.float64))

    assert _numpy(got).tolist() == [0.0]


def test_real_sgn_maps_both_zeros_to_zero():
    got = tp.sgn(tp.tensor([-0.0, 0.0], dtype=tp.float64))

    assert _numpy(got).tolist() == [0.0, 0.0]


def test_real_sgn_keeps_a_reduced_float_dtype():
    for dtype in (tp.float16, tp.bfloat16, tp.float32, tp.float64):
        got = tp.sgn(tp.tensor([-2.0, 0.0, 1.0], dtype=dtype))
        assert got.dtype == dtype


def test_integral_sgn_keeps_the_width():
    got = tp.sgn(tp.tensor([-3, 0, 4], dtype=tp.int32))

    assert got.dtype == tp.int32
    assert _numpy(got).tolist() == [-1, 0, 1]


def test_real_sgn_matches_the_closed_form():
    values = np.array([-7.0, -0.5, 0.25, 4.0], dtype=np.float64)

    got = tp.sgn(tp.tensor(values))

    np.testing.assert_array_equal(_numpy(got), np.sign(values))


def test_real_sgn_gradient_is_zero_away_from_the_kink():
    values = tp.tensor([-2.0, 1.5, 3.0], dtype=tp.float64, requires_grad=True)

    tp.sgn(values).sum().backward()

    np.testing.assert_array_equal(_numpy(values.grad), np.zeros(3))


def test_complex_sgn_has_unit_magnitude():
    values = np.array([3 + 4j, 1 - 2j, -5 + 12j], dtype=np.complex128)

    got = tp.sgn(tp.tensor(values))

    np.testing.assert_allclose(_numpy(got), values / np.abs(values),
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.abs(_numpy(got)), np.ones(3),
                               rtol=1e-12, atol=1e-12)


def test_complex_sgn_keeps_the_origin_at_zero():
    got = tp.sgn(tp.tensor(np.array([0 + 0j], dtype=np.complex128)))

    assert _numpy(got).tolist() == [0j]


def test_complex_sgn_propagates_nan():
    got = tp.sgn(tp.tensor(np.array([np.nan + 0j], dtype=np.complex128)))

    assert np.isnan(_numpy(got)).all()


@pytest.mark.parametrize("dtype", [tp.complex64, tp.complex128])
def test_complex_sgn_preserves_the_dtype(dtype):
    got = tp.sgn(tp.tensor([1 + 1j, 0 + 0j], dtype=dtype))

    assert got.dtype == dtype


def test_complex_sgn_handles_a_batch():
    values = np.array([[1 + 0j, 0 + 0j], [0 + 2j, -3 - 4j]], dtype=np.complex128)
    expected = np.divide(values, np.abs(values), out=np.zeros_like(values),
                         where=np.abs(values) != 0)

    got = tp.sgn(tp.tensor(values))

    assert got.shape == (2, 2)
    np.testing.assert_allclose(_numpy(got), expected, rtol=1e-12, atol=1e-12)


def test_sgn_out_variant_fills_the_destination():
    values = tp.tensor([-2.0, 0.0, 3.0])
    destination = tp.zeros(3)

    returned = tp.sgn(values, out=destination)

    assert returned is destination
    np.testing.assert_array_equal(_numpy(destination), [-1.0, 0.0, 1.0])


def test_sgn_out_variant_rejects_a_mismatched_dtype():
    values = tp.tensor([-2.0, 0.0, 3.0])
    destination = tp.zeros(3, dtype=tp.int64)

    with pytest.raises((RuntimeError, TypeError)):
        tp.sgn(values, out=destination)
