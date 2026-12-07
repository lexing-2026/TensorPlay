"""The normalized sinc and the logistic function, plus their aliases.

``sinc`` is the normalized form ``sin(pi x) / (pi x)`` with the removable
singularity at zero filled in as one.  ``expit`` is the logistic function, also
reachable as the sigmoid activation, and it has to stay finite at arguments
large enough to overflow a naive ``exp``.
"""

import math

import numpy as np
import pytest

import tensorplay as tp

SINC_POINTS = [0.0, 0.25, 0.5, 1.0, 1.5, -0.75, -2.5, 4.0]
EXPIT_POINTS = [-8.0, -2.0, -0.5, 0.0, 0.5, 2.0, 8.0]


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _ref_sinc(value):
    if value == 0.0:
        return 1.0
    scaled = math.pi * value
    return math.sin(scaled) / scaled


def _ref_expit(value):
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


# ---- sinc -----------------------------------------------------------------

def test_sinc_matches_the_normalized_sine_ratio():
    got = _numpy(tp.sinc(tp.tensor(SINC_POINTS, dtype=tp.float64)))

    np.testing.assert_allclose(got, [_ref_sinc(value) for value in SINC_POINTS],
                               rtol=1e-12, atol=1e-15)


def test_sinc_of_zero_is_one():
    assert _numpy(tp.sinc(tp.tensor([0.0], dtype=tp.float64)))[0] == 1.0


def test_sinc_vanishes_at_the_nonzero_integers():
    integers = [1.0, 2.0, -3.0, 7.0, -12.0]

    got = _numpy(tp.sinc(tp.tensor(integers, dtype=tp.float64)))

    assert np.max(np.abs(got)) < 1e-15


def test_sinc_is_even():
    points = [0.3, 1.7, -2.4, 5.5]

    positive = _numpy(tp.sinc(tp.tensor([abs(value) for value in points],
                                       dtype=tp.float64)))
    negative = _numpy(tp.sinc(tp.tensor([-abs(value) for value in points],
                                        dtype=tp.float64)))

    np.testing.assert_array_equal(positive, negative)


def test_sinc_is_continuous_through_the_removable_singularity():
    near = _numpy(tp.sinc(tp.tensor([1e-4, 1e-8, 1e-12], dtype=tp.float64)))

    # sinc(1e-4) = 1 - (pi * 1e-4)^2 / 6 + ..., so the gap to one is below
    # 2e-8; the smaller points sit closer still.
    np.testing.assert_allclose(near, np.ones(3), rtol=0.0, atol=2e-8)


def test_sinc_answers_nan_for_an_infinite_or_nan_argument():
    got = _numpy(tp.sinc(tp.tensor([math.inf, -math.inf, math.nan],
                                   dtype=tp.float64)))

    assert np.isnan(got).all()


def test_sinc_derivative_follows_the_quotient_rule():
    points = [0.4, 1.3, 2.7]
    tensor = tp.tensor(points, dtype=tp.float64, requires_grad=True)

    tp.sinc(tensor).sum().backward()

    values = _numpy(tp.sinc(tp.tensor(points, dtype=tp.float64)))
    expected = ((np.cos(np.pi * np.asarray(points))
                 - values) / np.asarray(points))
    np.testing.assert_allclose(_numpy(tensor.grad), expected,
                               rtol=1e-12, atol=1e-14)


# ---- expit ----------------------------------------------------------------

def test_expit_matches_the_logistic_formula():
    got = _numpy(tp.special_expit(tp.tensor(EXPIT_POINTS, dtype=tp.float64)))

    np.testing.assert_allclose(got, [_ref_expit(value) for value in EXPIT_POINTS],
                               rtol=1e-13, atol=1e-16)


def test_expit_of_zero_is_one_half():
    assert _numpy(tp.special_expit(tp.tensor([0.0],
                                             dtype=tp.float64)))[0] == 0.5


def test_expit_saturates_without_overflowing():
    got = _numpy(tp.special_expit(tp.tensor([40.0, 700.0, 1000.0, -40.0,
                                             -700.0, -1000.0],
                                            dtype=tp.float64)))

    assert got[0] == 1.0 and got[1] == 1.0 and got[2] == 1.0
    assert got[3] > 0.0
    # exp(-700) is subnormal but still representable; exp(-1000) is not.
    assert got[4] > 0.0 and got[5] == 0.0
    assert np.isfinite(got).all()


def test_expit_reflects_around_one_half():
    points = [0.3, 1.7, -2.4, 5.5]
    positive = _numpy(tp.special_expit(tp.tensor(points, dtype=tp.float64)))
    negative = _numpy(tp.special_expit(tp.tensor([-value for value in points],
                                                 dtype=tp.float64)))

    np.testing.assert_allclose(positive + negative, np.ones(len(points)),
                               rtol=1e-14, atol=1e-16)


def test_expit_sends_infinities_to_the_ends_and_nan_to_nan():
    got = _numpy(tp.special_expit(tp.tensor([math.inf, -math.inf, math.nan],
                                            dtype=tp.float64)))

    assert got[0] == 1.0
    assert got[1] == 0.0
    assert np.isnan(got[2])


def test_expit_derivative_is_the_logistic_kernel():
    points = [0.3, 1.7, -2.4]
    tensor = tp.tensor(points, dtype=tp.float64, requires_grad=True)

    tp.special_expit(tensor).sum().backward()

    values = _numpy(tp.special_expit(tp.tensor(points, dtype=tp.float64)))
    np.testing.assert_allclose(_numpy(tensor.grad), values * (1.0 - values),
                               rtol=1e-13, atol=1e-16)


# ---- dtypes and shapes ----------------------------------------------------

@pytest.mark.parametrize("name", ["sinc", "special_expit"])
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16, tp.float32,
                                   tp.float64])
def test_the_native_width_is_preserved(name, dtype):
    got = getattr(tp, name)(tp.tensor([0.5], dtype=dtype))

    assert got.dtype == dtype


@pytest.mark.parametrize("name", ["sinc", "special_expit"])
@pytest.mark.parametrize("dtype", [tp.bool, tp.int8, tp.int32, tp.int64])
def test_integral_input_widens_to_float32(name, dtype):
    got = getattr(tp, name)(tp.tensor([0, 1], dtype=dtype))

    assert got.dtype == tp.float32
    assert got.shape == (2,)


@pytest.mark.parametrize("name,expected", [
    ("exp", [1.0, 2.718281828459045]),
    ("tanh", [0.0, 0.7615941559557649]),
    ("sigmoid", [0.5, 0.7310585786300049]),
])
def test_boolean_arguments_reach_the_other_float_maps(name, expected):
    got = getattr(tp, name)(tp.tensor([0, 1], dtype=tp.bool))

    assert got.dtype == tp.float32
    np.testing.assert_allclose(_numpy(got), expected, rtol=1e-6)


@pytest.mark.parametrize("name", ["sinc", "special_expit"])
def test_scalar_and_empty_shapes_survive(name):
    assert getattr(tp, name)(tp.tensor(0.5)).shape == ()
    assert getattr(tp, name)(tp.zeros(0)).shape == (0,)


@pytest.mark.parametrize("name", ["sinc", "special_expit"])
def test_a_noncontiguous_argument_is_read_correctly(name):
    source = tp.tensor([[0.2, 0.9], [0.4, 0.7]], dtype=tp.float64)
    transposed = source.transpose(0, 1)

    got = _numpy(getattr(tp, name)(transposed))
    expected = np.array([[float(getattr(tp, name)(
        tp.tensor(value, dtype=tp.float64)).item()) for value in row]
        for row in _numpy(transposed)])
    np.testing.assert_allclose(got, expected, rtol=1e-14, atol=0.0)


# ---- aliases --------------------------------------------------------------

def test_the_special_namespace_forwards_sinc_and_expit():
    points = tp.tensor([0.2, 1.3], dtype=tp.float64)

    np.testing.assert_array_equal(_numpy(tp.special_sinc(points)),
                                  _numpy(tp.sinc(points)))
    np.testing.assert_array_equal(_numpy(tp.special_expit(points)),
                                  _numpy(tp.sigmoid(points)))


def test_the_gamma_aliases_forward_to_the_plain_names():
    points = tp.tensor([0.7, 1.9], dtype=tp.float64)

    np.testing.assert_array_equal(_numpy(tp.special_psi(points)),
                                  _numpy(tp.digamma(points)))
    np.testing.assert_array_equal(_numpy(tp.special_gammaln(points)),
                                  _numpy(tp.lgamma(points)))
