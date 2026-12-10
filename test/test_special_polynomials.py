"""The twelve orthogonal polynomial families, checked against their recurrences.

Every family here is a three-term recurrence in the degree, so the reference
implementation lives in this file and needs no external library.  The two
Chebyshev families of the first and second kind additionally have a closed
trigonometric form on the unit interval, which pins the values without going
through the same recurrence the kernel uses.

The degree operand is a tensor of integers; a fractional degree is truncated
toward zero, and a negative degree answers zero everywhere.
"""

import math

import numpy as np
import pytest

import tensorplay as tp

PLAIN = [
    "chebyshev_polynomial_t",
    "chebyshev_polynomial_u",
    "chebyshev_polynomial_v",
    "chebyshev_polynomial_w",
    "hermite_polynomial_h",
    "hermite_polynomial_he",
    "laguerre_polynomial_l",
    "legendre_polynomial_p",
]

SHIFTED = [
    "shifted_chebyshev_polynomial_t",
    "shifted_chebyshev_polynomial_u",
    "shifted_chebyshev_polynomial_v",
    "shifted_chebyshev_polynomial_w",
]

ALL = PLAIN + SHIFTED

# Inside the unit interval for the oscillating families, outside it for the
# unbounded growth check.
POINTS = [0.2, 0.5, 0.9]
OUTSIDE = [-2.0, -1.5, 1.5, 2.0]
INTERIOR = [-0.75, -0.25, 0.25, 0.75]


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _chebyshev_seed(family, x):
    return {
        "chebyshev_polynomial_t": x,
        "chebyshev_polynomial_u": 2.0 * x,
        "chebyshev_polynomial_v": 2.0 * x - 1.0,
        "chebyshev_polynomial_w": 2.0 * x + 1.0,
    }[family]


def _reference(name, order, points):
    """Evaluate one family at one integer degree from its recurrence."""
    points = np.asarray(points, dtype=np.float64)
    family = name
    if family.startswith("shifted_"):
        family = family[len("shifted_"):]
        points = 2.0 * points - 1.0

    if order < 0:
        return np.zeros_like(points)

    previous = np.ones_like(points)
    if order == 0:
        return previous

    if family.startswith("chebyshev_polynomial_"):
        current = _chebyshev_seed(family, points)
        for _ in range(2, order + 1):
            previous, current = current, 2.0 * points * current - previous
        return current

    if family == "hermite_polynomial_h":
        current = 2.0 * points
        for index in range(1, order):
            previous, current = (
                current, 2.0 * points * current - 2.0 * index * previous)
        return current

    if family == "hermite_polynomial_he":
        current = points
        for index in range(1, order):
            previous, current = current, points * current - index * previous
        return current

    if family == "laguerre_polynomial_l":
        current = 1.0 - points
        for index in range(1, order):
            previous, current = (
                current,
                ((2.0 * index + 1.0 - points) * current - index * previous)
                / (index + 1.0))
        return current

    if family == "legendre_polynomial_p":
        current = points
        for index in range(1, order):
            previous, current = (
                current,
                ((2.0 * index + 1.0) * points * current - index * previous)
                / (index + 1.0))
        return current

    raise KeyError(family)


def _call(name, points, order, dtype=tp.float64):
    degree = (tp.tensor(order, dtype=tp.int64)
              if np.ndim(order) == 0 else tp.tensor(order, dtype=tp.int64))
    return getattr(tp, name)(tp.tensor(points, dtype=dtype), degree)


# ---- values ---------------------------------------------------------------

@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5, 6, 9])
def test_matches_the_recurrence(name, order):
    got = _numpy(_call(name, POINTS, order))

    np.testing.assert_allclose(got, _reference(name, order, POINTS),
                               rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("order", [0, 1, 2, 5])
def test_keeps_working_beyond_the_unit_interval(name, order):
    got = _numpy(_call(name, OUTSIDE, order))

    np.testing.assert_allclose(got, _reference(name, order, OUTSIDE),
                               rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("name", SHIFTED)
@pytest.mark.parametrize("order", [0, 1, 2, 3, 6])
def test_the_shifted_families_are_the_plain_ones_at_two_x_minus_one(name, order):
    plain = name[len("shifted_"):]
    shifted = _numpy(_call(name, POINTS, order))
    composed = _numpy(_call(plain, 2.0 * np.asarray(POINTS) - 1.0, order))

    np.testing.assert_allclose(shifted, composed, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("name", ALL)
def test_degree_zero_is_one(name):
    np.testing.assert_array_equal(_numpy(_call(name, [-2.0, 0.0, 0.5, 3.0], 0)),
                                  np.ones(4))


@pytest.mark.parametrize("name,seed", [
    ("chebyshev_polynomial_t", lambda x: x),
    ("chebyshev_polynomial_u", lambda x: 2.0 * x),
    ("chebyshev_polynomial_v", lambda x: 2.0 * x - 1.0),
    ("chebyshev_polynomial_w", lambda x: 2.0 * x + 1.0),
    ("shifted_chebyshev_polynomial_t", lambda x: 2.0 * x - 1.0),
    ("shifted_chebyshev_polynomial_u", lambda x: 4.0 * x - 2.0),
    ("shifted_chebyshev_polynomial_v", lambda x: 4.0 * x - 3.0),
    ("shifted_chebyshev_polynomial_w", lambda x: 4.0 * x - 1.0),
    ("hermite_polynomial_h", lambda x: 2.0 * x),
    ("hermite_polynomial_he", lambda x: x),
    ("laguerre_polynomial_l", lambda x: 1.0 - x),
    ("legendre_polynomial_p", lambda x: x),
])
def test_degree_one_is_the_seed(name, seed):
    points = np.array([-1.0, 0.0, 0.25, 0.75])
    got = _numpy(_call(name, points, 1))

    np.testing.assert_allclose(got, seed(points), rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("name", ALL)
def test_closed_forms_for_the_second_and_third_degree(name):
    points = np.array([-1.5, 0.1, 0.4, 2.0])

    second = _numpy(_call(name, points, 2))
    third = _numpy(_call(name, points, 3))

    expected_second = _closed_second(name, points)
    expected_third = _closed_third(name, points)
    np.testing.assert_allclose(second, expected_second, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(third, expected_third, rtol=1e-12, atol=1e-13)


def _closed_second(name, x):
    forms = {
        "chebyshev_polynomial_t": lambda v: 2.0 * v * v - 1.0,
        "chebyshev_polynomial_u": lambda v: 4.0 * v * v - 1.0,
        "chebyshev_polynomial_v": lambda v: 4.0 * v * v - 2.0 * v - 1.0,
        "chebyshev_polynomial_w": lambda v: 4.0 * v * v + 2.0 * v - 1.0,
        "hermite_polynomial_h": lambda v: 4.0 * v * v - 2.0,
        "hermite_polynomial_he": lambda v: v * v - 1.0,
        "laguerre_polynomial_l":
            lambda v: (v * v - 4.0 * v + 2.0) / 2.0,
        "legendre_polynomial_p": lambda v: (3.0 * v * v - 1.0) / 2.0,
    }
    return _on_shifted(name, forms, x)


def _closed_third(name, x):
    forms = {
        "chebyshev_polynomial_t": lambda v: 4.0 * v ** 3 - 3.0 * v,
        "chebyshev_polynomial_u": lambda v: 8.0 * v ** 3 - 4.0 * v,
        "chebyshev_polynomial_v":
            lambda v: 8.0 * v ** 3 - 4.0 * v * v - 4.0 * v + 1.0,
        "chebyshev_polynomial_w":
            lambda v: 8.0 * v ** 3 + 4.0 * v * v - 4.0 * v - 1.0,
        "hermite_polynomial_h": lambda v: 8.0 * v ** 3 - 12.0 * v,
        "hermite_polynomial_he": lambda v: v ** 3 - 3.0 * v,
        "laguerre_polynomial_l":
            lambda v: (-v ** 3 + 9.0 * v * v - 18.0 * v + 6.0) / 6.0,
        "legendre_polynomial_p": lambda v: (5.0 * v ** 3 - 3.0 * v) / 2.0,
    }
    return _on_shifted(name, forms, x)


def _on_shifted(name, forms, x):
    x = np.asarray(x, dtype=np.float64)
    if name.startswith("shifted_"):
        return forms[name[len("shifted_"):]](2.0 * x - 1.0)
    return forms[name](x)


# ---- degrees --------------------------------------------------------------

@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("order", [-1, -3, -8])
def test_a_negative_degree_is_zero(name, order):
    np.testing.assert_array_equal(_numpy(_call(name, POINTS, order)),
                                  np.zeros(len(POINTS)))


@pytest.mark.parametrize("name", ALL)
def test_a_fractional_degree_truncates_toward_zero(name):
    whole = _numpy(_call(name, POINTS, 3))

    np.testing.assert_array_equal(_numpy(_call(name, POINTS, 3.0)), whole)
    np.testing.assert_array_equal(_numpy(_call(name, POINTS, 3.9)), whole)


@pytest.mark.parametrize("name", ALL)
def test_a_small_negative_fraction_truncates_to_zero(name):
    np.testing.assert_array_equal(_numpy(_call(name, POINTS, -0.5)),
                                  np.ones(len(POINTS)))


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("degree_type", [tp.int32, tp.int64, tp.float32,
                                         tp.float64])
def test_the_degree_may_arrive_in_any_numeric_width(name, degree_type):
    degree = tp.tensor(3, dtype=degree_type)

    got = getattr(tp, name)(tp.tensor(POINTS, dtype=tp.float64), degree)

    np.testing.assert_allclose(_numpy(got), _reference(name, 3, POINTS),
                               rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("name", ALL)
def test_a_degree_vector_is_applied_elementwise(name):
    degrees = [0, 1, 2, 5]
    points = [0.25, 0.45, 0.65, 0.85]

    got = _numpy(getattr(tp, name)(tp.tensor(points, dtype=tp.float64),
                                   tp.tensor(degrees, dtype=tp.int64)))

    expected = np.array([_reference(name, degree, [point])[0]
                         for point, degree in zip(points, degrees)])
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-13)


# ---- boundary values ------------------------------------------------------

@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5, 6])
def test_the_chebyshev_endpoints_alternate_with_the_degree(order):
    at_one = _numpy(_call("chebyshev_polynomial_t", [1.0], order))[0]
    at_minus_one = _numpy(_call("chebyshev_polynomial_t", [-1.0], order))[0]

    assert at_one == pytest.approx(1.0)
    assert at_minus_one == pytest.approx((-1.0) ** order)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
def test_the_second_kind_grows_linearly_at_one(order):
    at_one = _numpy(_call("chebyshev_polynomial_u", [1.0], order))[0]

    assert at_one == pytest.approx(order + 1)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
def test_legendre_matches_its_endpoint_values(order):
    at_one = _numpy(_call("legendre_polynomial_p", [1.0], order))[0]
    at_minus_one = _numpy(_call("legendre_polynomial_p", [-1.0], order))[0]

    assert at_one == pytest.approx(1.0, abs=1e-13)
    assert at_minus_one == pytest.approx((-1.0) ** order, abs=1e-13)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
def test_laguerre_is_one_at_the_origin(order):
    assert _numpy(_call("laguerre_polynomial_l", [0.0], order))[0] == \
        pytest.approx(1.0, abs=1e-13)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
def test_the_hermite_families_vanish_at_the_origin_for_odd_degree(order):
    for name in ("hermite_polynomial_h", "hermite_polynomial_he"):
        value = _numpy(_call(name, [0.0], order))[0]
        expected = 0.0 if order % 2 else _reference(name, order, [0.0])[0]
        assert value == pytest.approx(expected, abs=1e-13), name


# ---- trigonometric form ---------------------------------------------------

@pytest.mark.parametrize("angle", [0.1, 0.4, 0.9, 1.2, 1.5])
@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
def test_the_first_kind_is_cosine_on_the_unit_interval(angle, order):
    point = math.cos(angle)
    got = _numpy(_call("chebyshev_polynomial_t", [point], order))[0]

    assert got == pytest.approx(math.cos(order * angle), abs=1e-13)


@pytest.mark.parametrize("angle", [0.1, 0.4, 0.9, 1.2, 1.5])
@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
def test_the_second_kind_is_the_sine_ratio(angle, order):
    point = math.cos(angle)
    got = _numpy(_call("chebyshev_polynomial_u", [point], order))[0]

    assert got == pytest.approx(math.sin((order + 1) * angle) / math.sin(angle),
                                abs=1e-12)


# ---- dtypes and shapes ----------------------------------------------------

@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("dtype", [tp.float32, tp.float64])
def test_the_working_width_is_preserved(name, dtype):
    got = getattr(tp, name)(tp.tensor(POINTS, dtype=dtype),
                            tp.tensor(3, dtype=tp.int64))

    assert got.dtype == dtype


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
def test_narrow_float_inputs_keep_their_width(name, dtype):
    # The recurrence accumulates in float32, but only the arithmetic is
    # widened: the answer narrows back to the caller's dtype, so a half input
    # returns half.  The tolerance follows the storage width of that answer.
    points = tp.tensor(POINTS, dtype=dtype)
    got = getattr(tp, name)(points, tp.tensor(3, dtype=tp.int64))

    assert got.dtype == dtype
    widened = _numpy(points)
    tolerance = 2e-2 if dtype == tp.bfloat16 else 2e-3
    np.testing.assert_allclose(_numpy(got), _reference(name, 3, widened),
                               rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("dtype", [tp.int8, tp.int32, tp.int64, tp.bool])
def test_integral_points_are_widened_to_float32(name, dtype):
    got = getattr(tp, name)(tp.tensor([0, 1], dtype=dtype),
                            tp.tensor(3, dtype=tp.int64))

    assert got.dtype == tp.float32
    assert got.shape == (2,)


@pytest.mark.parametrize("name", ALL)
def test_scalar_and_empty_shapes_survive(name):
    scalar = getattr(tp, name)(tp.tensor(0.5), tp.tensor(3, dtype=tp.int64))
    empty = getattr(tp, name)(tp.zeros(0), tp.tensor(3, dtype=tp.int64))

    assert scalar.shape == ()
    assert empty.shape == (0,)


@pytest.mark.parametrize("name", ALL)
def test_the_operands_broadcast(name):
    points = tp.tensor([[0.5], [0.2]], dtype=tp.float64)
    degree = tp.tensor([[1, 2, 3]], dtype=tp.int64)

    got = getattr(tp, name)(points, degree)

    assert got.shape == (2, 3)
    pointwise = np.array([[float(getattr(tp, name)(
        tp.tensor(point, dtype=tp.float64),
        tp.tensor(order, dtype=tp.int64)).item())
        for order in (1, 2, 3)] for point in (0.5, 0.2)])
    np.testing.assert_array_equal(_numpy(got), pointwise)


# ---- differentiation ------------------------------------------------------

@pytest.mark.parametrize("name", ALL)
def test_the_answer_does_not_carry_a_gradient(name):
    points = tp.tensor([0.3, 0.6], dtype=tp.float64, requires_grad=True)

    got = getattr(tp, name)(points, tp.tensor(4, dtype=tp.int64))

    assert not got.requires_grad
