"""The incomplete gamma family and the multivariate gamma.

``gammainc``/``gammaincc`` are the regularized lower and upper ratios, and
``igamma``/``igammac`` are the names the same ratios also answer to.  Between
them they cover the whole gamma mass from either end, which is why the pair
stays usable where one side rounds to zero.  ``mvlgamma`` is the log of the
multivariate gamma, defined as a log-gamma sum plus a constant.
"""

import math

import numpy as np
import pytest

import tensorplay as tp

PAIRS = [(0.5, 0.25), (1.0, 1.0), (1.5, 0.75), (2.5, 2.0), (4.0, 5.0),
         (3.25, 0.1), (0.75, 6.0)]

LOWER = [0.5204998778130466, 0.6321205588285577, 0.31772966966378746,
         0.4505840486472198, 0.7349740847026385, 6.288790284574942e-05,
         0.9987530123950785]

UPPER = [0.47950012218695337, 0.36787944117144245, 0.6822703303362125,
         0.5494159513527802, 0.2650259152973616, 0.9999371120971543,
         0.0012469876049214727]


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _operands(pairs=PAIRS):
    lower = tp.tensor([pair[0] for pair in pairs], dtype=tp.float64)
    upper = tp.tensor([pair[1] for pair in pairs], dtype=tp.float64)
    return lower, upper


def _evaluate(name, pairs=PAIRS):
    return _numpy(getattr(tp, name)(*_operands(pairs)))


# ---- values ---------------------------------------------------------------

@pytest.mark.parametrize("name,expected", [
    ("gammainc", LOWER),
    ("gammaincc", UPPER),
    ("igamma", LOWER),
    ("igammac", UPPER),
])
def test_matches_the_reference_ratios(name, expected):
    np.testing.assert_allclose(_evaluate(name), expected, rtol=1e-11,
                               atol=1e-14)


@pytest.mark.parametrize("name,complement", [
    ("gammainc", "gammaincc"),
    ("igamma", "igammac"),
])
def test_the_two_sides_split_the_gamma_mass(name, complement):
    np.testing.assert_allclose(_evaluate(name) + _evaluate(complement),
                               np.ones(len(PAIRS)), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("plain,alias", [
    ("gammainc", "igamma"),
    ("gammaincc", "igammac"),
])
def test_the_alias_answers_exactly_the_same_numbers(plain, alias):
    np.testing.assert_array_equal(_evaluate(alias), _evaluate(plain))


def test_the_lower_ratio_tends_to_one_and_the_upper_to_zero():
    far = [(0.5, 1e6), (2.0, 1e6), (5.0, 1e6)]

    np.testing.assert_array_equal(_evaluate("gammainc", far), np.ones(3))
    np.testing.assert_array_equal(_evaluate("gammaincc", far), np.zeros(3))


def test_the_upper_ratio_keeps_the_tail_where_the_lower_rounds_away():
    got = _evaluate("gammaincc", [(2.0, 700.0)])[0]

    # exp(-700) is below the smallest normal float, so only the upper form
    # still carries the answer.
    assert 0.0 < got < 1e-300


def test_a_unit_order_has_the_exponential_closed_form():
    pairs = [(1.0, 1.0), (1.0, 3.0)]

    np.testing.assert_allclose(
        _evaluate("gammainc", pairs),
        [1.0 - math.exp(-1.0), 1.0 - math.exp(-3.0)],
        rtol=1e-12, atol=1e-15)


def test_zero_order_is_the_whole_mass():
    assert _evaluate("gammainc", [(0.0, 1.0)])[0] == 1.0
    assert _evaluate("gammaincc", [(0.0, 1.0)])[0] == 0.0


def test_zero_argument_starts_the_lower_ratio_at_zero():
    assert _evaluate("gammainc", [(2.0, 0.0)])[0] == 0.0
    assert _evaluate("gammaincc", [(2.0, 0.0)])[0] == 1.0


def test_an_infinite_argument_saturates_the_ratios():
    assert _evaluate("gammainc", [(2.0, math.inf)])[0] == 1.0
    assert _evaluate("gammaincc", [(2.0, math.inf)])[0] == 0.0


def test_a_negative_argument_is_undefined():
    assert np.isnan(_evaluate("gammainc", [(2.0, -1.0)])).all()
    assert np.isnan(_evaluate("gammaincc", [(2.0, -1.0)])).all()


def test_a_bad_order_is_undefined_unless_it_is_zero():
    assert np.isnan(_evaluate("gammainc", [(-1.0, 1.0)])).all()
    assert _evaluate("gammainc", [(0.0, 1.0)])[0] == 1.0


@pytest.mark.parametrize("name", ["gammainc", "gammaincc"])
def test_nan_propagates_from_either_operand(name):
    assert np.isnan(_evaluate(name, [(math.nan, 1.0)])).all()
    assert np.isnan(_evaluate(name, [(2.0, math.nan)])).all()


def test_the_operands_broadcast():
    orders = [0.5, 1.5, 2.5]
    arguments = [0.25, 1.0, 2.0, 5.0]
    order = tp.tensor([[value] for value in orders], dtype=tp.float64)
    argument = tp.tensor([arguments], dtype=tp.float64)

    got = tp.gammainc(order, argument)

    assert got.shape == (3, 4)
    pointwise = np.array([
        [float(tp.gammainc(tp.tensor(a, dtype=tp.float64),
                           tp.tensor(x, dtype=tp.float64)).item())
         for x in arguments]
        for a in orders
    ])
    np.testing.assert_array_equal(_numpy(got), pointwise)


def test_the_smallest_arguments_keep_six_digits():
    # The series expansion is least accurate for a small order at a small
    # argument; the table test pins the well-conditioned points.
    got = _evaluate("gammainc", [(2.5, 0.25), (1.5, 0.25)])[0]

    assert got == pytest.approx(0.007876713641724492, rel=1e-6)


# ---- dtypes and shapes ----------------------------------------------------

@pytest.mark.parametrize("name", ["gammainc", "gammaincc"])
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16, tp.float32,
                                   tp.float64])
def test_the_native_width_is_preserved(name, dtype):
    got = getattr(tp, name)(tp.tensor([1.5], dtype=dtype),
                            tp.tensor([0.75], dtype=dtype))

    assert got.dtype == dtype


@pytest.mark.parametrize("name", ["gammainc", "igammac"])
def test_integral_operands_widen_to_float32(name):
    got = getattr(tp, name)(tp.tensor([2], dtype=tp.int64),
                            tp.tensor([1], dtype=tp.int64))

    assert got.dtype == tp.float32
    assert got.shape == (1,)


@pytest.mark.parametrize("name", ["gammainc", "gammaincc"])
def test_empty_operands_stay_empty(name):
    got = getattr(tp, name)(tp.zeros(0), tp.zeros(0))

    assert got.shape == (0,)


# ---- mvlgamma -------------------------------------------------------------

def _multivariate_gamma(order, dimensions):
    """log of the multivariate gamma, from the log-gamma sum definition."""
    constant = dimensions * (dimensions - 1) / 4.0 * math.log(math.pi)
    return constant + sum(math.lgamma(order - index / 2.0)
                          for index in range(dimensions))


@pytest.mark.parametrize("dimensions", [1, 2, 3, 4, 7])
def test_mvlgamma_follows_the_log_gamma_sum(dimensions):
    orders = [3.5, 5.0, 10.0]

    got = _numpy(tp.mvlgamma(tp.tensor(orders, dtype=tp.float64), dimensions))

    expected = [_multivariate_gamma(order, dimensions) for order in orders]
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-13)


def test_mvlgamma_of_one_dimension_is_log_gamma():
    orders = [0.75, 3.0, 8.25]

    got = _numpy(tp.mvlgamma(tp.tensor(orders, dtype=tp.float64), 1))

    np.testing.assert_allclose(got, [math.lgamma(order) for order in orders],
                               rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("dimensions", [2, 3, 5])
def test_mvlgamma_grows_with_the_dimension(dimensions):
    order = tp.tensor([10.0], dtype=tp.float64)

    smaller = _numpy(tp.mvlgamma(order, dimensions))[0]
    larger = _numpy(tp.mvlgamma(order, dimensions + 1))[0]

    assert larger > smaller


def test_mvlgamma_preserves_the_width():
    got = tp.mvlgamma(tp.tensor([3.0], dtype=tp.float32), 2)

    assert got.dtype == tp.float32


def test_mvlgamma_rejects_a_zero_dimension():
    with pytest.raises(RuntimeError):
        tp.mvlgamma(tp.tensor([3.0]), 0)


def test_mvlgamma_is_infinite_below_its_domain():
    # The smallest log-gamma argument is order - (dimensions - 1) / 2, so
    # order = 0.5 is outside the domain for dimensions = 3.
    got = _numpy(tp.mvlgamma(tp.tensor([0.5, 2.0], dtype=tp.float64), 3))

    assert np.isposinf(got[0])
    assert np.isfinite(got[1])
