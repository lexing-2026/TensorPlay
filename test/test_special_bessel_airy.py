"""Bessel, Airy and gamma-family special functions.

The family splits into three groups that behave differently outside their
domain: ``bessel_y*`` and ``modified_bessel_k*`` are singular at zero and
undefined below it, ``airy_ai`` is finite everywhere with a different shape
on each side of the origin, and the exponentially scaled forms exist so the
large-argument answer stays inside the float range.  The tables below carry
reference values with enough digits to pin the float64 result.
"""

import math

import numpy as np
import pytest

import tensorplay as tp

POINTS = [0.25, 0.5, 1.0, 1.5, 2.5, 3.75]

REFERENCE = {
    "airy_ai": [0.2911639543485452, 0.23169360648083343,
                0.13529241631288147, 0.07174949700810529,
                0.015725923380470484, 0.001580071717921013],
    "bessel_j0": [0.9844359292958528, 0.938469807240813,
                  0.7651976865579665, 0.5118276717359181,
                  -0.04838377646819804, -0.4014060549361744],
    "bessel_j1": [0.12402597732272692, 0.24226845767487387,
                  0.44005058574493355, 0.5579365079100997,
                  0.497094102464274, 0.03322934912967973],
    "bessel_y0": [-0.9315730249300588, -0.4445187335067066,
                  0.08825696421567697, 0.38244892379775886,
                  0.498070359615232, 0.08525675697736312],
    "bessel_y1": [-2.7041052293152825, -1.4714723926702433,
                  -0.7812128213002888, -0.41230862697391135,
                  0.14591813796678577, 0.41586877934522737],
    "modified_bessel_i0": [1.015686141223608, 1.0634833707413234,
                           1.2660658777520082, 1.6467231897728907,
                           3.289839144050123, 9.118945860844567],
    "modified_bessel_i1": [0.12597910894546785, 0.25789430539089636,
                           0.5651591039924851, 0.9816664285779079,
                           2.5167162452886984, 7.780015229824416],
    "modified_bessel_k0": [1.5415067512483027, 0.9244190712276656,
                           0.42102443824070823, 0.21380556264752565,
                           0.062347553200366196, 0.014774250877128702],
    "modified_bessel_k1": [3.747025974440712, 1.6564411200033007,
                           0.6019072301972346, 0.2773878004568438,
                           0.07389081634774705, 0.016638191754688905],
    "scaled_modified_bessel_k0": [1.9793338485985683, 1.5241093857739092,
                                  1.1444630798068947, 0.9582100532948961,
                                  0.7595486903280997, 0.628217133035889],
    "scaled_modified_bessel_k1": [4.811276588171025, 2.7310097082117855,
                                  1.636153486263258, 1.2431658735525528,
                                  0.9001744239078779, 0.7074739159338954],
    "i0": [1.015686141223608, 1.0634833707413234, 1.2660658777520082,
           1.6467231897728907, 3.289839144050123, 9.118945860844567],
    "i0e": [0.7910171621397195, 0.64503527044915, 0.46575960759364043,
            0.36743360905415834, 0.27004644161220276,
            0.2144570512300487],
    "i1": [0.12597910894546785, 0.25789430539089636, 0.5651591039924851,
           0.9816664285779079, 2.5167162452886984, 7.780015229824416],
    "i1e": [0.0981126286973682, 0.15642080318487173, 0.2079104153497085,
            0.21903938742092574, 0.20658464953126654,
            0.1829684209308909],
    "spherical_bessel_j0": [0.9896158370180917, 0.958851077208406,
                            0.8414709848078965, 0.6649966577360363,
                            0.23938885764158263, -0.152416351664625],
    "erfc": [0.7236736098317631, 0.4795001221869535, 0.15729920705028516,
             0.03389485352468927, 0.00040695201744495886,
             1.1372725656979664e-07],
    "lgamma": [1.2880225246980774, 0.5723649429247, 0.0,
               -0.12078223763524526, 0.2846828704729192,
               1.4868155785934172],
    "digamma": [-4.2274535333762655, -1.9635100260214235,
                -0.5772156649015329, 0.03648997397857652,
                0.7031566406452432, 1.1825373886117962],
}


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _values(name, points=POINTS):
    return _numpy(getattr(tp, name)(tp.tensor(points, dtype=tp.float64)))


# ---- values ---------------------------------------------------------------

@pytest.mark.parametrize("name,expected", REFERENCE.items())
def test_matches_the_reference_table(name, expected):
    np.testing.assert_allclose(_values(name), expected, rtol=1e-9, atol=1e-11)


def test_airy_ai_on_the_negative_side():
    got = _values("airy_ai", [-1.0, -3.0, -5.0])

    # The oscillating branch is a different expansion; away from its worst
    # point (x = -2.5) it still holds about eight digits.
    np.testing.assert_allclose(
        got, [0.5355608832923522, -0.37881429367765824,
              0.3507610090241142], rtol=1e-7, atol=1e-9)


def test_airy_ai_stays_accurate_across_the_expansion_switch():
    # The oscillating side is evaluated by a different expansion than the
    # decaying side; the worst relative error sits around x = -2.5.
    got = _values("airy_ai", [-2.5])[0]

    assert got == pytest.approx(-0.11232506769296623, rel=5e-6)


@pytest.mark.parametrize("name", ["bessel_j0", "modified_bessel_i0", "i0",
                                  "i0e"])
def test_the_first_kind_starts_at_one(name):
    assert _values(name, [0.0])[0] == pytest.approx(1.0, rel=1e-12)


def test_spherical_bessel_j0_is_one_at_the_removable_singularity():
    assert _values("spherical_bessel_j0", [0.0])[0] == 1.0


def test_i1e_starts_at_zero():
    assert _values("i1e", [0.0])[0] == 0.0


def test_second_kind_is_singular_at_zero():
    for name in ("bessel_y0", "bessel_y1"):
        assert np.isneginf(_values(name, [0.0])).all(), name
    for name in ("modified_bessel_k0", "modified_bessel_k1"):
        assert np.isposinf(_values(name, [0.0])).all(), name


def test_second_kind_is_undefined_below_zero():
    for name in ("bessel_y0", "bessel_y1", "modified_bessel_k0",
                 "modified_bessel_k1", "scaled_modified_bessel_k0",
                 "scaled_modified_bessel_k1"):
        assert np.isnan(_values(name, [-1.0])).all(), name


def test_erfc_keeps_the_far_tail():
    # exp(-676) is far below the smallest normal float, so only a direct
    # erfc evaluation can still answer.
    got = _values("erfc", [26.0])[0]

    assert 5.66e-296 < got < 5.67e-296


def test_erfinv_is_unbounded_at_the_ends_of_its_domain():
    low, high = _values("erfinv", [-1.0, 1.0])

    assert np.isneginf(low) and np.isposinf(high)


def test_erfinv_is_nan_outside_its_domain():
    assert np.isnan(_values("erfinv", [-1.5, 1.5, 3.75])).all()


def test_lgamma_is_infinite_at_the_pole():
    assert np.isposinf(_values("lgamma", [0.0])).all()


def test_lgamma_folds_the_sign_into_the_absolute_value():
    got = _values("lgamma", [-0.5, -1.5])

    np.testing.assert_allclose(got, [1.2655121234846454, 0.8600470155393567],
                               rtol=1e-9, atol=1e-11)


def test_digamma_is_negative_infinite_at_zero():
    assert np.isneginf(_values("digamma", [0.0])).all()


def test_scaled_forms_survive_what_the_plain_forms_overflow():
    large = [1000.0]

    assert np.isposinf(_values("i0", large)).all()
    assert np.isfinite(_values("i0e", large)).all()
    assert _values("modified_bessel_k0", large)[0] == 0.0
    assert _values("scaled_modified_bessel_k0", large)[0] > 0.0


def test_scaled_forms_decay_like_the_inverse_square_root():
    arguments = [1000.0, 10000.0]
    values = _values("scaled_modified_bessel_k0", arguments)

    for value, argument in zip(values, arguments):
        expected = math.sqrt(math.pi / (2.0 * argument))
        assert value == pytest.approx(expected, rel=1e-3)


# ---- the two-argument members ---------------------------------------------

def test_zeta_matches_the_hurwitz_series():
    got = _numpy(tp.zeta(tp.tensor([2.5, 3.0], dtype=tp.float64),
                         tp.tensor([2.0, 0.5], dtype=tp.float64)))

    np.testing.assert_allclose(got, [0.34148725725091705, 8.414398322117158],
                               rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize("order,expected", [
    (0, [0.03648997397857652, 0.7031566406452432]),
    (1, [0.9348022005446793, 0.4903577561002349]),
    (2, [-0.8287966442343201, -0.23620405164172736]),
])
def test_polygamma_matches_the_reference(order, expected):
    got = _numpy(tp.polygamma(order,
                              tp.tensor([1.5, 2.5], dtype=tp.float64)))

    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-11)


# ---- dtypes and shapes ----------------------------------------------------

@pytest.mark.parametrize("name", list(REFERENCE))
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16, tp.float32,
                                   tp.float64])
def test_the_native_width_is_preserved(name, dtype):
    got = getattr(tp, name)(tp.tensor([0.5], dtype=dtype))

    assert got.dtype == dtype


@pytest.mark.parametrize("name", ["airy_ai", "bessel_j0",
                                  "modified_bessel_k1", "i1e"])
def test_integral_input_widens_to_float32(name):
    got = getattr(tp, name)(tp.tensor([1, 2], dtype=tp.int64))

    assert got.dtype == tp.float32


@pytest.mark.parametrize("name", list(REFERENCE))
def test_empty_and_scalar_shapes_survive(name):
    assert getattr(tp, name)(tp.zeros(0)).shape == (0,)
    assert getattr(tp, name)(tp.tensor(0.5)).shape == ()


@pytest.mark.parametrize("name", ["bessel_j0", "bessel_y0",
                                  "modified_bessel_k0", "i1e",
                                  "spherical_bessel_j0", "airy_ai"])
def test_nan_input_propagates(name):
    got = _values(name, [float("nan")])

    assert np.isnan(got).all()


# ---- the special namespace ------------------------------------------------

ALIASED = [name for name in REFERENCE if hasattr(tp, "special_" + name)]


@pytest.mark.parametrize("name", ALIASED)
def test_special_namespace_forwards_to_the_plain_name(name):
    points = tp.tensor([0.5, 1.3], dtype=tp.float64)

    plain = getattr(tp, name)(points)
    aliased = getattr(tp, "special_" + name)(points)

    np.testing.assert_array_equal(_numpy(aliased), _numpy(plain))


def test_special_zeta_and_polygamma_forward_to_the_plain_names():
    lower = tp.tensor([2.5], dtype=tp.float64)
    order = tp.tensor(2.0, dtype=tp.float64)

    np.testing.assert_array_equal(_numpy(tp.special_zeta(lower, order)),
                                  _numpy(tp.zeta(lower, order)))
    np.testing.assert_array_equal(
        _numpy(tp.special_polygamma(2, lower)),
        _numpy(tp.polygamma(2, lower)))


# ---- derivatives ----------------------------------------------------------

def _gradient(name, values):
    tensor = tp.tensor(list(values), dtype=tp.float64, requires_grad=True)
    getattr(tp, name)(tensor).sum().backward()
    return _numpy(tensor.grad)


GRADIENT_POINTS = [0.7, 1.3, 2.9]


@pytest.mark.parametrize("name,expected", [
    ("bessel_j0", lambda x: -tp.bessel_j1(x)),
    ("bessel_j1", lambda x: tp.bessel_j0(x) - tp.bessel_j1(x) / x),
    ("bessel_y0", lambda x: -tp.bessel_y1(x)),
    ("bessel_y1", lambda x: tp.bessel_y0(x) - tp.bessel_y1(x) / x),
    ("modified_bessel_i0", lambda x: tp.modified_bessel_i1(x)),
    ("modified_bessel_i1",
     lambda x: tp.modified_bessel_i0(x) - tp.modified_bessel_i1(x) / x),
    ("modified_bessel_k0", lambda x: -tp.modified_bessel_k1(x)),
    ("modified_bessel_k1",
     lambda x: -tp.modified_bessel_k0(x) - tp.modified_bessel_k1(x) / x),
    ("i0", lambda x: tp.i1(x)),
    ("i1", lambda x: tp.i0(x) - tp.i1(x) / x),
    ("i0e", lambda x: tp.i1e(x) - tp.i0e(x)),
    ("i1e", lambda x: tp.i0e(x) - tp.i1e(x) / x - tp.i1e(x)),
])
def test_the_derivative_follows_the_bessel_identities(name, expected):
    points = tp.tensor(GRADIENT_POINTS, dtype=tp.float64)

    np.testing.assert_allclose(_gradient(name, GRADIENT_POINTS),
                               _numpy(expected(points)),
                               rtol=1e-10, atol=1e-12)


def test_erfc_derivative_is_the_gaussian_kernel():
    points = tp.tensor(GRADIENT_POINTS, dtype=tp.float64)
    expected = -2.0 / math.sqrt(math.pi) * tp.exp(-points * points)

    np.testing.assert_allclose(_gradient("erfc", GRADIENT_POINTS),
                               _numpy(expected), rtol=1e-9, atol=1e-12)


def test_erfinv_derivative_inverts_the_gaussian_cdf():
    points = [0.1, 0.5, 0.9]
    tensor = tp.tensor(points, dtype=tp.float64)

    np.testing.assert_allclose(
        _gradient("erfinv", points),
        _numpy(math.sqrt(math.pi) / 2.0 * tp.exp(tp.erfinv(tensor) ** 2)),
        rtol=1e-9, atol=1e-12)


def test_lgamma_derivative_is_digamma():
    points = tp.tensor(GRADIENT_POINTS, dtype=tp.float64)

    np.testing.assert_allclose(_gradient("lgamma", GRADIENT_POINTS),
                               _numpy(tp.digamma(points)),
                               rtol=1e-10, atol=1e-12)


def test_digamma_derivative_is_trigamma():
    points = tp.tensor(GRADIENT_POINTS, dtype=tp.float64)

    np.testing.assert_allclose(_gradient("digamma", GRADIENT_POINTS),
                               _numpy(tp.polygamma(1, points)),
                               rtol=1e-10, atol=1e-12)
