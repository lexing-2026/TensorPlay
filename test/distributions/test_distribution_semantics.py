"""Semantics of the probability distribution objects.

The sampling kernels are covered elsewhere; this suite checks the parts of a
``Distribution`` that are pure mathematics: the log-density, cumulative
function, entropy, mean/variance, shape bookkeeping, and divergence. Every
expected value is computed here from its closed form, so a failure points at
the distribution wrapper rather than at a random draw.
"""

import math

import numpy as np
import pytest

import tensorplay as tp

D = tp.distributions


def _tensor(values, dtype=tp.float64):
    return tp.tensor(values, dtype=dtype)


def _numpy(value):
    return value.detach().numpy() if hasattr(value, "detach") else np.asarray(value)


def _standard_normal_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, dtype=np.float64) / math.sqrt(2.0)))


def test_normal_log_prob_matches_closed_form():
    loc = np.array([0.0, -1.5, 2.0])
    scale = np.array([1.0, 0.5, 3.0])
    value = np.array([0.5, -1.0, 3.0])

    dist = D.Normal(_tensor(loc), _tensor(scale))
    expected = -0.5 * (value - loc) ** 2 / scale**2 - np.log(scale) - 0.5 * math.log(2.0 * math.pi)

    np.testing.assert_allclose(_numpy(dist.log_prob(_tensor(value))), expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(_numpy(dist.mean), loc)
    np.testing.assert_allclose(_numpy(dist.variance), scale**2)
    np.testing.assert_allclose(_numpy(dist.stddev), scale)


def test_normal_functions_are_inverses_of_each_other():
    dist = D.Normal(_tensor(0.0), _tensor(1.0))
    quantiles = np.array([0.001, 0.25, 0.5, 0.75, 0.999])

    expected = np.array([-3.09023231, -0.67448975, 0.0, 0.67448975, 3.09023231])
    np.testing.assert_allclose(_numpy(dist.icdf(_tensor(quantiles))), expected, rtol=1e-5, atol=1e-6)

    recovered = dist.cdf(dist.icdf(_tensor(quantiles)))
    np.testing.assert_allclose(_numpy(recovered), quantiles, rtol=1e-5, atol=1e-6)

    np.testing.assert_allclose(
        _numpy(dist.cdf(_tensor([0.0, 1.0, -1.0]))),
        _standard_normal_cdf([0.0, 1.0, -1.0]),
        rtol=1e-6,
    )
    np.testing.assert_allclose(_numpy(dist.cdf(_tensor([-1e9, 1e9]))), [0.0, 1.0], atol=1e-6)


def test_normal_entropy_is_half_log_two_pi_e_times_the_scale():
    scale = np.array([0.5, 1.0, 4.0])
    dist = D.Normal(_tensor(np.zeros(3)), _tensor(scale))
    expected = np.log(scale) + 0.5 * math.log(2.0 * math.pi * math.e)
    np.testing.assert_allclose(_numpy(dist.entropy()), expected, rtol=1e-6)


def test_normal_broadcasting_uses_the_union_of_the_batch_shapes():
    loc = tp.zeros(3, 1, dtype=tp.float64)
    scale = tp.ones(1, 4, dtype=tp.float64)
    dist = D.Normal(loc, scale)

    assert tuple(dist.batch_shape) == (3, 4)
    samples = dist.sample()
    assert tuple(samples.shape) == (3, 4)
    assert tuple(dist.log_prob(tp.zeros(3, 4, dtype=tp.float64)).shape) == (3, 4)


def test_normal_expand_preserves_the_density():
    dist = D.Normal(_tensor(0.0), _tensor(1.0))
    expanded = dist.expand((5,))
    assert tuple(expanded.batch_shape) == (5,)
    assert tuple(expanded.sample().shape) == (5,)

    values = _tensor([-1.0, 0.0, 1.0])
    np.testing.assert_allclose(
        _numpy(expanded.log_prob(values[0])),
        [dist.log_prob(values[0]).item()] * 5,
        rtol=1e-12,
    )


def test_normal_sample_shape_prefixes_the_batch_shape():
    dist = D.Normal(_tensor(np.zeros(2)), _tensor(np.ones(2)))
    for shape in ((), (4,), (2, 3)):
        expected = tuple(shape) + (2,)
        assert tuple(dist.sample(shape).shape) == expected
    assert tuple(dist.sample(tp.Size([2, 3])).shape) == (2, 3, 2)


def test_bernoulli_probs_and_logits_are_equivalent():
    probs = np.array([0.1, 0.25, 0.5, 0.9])
    from_probs = D.Bernoulli(probs=_tensor(probs))
    from_logits = D.Bernoulli(logits=_tensor(np.log(probs) - np.log1p(-probs)))

    np.testing.assert_allclose(_numpy(from_logits.probs), probs, rtol=1e-10, atol=1e-12)
    ones = _tensor(np.ones(4))
    np.testing.assert_allclose(
        _numpy(from_probs.log_prob(ones)),
        _numpy(from_logits.log_prob(ones)),
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _numpy(from_probs.log_prob(_tensor(np.zeros(4)))),
        np.log1p(-probs),
        rtol=1e-10,
        atol=1e-12,
    )


def test_bernoulli_moments_and_entropy():
    probs = np.array([0.1, 0.25, 0.5, 0.9])
    dist = D.Bernoulli(probs=_tensor(probs))

    np.testing.assert_allclose(_numpy(dist.mean), probs, rtol=1e-10)
    np.testing.assert_allclose(_numpy(dist.variance), probs * (1.0 - probs), rtol=1e-10)

    expected = -(probs * np.log(probs) + (1.0 - probs) * np.log1p(-probs))
    np.testing.assert_allclose(_numpy(dist.entropy()), expected, rtol=1e-9)

    # The support is returned per batch element, so both rows repeat the
    # element they describe.
    support = _numpy(dist.enumerate_support())
    np.testing.assert_array_equal(support, np.array([[0.0] * 4, [1.0] * 4]))


def test_categorical_probs_and_logits_agree_and_sample_within_support():
    probs = np.array([0.2, 0.3, 0.5])
    from_probs = D.Categorical(probs=_tensor(probs))
    from_logits = D.Categorical(logits=_tensor(np.log(probs)))

    samples = from_probs.sample((500,))
    samples_numpy = _numpy(samples)
    assert tuple(samples_numpy.shape) == (500,)
    assert samples_numpy.min() >= 0 and samples_numpy.max() < 3

    np.testing.assert_allclose(_numpy(from_logits.probs), probs, rtol=1e-10)
    np.testing.assert_allclose(
        _numpy(from_probs.log_prob(_tensor([0, 2, 1]))),
        np.log(probs[[0, 2, 1]]),
        rtol=1e-10,
    )
    np.testing.assert_allclose(_numpy(from_probs.entropy()), -(probs * np.log(probs)).sum(), rtol=1e-9)


def test_categorical_batched_samples_take_one_draw_per_row():
    probs = _tensor([[0.2, 0.8], [0.5, 0.5], [0.9, 0.1]])
    dist = D.Categorical(probs=probs)
    assert tuple(dist.batch_shape) == (3,)
    assert tuple(dist.sample().shape) == (3,)
    assert tuple(dist.sample((4,)).shape) == (4, 3)


def test_exponential_matches_closed_form():
    rate = np.array([0.5, 1.0, 2.0])
    value = np.array([0.25, 1.0, 2.0])
    dist = D.Exponential(_tensor(rate))

    np.testing.assert_allclose(_numpy(dist.log_prob(_tensor(value))), np.log(rate) - rate * value, rtol=1e-10)
    np.testing.assert_allclose(_numpy(dist.cdf(_tensor(value))), 1.0 - np.exp(-rate * value), rtol=1e-10)
    np.testing.assert_allclose(_numpy(dist.entropy()), 1.0 - np.log(rate), rtol=1e-9)
    np.testing.assert_allclose(_numpy(dist.mean), 1.0 / rate, rtol=1e-10)
    np.testing.assert_allclose(_numpy(dist.variance), 1.0 / rate**2, rtol=1e-10)


def test_uniform_density_between_the_bounds_and_zero_outside():
    dist = D.Uniform(_tensor(0.0), _tensor(2.0), validate_args=False)

    np.testing.assert_allclose(_numpy(dist.log_prob(_tensor(1.0))), -math.log(2.0), rtol=1e-10)
    np.testing.assert_allclose(
        _numpy(dist.log_prob(_tensor([-1.0, 3.0]))),
        [-math.inf, -math.inf],
    )
    np.testing.assert_allclose(_numpy(dist.cdf(_tensor([-1.0, 1.0, 3.0]))), [0.0, 0.5, 1.0], rtol=1e-10)
    np.testing.assert_allclose(_numpy(dist.entropy()), math.log(2.0), rtol=1e-10)
    np.testing.assert_allclose(_numpy(dist.mean), 1.0, rtol=1e-10)
    np.testing.assert_allclose(_numpy(dist.variance), 1.0 / 3.0, rtol=1e-6)


def test_uniform_rejects_out_of_support_values_when_validation_is_on():
    dist = D.Uniform(_tensor(0.0), _tensor(2.0), validate_args=True)
    with pytest.raises((ValueError, RuntimeError)):
        dist.log_prob(_tensor(3.0))


def test_independent_sums_the_log_density_over_reinterpreted_dimensions():
    dist = D.Independent(D.Normal(_tensor(np.zeros(3)), _tensor(np.ones(3))), 1)
    assert tuple(dist.batch_shape) == ()
    assert tuple(dist.event_shape) == (3,)

    point = _tensor([0.5, -1.0, 2.0])
    component = D.Normal(_tensor(np.zeros(3)), _tensor(np.ones(3)))
    np.testing.assert_allclose(_numpy(dist.log_prob(point)), _numpy(component.log_prob(point)).sum(), rtol=1e-10)
    np.testing.assert_allclose(_numpy(dist.entropy()), _numpy(component.entropy()).sum(), rtol=1e-10)
    assert tuple(dist.sample().shape) == (3,)
    assert tuple(dist.sample((4,)).shape) == (4, 3)


def test_transformed_distribution_applies_the_log_determinant():
    base = D.Normal(_tensor(0.0), _tensor(1.0))
    log_normal = D.TransformedDistribution(base, [D.ExpTransform()])

    value = _tensor([0.5, 1.0, 2.0])
    expected = _numpy(base.log_prob(tp.log(value))) - _numpy(tp.log(value))
    np.testing.assert_allclose(_numpy(log_normal.log_prob(value)), expected, rtol=1e-10)

    samples = _numpy(log_normal.sample((64,)))
    assert np.all(samples > 0.0)
    np.testing.assert_allclose(_numpy(log_normal.cdf(value)), _numpy(base.cdf(tp.log(value))), rtol=1e-10)


def test_gamma_moments_and_density():
    concentration = np.array([2.0, 3.0])
    rate = np.array([3.0, 0.5])
    dist = D.Gamma(_tensor(concentration), _tensor(rate))

    np.testing.assert_allclose(_numpy(dist.mean), concentration / rate, rtol=1e-10)
    np.testing.assert_allclose(_numpy(dist.variance), concentration / rate**2, rtol=1e-10)

    value = np.array([1.0, 2.0])
    expected = (
        concentration * np.log(rate)
        - np.vectorize(math.lgamma)(concentration)
        + (concentration - 1.0) * np.log(value)
        - rate * value
    )
    np.testing.assert_allclose(_numpy(dist.log_prob(_tensor(value))), expected, rtol=1e-9, atol=1e-10)


def test_multivariate_normal_matches_its_quadratic_form():
    mean = np.array([0.0, 0.0])
    covariance = np.array([[1.0, 0.5], [0.5, 2.0]])
    dist = D.MultivariateNormal(_tensor(mean), _tensor(covariance))

    assert tuple(dist.event_shape) == (2,)
    assert tuple(dist.batch_shape) == ()
    assert tuple(dist.sample().shape) == (2,)
    assert tuple(dist.sample((5,)).shape) == (5, 2)

    point = np.array([1.0, -1.0])
    delta = point - mean
    inverse = np.linalg.inv(covariance)
    expected = -0.5 * (
        len(mean) * math.log(2.0 * math.pi)
        + np.linalg.slogdet(covariance)[1]
        + delta @ inverse @ delta
    )
    np.testing.assert_allclose(_numpy(dist.log_prob(_tensor(point))), expected, rtol=1e-9)

    expected_entropy = 0.5 * len(mean) * (1.0 + math.log(2.0 * math.pi)) + 0.5 * np.linalg.slogdet(covariance)[1]
    np.testing.assert_allclose(_numpy(dist.entropy()), expected_entropy, rtol=1e-9)


def test_kl_divergence_matches_the_analytic_expressions():
    kl = D.kl_divergence

    normal = kl(
        D.Normal(_tensor(0.0), _tensor(1.0)),
        D.Normal(_tensor(1.0), _tensor(2.0)),
    )
    np.testing.assert_allclose(_numpy(normal), math.log(2.0) + 0.25 - 0.5, rtol=1e-9)

    bernoulli = kl(
        D.Bernoulli(probs=_tensor(0.5)),
        D.Bernoulli(probs=_tensor(0.25)),
    )
    expected = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)
    np.testing.assert_allclose(_numpy(bernoulli), expected, rtol=1e-9)

    exponential = kl(
        D.Exponential(_tensor(1.0)),
        D.Exponential(_tensor(2.0)),
    )
    np.testing.assert_allclose(_numpy(exponential), math.log(0.5) + 2.0 - 1.0, rtol=1e-9)

    categorical = kl(
        D.Categorical(probs=_tensor([0.2, 0.3, 0.5])),
        D.Categorical(probs=_tensor([0.25, 0.25, 0.5])),
    )
    expected = 0.2 * math.log(0.2 / 0.25) + 0.3 * math.log(0.3 / 0.25)
    np.testing.assert_allclose(_numpy(categorical), expected, rtol=1e-9)


def test_kl_divergence_of_a_distribution_with_itself_is_zero():
    for dist in (
        D.Normal(_tensor(0.0), _tensor(2.0)),
        D.Exponential(_tensor(3.0)),
        D.Bernoulli(probs=_tensor(0.3)),
        D.Categorical(probs=_tensor([0.2, 0.8])),
    ):
        np.testing.assert_allclose(_numpy(D.kl_divergence(dist, dist)), 0.0, atol=1e-6)


def test_sampling_follows_the_global_seed():
    dist = D.Normal(_tensor(0.0), _tensor(1.0))

    tp.manual_seed(17)
    first = dist.sample((8,))
    tp.manual_seed(17)
    second = dist.sample((8,))
    np.testing.assert_array_equal(_numpy(first), _numpy(second))

    tp.manual_seed(18)
    third = dist.sample((8,))
    assert not np.array_equal(_numpy(first), _numpy(third))


def test_samples_reproduce_the_declared_moments():
    dist = D.Normal(_tensor(np.array([0.0, -2.0, 1.0, 5.0])), _tensor(np.array([1.0, 0.5, 2.0, 3.0])))
    samples = _numpy(dist.sample((20000,)))

    assert samples.shape == (20000, 4)
    np.testing.assert_allclose(samples.mean(axis=0), _numpy(dist.mean), atol=0.05)
    np.testing.assert_allclose(samples.std(axis=0), _numpy(dist.stddev), rtol=0.05)
