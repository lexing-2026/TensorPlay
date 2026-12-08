"""Closed-form checks for the distribution families and their transforms.

Every expected value comes from the density, the moments or the cumulative
function of the family under test; nothing is compared against another
runtime.  The transforms are checked by mapping a value forward, mapping it
back, and recomputing the log-volume term.
"""

import math

import numpy as np
import pytest

import tensorplay as tp

D = tp.distributions
C = D.constraints

EULER = 0.5772156649015329


def t(values):
    return tp.tensor(np.asarray(values, dtype=np.float64))


def a(value):
    return value.detach().numpy() if hasattr(value, "detach") else np.asarray(value)


def psi_integer(n):
    """Digamma at a positive integer: ``-gamma + H_{n-1}``."""
    return -EULER + sum(1.0 / k for k in range(1, n))


def lbeta(alpha, beta):
    return math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)


def bessel_i(n, x, terms=80):
    total = 0.0
    for m in range(terms):
        total += (x / 2.0) ** (2 * m + n) / (math.factorial(m) * math.gamma(m + n + 1))
    return total


def standard_normal_cdf(x):
    return 0.5 * (1.0 + math.erf(np.asarray(x, dtype=np.float64) / math.sqrt(2.0)))


# ---------------------------------------------------------------------------
# transforms
# ---------------------------------------------------------------------------


def test_exp_transform_is_invertible():
    transform = D.ExpTransform()
    values = t([-1.0, 0.0, 2.0])
    forwarded = transform(values)
    np.testing.assert_allclose(a(forwarded), np.exp(a(values)), rtol=1e-12)
    np.testing.assert_allclose(a(transform.inv(forwarded)), a(values), rtol=1e-12)
    np.testing.assert_allclose(
        a(transform.log_abs_det_jacobian(values, forwarded)), a(values), rtol=1e-12
    )


def test_sigmoid_transform_matches_its_log_det():
    transform = D.SigmoidTransform()
    values = t([-1.0, 0.0, 1.5])
    forwarded = transform(values)
    expected = 1.0 / (1.0 + np.exp(-a(values)))
    np.testing.assert_allclose(a(forwarded), expected, rtol=1e-12)
    np.testing.assert_allclose(a(transform.inv(forwarded)), a(values), rtol=1e-12)
    np.testing.assert_allclose(
        a(transform.log_abs_det_jacobian(values, forwarded)),
        np.log(expected) + np.log1p(-expected),
        rtol=1e-12,
    )


def test_tanh_transform_is_its_own_hyperbolic_map():
    transform = D.TanhTransform()
    values = t([-1.0, 0.0, 0.5])
    forwarded = transform(values)
    np.testing.assert_allclose(a(forwarded), np.tanh(a(values)), rtol=1e-12)
    np.testing.assert_allclose(
        a(transform.inv(forwarded)), a(values), rtol=1e-10, atol=1e-12
    )


def test_softplus_transform_is_the_inverse_of_log1p_exp():
    transform = D.SoftplusTransform()
    values = t([-2.0, 0.0, 2.0])
    forwarded = transform(values)
    expected = np.log1p(np.exp(a(values)))
    np.testing.assert_allclose(a(forwarded), expected, rtol=1e-12)
    np.testing.assert_allclose(a(transform.inv(forwarded)), a(values), rtol=1e-10)


def test_power_transform_scales_the_log_volume():
    exponent = 2.0
    transform = D.PowerTransform(t(exponent))
    values = t([1.0, 2.0, 3.0])
    forwarded = transform(values)
    np.testing.assert_allclose(a(forwarded), a(values) ** exponent, rtol=1e-12)
    np.testing.assert_allclose(a(transform.inv(forwarded)), a(values), rtol=1e-12)
    np.testing.assert_allclose(
        a(transform.log_abs_det_jacobian(values, forwarded)),
        math.log(exponent) + (exponent - 1.0) * np.log(a(values)),
        rtol=1e-12,
    )


def test_affine_transform_is_a_shift_and_a_scale():
    loc, scale = 2.0, 3.0
    transform = D.AffineTransform(t(loc), t(scale))
    values = t([-1.0, 0.0, 1.0])
    forwarded = transform(values)
    np.testing.assert_allclose(a(forwarded), scale * a(values) + loc, rtol=1e-12)
    np.testing.assert_allclose(a(transform.inv(forwarded)), a(values), rtol=1e-12)
    np.testing.assert_allclose(
        a(transform.log_abs_det_jacobian(values, forwarded)),
        np.full(3, math.log(scale)),
        rtol=1e-12,
    )


def test_abs_transform_maps_to_magnitudes():
    transform = D.AbsTransform()
    values = t([-2.0, 0.0, 3.0])
    forwarded = transform(values)
    np.testing.assert_allclose(a(forwarded), np.abs(a(values)), rtol=1e-12)
    # The map folds the two signs together, so it has no volume term.
    with pytest.raises(NotImplementedError):
        transform.log_abs_det_jacobian(values, forwarded)


def test_softmax_transform_normalises_the_last_dimension():
    transform = D.SoftmaxTransform()
    values = t([[0.0, 0.0], [1.0, 2.0]])
    forwarded = transform(values)
    rows = a(forwarded)
    np.testing.assert_allclose(rows.sum(axis=-1), [1.0, 1.0], rtol=1e-12)
    expected_latent = a(values) - np.log(np.exp(a(values)).sum(axis=-1, keepdims=True))
    np.testing.assert_allclose(a(transform.inv(forwarded)), expected_latent, rtol=1e-10, atol=1e-12)


def test_stick_breaking_transform_round_trips():
    transform = D.StickBreakingTransform()
    simplex_points = t([[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]])
    latent = transform.inv(simplex_points)
    np.testing.assert_allclose(a(transform(latent)), a(simplex_points), rtol=1e-10, atol=1e-12)


def test_composed_transform_applies_in_order():
    transform = D.ComposeTransform([D.ExpTransform(), D.PowerTransform(t(2.0))])
    values = t([0.0, 1.0])
    np.testing.assert_allclose(a(transform(values)), np.exp(a(values)) ** 2, rtol=1e-12)
    np.testing.assert_allclose(a(transform.inv(transform(values))), a(values), rtol=1e-10)


def test_transform_metadata_describes_the_map():
    exp = D.ExpTransform()
    assert exp.event_dim == 0
    assert exp.sign == 1
    assert exp.bijective
    assert exp.inv is not None

    affine = D.AffineTransform(t(1.0), t(-2.0))
    assert affine.sign == -1


# ---------------------------------------------------------------------------
# univariate continuous families
# ---------------------------------------------------------------------------


def test_beta_matches_closed_form():
    alpha, beta = 2.0, 3.0
    dist = D.Beta(t(alpha), t(beta))
    value = 0.4

    expected_lp = (alpha - 1) * math.log(value) + (beta - 1) * math.log1p(-value) - lbeta(alpha, beta)
    np.testing.assert_allclose(a(dist.log_prob(t(value))), expected_lp, rtol=1e-12)

    np.testing.assert_allclose(a(dist.mean), alpha / (alpha + beta), rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.variance), alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1)), rtol=1e-12
    )
    np.testing.assert_allclose(a(dist.mode), (alpha - 1) / (alpha + beta - 2), rtol=1e-12)

    expected_entropy = (
        lbeta(alpha, beta)
        - (alpha - 1) * psi_integer(2)
        - (beta - 1) * psi_integer(3)
        + (alpha + beta - 2) * psi_integer(5)
    )
    np.testing.assert_allclose(a(dist.entropy()), expected_entropy, rtol=1e-12)


def test_beta_broadcasts_batch_parameters():
    dist = D.Beta(t([2.0, 3.0]), t([3.0, 4.0]))
    assert tuple(dist.batch_shape) == (2,)
    np.testing.assert_allclose(a(dist.mean), [0.4, 3.0 / 7.0], rtol=1e-12)
    assert tuple(dist.sample((5,)).shape) == (5, 2)


def test_binomial_pmf_and_moments():
    total_count, probs = 10, 0.3
    dist = D.Binomial(total_count, probs=t(probs))

    def pmf(k):
        return (
            math.lgamma(total_count + 1)
            - math.lgamma(k + 1)
            - math.lgamma(total_count - k + 1)
            + k * math.log(probs)
            + (total_count - k) * math.log1p(-probs)
        )

    ks = [0.0, 3.0, 10.0]
    np.testing.assert_allclose(a(dist.log_prob(t(ks))), [pmf(k) for k in ks], rtol=1e-12)
    np.testing.assert_allclose(a(dist.mean), total_count * probs, rtol=1e-12)
    np.testing.assert_allclose(a(dist.variance), total_count * probs * (1 - probs), rtol=1e-12)
    np.testing.assert_allclose(a(dist.mode), 3.0, rtol=1e-12)
    assert dist.total_count == 10
    assert dist.has_enumerate_support


def test_binomial_enumerates_its_support():
    dist = D.Binomial(4, probs=t(0.5))
    np.testing.assert_array_equal(a(dist.enumerate_support()), np.arange(5, dtype=np.float64))


def test_cauchy_matches_closed_form():
    loc, scale = 0.0, 2.0
    dist = D.Cauchy(t(loc), t(scale))
    value = 1.0

    expected_lp = -math.log(math.pi * scale) - math.log1p(((value - loc) / scale) ** 2)
    np.testing.assert_allclose(a(dist.log_prob(t(value))), expected_lp, rtol=1e-12)

    expected_cdf = 0.5 + math.atan((value - loc) / scale) / math.pi
    np.testing.assert_allclose(a(dist.cdf(t(value))), expected_cdf, rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.icdf(t([0.25, 0.5, 0.75]))),
        [loc + scale * math.tan(math.pi * (q - 0.5)) for q in (0.25, 0.5, 0.75)],
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(a(dist.entropy()), math.log(4 * math.pi * scale), rtol=1e-12)
    np.testing.assert_allclose(a(dist.mode), loc, rtol=1e-12)


def test_chi2_is_a_gamma_with_half_the_degrees():
    df = 4.0
    dist = D.Chi2(t(df))
    np.testing.assert_allclose(a(dist.mean), df, rtol=1e-12)
    np.testing.assert_allclose(a(dist.variance), 2 * df, rtol=1e-12)

    value = 2.0
    gamma = D.Gamma(t(df / 2.0), t(0.5))
    np.testing.assert_allclose(a(dist.log_prob(t(value))), a(gamma.log_prob(t(value))), rtol=1e-12)

    # With an even number of degrees the survival function has a finite sum.
    expected_cdf = 1.0 - math.exp(-value / 2.0) * (1.0 + value / 2.0)
    np.testing.assert_allclose(a(dist.cdf(t(value))), expected_cdf, rtol=1e-12)


def test_continuous_bernoulli_cdf_and_icdf_are_inverses():
    dist = D.ContinuousBernoulli(t(0.4))
    probabilities = t([0.1, 0.5, 0.9])
    np.testing.assert_allclose(
        a(dist.cdf(dist.icdf(probabilities))), a(probabilities), rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(a(dist.cdf(t(0.0))), 0.0, atol=1e-12)
    np.testing.assert_allclose(a(dist.cdf(t(1.0))), 1.0, atol=1e-12)

    grid = np.linspace(0.0, 1.0, 4001)
    density = np.exp(a(dist.log_prob(t(grid))))
    cumulative = np.concatenate([[0.0], np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(grid))])
    probes = [0.1, 0.5, 0.9]
    expected = np.interp(probes, grid, cumulative)
    np.testing.assert_allclose(a(dist.cdf(t(probes))), expected, rtol=1e-4, atol=1e-4)

    mass = np.trapezoid(density, grid)
    np.testing.assert_allclose(mass, 1.0, rtol=1e-4)
    mean = np.trapezoid(grid * density, grid)
    np.testing.assert_allclose(a(dist.mean), mean, rtol=1e-4)
    second_moment = np.trapezoid(grid**2 * density, grid)
    np.testing.assert_allclose(a(dist.variance), second_moment - mean**2, rtol=1e-3)

    np.testing.assert_allclose(a(dist.support.lower_bound), 0.0)
    np.testing.assert_allclose(a(dist.support.upper_bound), 1.0)


def test_dirichlet_matches_closed_form():
    concentration = [2.0, 3.0, 4.0]
    total = sum(concentration)
    dist = D.Dirichlet(t(concentration))
    point = [0.2, 0.3, 0.5]

    expected_lp = (
        math.lgamma(total)
        - sum(math.lgamma(c) for c in concentration)
        + sum((c - 1) * math.log(p) for c, p in zip(concentration, point))
    )
    np.testing.assert_allclose(a(dist.log_prob(t(point))), expected_lp, rtol=1e-12)

    expected_mean = [c / total for c in concentration]
    np.testing.assert_allclose(a(dist.mean), expected_mean, rtol=1e-12)
    expected_variance = [c * (total - c) / (total**2 * (total + 1)) for c in concentration]
    np.testing.assert_allclose(a(dist.variance), expected_variance, rtol=1e-12)
    np.testing.assert_allclose(a(dist.mode), [1.0 / 6.0, 1.0 / 3.0, 0.5], rtol=1e-12)

    expected_entropy = (
        sum(math.lgamma(c) for c in concentration)
        - math.lgamma(total)
        + (total - 3) * psi_integer(9)
        - sum((c - 1) * psi_integer(int(c)) for c in concentration)
    )
    np.testing.assert_allclose(a(dist.entropy()), expected_entropy, rtol=1e-12)
    assert tuple(dist.event_shape) == (3,)


def test_exponential_icdf_is_the_inverse_of_the_cdf():
    rate = 2.0
    dist = D.Exponential(t(rate))
    probabilities = t([0.1, 0.5, 0.9])
    expected = -np.log1p(-a(probabilities)) / rate
    np.testing.assert_allclose(a(dist.icdf(probabilities)), expected, rtol=1e-12)
    np.testing.assert_allclose(a(dist.cdf(dist.icdf(probabilities))), a(probabilities), rtol=1e-12)


def test_fisher_snedecor_moments_and_density():
    df1, df2 = 4.0, 6.0
    dist = D.FisherSnedecor(t(df1), t(df2))
    value = 1.0

    expected_lp = (
        0.5 * (df1 * math.log(df1) + df2 * math.log(df2) - (df1 + df2) * math.log(df1 * value + df2))
        - math.log(value)
        - lbeta(df1 / 2, df2 / 2)
    )
    np.testing.assert_allclose(a(dist.log_prob(t(value))), expected_lp, rtol=1e-12)
    np.testing.assert_allclose(a(dist.mean), df2 / (df2 - 2), rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.variance),
        2 * df2**2 * (df1 + df2 - 2) / (df1 * (df2 - 2) ** 2 * (df2 - 4)),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        a(dist.mode), ((df1 - 2) * df2) / (df1 * (df2 + 2)), rtol=1e-12
    )


def test_gamma_cdf_for_integer_shape():
    shape, rate = 3.0, 2.0
    dist = D.Gamma(t(shape), t(rate))
    value = 1.5
    # P(k, rate * x) = 1 - exp(-rate * x) * sum_{n=0}^{k-1} (rate * x)^n / n!
    scaled = rate * value
    expected = 1.0 - math.exp(-scaled) * sum(scaled**n / math.factorial(n) for n in range(3))
    np.testing.assert_allclose(a(dist.cdf(t(value))), expected, rtol=1e-12)


def test_geometric_pmf_and_moments():
    probs = 0.25
    dist = D.Geometric(t(probs))

    def pmf(k):
        return math.log(probs) + k * math.log1p(-probs)

    ks = [0.0, 2.0, 5.0]
    np.testing.assert_allclose(a(dist.log_prob(t(ks))), [pmf(k) for k in ks], rtol=1e-12)
    np.testing.assert_allclose(a(dist.mean), (1 - probs) / probs, rtol=1e-12)
    np.testing.assert_allclose(a(dist.variance), (1 - probs) / probs**2, rtol=1e-12)
    np.testing.assert_allclose(a(dist.mode), 0.0)

    expected_entropy = (-(1 - probs) * math.log1p(-probs) - probs * math.log(probs)) / probs
    np.testing.assert_allclose(a(dist.entropy()), expected_entropy, rtol=1e-12)


def test_gumbel_matches_closed_form():
    loc, scale = 0.0, 1.0
    dist = D.Gumbel(t(loc), t(scale))
    value = 0.5

    expected_lp = -(value - loc) / scale - math.exp(-(value - loc) / scale) - math.log(scale)
    np.testing.assert_allclose(a(dist.log_prob(t(value))), expected_lp, rtol=1e-12)
    np.testing.assert_allclose(a(dist.cdf(t(value))), math.exp(-math.exp(-(value - loc) / scale)), rtol=1e-12)

    expected_icdf = loc - scale * math.log(-math.log(0.5))
    np.testing.assert_allclose(a(dist.icdf(t(0.5))), expected_icdf, rtol=1e-12)
    np.testing.assert_allclose(a(dist.mean), loc + EULER * scale, rtol=1e-12)
    np.testing.assert_allclose(a(dist.variance), math.pi**2 / 6 * scale**2, rtol=1e-12)
    np.testing.assert_allclose(a(dist.entropy()), math.log(scale) + EULER + 1.0, rtol=1e-12)


def test_half_cauchy_matches_closed_form():
    scale = 2.0
    dist = D.HalfCauchy(t(scale))
    value = 0.5

    expected_lp = math.log(2.0 / (math.pi * scale)) - math.log1p((value / scale) ** 2)
    np.testing.assert_allclose(a(dist.log_prob(t(value))), expected_lp, rtol=1e-12)
    np.testing.assert_allclose(a(dist.cdf(t(value))), 2.0 / math.pi * math.atan(value / scale), rtol=1e-12)
    np.testing.assert_allclose(a(dist.entropy()), math.log(2 * math.pi * scale), rtol=1e-12)


def test_half_normal_matches_closed_form():
    scale = 2.0
    dist = D.HalfNormal(t(scale))
    value = 0.5

    expected_lp = 0.5 * math.log(2.0 / math.pi) - math.log(scale) - value**2 / (2 * scale**2)
    np.testing.assert_allclose(a(dist.log_prob(t(value))), expected_lp, rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.cdf(t(value))), math.erf(value / (scale * math.sqrt(2.0))), rtol=1e-12
    )
    np.testing.assert_allclose(a(dist.mean), scale * math.sqrt(2.0 / math.pi), rtol=1e-12)
    np.testing.assert_allclose(a(dist.variance), scale**2 * (1 - 2 / math.pi), rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.entropy()), 0.5 * math.log(math.pi / 2) + 0.5 + math.log(scale), rtol=1e-12
    )


def test_inverse_gamma_matches_closed_form():
    concentration, rate = 3.0, 2.0
    dist = D.InverseGamma(t(concentration), t(rate))
    value = 1.0

    expected_lp = (
        concentration * math.log(rate)
        - math.lgamma(concentration)
        - (concentration + 1) * math.log(value)
        - rate / value
    )
    np.testing.assert_allclose(a(dist.log_prob(t(value))), expected_lp, rtol=1e-12)
    np.testing.assert_allclose(a(dist.mean), rate / (concentration - 1), rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.variance), rate**2 / ((concentration - 1) ** 2 * (concentration - 2)), rtol=1e-12
    )
    np.testing.assert_allclose(a(dist.mode), rate / (concentration + 1), rtol=1e-12)

    # Q(a, rate / x) for an integer shape has a finite sum.
    scaled = rate / value
    survival = math.exp(-scaled) * sum(scaled**n / math.factorial(n) for n in range(int(concentration)))
    np.testing.assert_allclose(a(dist.cdf(t(value))), survival, rtol=1e-12)

    expected_entropy = (
        concentration + math.log(rate) + math.lgamma(concentration)
        - (concentration + 1) * psi_integer(int(concentration))
    )
    np.testing.assert_allclose(a(dist.entropy()), expected_entropy, rtol=1e-12)


def test_kumaraswamy_matches_closed_form():
    alpha, beta = 2.0, 3.0
    dist = D.Kumaraswamy(t(alpha), t(beta))
    value = 0.4

    expected_lp = (
        math.log(alpha) + math.log(beta) + (alpha - 1) * math.log(value)
        + (beta - 1) * math.log1p(-(value**alpha))
    )
    np.testing.assert_allclose(a(dist.log_prob(t(value))), expected_lp, rtol=1e-10)

    expected_cdf = 1.0 - (1.0 - value**alpha) ** beta
    np.testing.assert_allclose(a(dist.cdf(t(value))), expected_cdf, rtol=1e-12)

    probabilities = t([0.1, 0.5, 0.9])
    expected_icdf = (1.0 - (1.0 - a(probabilities)) ** (1.0 / beta)) ** (1.0 / alpha)
    np.testing.assert_allclose(a(dist.icdf(probabilities)), expected_icdf, rtol=1e-12, atol=1e-12)

    expected_mean = beta * math.exp(lbeta(1 + 1 / alpha, beta))
    np.testing.assert_allclose(a(dist.mean), expected_mean, rtol=1e-12)
    second_moment = beta * math.exp(lbeta(1 + 2 / alpha, beta))
    np.testing.assert_allclose(
        a(dist.variance), second_moment - expected_mean**2, rtol=1e-10
    )


def test_laplace_matches_closed_form():
    loc, scale = 0.0, 2.0
    dist = D.Laplace(t(loc), t(scale))
    low, high = -1.0, 3.0

    expected_low = -math.log(2 * scale) - abs(low - loc) / scale
    expected_high = -math.log(2 * scale) - abs(high - loc) / scale
    np.testing.assert_allclose(a(dist.log_prob(t([low, high]))), [expected_low, expected_high], rtol=1e-12)

    expected_cdf_low = 0.5 * math.exp((low - loc) / scale)
    expected_cdf_high = 1.0 - 0.5 * math.exp(-(high - loc) / scale)
    np.testing.assert_allclose(a(dist.cdf(t([low, high]))), [expected_cdf_low, expected_cdf_high], rtol=1e-12)

    probabilities = t([0.1, 0.5, 0.9])
    expected_icdf = loc - scale * np.sign(a(probabilities) - 0.5) * np.log1p(-2 * np.abs(a(probabilities) - 0.5))
    np.testing.assert_allclose(a(dist.icdf(probabilities)), expected_icdf, rtol=1e-12, atol=1e-12)

    np.testing.assert_allclose(a(dist.variance), 2 * scale**2, rtol=1e-12)
    np.testing.assert_allclose(a(dist.entropy()), 1.0 + math.log(2 * scale), rtol=1e-12)


def test_log_normal_matches_closed_form():
    loc, scale = 0.0, 0.5
    dist = D.LogNormal(t(loc), t(scale))
    value = 2.0

    expected_lp = (
        -math.log(value) - math.log(scale) - 0.5 * math.log(2 * math.pi)
        - (math.log(value) - loc) ** 2 / (2 * scale**2)
    )
    np.testing.assert_allclose(a(dist.log_prob(t(value))), expected_lp, rtol=1e-12)

    probabilities = t([0.1, 0.5, 0.9])
    np.testing.assert_allclose(
        a(dist.cdf(dist.icdf(probabilities))), a(probabilities), rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(a(dist.mean), math.exp(loc + scale**2 / 2), rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.variance),
        math.exp(2 * loc + scale**2) * (math.exp(scale**2) - 1),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        a(dist.entropy()), loc + 0.5 + 0.5 * math.log(2 * math.pi * scale**2), rtol=1e-12
    )


def test_logistic_normal_is_a_transformed_normal():
    loc = [0.0, 0.0]
    scale = [1.0, 1.0]
    point = t([0.2, 0.3, 0.5])
    dist = D.LogisticNormal(t(loc), t(scale))

    assert tuple(dist.batch_shape) == ()
    assert tuple(dist.event_shape) == (3,)

    transform = dist.transforms[0]
    latent = transform.inv(point)
    expected = a(dist.base_dist.log_prob(latent)) - a(
        transform.log_abs_det_jacobian(latent, point)
    )
    np.testing.assert_allclose(a(dist.log_prob(point)), expected, rtol=1e-12)

    samples = a(dist.sample((16,)))
    assert samples.shape == (16, 3)
    np.testing.assert_allclose(samples.sum(axis=-1), np.ones(16), rtol=1e-6)
    assert np.all(samples > 0.0)


def test_negative_binomial_pmf_and_moments():
    total_count, probs = 5.0, 0.5
    dist = D.NegativeBinomial(t(total_count), t(probs))

    def pmf(k):
        return (
            math.lgamma(k + total_count)
            - math.lgamma(total_count)
            - math.lgamma(k + 1)
            + total_count * math.log(probs)
            + k * math.log1p(-probs)
        )

    ks = [0.0, 3.0, 7.0]
    np.testing.assert_allclose(a(dist.log_prob(t(ks))), [pmf(k) for k in ks], rtol=1e-12)
    np.testing.assert_allclose(a(dist.mean), total_count * (1 - probs) / probs, rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.variance), total_count * (1 - probs) / probs**2, rtol=1e-12
    )


def test_pareto_matches_closed_form():
    scale, alpha = 3.0, 2.0
    dist = D.Pareto(t(scale), t(alpha))
    value = 5.0

    expected_lp = math.log(alpha) + alpha * math.log(scale) - (alpha + 1) * math.log(value)
    np.testing.assert_allclose(a(dist.log_prob(t(value))), expected_lp, rtol=1e-12)

    np.testing.assert_allclose(a(dist.cdf(t(value))), 1.0 - (scale / value) ** alpha, rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.icdf(t(0.5))), scale * (1.0 - 0.5) ** (-1.0 / alpha), rtol=1e-12
    )
    np.testing.assert_allclose(a(dist.mean), alpha * scale / (alpha - 1), rtol=1e-12)
    np.testing.assert_allclose(a(dist.mode), scale, rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.entropy()), math.log(scale / alpha) + 1.0 + 1.0 / alpha, rtol=1e-12
    )


def test_poisson_pmf_and_moments():
    rate = 2.5
    dist = D.Poisson(t(rate))

    def pmf(k):
        return k * math.log(rate) - rate - math.lgamma(k + 1)

    ks = [0.0, 3.0, 9.0]
    np.testing.assert_allclose(a(dist.log_prob(t(ks))), [pmf(k) for k in ks], rtol=1e-12)
    np.testing.assert_allclose(a(dist.mean), rate, rtol=1e-12)
    np.testing.assert_allclose(a(dist.variance), rate, rtol=1e-12)
    np.testing.assert_allclose(a(dist.mode), 2.0, rtol=1e-12)


def test_student_t_density_and_moments():
    df = 5.0
    dist = D.StudentT(t(df))
    value = 0.5

    expected_lp = (
        math.lgamma((df + 1) / 2)
        - math.lgamma(df / 2)
        - 0.5 * math.log(df * math.pi)
        - (df + 1) / 2 * math.log1p(value**2 / df)
    )
    np.testing.assert_allclose(a(dist.log_prob(t(value))), expected_lp, rtol=1e-12)
    np.testing.assert_allclose(a(dist.mean), 0.0, atol=1e-12)
    np.testing.assert_allclose(a(dist.variance), df / (df - 2), rtol=1e-12)


def test_von_mises_log_density_is_a_cosine():
    loc, concentration = 0.0, 1.0
    dist = D.VonMises(t(loc), t(concentration))

    points = t([0.5, 1.0, -0.5])
    differences = a(dist.log_prob(points)) - a(dist.log_prob(t(loc)))
    np.testing.assert_allclose(
        differences, concentration * (np.cos(a(points) - loc) - 1.0), rtol=1e-12
    )

    expected_variance = 1.0 - bessel_i(1, concentration) / bessel_i(0, concentration)
    np.testing.assert_allclose(a(dist.variance), expected_variance, rtol=1e-7)
    np.testing.assert_allclose(a(dist.mean), loc, rtol=1e-12)


def test_weibull_matches_closed_form():
    scale, concentration = 2.0, 3.0
    dist = D.Weibull(t(scale), t(concentration))
    value = 1.0

    expected_lp = (
        math.log(concentration) - math.log(scale)
        + (concentration - 1) * math.log(value / scale)
        - (value / scale) ** concentration
    )
    np.testing.assert_allclose(a(dist.log_prob(t(value))), expected_lp, rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.cdf(t(value))), 1.0 - math.exp(-((value / scale) ** concentration)), rtol=1e-12
    )
    np.testing.assert_allclose(
        a(dist.icdf(t(0.5))), scale * (-math.log(0.5)) ** (1.0 / concentration), rtol=1e-12
    )
    np.testing.assert_allclose(a(dist.mean), scale * math.gamma(1 + 1 / concentration), rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.variance),
        scale**2 * (math.gamma(1 + 2 / concentration) - math.gamma(1 + 1 / concentration) ** 2),
        rtol=1e-12,
    )


# ---------------------------------------------------------------------------
# discrete multivariate families
# ---------------------------------------------------------------------------


def test_multinomial_pmf_and_moments():
    total_count = 10
    probs = [0.2, 0.3, 0.5]
    counts = [2.0, 3.0, 5.0]
    dist = D.Multinomial(total_count, probs=t(probs))

    expected_lp = (
        math.lgamma(total_count + 1)
        - sum(math.lgamma(c + 1) for c in counts)
        + sum(c * math.log(p) for c, p in zip(counts, probs))
    )
    np.testing.assert_allclose(a(dist.log_prob(t(counts))), expected_lp, rtol=1e-12)

    np.testing.assert_allclose(a(dist.mean), [total_count * p for p in probs], rtol=1e-12)
    np.testing.assert_allclose(
        a(dist.variance), [total_count * p * (1 - p) for p in probs], rtol=1e-12
    )
    assert tuple(dist.event_shape) == (3,)
    assert dist.total_count == total_count

    draws = a(dist.sample((32,)))
    np.testing.assert_allclose(draws.sum(axis=-1), np.full(32, total_count), atol=1e-6)


def test_one_hot_categorical_matches_categorical():
    probs = [0.2, 0.3, 0.5]
    dist = D.OneHotCategorical(probs=t(probs))
    categorical = D.Categorical(probs=t(probs))

    for index in range(3):
        one_hot = np.zeros(3)
        one_hot[index] = 1.0
        np.testing.assert_allclose(
            a(dist.log_prob(t(one_hot))),
            a(categorical.log_prob(t(float(index)))),
            rtol=1e-12,
        )

    np.testing.assert_allclose(a(dist.mean), probs, rtol=1e-12)
    np.testing.assert_allclose(a(dist.variance), [p * (1 - p) for p in probs], rtol=1e-12)
    np.testing.assert_allclose(a(dist.mode), [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(a(dist.enumerate_support()), np.eye(3))
    assert tuple(dist.event_shape) == (3,)


# ---------------------------------------------------------------------------
# matrix-variate families
# ---------------------------------------------------------------------------


def test_wishart_moments_and_density():
    df = 4.0
    covariance = np.eye(2)
    dist = D.Wishart(t(df), t(covariance))

    np.testing.assert_allclose(a(dist.mean), df * covariance, rtol=1e-12)
    np.testing.assert_allclose(a(dist.variance), [[8.0, 4.0], [4.0, 8.0]], rtol=1e-12)

    point = np.eye(2)
    # log p(X) with the Wishart normaliser for a two-dimensional matrix.
    log_normaliser = (
        math.lgamma(df / 2)
        + math.lgamma(df / 2 - 0.5)
        + (2 * (2 - 1) / 4) * math.log(math.pi)
    )
    expected = np.linalg.slogdet(point)[1] * 0 - 0.5 * np.trace(covariance) * 1
    expected -= df * 2 / 2 * math.log(2)
    expected -= log_normaliser
    np.testing.assert_allclose(a(dist.log_prob(t(point))), expected, rtol=1e-12)


def test_wishart_samples_are_symmetric_positive_definite():
    dist = D.Wishart(t(6.0), t(np.eye(2)))
    samples = a(dist.sample((8,)))
    assert samples.shape == (8, 2, 2)
    np.testing.assert_allclose(samples, np.swapaxes(samples, -1, -2), atol=1e-5)
    for matrix in samples:
        assert np.all(np.linalg.eigvalsh(matrix) > 0.0)


def test_lkj_cholesky_density_scales_with_the_correlation():
    for eta in (1.5, 2.0, 3.0):
        dist = D.LKJCholesky(2, t(eta))
        correlation = 0.5
        factor = np.array([[1.0, 0.0], [correlation, math.sqrt(1 - correlation**2)]])
        difference = a(dist.log_prob(t(factor))) - a(dist.log_prob(t(np.eye(2))))
        expected = (eta - 1.0) * math.log(1 - correlation**2)
        np.testing.assert_allclose(difference, expected, rtol=1e-12)


def test_lkj_samples_are_valid_cholesky_factors():
    dist = D.LKJCholesky(3, t(2.0))
    samples = a(dist.sample((6,)))
    assert samples.shape == (6, 3, 3)
    for factor in samples:
        np.testing.assert_allclose(np.triu(factor, 1), np.zeros((3, 3)), atol=1e-6)
        assert np.all(np.diag(factor) > 0.0)
        product = factor @ factor.T
        assert np.all(np.linalg.eigvalsh(product) > 0.0)
        np.testing.assert_allclose(np.diag(product), np.ones(3), atol=1e-5)


def test_multivariate_normal_covariance_and_kl():
    mean = np.array([0.0, 0.0])
    covariance = np.array([[1.0, 0.5], [0.5, 2.0]])
    dist = D.MultivariateNormal(t(mean), t(covariance))
    np.testing.assert_allclose(a(dist.covariance_matrix), covariance, rtol=1e-12)

    other_mean = np.array([1.0, -1.0])
    other_covariance = np.array([[2.0, 0.1], [0.1, 1.0]])
    other = D.MultivariateNormal(t(other_mean), t(other_covariance))

    delta = other_mean - mean
    inverse = np.linalg.inv(other_covariance)
    expected = 0.5 * (
        np.trace(inverse @ covariance)
        + delta @ inverse @ delta
        - 2.0
        + np.linalg.slogdet(other_covariance)[1]
        - np.linalg.slogdet(covariance)[1]
    )
    np.testing.assert_allclose(a(D.kl_divergence(dist, other)), expected, rtol=1e-10)


def test_low_rank_multivariate_normal_matches_the_full_covariance():
    mean = np.array([0.0, 0.0])
    factor = np.array([[0.5], [0.5]])
    diagonal = np.array([1.0, 2.0])
    dist = D.LowRankMultivariateNormal(t(mean), t(factor), t(diagonal))

    expected_covariance = factor @ factor.T + np.diag(diagonal)
    np.testing.assert_allclose(a(dist.covariance_matrix), expected_covariance, rtol=1e-12)

    full = D.MultivariateNormal(t(mean), t(expected_covariance))
    point = t([0.5, -0.5])
    np.testing.assert_allclose(a(dist.log_prob(point)), a(full.log_prob(point)), rtol=1e-10)
    np.testing.assert_allclose(a(dist.entropy()), a(full.entropy()), rtol=1e-10)


def test_mixture_same_family_sums_the_weighted_densities():
    weights = [0.25, 0.75]
    locations = [-1.0, 2.0]
    scales = [0.5, 1.0]
    dist = D.MixtureSameFamily(
        D.Categorical(probs=t(weights)), D.Normal(t(locations), t(scales))
    )

    value = 0.0
    components = [
        math.log(w)
        - 0.5 * ((value - loc) / scale) ** 2
        - math.log(scale)
        - 0.5 * math.log(2 * math.pi)
        for w, loc, scale in zip(weights, locations, scales)
    ]
    np.testing.assert_allclose(
        a(dist.log_prob(t(value))), np.logaddexp(components[0], components[1]), rtol=1e-12
    )

    np.testing.assert_allclose(a(dist.mean), 1.25, rtol=1e-12)
    np.testing.assert_allclose(a(dist.variance), 2.5, rtol=1e-12)

    expected_cdf = sum(w * standard_normal_cdf((value - loc) / scale) for w, loc, scale in zip(weights, locations, scales))
    np.testing.assert_allclose(a(dist.cdf(t(value))), expected_cdf, rtol=1e-12)


# ---------------------------------------------------------------------------
# shape, support and dispatch bookkeeping
# ---------------------------------------------------------------------------


def test_batched_distributions_prefix_the_sample_shape():
    dist = D.Normal(t([0.0, -2.0]), t([1.0, 0.5]))
    assert tuple(dist.batch_shape) == (2,)
    for shape in ((), (3,), (2, 4)):
        assert tuple(dist.sample(shape).shape) == tuple(shape) + (2,)

    expanded = dist.expand((5, 2))
    assert tuple(expanded.batch_shape) == (5, 2)
    assert tuple(expanded.sample().shape) == (5, 2)


def test_has_rsample_flags():
    reparameterised = (
        D.Normal(t(0.0), t(1.0)),
        D.Beta(t(2.0), t(3.0)),
        D.Gamma(t(2.0), t(3.0)),
        D.Dirichlet(t([2.0, 3.0])),
        D.MultivariateNormal(t([0.0, 0.0]), t(np.eye(2))),
        D.Wishart(t(4.0), t(np.eye(2))),
    )
    for dist in reparameterised:
        assert dist.has_rsample

    score_only = (
        D.Bernoulli(probs=t(0.3)),
        D.Categorical(probs=t([0.2, 0.8])),
        D.Binomial(4, probs=t(0.5)),
        D.Geometric(t(0.25)),
        D.Poisson(t(2.0)),
        D.Multinomial(4, probs=t([0.2, 0.8])),
        D.LKJCholesky(2, t(2.0)),
    )
    for dist in score_only:
        assert not dist.has_rsample


def test_support_of_common_families():
    beta = D.Beta(t(2.0), t(3.0)).support
    np.testing.assert_allclose(a(beta.lower_bound), 0.0)
    np.testing.assert_allclose(a(beta.upper_bound), 1.0)

    pareto = D.Pareto(t(3.0), t(2.0)).support
    np.testing.assert_array_equal(a(pareto.check(t([2.0, 4.0]))), [False, True])

    poisson = D.Poisson(t(2.0)).support
    np.testing.assert_array_equal(a(poisson.check(t([0.0, 1.5, -1.0]))), [True, False, False])

    mvn = D.MultivariateNormal(t([0.0, 0.0]), t(np.eye(2))).support
    assert mvn.check(t([1.0, 2.0]))


def test_enumerate_support_for_discrete_families():
    bernoulli = D.Bernoulli(probs=t([0.2, 0.8]))
    np.testing.assert_array_equal(a(bernoulli.enumerate_support()), [[0.0, 0.0], [1.0, 1.0]])

    categorical = D.Categorical(probs=t([0.2, 0.3, 0.5]))
    np.testing.assert_array_equal(a(categorical.enumerate_support()), [0.0, 1.0, 2.0])

    one_hot = D.OneHotCategorical(probs=t([0.2, 0.3, 0.5]))
    np.testing.assert_array_equal(a(one_hot.enumerate_support()), np.eye(3))


def test_constraints_check_membership():
    np.testing.assert_array_equal(a(C.real.check(t([1.0, -1.0]))), [True, True])
    np.testing.assert_array_equal(a(C.positive.check(t([1.0, -1.0]))), [True, False])
    np.testing.assert_array_equal(
        a(C.unit_interval.check(t([0.0, 0.5, 1.5]))), [True, True, False]
    )
    np.testing.assert_array_equal(
        a(C.simplex.check(t([[0.5, 0.5], [0.2, 0.2]]))), [True, False]
    )
    np.testing.assert_array_equal(
        a(C.interval(t(0.0), t(1.0)).check(t([0.5, 2.0]))), [True, False]
    )
    np.testing.assert_array_equal(
        a(C.integer_interval(0, 3).check(t([0.0, 2.0, 3.0, 4.0, 1.5]))),
        [True, True, True, False, False],
    )
    np.testing.assert_array_equal(a(C.one_hot.check(t([[1.0, 0.0], [0.5, 0.5]]))), [True, False])
    np.testing.assert_array_equal(
        a(C.positive_definite.check(t([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 2.0], [2.0, 1.0]]]))),
        [True, False],
    )
    np.testing.assert_array_equal(
        a(C.lower_cholesky.check(t([[[1.0, 0.0], [2.0, 1.0]], [[1.0, 2.0], [0.0, 1.0]]]))),
        [True, False],
    )
    np.testing.assert_array_equal(
        a(C.cat([C.positive, C.positive]).check(t([[1.0, 2.0], [1.0, -1.0]]))),
        [[True, True], [True, False]],
    )


def test_kl_divergence_for_continuous_families():
    gamma = D.kl_divergence(D.Gamma(t(2.0), t(1.0)), D.Gamma(t(3.0), t(2.0)))
    expected_gamma = (
        2 * math.log(1.0) - 3 * math.log(2.0) - math.lgamma(2.0) + math.lgamma(3.0)
        + (2.0 - 3.0) * psi_integer(2) - 2.0 + 2.0 * 2.0
    )
    np.testing.assert_allclose(a(gamma), expected_gamma, rtol=1e-12)

    laplace = D.kl_divergence(D.Laplace(t(0.0), t(1.0)), D.Laplace(t(1.0), t(2.0)))
    expected_laplace = math.log(2.0) + 0.5 + 0.5 * math.exp(-1.0) - 1.0
    np.testing.assert_allclose(a(laplace), expected_laplace, rtol=1e-12)

    cauchy = D.kl_divergence(D.Cauchy(t(0.0), t(1.0)), D.Cauchy(t(1.0), t(2.0)))
    expected_cauchy = math.log((1.0 + 2.0) ** 2 + 1.0) - math.log(4.0 * 1.0 * 2.0)
    np.testing.assert_allclose(a(cauchy), expected_cauchy, rtol=1e-12)

    half_normal = D.kl_divergence(D.HalfNormal(t(1.0)), D.HalfNormal(t(2.0)))
    np.testing.assert_allclose(a(half_normal), math.log(2.0) + 0.125 - 0.5, rtol=1e-12)

    uniform = D.kl_divergence(D.Uniform(t(0.0), t(1.0)), D.Uniform(t(0.0), t(2.0)))
    np.testing.assert_allclose(a(uniform), math.log(2.0), rtol=1e-12)

    poisson = D.kl_divergence(D.Poisson(t(1.0)), D.Poisson(t(2.0)))
    np.testing.assert_allclose(a(poisson), math.log(0.5) + 1.0, rtol=1e-12)


def test_kl_divergence_for_beta_matches_closed_form():
    alpha1, beta1, alpha2, beta2 = 2.0, 3.0, 3.0, 3.0
    got = D.kl_divergence(D.Beta(t(alpha1), t(beta1)), D.Beta(t(alpha2), t(beta2)))

    expected = (
        lbeta(alpha2, beta2) - lbeta(alpha1, beta1)
        + (alpha1 - alpha2) * psi_integer(2)
        + (beta1 - beta2) * psi_integer(3)
        + (alpha2 - alpha1 + beta2 - beta1) * psi_integer(5)
    )
    np.testing.assert_allclose(a(got), expected, rtol=1e-12)


def test_kl_divergence_rejects_unsupported_pairs():
    with pytest.raises(NotImplementedError):
        D.kl_divergence(
            D.Multinomial(4, probs=t([0.2, 0.8])),
            D.Multinomial(4, probs=t([0.5, 0.5])),
        )


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def test_negative_scale_is_rejected():
    with pytest.raises(ValueError):
        D.Normal(t(0.0), t(-1.0), validate_args=True)
    with pytest.raises(ValueError):
        D.HalfNormal(t(-1.0), validate_args=True)
    with pytest.raises(ValueError):
        D.Weibull(t(-1.0), t(2.0), validate_args=True)


def test_non_positive_concentration_is_rejected():
    with pytest.raises(ValueError):
        D.Dirichlet(t([0.0, 1.0]), validate_args=True)
    with pytest.raises(ValueError):
        D.Beta(t(0.0), t(1.0), validate_args=True)


def test_non_integral_total_count_is_rejected():
    with pytest.raises(ValueError):
        D.Binomial(t(10.5), probs=t(0.3), validate_args=True)
    with pytest.raises(NotImplementedError):
        D.Multinomial(t(10.0), probs=t([0.2, 0.8]))


def test_independent_rejects_too_many_reinterpreted_dims():
    with pytest.raises(ValueError):
        D.Independent(D.Normal(t(np.zeros(3)), t(np.ones(3))), 2)


def test_mixture_requires_matching_component_count():
    with pytest.raises(ValueError):
        D.MixtureSameFamily(
            D.Categorical(probs=t([0.2, 0.3, 0.5])),
            D.Normal(t([0.0, 1.0]), t([1.0, 1.0])),
        )


def test_matrix_variates_reject_the_wrong_event_shape():
    with pytest.raises(ValueError):
        D.LKJCholesky(2, t(2.0)).log_prob(t(np.eye(3)))
    with pytest.raises(ValueError):
        D.MultivariateNormal(t([0.0, 0.0]), t([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError):
        D.Wishart(t(4.0), t([[1.0, 2.0], [2.0, 1.0]]))


def test_values_outside_the_support_are_rejected():
    with pytest.raises((ValueError, RuntimeError)):
        D.Pareto(t(3.0), t(2.0), validate_args=True).log_prob(t(2.0))
    with pytest.raises((ValueError, RuntimeError)):
        D.Uniform(t(0.0), t(2.0), validate_args=True).log_prob(t(3.0))


def test_expand_rejects_a_negative_or_mismatched_shape():
    scalar = D.Normal(t(0.0), t(1.0))
    with pytest.raises((ValueError, RuntimeError)):
        scalar.expand((-1,))

    batched = D.Normal(t([0.0, 1.0]), t([1.0, 1.0]))
    with pytest.raises((ValueError, RuntimeError)):
        batched.expand((3,))
    assert tuple(scalar.expand((3,)).batch_shape) == (3,)
