"""Shape, vectorization and closed-form contracts across distribution families.

The density and moment formulas for each family live in the sibling suites.
This suite focuses on the bookkeeping around them: which dimensions are batch
dimensions and which are event dimensions, how a vectorized parameter list
shapes a result, the additional ``cdf``/``icdf``/``entropy``/``kl`` closed
forms, and the lazy-property and transform-cache behavior.
"""

import math

import pytest

import tensorplay as tp
from tensorplay.distributions import (
    Bernoulli,
    Beta,
    Binomial,
    Categorical,
    Cauchy,
    Chi2,
    ContinuousBernoulli,
    Dirichlet,
    Exponential,
    FisherSnedecor,
    Gamma,
    GeneralizedPareto,
    Geometric,
    Gumbel,
    HalfCauchy,
    HalfNormal,
    Laplace,
    LogNormal,
    LogisticNormal,
    LowRankMultivariateNormal,
    Multinomial,
    MultivariateNormal,
    NegativeBinomial,
    Normal,
    OneHotCategorical,
    Pareto,
    Poisson,
    StudentT,
    Uniform,
    Weibull,
    Wishart,
    kl_divergence,
)
from tensorplay.distributions import transforms as T


DTYPE = tp.float64


def t(values):
    return tp.tensor(values, dtype=DTYPE)


def close(actual, expected, tol=1e-5):
    actual = actual.tolist() if isinstance(actual, tp.Tensor) else actual
    expected = expected.tolist() if isinstance(expected, tp.Tensor) else expected
    if isinstance(actual, list) and not isinstance(expected, list):
        return all(close(a, expected, tol) for a in actual)
    if isinstance(expected, list) and not isinstance(actual, list):
        return all(close(actual, e, tol) for e in expected)
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(
            close(a, e, tol) for a, e in zip(actual, expected)
        )
    if isinstance(actual, float) and math.isinf(actual):
        return isinstance(expected, float) and actual == expected
    return abs(float(actual) - float(expected)) <= tol * max(1.0, abs(float(expected)))


def _univariate_families():
    return {
        "Normal": Normal(t([0.0, 1.0]), t([1.0, 2.0])),
        "Bernoulli": Bernoulli(t([0.2, 0.7])),
        "Beta": Beta(t([2.0, 3.0]), t([1.0, 2.0])),
        "Binomial": Binomial(5, t([0.2, 0.7])),
        "Categorical": Categorical(t([[0.2, 0.8], [0.6, 0.4]])),
        "Cauchy": Cauchy(t([0.0, 1.0]), t([1.0, 2.0])),
        "Chi2": Chi2(t([1.0, 2.0])),
        "ContinuousBernoulli": ContinuousBernoulli(t([0.2, 0.7])),
        "Exponential": Exponential(t([1.0, 2.0])),
        "Gamma": Gamma(t([2.0, 3.0]), t([1.0, 2.0])),
        "Geometric": Geometric(t([0.2, 0.7])),
        "Gumbel": Gumbel(t([0.0, 1.0]), t([1.0, 2.0])),
        "Laplace": Laplace(t([0.0, 1.0]), t([1.0, 2.0])),
        "LogNormal": LogNormal(t([0.0, 1.0]), t([1.0, 2.0])),
        "NegativeBinomial": NegativeBinomial(3, t([0.2, 0.7])),
        "Pareto": Pareto(t([1.0, 2.0]), t([1.0, 2.0])),
        "Poisson": Poisson(t([1.0, 2.0])),
        "StudentT": StudentT(t([3.0, 5.0])),
        "Uniform": Uniform(t([0.0, 1.0]), t([1.0, 2.0])),
        "Weibull": Weibull(t([1.0, 2.0]), t([1.0, 2.0])),
        "GeneralizedPareto": GeneralizedPareto(
            t([0.0, 1.0]), t([1.0, 2.0]), t([0.1, 0.2])
        ),
    }


def test_univariate_families_report_the_parameter_batch_shape():
    for name, dist in _univariate_families().items():
        assert tuple(dist.batch_shape) == (2,), name
        assert tuple(dist.event_shape) == (), name


def test_univariate_samples_prefix_the_batch_shape():
    for name, dist in _univariate_families().items():
        assert tuple(dist.sample().shape) == (2,), name
        assert tuple(dist.sample((3,)).shape) == (3, 2), name


def test_univariate_moments_have_the_batch_shape():
    for name, dist in _univariate_families().items():
        assert tuple(dist.mean.shape) == (2,), name
        assert tuple(dist.variance.shape) == (2,), name


def test_vector_variate_families_report_an_event_dimension():
    families = {
        "Dirichlet": (Dirichlet(t([[1.0, 2.0], [2.0, 3.0]])), (2,)),
        "Multinomial": (Multinomial(4, t([[0.2, 0.8], [0.6, 0.4]])), (2,)),
        "OneHotCategorical": (OneHotCategorical(t([[0.2, 0.8], [0.6, 0.4]])), (2,)),
    }
    for name, (dist, event) in families.items():
        assert tuple(dist.batch_shape) == (2,), name
        assert tuple(dist.event_shape) == event, name
        assert tuple(dist.sample().shape) == (2,) + event, name


def test_matrix_variate_families_report_a_square_event():
    mean = t([0.0, 0.0])
    cov = t([[1.0, 0.0], [0.0, 1.0]])
    families = {
        "MultivariateNormal": (MultivariateNormal(mean, cov), (2,)),
        "LowRankMultivariateNormal": (
            LowRankMultivariateNormal(mean, t([[1.0], [0.0]]), t([1.0, 1.0])),
            (2,),
        ),
        "Wishart": (Wishart(3, cov, validate_args=False), (2, 2)),
    }
    for name, (dist, event) in families.items():
        assert tuple(dist.batch_shape) == (), name
        assert tuple(dist.event_shape) == event, name
        assert tuple(dist.sample().shape) == event, name


def test_entropy_is_undefined_for_some_families():
    with pytest.raises(NotImplementedError):
        FisherSnedecor(t(2.0), t(3.0)).entropy()
    with pytest.raises(NotImplementedError):
        NegativeBinomial(3, t(0.4)).entropy()
    with pytest.raises(NotImplementedError):
        Poisson(t(3.0)).entropy()


def test_moments_are_undefined_for_some_transformed_families():
    with pytest.raises(NotImplementedError):
        LogisticNormal(t([0.0, 0.0]), t([1.0, 1.0])).mean


def test_parameter_broadcasting_uses_the_union_of_the_shapes():
    dist = Normal(t([0.0, 1.0]), t(1.0))
    assert tuple(dist.batch_shape) == (2,)
    dist = Normal(t([[0.0], [1.0]]), t([1.0, 2.0, 3.0]))
    assert tuple(dist.batch_shape) == (2, 3)


def test_incompatible_parameters_are_rejected():
    with pytest.raises(RuntimeError):
        Normal(t([0.0, 1.0]), t([1.0, 2.0, 3.0]))


def test_expand_changes_only_the_batch_dimensions():
    dist = MultivariateNormal(t([0.0, 1.0]), t([[1.0, 0.0], [0.0, 1.0]]))
    expanded = dist.expand((3,))
    assert tuple(expanded.batch_shape) == (3,)
    assert tuple(expanded.event_shape) == (2,)
    assert tuple(expanded.sample().shape) == (3, 2)


def test_multivariate_normal_from_precision_matrix_inverts_the_covariance():
    precision = t([[2.0, 0.0], [0.0, 4.0]])
    dist = MultivariateNormal(t([0.0, 0.0]), precision_matrix=precision)
    assert close(dist.covariance_matrix, t([[0.5, 0.0], [0.0, 0.25]]))
    assert close(dist.variance, [0.5, 0.25])


def test_multivariate_normal_from_scale_tril_agrees_with_the_covariance():
    scale_tril = t([[1.0, 0.0], [0.5, 2.0]])
    dist = MultivariateNormal(t([0.0, 0.0]), scale_tril=scale_tril)
    expected = t([[1.0, 0.5], [0.5, 4.25]])
    assert close(dist.covariance_matrix, expected)


def test_low_rank_covariance_matches_its_factorization():
    cov_factor = t([[1.0], [2.0]])
    cov_diag = t([1.0, 1.0])
    dist = LowRankMultivariateNormal(t([0.0, 0.0]), cov_factor, cov_diag)
    expected = cov_factor @ cov_factor.mT + tp.diag(cov_diag)
    assert close(dist.covariance_matrix, expected)


def test_wishart_from_precision_matrix_inverts_the_scale():
    precision = t([[2.0, 0.0], [0.0, 4.0]])
    dist = Wishart(4, precision_matrix=precision, validate_args=False)
    assert close(dist.covariance_matrix, t([[0.5, 0.0], [0.0, 0.25]]))
    assert close(dist.mean, t([[2.0, 0.0], [0.0, 1.0]]))


def test_categorical_samples_are_integer_indices():
    dist = Categorical(t([0.2, 0.3, 0.5]))
    sample = dist.sample((4,))
    assert sample.dtype == tp.int64
    assert all(0 <= int(v) < 3 for v in sample)


def test_bernoulli_samples_are_binary():
    sample = Bernoulli(t([0.2, 0.7])).sample((4,))
    assert set(float(v) for v in sample.reshape(-1)) <= {0.0, 1.0}


def test_geometric_samples_are_non_negative_counts():
    sample = Geometric(t(0.4)).sample((6,))
    assert all(int(v) >= 0 for v in sample)
    assert all(float(v) == int(float(v)) for v in sample)


def test_poisson_samples_keep_the_batch_dimension():
    sample = Poisson(t([1.0, 2.0])).sample((3,))
    assert tuple(sample.shape) == (3, 2)
    assert all(int(v) >= 0 for v in sample.reshape(-1))


def test_binomial_vectorizes_the_count_argument():
    dist = Binomial(5, t(0.4))
    counts = t([1.0, 2.0, 3.0])
    expected = [
        math.log(math.comb(5, k) * 0.4**k * 0.6 ** (5 - k)) for k in (1, 2, 3)
    ]
    assert close(dist.log_prob(counts), expected)


def test_negative_binomial_vectorizes_the_count_argument():
    total_count, probs = 3, 0.4
    dist = NegativeBinomial(total_count, t(probs))
    counts = t([0.0, 1.0, 2.0])
    expected = [
        math.log(
            math.comb(int(k) + total_count - 1, int(k))
            * (1 - probs) ** total_count
            * probs**k
        )
        for k in counts
    ]
    assert close(dist.log_prob(counts), expected)


def test_multinomial_batched_log_prob_matches_the_pmf():
    probs = [0.2, 0.8]
    dist = Multinomial(5, t(probs))
    counts = t([1.0, 4.0])
    expected = math.log(
        math.factorial(5) / (math.factorial(1) * math.factorial(4))
        * probs[0] ** 1
        * probs[1] ** 4
    )
    assert close(dist.log_prob(counts), expected)


def test_multinomial_probs_and_logits_agree_when_both_are_uniform():
    probs_dist = Multinomial(5, probs=t([0.5, 0.5]))
    logits_dist = Multinomial(5, logits=t([0.0, 0.0]))
    counts = t([[1.0, 4.0], [2.0, 3.0]])
    assert close(probs_dist.log_prob(counts), logits_dist.log_prob(counts))


def test_lazy_property_grad_reaches_the_parameter():
    cov = t([[2.0, 0.0], [0.0, 3.0]])
    cov.requires_grad_(True)
    dist = MultivariateNormal(t([0.0, 0.0]), cov)
    dist.scale_tril.sum().backward()
    assert cov.grad is not None


def test_exponential_entropy_is_the_log_of_the_rate_reciprocal():
    assert close(Exponential(t(2.0)).entropy(), 1.0 - math.log(2.0))


def test_laplace_entropy_is_one_plus_log_two_scale():
    assert close(Laplace(t(1.0), t(2.0)).entropy(), 1.0 + math.log(4.0))


def test_uniform_entropy_is_the_log_width():
    assert close(Uniform(t(1.0), t(4.0)).entropy(), math.log(3.0))


def test_gumbel_entropy_uses_the_euler_constant():
    euler = 0.5772156649015329
    assert close(Gumbel(t(1.0), t(2.0)).entropy(), 1.0 + math.log(2.0) + euler)


def test_gamma_entropy_matches_the_closed_form():
    alpha, beta = 2.0, 3.0
    expected = (
        alpha
        - math.log(beta)
        + math.lgamma(alpha)
        + (1.0 - alpha) * float(tp.digamma(t(alpha)))
    )
    assert close(Gamma(t(alpha), t(beta)).entropy(), expected)


def test_beta_entropy_matches_the_closed_form():
    a, b = 2.0, 3.0
    expected = (
        math.lgamma(a)
        + math.lgamma(b)
        - math.lgamma(a + b)
        - (a - 1.0) * float(tp.digamma(t(a)))
        - (b - 1.0) * float(tp.digamma(t(b)))
        + (a + b - 2.0) * float(tp.digamma(t(a + b)))
    )
    assert close(Beta(t(a), t(b)).entropy(), expected)


def test_kl_exponential_matches_the_rate_ratio_formula():
    p, q = 2.0, 4.0
    expected = math.log(p / q) + q / p - 1.0
    assert close(kl_divergence(Exponential(t(p)), Exponential(t(q))), expected)


def test_kl_bernoulli_matches_the_binary_entropy_formula():
    p, q = 0.3, 0.6
    expected = p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
    assert close(kl_divergence(Bernoulli(t(p)), Bernoulli(t(q))), expected)


def test_kl_laplace_matches_the_asymmetric_laplace_formula():
    p_loc, p_scale = 0.0, 1.0
    q_loc, q_scale = 2.0, 3.0
    ratio = p_scale / q_scale
    expected = (
        -math.log(ratio)
        + abs(p_loc - q_loc) / q_scale
        + ratio * math.exp(-abs(p_loc - q_loc) / p_scale)
        - 1.0
    )
    assert close(
        kl_divergence(Laplace(t(p_loc), t(p_scale)), Laplace(t(q_loc), t(q_scale))),
        expected,
    )


def test_kl_uniform_is_the_log_width_ratio_when_q_covers_p():
    expected = math.log(3.0 / 1.0)
    assert close(
        kl_divergence(Uniform(t(0.0), t(1.0)), Uniform(t(-1.0), t(2.0))), expected
    )


def test_kl_uniform_is_infinite_when_q_does_not_cover_p():
    value = kl_divergence(Uniform(t(0.0), t(2.0)), Uniform(t(0.0), t(1.0)))
    assert math.isinf(value.item())


def test_kl_gamma_matches_the_closed_form():
    p_alpha, p_beta = 2.0, 1.0
    q_alpha, q_beta = 3.0, 2.0
    expected = (
        q_alpha * math.log(p_beta / q_beta)
        + math.lgamma(q_alpha)
        - math.lgamma(p_alpha)
        + (p_alpha - q_alpha) * float(tp.digamma(t(p_alpha)))
        + (q_beta - p_beta) * (p_alpha / p_beta)
    )
    assert close(
        kl_divergence(Gamma(t(p_alpha), t(p_beta)), Gamma(t(q_alpha), t(q_beta))),
        expected,
    )


def test_kl_categorical_matches_the_sum_of_probability_mass_times_log_ratio():
    p = [0.2, 0.8]
    q = [0.5, 0.5]
    expected = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
    assert close(
        kl_divergence(Categorical(t(p)), Categorical(t(q))), expected, tol=1e-4
    )


def test_transform_cache_reuses_the_forward_value():
    transform = T.ExpTransform().with_cache(1)
    x = t([1.0, 2.0])
    assert transform(x) is transform(x)
    assert close(transform(x), [math.e, math.exp(2.0)])


def test_exp_transform_log_det_is_the_input():
    transform = T.ExpTransform()
    x = t([1.0, 2.0])
    assert close(transform.log_abs_det_jacobian(x, transform(x)), x)


def test_power_transform_log_det_scales_by_the_exponent():
    power = 2.0
    transform = T.PowerTransform(power)
    x = t([1.0, 2.0])
    expected = [math.log(power) + (power - 1.0) * math.log(v) for v in (1.0, 2.0)]
    assert close(transform.log_abs_det_jacobian(x, transform(x)), expected)


def test_affine_transform_log_det_is_the_log_scale():
    transform = T.AffineTransform(1.0, 3.0)
    x = t([1.0, 2.0])
    assert close(
        transform.log_abs_det_jacobian(x, transform(x)),
        [math.log(3.0), math.log(3.0)],
    )


def test_sigmoid_transform_log_det_matches_the_logistic_density():
    transform = T.SigmoidTransform()
    x = t([-1.0, 0.0, 1.0])
    y = transform(x)
    assert close(transform.log_abs_det_jacobian(x, y), y.log() + (1.0 - y).log())


def test_stick_breaking_log_det_has_the_reduced_event_shape():
    transform = T.StickBreakingTransform()
    x = t([0.2, -1.0, 1.5])
    y = transform(x)
    log_det = transform.log_abs_det_jacobian(x, y)
    assert tuple(log_det.shape) == ()
    assert math.isfinite(float(log_det))


def test_half_normal_cdf_and_icdf_are_erf_based():
    dist = HalfNormal(t(1.0))
    assert close(dist.cdf(t(0.5)), math.erf(0.5 / math.sqrt(2.0)))
    assert close(dist.icdf(t(0.5)), 0.6744897501960817)


def test_half_cauchy_cdf_and_icdf_are_atan_based():
    dist = HalfCauchy(t(1.0))
    assert close(dist.cdf(t(0.5)), 2.0 / math.pi * math.atan(0.5))
    assert close(dist.icdf(t(0.5)), 1.0)


def test_log_normal_cdf_and_icdf_invert_each_other():
    dist = LogNormal(t(0.0), t(1.0))
    assert close(dist.icdf(t(0.5)), 1.0)
    assert close(dist.cdf(dist.icdf(t([0.2, 0.5, 0.8]))), [0.2, 0.5, 0.8])


def test_weibull_cdf_and_icdf_invert_each_other():
    dist = Weibull(t(1.0), t(1.0))
    assert close(dist.cdf(t(0.5)), 1.0 - math.exp(-0.5))
    assert close(dist.icdf(t(0.5)), math.log(2.0))
    assert close(dist.cdf(dist.icdf(t([0.2, 0.5, 0.8]))), [0.2, 0.5, 0.8])


def test_generalized_pareto_with_zero_concentration_is_exponential():
    dist = GeneralizedPareto(
        tp.tensor(0.0), tp.tensor(1.0), tp.tensor(0.0)
    )
    assert close(dist.cdf(t(0.5)), 1.0 - math.exp(-0.5))
    assert close(dist.icdf(t(0.5)), math.log(2.0))


def test_pareto_cdf_is_the_survival_complement():
    dist = Pareto(t(1.0), t(1.0))
    assert close(dist.cdf(t(2.0)), 0.5)
    assert close(dist.icdf(t(0.5)), 2.0)
