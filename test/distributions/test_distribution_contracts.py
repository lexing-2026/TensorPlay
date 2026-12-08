"""Distribution contracts shared by every family.

The family-specific densities are covered in the sibling suites.  This suite
checks the API contract a distribution is expected to satisfy regardless of
its parameterization: batch/event shape bookkeeping under ``expand``, the
``cdf``/``icdf`` pair, ``mode``, lazy ``probs``/``logits`` initialization, the
validate-args switch, sample/rsample autograd, support and argument
constraints, and the small constraint-to-transform registry.
"""

import math

import pytest

import tensorplay as tp
from tensorplay.distributions import (
    Bernoulli,
    Beta,
    Categorical,
    Cauchy,
    Dirichlet,
    Exponential,
    Gamma,
    Gumbel,
    Independent,
    Laplace,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    OneHotCategorical,
    Uniform,
    biject_to,
    transform_to,
)
from tensorplay.distributions import constraints as C
from tensorplay.distributions import transforms as T
from tensorplay.distributions import utils as U


DTYPE = tp.float64


def tensor(values, dtype=DTYPE):
    return tp.tensor(values, dtype=dtype)


def scalar(value):
    return tp.tensor(value, dtype=DTYPE)


# ``Poison`` is not a public export; the suite uses ``Poisson`` instead.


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
    if isinstance(actual, float) and math.isnan(actual):
        return isinstance(expected, float) and math.isnan(expected)
    return abs(float(actual) - float(expected)) <= tol * max(1.0, abs(float(expected)))


# ---------------------------------------------------------------------------
# expand
# ---------------------------------------------------------------------------


def _expand_cases():
    return [
        (Normal(tensor([0.0, 1.0]), tensor([1.0, 2.0])), (3, 2)),
        (Bernoulli(tensor([0.2, 0.7])), (3, 2)),
        (Exponential(tensor([1.0, 2.0])), (3, 2)),
        (Gamma(tensor([2.0, 3.0]), tensor([1.0, 1.0])), (3, 2)),
        (Dirichlet(tensor([[1.0, 2.0], [2.0, 3.0]])), (3, 2)),
    ]


def test_expand_preserves_the_family_and_batch_shape():
    for dist, expanded_shape in _expand_cases():
        expanded = dist.expand(expanded_shape)
        assert type(expanded) is type(dist)
        assert tuple(expanded.batch_shape) == expanded_shape
        assert tuple(expanded.event_shape) == tuple(dist.event_shape)


def test_expand_prefixes_the_sample_shape():
    for dist, expanded_shape in _expand_cases():
        expanded = dist.expand(expanded_shape)
        expected = expanded_shape + tuple(dist.event_shape)
        assert tuple(expanded.sample((2,)).shape) == (2,) + expected


def test_expand_keeps_the_density():
    for dist, expanded_shape in _expand_cases():
        expanded = dist.expand(expanded_shape)
        value = expanded.sample()
        assert expanded.log_prob(value).shape == expanded_shape
        assert close(expanded.log_prob(value), dist.log_prob(value), tol=1e-4)


def test_expand_keeps_subclass_identity():
    class SubNormal(Normal):
        pass

    dist = SubNormal(tensor([0.0, 1.0]), scalar(1.0)).expand((3, 2))
    assert type(dist) is SubNormal


def test_expand_matrix_variate_event_shape():
    dist = MultivariateNormal(tp.zeros(3, dtype=DTYPE), tp.eye(3, dtype=DTYPE))
    expanded = dist.expand((2,))
    assert tuple(expanded.batch_shape) == (2,)
    assert tuple(expanded.event_shape) == (3,)
    assert tuple(expanded.sample().shape) == (2, 3)
    assert tuple(expanded.log_prob(tp.zeros(2, 3, dtype=DTYPE)).shape) == (2,)


def test_expand_rejects_a_shape_that_cannot_broadcast():
    with pytest.raises(RuntimeError):
        Normal(tensor([0.0, 1.0]), scalar(1.0)).expand((3,))


# ---------------------------------------------------------------------------
# cdf / icdf
# ---------------------------------------------------------------------------


def test_normal_cdf_matches_the_error_function():
    dist = Normal(scalar(0.0), scalar(1.0))
    for value in (-1.0, 0.0, 0.3, 2.0):
        expected = 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))
        assert close(dist.cdf(scalar(value)), expected)


def test_normal_icdf_inverts_the_cdf():
    dist = Normal(tensor([0.0, 1.0]), tensor([1.0, 2.0]))
    probs = tensor([0.1, 0.5, 0.9])
    values = dist.icdf(probs[:, None])
    assert close(dist.cdf(values), probs[:, None].expand(3, 2))


def test_cauchy_cdf_and_icdf_are_analytic():
    dist = Cauchy(scalar(0.0), scalar(1.0))
    assert close(dist.cdf(scalar(0.5)), 0.5 + math.atan(0.5) / math.pi)
    assert close(dist.icdf(scalar(0.75)), 1.0)


def test_gumbel_cdf_and_icdf_are_analytic():
    dist = Gumbel(scalar(0.0), scalar(1.0))
    assert close(dist.cdf(scalar(0.3)), math.exp(-math.exp(-0.3)))
    assert close(dist.icdf(scalar(0.5)), -math.log(-math.log(0.5)))


def test_laplace_cdf_and_icdf_are_analytic():
    dist = Laplace(scalar(1.0), scalar(2.0))
    assert close(dist.cdf(scalar(2.0)), 0.5 + 0.5 * (1 - math.exp(-0.5)))
    assert close(dist.icdf(scalar(0.25)), 1.0 + 2.0 * math.log(0.5))


def test_exponential_cdf_icdf_round_trip():
    dist = Exponential(tensor([0.5, 2.0]))
    probs = tensor([0.2, 0.8])
    assert close(dist.cdf(dist.icdf(probs)), probs)


def test_uniform_cdf_is_linear_between_the_bounds():
    dist = Uniform(scalar(0.0), scalar(2.0), validate_args=False)
    assert close(
        dist.cdf(tensor([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0])),
        [0.0, 0.0, 0.25, 0.5, 1.0, 1.0],
    )


def test_cdf_is_monotone():
    dist = Normal(scalar(0.0), scalar(1.0))
    values = tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    cdf = dist.cdf(values)
    assert all(float(b) >= float(a) for a, b in zip(cdf[:-1], cdf[1:]))


def test_discrete_families_do_not_provide_a_cdf():
    with pytest.raises(NotImplementedError):
        Bernoulli(tensor(0.5)).cdf(tensor(1.0))
    with pytest.raises(NotImplementedError):
        tp.distributions.Poisson(tensor(3.0)).cdf(tensor(1.0))


# ---------------------------------------------------------------------------
# mode
# ---------------------------------------------------------------------------


def test_bernoulli_mode_picks_the_more_likely_outcome():
    assert close(Bernoulli(tensor(0.7)).mode, 1.0)
    assert close(Bernoulli(tensor(0.3)).mode, 0.0)


def test_categorical_mode_is_the_most_likely_index():
    dist = Categorical(tensor([0.2, 0.5, 0.3]))
    assert int(dist.mode) == 1


def test_poisson_mode_is_the_floor_of_the_rate():
    assert close(tp.distributions.Poisson(tensor(3.7)).mode, 3.0)


def test_normal_and_gamma_modes_match_their_parameters():
    assert close(Normal(scalar(2.0), scalar(3.0)).mode, 2.0)
    assert close(Gamma(scalar(2.0), scalar(1.0)).mode, 1.0)


# ---------------------------------------------------------------------------
# lazy probabilities and logits
# ---------------------------------------------------------------------------


def test_bernoulli_derives_probs_from_logits():
    dist = Bernoulli(logits=tensor([0.0, 1.0]))
    assert close(dist.probs, [0.5, 1.0 / (1.0 + math.exp(-1.0))])
    assert close(dist.logits, [0.0, 1.0])


def test_bernoulli_derives_logits_from_probs():
    dist = Bernoulli(probs=tensor([0.25, 0.75]))
    assert close(dist.probs, [0.25, 0.75])
    assert close(dist.logits, [math.log(1.0 / 3.0), math.log(3.0)])


def test_categorical_derives_normalized_probs_from_logits():
    dist = Categorical(logits=tensor([0.0, math.log(2.0)]))
    assert close(dist.probs, [1.0 / 3.0, 2.0 / 3.0])
    assert close(dist.logits, [math.log(1.0 / 3.0), math.log(2.0 / 3.0)])


def test_one_hot_categorical_logits_are_normalized():
    dist = OneHotCategorical(logits=tensor([0.0, 0.0, math.log(3.0)]))
    assert close(dist.probs.sum(), 1.0)
    assert close(dist.probs[2], 0.6)


def test_bernoulli_with_extreme_logits_is_saturated():
    low = Bernoulli(logits=tensor(-100.0))
    high = Bernoulli(logits=tensor(100.0))
    assert close(low.probs, 0.0)
    assert close(high.probs, 1.0)
    assert close(low.entropy(), 0.0)
    assert close(high.entropy(), 0.0)


def test_categorical_with_extreme_logits_is_stable():
    dist = Categorical(logits=tensor([0.0, 100.0]))
    assert close(dist.probs, [0.0, 1.0])
    assert close(dist.log_prob(tensor(1)), 0.0)


# ---------------------------------------------------------------------------
# validate-args switch
# ---------------------------------------------------------------------------


def test_default_validate_args_can_be_switched_off():
    previous = tp.distributions.Distribution._validate_args
    try:
        tp.distributions.Distribution.set_default_validate_args(False)
        value = Normal(scalar(0.0), scalar(-1.0)).log_prob(scalar(0.0))
        assert math.isnan(value.item())
    finally:
        tp.distributions.Distribution.set_default_validate_args(previous)


def test_explicit_validate_args_overrides_the_default():
    previous = tp.distributions.Distribution._validate_args
    try:
        tp.distributions.Distribution.set_default_validate_args(False)
        with pytest.raises(ValueError):
            Normal(scalar(0.0), scalar(-1.0), validate_args=True).log_prob(scalar(0.0))
        value = Normal(scalar(0.0), scalar(-1.0), validate_args=False).log_prob(
            scalar(0.0)
        )
        assert math.isnan(value.item())
    finally:
        tp.distributions.Distribution.set_default_validate_args(previous)


def test_out_of_support_values_are_rejected_when_validation_is_on():
    dist = Uniform(scalar(0.0), scalar(1.0))
    with pytest.raises(ValueError):
        dist.log_prob(tensor([0.5, 2.0]))


def test_out_of_support_values_are_infinite_without_validation():
    dist = Uniform(scalar(0.0), scalar(1.0), validate_args=False)
    assert close(dist.log_prob(tensor([-1.0, 0.5, 2.0])), [-math.inf, 0.0, -math.inf])


def test_invalid_parameters_are_rejected_at_construction():
    with pytest.raises(ValueError):
        Normal(scalar(0.0), scalar(-1.0)).log_prob(scalar(0.0))
    with pytest.raises(ValueError):
        Beta(scalar(-1.0), scalar(2.0)).log_prob(scalar(0.5))


# ---------------------------------------------------------------------------
# sampling and autograd
# ---------------------------------------------------------------------------


def test_sample_is_detached_from_the_parameters():
    dist = Normal(scalar(0.0), scalar(1.0))
    assert dist.sample().requires_grad is False


def test_rsample_tracks_parameter_gradients():
    loc = tp.tensor(0.0, dtype=DTYPE, requires_grad=True)
    scale = tp.tensor(1.0, dtype=DTYPE, requires_grad=True)
    Normal(loc, scale).rsample((3,)).sum().backward()
    assert loc.grad is not None and scale.grad is not None
    assert close(loc.grad, 3.0)


def test_dirichlet_rsample_gradient_uses_the_reparameterized_identity():
    concentration = tp.tensor([2.0, 3.0], dtype=DTYPE, requires_grad=True)
    dist = Dirichlet(concentration, validate_args=False)
    sample = dist.rsample()
    weight = tensor([1.0, 2.0])
    (sample * weight).sum().backward()

    total = concentration.sum(-1, True).expand_as(concentration)
    grad = tp._dirichlet_grad(sample.detach(), concentration.detach(), total)
    expected = grad * (weight - (sample.detach() * weight).sum(-1, True))
    assert concentration.grad is not None
    assert close(concentration.grad, expected)


def _digamma(value):
    return float(tp.digamma(scalar(value)))


def _dirichlet_alpha_small(x, alpha, beta):
    factor = _digamma(alpha) - _digamma(alpha + beta) - math.log(x)
    numer = 1.0
    series = numer / alpha * (factor + 1.0 / alpha)
    for i in range(1, 11):
        numer *= (i - beta) * x / i
        denom = alpha + i
        series += numer / denom * (factor + 1.0 / denom)
    return x * (1.0 - x) ** (-beta) * series


def test_dirichlet_grad_matches_the_small_sample_expansion():
    expected = _dirichlet_alpha_small(0.2, 1.0, 5.0)
    actual = tp._dirichlet_grad(
        tensor(0.2),
        tensor(1.0),
        tensor(6.0),
    )
    assert close(actual, expected)


def _dirichlet_beta_small(x, alpha, beta):
    factor = _digamma(alpha + beta) - _digamma(beta)
    numer = 1.0
    betas = 1.0
    dbetas = 0.0
    series = factor / alpha
    for i in range(1, 9):
        numer *= -x / i
        dbetas = dbetas * (beta - i) + betas
        betas *= beta - i
        series += numer / (alpha + i) * (dbetas + factor * betas)
    return -(1.0 - x) ** (1.0 - beta) * series


def test_dirichlet_grad_matches_the_large_sample_expansion():
    # x >= 0.5 with a small boundary selects the reflected expansion.
    x, alpha, total = 0.8, 1.0, 3.0
    beta = total - alpha
    expected = -_dirichlet_beta_small(1.0 - x, beta, alpha)
    actual = tp._dirichlet_grad(tensor(x), tensor(alpha), tensor(total))
    assert close(actual, expected)


def test_dirichlet_grad_preserves_shape_and_dtype():
    x = tensor([0.2, 0.8])
    alpha = tensor([1.0, 2.0])
    total = tensor([6.0, 3.0])
    grad = tp._dirichlet_grad(x, alpha, total)
    assert tuple(grad.shape) == (2,)
    assert grad.dtype == DTYPE


# ---------------------------------------------------------------------------
# support and argument constraints
# ---------------------------------------------------------------------------


def test_arg_constraints_name_every_parameter():
    expected = {
        Normal: {"loc", "scale"},
        Bernoulli: {"probs", "logits"},
        Beta: {"concentration1", "concentration0"},
        Dirichlet: {"concentration"},
    }
    for cls, names in expected.items():
        assert set(cls.arg_constraints) == names


def test_support_matches_the_family():
    assert isinstance(Normal(scalar(0.0), scalar(1.0)).support, type(C.real))
    assert isinstance(Uniform(scalar(0.0), scalar(1.0)).support, type(C.interval(0.0, 1.0)))
    assert isinstance(Beta(scalar(2.0), scalar(2.0)).support, type(C.unit_interval))
    assert isinstance(Dirichlet(tensor([1.0, 2.0])).support, type(C.simplex))


def test_constraint_membership_agrees_with_the_support():
    assert C.real.check(tensor([1.0, -2.0])).all()
    assert not C.positive.check(tensor([1.0, -2.0])).all()
    assert C.unit_interval.check(tensor([0.0, 0.5, 1.0])).all()
    assert not C.unit_interval.check(tensor([-0.1, 1.1])).any()
    assert C.simplex.check(tensor([0.3, 0.7])).all()
    assert not C.simplex.check(tensor([0.3, 0.8])).any()


# ---------------------------------------------------------------------------
# enumerate_support
# ---------------------------------------------------------------------------


def test_bernoulli_enumerate_support_expands_the_batch():
    dist = Bernoulli(tensor([0.2, 0.7]))
    compact = dist.enumerate_support(expand=False)
    expanded = dist.enumerate_support(expand=True)
    assert tuple(compact.shape) == (2, 1)
    assert tuple(expanded.shape) == (2, 2)
    assert close(compact, [[0.0], [1.0]])
    assert close(expanded, [[0.0, 0.0], [1.0, 1.0]])


def test_categorical_enumerate_support_is_the_identity_basis():
    dist = Categorical(tensor([[0.2, 0.8], [0.6, 0.4]]))
    support = dist.enumerate_support()
    assert tuple(support.shape) == (2, 2)
    assert close(support, [[0.0, 0.0], [1.0, 1.0]])


def test_one_hot_categorical_enumerate_support_is_the_identity_matrix():
    dist = OneHotCategorical(tensor([0.2, 0.3, 0.5]))
    assert close(dist.enumerate_support(), tp.eye(3))


# ---------------------------------------------------------------------------
# perplexity and repr
# ---------------------------------------------------------------------------


def test_perplexity_is_the_exponential_of_entropy():
    dist = Bernoulli(tensor([0.2, 0.7]))
    assert close(dist.perplexity(), dist.entropy().exp())


def test_repr_reports_the_parameter_values():
    text = repr(Normal(scalar(0.0), scalar(1.0)))
    assert text.startswith("Normal(")
    assert "loc" in text and "scale" in text


# ---------------------------------------------------------------------------
# utils
# ---------------------------------------------------------------------------


def test_probability_and_logit_conversions_round_trip():
    probs = tensor([0.25, 0.75])
    logits = U.probs_to_logits(probs)
    assert close(U.logits_to_probs(logits), probs)


def test_binary_logit_conversions_round_trip():
    probs = tensor([0.25, 0.75])
    logits = U.probs_to_logits(probs, is_binary=True)
    assert close(U.logits_to_probs(logits, is_binary=True), probs)


def test_clamp_probs_keeps_values_inside_the_open_interval():
    clamped = U.clamp_probs(tensor([-0.5, 0.0, 0.5, 1.0, 1.5]))
    assert close(clamped, [0.0, 0.0, 0.5, 1.0, 1.0])
    assert (clamped > 0).all() and (clamped < 1).all()


def test_broadcast_all_promotes_scalars_to_the_first_tensor_dtype():
    values = U.broadcast_all(1.0, tp.zeros(3, dtype=DTYPE), 2.0)
    assert all(tuple(v.shape) == (3,) for v in values)
    assert all(v.dtype == DTYPE for v in values)


def test_broadcast_all_rejects_non_numeric_values():
    with pytest.raises(ValueError):
        U.broadcast_all(tensor(1.0), "nope")


def test_tril_helpers_round_trip():
    matrix = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    for diag in (0, -1, -2):
        vec = U.tril_matrix_to_vec(matrix, diag)
        rebuilt = U.vec_to_tril_matrix(vec, diag)
        mask = tp.tril(tp.ones(3, 3, dtype=DTYPE), diag)
        assert close(rebuilt, matrix * mask)


def test_tril_helpers_reject_out_of_range_arguments():
    with pytest.raises(ValueError):
        U.tril_matrix_to_vec(tp.eye(3, dtype=DTYPE), 3)
    with pytest.raises(ValueError):
        U.vec_to_tril_matrix(tensor([1.0, 2.0]), 0)


# ---------------------------------------------------------------------------
# transforms
# ---------------------------------------------------------------------------


def test_cat_transform_splits_applies_and_recombines():
    transform = T.CatTransform(
        [T.ExpTransform(), T.identity_transform], dim=1, lengths=[2, 2]
    )
    x = tensor([[1.0, 2.0, 3.0, 4.0]])
    y = transform(x)
    assert close(y[0], [math.e, math.exp(2.0), 3.0, 4.0])
    assert close(transform.inv(y), x)


def test_cat_transform_log_det_is_the_sum_of_the_pieces():
    transform = T.CatTransform(
        [T.ExpTransform(), T.identity_transform], dim=1, lengths=[2, 2]
    )
    x = tensor([[1.0, 2.0, 3.0, 4.0]])
    y = transform(x)
    assert close(transform.log_abs_det_jacobian(x, y), [[1.0, 2.0, 0.0, 0.0]])


def test_cat_transform_checks_the_total_length():
    transform = T.CatTransform([T.ExpTransform()], dim=1, lengths=[2])
    with pytest.raises(AssertionError):
        transform(tensor([[1.0, 2.0, 3.0]]))


def test_stack_transform_applies_one_transform_per_slice():
    transform = T.StackTransform([T.ExpTransform(), T.identity_transform], dim=1)
    x = tensor([[1.0, 1.0], [2.0, 2.0]])
    y = transform(x)
    assert close(y, [[math.e, 1.0], [math.exp(2.0), 2.0]])
    assert close(transform.inv(y), x)


def test_stack_transform_log_det_is_per_slice():
    transform = T.StackTransform([T.ExpTransform(), T.identity_transform], dim=1)
    x = tensor([[1.0, 1.0], [2.0, 2.0]])
    y = transform(x)
    assert close(transform.log_abs_det_jacobian(x, y), [[1.0, 0.0], [2.0, 0.0]])


def test_reshape_transform_is_a_view_round_trip():
    transform = T.ReshapeTransform([2, 2], [4])
    x = tensor([[1.0, 2.0], [3.0, 4.0]])
    y = transform(x)
    assert tuple(y.shape) == (4,)
    assert close(transform.inv(y), x)
    assert close(transform.log_abs_det_jacobian(x, y), 0.0)


def test_independent_transform_sums_the_log_det_over_the_event():
    transform = T.IndependentTransform(T.ExpTransform(), 1)
    x = tensor([[1.0, 2.0], [3.0, 4.0]])
    y = transform(x)
    assert close(transform.log_abs_det_jacobian(x, y), [3.0, 7.0])


def test_lower_cholesky_transform_round_trips():
    transform = T.LowerCholeskyTransform()
    x = tensor([[1.0, 0.0], [2.0, 3.0]])
    y = transform(x)
    assert close(y, [[math.e, 0.0], [2.0, math.exp(3.0)]])
    assert close(transform.inv(y), x)


def test_positive_definite_transform_produces_a_symmetric_matrix():
    transform = T.PositiveDefiniteTransform()
    x = tensor([[1.0, 0.0], [2.0, 3.0]])
    y = transform(x)
    assert close(y, y.mT)
    assert close(transform.inv(y), x)


def test_corr_cholesky_transform_produces_a_valid_factor():
    transform = T.CorrCholeskyTransform()
    x = tensor([1.0, 2.0, 3.0])
    y = transform(x)
    assert (y.diagonal() > 0).all()
    assert close(y, y.tril())
    assert close(transform.inv(y), x)


def test_cumulative_distribution_transform_uses_the_log_density():
    dist = Normal(scalar(0.0), scalar(1.0))
    transform = T.CumulativeDistributionTransform(dist)
    x = tensor([-1.0, 0.0, 1.0])
    y = transform(x)
    assert close(y, dist.cdf(x))
    assert close(transform.inv(y), x)
    assert close(transform.log_abs_det_jacobian(x, y), dist.log_prob(x))


def test_compose_transform_applies_parts_in_order():
    transform = T.ComposeTransform([T.ExpTransform(), T.AffineTransform(1.0, 2.0)])
    x = tensor([0.0, 1.0])
    assert close(transform(x), [3.0, 1.0 + 2.0 * math.e])
    assert close(transform.inv(transform(x)), x)


def test_transform_domain_and_codomain_are_declared():
    assert type(T.ExpTransform().domain) is type(C.real)
    assert type(T.ExpTransform().codomain) is type(C.positive)
    assert type(T.SigmoidTransform().codomain) is type(C.unit_interval)
    assert T.ExpTransform().bijective is True


# ---------------------------------------------------------------------------
# constraint registry
# ---------------------------------------------------------------------------


def test_biject_to_real_is_the_identity():
    transform = biject_to(C.real)
    x = tensor([1.0, -2.0])
    assert close(transform(x), x)
    assert close(transform.log_abs_det_jacobian(x, x), [0.0, 0.0])


def test_biject_to_positive_keeps_values_positive():
    transform = biject_to(C.positive)
    x = tensor([-1.0, 0.0, 1.0])
    assert (transform(x) > 0).all()
    assert close(transform.inv(transform(x)), x)


def test_biject_to_simplex_is_stick_breaking():
    transform = biject_to(C.simplex)
    assert isinstance(transform, T.StickBreakingTransform)
    x = tensor([0.2, -0.5, 0.9])
    y = transform(x)
    assert close(y.sum(), 1.0)
    assert (y > 0).all()


def test_transform_to_simplex_is_softmax():
    transform = transform_to(C.simplex)
    assert isinstance(transform, T.SoftmaxTransform)


def test_biject_to_interval_is_sigmoid():
    transform = biject_to(C.interval(0.0, 1.0))
    assert isinstance(transform, T.SigmoidTransform)


def test_biject_to_greater_than_shifts_the_exponential():
    transform = biject_to(C.greater_than(2.0))
    x = tensor([-1.0, 0.0, 1.0])
    y = transform(x)
    assert (y > 2.0).all()
    assert close(transform.inv(y), x)


def test_biject_to_independent_wraps_the_base_transform():
    transform = biject_to(C.independent(C.positive, 1))
    assert isinstance(transform, T.IndependentTransform)
    assert transform.reinterpreted_batch_ndims == 1


def test_biject_to_rejects_a_constraint_without_a_registration():
    with pytest.raises(NotImplementedError):
        biject_to(C.boolean)


def test_custom_registry_accepts_decorator_registration():
    registry = tp.distributions.constraint_registry.ConstraintRegistry()

    @registry.register(C.real)
    def make(constraint):
        return T.ExpTransform()

    assert isinstance(registry(C.real), T.ExpTransform)


def test_custom_registry_rejects_non_constraints():
    registry = tp.distributions.constraint_registry.ConstraintRegistry()
    with pytest.raises(TypeError):
        registry.register(int, lambda c: T.ExpTransform())


# ---------------------------------------------------------------------------
# composed distributions
# ---------------------------------------------------------------------------


def test_transformed_distribution_applies_the_change_of_variables():
    base = Normal(scalar(0.0), scalar(1.0))
    dist = tp.distributions.TransformedDistribution(
        base, [T.ExpTransform(), T.AffineTransform(0.0, 2.0)]
    )
    value = tensor(3.0)
    # y = 2 * exp(x)  =>  x = log(y / 2)
    log_prob = base.log_prob((value / 2.0).log()) - math.log(2.0 * value / 2.0)
    assert close(dist.log_prob(value), log_prob)


def test_transformed_distribution_cdf_composes_the_transforms():
    base = Normal(scalar(0.0), scalar(1.0))
    dist = tp.distributions.TransformedDistribution(base, [T.ExpTransform()])
    value = tensor(2.0)
    assert close(dist.cdf(value), base.cdf(value.log()))


def test_independent_reinterprets_batch_dimensions_as_events():
    dist = Independent(Normal(tp.zeros(2, dtype=DTYPE), tp.ones(2, dtype=DTYPE)), 1)
    assert tuple(dist.batch_shape) == ()
    assert tuple(dist.event_shape) == (2,)
    assert close(dist.log_prob(tp.zeros(2, dtype=DTYPE)), -math.log(2 * math.pi))


def test_independent_rejects_too_many_reinterpreted_dimensions():
    with pytest.raises(ValueError):
        Independent(Normal(scalar(0.0), scalar(1.0)), 1)


def test_mixture_same_family_shapes_and_moments():
    dist = MixtureSameFamily(
        Categorical(tensor([0.5, 0.5])),
        Normal(tensor([0.0, 1.0]), tensor([1.0, 1.0])),
    )
    assert tuple(dist.batch_shape) == ()
    assert tuple(dist.event_shape) == ()
    assert close(dist.mean, 0.5)
    assert close(dist.variance, 1.25)


def test_mixture_same_family_log_prob_is_the_weighted_logsumexp():
    mixing = Categorical(tensor([0.25, 0.75]))
    components = Normal(tensor([0.0, 1.0]), tensor([1.0, 2.0]))
    dist = MixtureSameFamily(mixing, components)
    value = tensor(0.5)
    expected = tp.logsumexp(
        mixing.logits + components.log_prob(value.unsqueeze(-1)), -1
    )
    assert close(dist.log_prob(value), expected)


def test_kl_divergence_of_normals_matches_the_closed_form():
    p = Normal(scalar(0.0), scalar(1.0))
    q = Normal(scalar(1.0), scalar(2.0))
    expected = math.log(2.0) + (1.0 + 1.0) / (2.0 * 4.0) - 0.5
    assert close(tp.distributions.kl_divergence(p, q), expected)


def test_kl_divergence_of_a_distribution_with_itself_is_zero():
    dist = Normal(tensor([0.0, 1.0]), tensor([1.0, 2.0]))
    assert close(tp.distributions.kl_divergence(dist, dist), [0.0, 0.0])


def test_kl_divergence_with_disjoint_support_is_infinite():
    value = tp.distributions.kl_divergence(Normal(scalar(0.0), scalar(1.0)), Beta(scalar(2.0), scalar(2.0)))
    assert math.isinf(value.item())
