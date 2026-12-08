"""Update-rule checks for the optimizers.

Each test drives one optimizer over an explicit gradient sequence and compares
the parameters with the closed-form update written out in the test.  The slow
convergence tests only assert that the loss falls and that the parameter stays
finite, so they cannot mask a wrong constant in a single step.
"""

import math

import pytest

import tensorplay as tp
import tensorplay.optim as optim


def make(values, requires_grad=True, dtype=tp.float64):
    return tp.tensor(values, dtype=dtype, requires_grad=requires_grad)


def fill_grad(param, values):
    param.grad = tp.tensor(values, dtype=param.dtype)


def values_of(param):
    return param.detach().tolist()


def assert_close(got, expected, rtol=1e-6, atol=1e-8):
    assert len(got) == len(expected)
    for observed, target in zip(got, expected):
        assert math.isclose(observed, target, rel_tol=rtol, abs_tol=atol), (got, expected)


# ---------------------------------------------------------------------------
# stochastic gradient descent
# ---------------------------------------------------------------------------


def test_sgd_first_step_moves_against_the_gradient():
    param = make([1.0, -2.0])
    optimizer = optim.SGD([param], lr=0.1)
    fill_grad(param, [2.0, -3.0])
    optimizer.step()
    assert_close(values_of(param), [0.8, -1.7])


def test_sgd_momentum_accumulates_the_velocity():
    param, lr, momentum = make([1.0]), 0.1, 0.9
    optimizer = optim.SGD([param], lr=lr, momentum=momentum)

    fill_grad(param, [2.0])
    optimizer.step()
    first_velocity = 2.0
    expected = 1.0 - lr * first_velocity

    fill_grad(param, [1.0])
    optimizer.step()
    second_velocity = momentum * first_velocity + 1.0
    expected -= lr * second_velocity

    assert_close(values_of(param), [expected])


def test_sgd_dampening_reduces_later_momentum():
    param, lr, momentum, dampening = make([1.0]), 0.1, 0.9, 0.5
    optimizer = optim.SGD([param], lr=lr, momentum=momentum, dampening=dampening)

    fill_grad(param, [2.0])
    optimizer.step()
    expected = 1.0 - lr * 2.0

    fill_grad(param, [1.0])
    optimizer.step()
    velocity = momentum * 2.0 + (1 - dampening) * 1.0
    expected -= lr * velocity
    assert_close(values_of(param), [expected])


def test_sgd_nesterov_looks_ahead():
    param, lr, momentum = make([1.0]), 0.1, 0.9
    optimizer = optim.SGD([param], lr=lr, momentum=momentum, nesterov=True)
    fill_grad(param, [2.0])
    optimizer.step()
    velocity = 2.0
    assert_close(values_of(param), [1.0 - lr * (2.0 + momentum * velocity)])


def test_sgd_weight_decay_folds_into_the_gradient():
    param, lr, decay = make([1.0]), 0.1, 0.01
    optimizer = optim.SGD([param], lr=lr, weight_decay=decay)
    fill_grad(param, [2.0])
    optimizer.step()
    assert_close(values_of(param), [1.0 - lr * (2.0 + decay * 1.0)])


def test_sgd_maximize_flips_the_gradient():
    param, lr = make([1.0]), 0.1
    optimizer = optim.SGD([param], lr=lr, maximize=True)
    fill_grad(param, [2.0])
    optimizer.step()
    assert_close(values_of(param), [1.0 + lr * 2.0])


# ---------------------------------------------------------------------------
# adaptive gradient methods
# ---------------------------------------------------------------------------


def test_adagrad_accumulates_squared_gradients():
    param, lr = make([1.0]), 0.1
    optimizer = optim.Adagrad([param], lr=lr)

    fill_grad(param, [2.0])
    optimizer.step()
    total = 4.0
    expected = 1.0 - lr * 2.0 / math.sqrt(total)

    fill_grad(param, [1.0])
    optimizer.step()
    total += 1.0
    expected -= lr * 1.0 / math.sqrt(total)
    assert_close(values_of(param), [expected])


def test_adadelta_normalises_by_the_running_average():
    param, lr, rho, eps = make([1.0]), 1.0, 0.9, 1e-6
    optimizer = optim.Adadelta([param], lr=lr, rho=rho, eps=eps)

    square_average = (1 - rho) * 4.0
    accumulated = 0.0
    update = math.sqrt(accumulated + eps) / math.sqrt(square_average + eps) * 2.0
    expected = 1.0 - lr * update
    accumulated = rho * accumulated + (1 - rho) * update**2

    fill_grad(param, [2.0])
    optimizer.step()
    assert_close(values_of(param), [expected])


def test_rmsprop_uses_the_average_square():
    param, lr, alpha, momentum = make([1.0]), 0.1, 0.99, 0.9
    optimizer = optim.RMSprop([param], lr=lr, alpha=alpha, momentum=momentum)

    fill_grad(param, [2.0])
    optimizer.step()
    square_average = (1 - alpha) * 4.0
    average = math.sqrt(square_average) + 1e-8
    velocity = 2.0 / average
    expected = 1.0 - lr * velocity

    fill_grad(param, [1.0])
    optimizer.step()
    square_average = alpha * square_average + (1 - alpha) * 1.0
    average = math.sqrt(square_average) + 1e-8
    velocity = momentum * velocity + 1.0 / average
    expected -= lr * velocity
    assert_close(values_of(param), [expected])


def test_rmsprop_centered_subtracts_the_gradient_mean():
    param, lr, alpha = make([1.0]), 0.1, 0.9
    optimizer = optim.RMSprop([param], lr=lr, alpha=alpha, centered=True)

    gradient = 2.0
    square_average = (1 - alpha) * gradient**2
    gradient_average = (1 - alpha) * gradient
    average = math.sqrt(square_average - gradient_average**2) + 1e-8
    expected = 1.0 - lr * gradient / average

    fill_grad(param, [gradient])
    optimizer.step()
    assert_close(values_of(param), [expected])


def test_adam_bias_corrects_the_moments():
    param, lr, beta1, beta2, eps = make([1.0]), 0.1, 0.9, 0.999, 1e-8
    optimizer = optim.Adam([param], lr=lr, betas=(beta1, beta2), eps=eps)

    expected = 1.0
    first_moment = 0.0
    second_moment = 0.0
    for step, gradient in enumerate((2.0, 1.0), start=1):
        first_moment = beta1 * first_moment + (1 - beta1) * gradient
        second_moment = beta2 * second_moment + (1 - beta2) * gradient**2
        correction1 = 1 - beta1**step
        correction2 = 1 - beta2**step
        expected -= (
            lr
            / correction1
            * first_moment
            / (math.sqrt(second_moment) / math.sqrt(correction2) + eps)
        )

    for gradient in (2.0, 1.0):
        fill_grad(param, [gradient])
        optimizer.step()
    assert_close(values_of(param), [expected])


def test_adam_amsgrad_tracks_the_maximum_second_moment():
    param, lr, beta1, beta2, eps = make([1.0]), 0.1, 0.9, 0.999, 1e-8
    optimizer = optim.Adam([param], lr=lr, betas=(beta1, beta2), eps=eps, amsgrad=True)

    expected = 1.0
    first_moment = 0.0
    second_moment = 0.0
    maximum = 0.0
    for step, gradient in enumerate((4.0, 1.0), start=1):
        first_moment = beta1 * first_moment + (1 - beta1) * gradient
        second_moment = beta2 * second_moment + (1 - beta2) * gradient**2
        maximum = max(maximum, second_moment)
        correction1 = 1 - beta1**step
        correction2 = 1 - beta2**step
        expected -= (
            lr
            / correction1
            * first_moment
            / (math.sqrt(maximum) / math.sqrt(correction2) + eps)
        )

    for gradient in (4.0, 1.0):
        fill_grad(param, [gradient])
        optimizer.step()
    assert_close(values_of(param), [expected])


def test_adamw_decays_the_weights_separately():
    param, lr, decay = make([1.0]), 0.1, 0.01
    optimizer = optim.AdamW([param], lr=lr, weight_decay=decay)

    gradient = 2.0
    expected = 1.0 * (1 - lr * decay)
    expected -= lr * gradient / (math.sqrt(gradient**2) + 1e-8)

    fill_grad(param, [gradient])
    optimizer.step()
    assert_close(values_of(param), [expected])


def test_adamax_uses_the_gradient_magnitude():
    param, lr, beta1, beta2 = make([1.0]), 0.1, 0.9, 0.999
    optimizer = optim.Adamax([param], lr=lr, betas=(beta1, beta2))

    expected = 1.0
    first_moment = 0.0
    infinity_norm = 0.0
    for step, gradient in enumerate((2.0, -3.0), start=1):
        first_moment = beta1 * first_moment + (1 - beta1) * gradient
        infinity_norm = max(beta2 * infinity_norm, abs(gradient))
        expected -= (lr / (1 - beta1**step)) * first_moment / (infinity_norm + 1e-8)

    for gradient in (2.0, -3.0):
        fill_grad(param, [gradient])
        optimizer.step()
    assert_close(values_of(param), [expected])


def test_asgd_averages_over_time():
    param, lr = make([1.0]), 0.1
    weight_decay, alpha = 1e-4, 0.75
    optimizer = optim.ASGD([param], lr=lr, lambd=weight_decay, alpha=alpha)

    expected = 1.0
    for step, gradient in enumerate((2.0, 1.0), start=1):
        eta = lr / (1 + weight_decay * lr * step) ** alpha
        expected -= eta * (gradient + weight_decay * expected)

    for gradient in (2.0, 1.0):
        fill_grad(param, [gradient])
        optimizer.step()
    assert_close(values_of(param), [expected], rtol=1e-4)


def test_rprop_grows_and_shrinks_the_step_size():
    param = make([1.0])
    optimizer = optim.Rprop([param], lr=0.1)

    fill_grad(param, [2.0])
    optimizer.step()
    assert_close(values_of(param), [0.9])

    # The same direction grows the step size by a factor of 1.2.
    fill_grad(param, [2.0])
    optimizer.step()
    assert_close(values_of(param), [0.78])

    # A sign change halves the step size and skips the move.
    fill_grad(param, [-2.0])
    optimizer.step()
    assert_close(values_of(param), [0.78])


def test_nadam_reduces_a_quadratic():
    param = make([5.0])
    optimizer = optim.NAdam([param], lr=0.1)
    start = float((param**2).sum())
    for _ in range(60):
        optimizer.zero_grad()
        (param**2).sum().backward()
        optimizer.step()
    assert float((param**2).sum()) < start
    assert abs(param.item()) < 1.0


def test_radam_reduces_a_quadratic():
    param = make([5.0])
    optimizer = optim.RAdam([param], lr=0.1)
    start = float((param**2).sum())
    for _ in range(60):
        optimizer.zero_grad()
        (param**2).sum().backward()
        optimizer.step()
    assert float((param**2).sum()) < start
    assert abs(param.item()) < 1.0


def test_adafactor_reduces_a_quadratic():
    param = make([5.0])
    optimizer = optim.Adafactor([param], lr=0.1)
    start = float((param**2).sum())
    for _ in range(60):
        optimizer.zero_grad()
        (param**2).sum().backward()
        optimizer.step()
    assert float((param**2).sum()) < start
    assert math.isfinite(float(param.item()))


# ---------------------------------------------------------------------------
# LBFGS and Muon
# ---------------------------------------------------------------------------


def test_lbfgs_solves_a_quadratic():
    param = make([5.0])
    optimizer = optim.LBFGS([param], lr=0.5, max_iter=20)

    def closure():
        optimizer.zero_grad()
        loss = ((param - 3.0) ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    assert abs(param.item() - 3.0) < 1e-2


def test_lbfgs_requires_a_closure():
    optimizer = optim.LBFGS([make([1.0])], lr=0.1)
    with pytest.raises(TypeError):
        optimizer.step()


def test_muon_requires_matrix_parameters():
    with pytest.raises(ValueError):
        optim.Muon([make([1.0, 2.0])], lr=0.02)


def test_muon_updates_a_matrix():
    matrix = tp.randn(4, 4, dtype=tp.float64)
    matrix.requires_grad_(True)
    optimizer = optim.Muon([matrix], lr=0.02)
    before = matrix.detach().clone()
    matrix.grad = tp.ones(4, 4, dtype=tp.float64)
    optimizer.step()
    assert tuple(matrix.shape) == (4, 4)
    assert not tp.allclose(matrix.detach(), before)


# ---------------------------------------------------------------------------
# gradient lifecycle and parameter groups
# ---------------------------------------------------------------------------


def test_zero_grad_defaults_to_none():
    param = make([1.0])
    optimizer = optim.SGD([param], lr=0.1)
    fill_grad(param, [2.0])
    optimizer.zero_grad()
    assert param.grad is None


def test_zero_grad_can_keep_zero_tensors():
    param = make([1.0])
    optimizer = optim.SGD([param], lr=0.1)
    fill_grad(param, [2.0])
    optimizer.zero_grad(set_to_none=False)
    assert param.grad is not None
    assert values_of(param.grad) == [0.0]


def test_parameter_groups_keep_independent_learning_rates():
    slow, fast = make([1.0]), make([1.0])
    optimizer = optim.SGD(
        [{"params": [slow], "lr": 0.1}, {"params": [fast], "lr": 0.2}], lr=0.1
    )
    fill_grad(slow, [2.0])
    fill_grad(fast, [2.0])
    optimizer.step()
    assert_close(values_of(slow), [0.8])
    assert_close(values_of(fast), [0.6])


def test_add_param_group_extends_the_optimizer():
    first, second = make([1.0]), make([1.0])
    optimizer = optim.SGD([first], lr=0.1)
    optimizer.add_param_group({"params": [second], "lr": 0.5})
    assert len(optimizer.param_groups) == 2

    fill_grad(first, [2.0])
    fill_grad(second, [2.0])
    optimizer.step()
    assert_close(values_of(first), [0.8])
    assert_close(values_of(second), [0.0])


def test_per_parameter_options_override_defaults():
    param = make([1.0])
    optimizer = optim.SGD([{"params": [param], "weight_decay": 0.5}], lr=0.1)
    fill_grad(param, [2.0])
    optimizer.step()
    assert_close(values_of(param), [1.0 - 0.1 * (2.0 + 0.5 * 1.0)])


def test_state_dict_round_trip_resumes_the_trajectory():
    first = make([1.0])
    optimizer = optim.Adam([first], lr=0.1)
    for gradient in (2.0, 1.0, -1.0):
        fill_grad(first, [gradient])
        optimizer.step()
    saved = optimizer.state_dict()

    restart = make(values_of(first))
    resumed = optim.Adam([restart], lr=0.1)
    resumed.load_state_dict(saved)
    fill_grad(restart, [0.5])
    resumed.step()

    # The same three steps followed by the fourth, without a round trip.
    reference = make([1.0])
    reference_optimizer = optim.Adam([reference], lr=0.1)
    for gradient in (2.0, 1.0, -1.0, 0.5):
        fill_grad(reference, [gradient])
        reference_optimizer.step()

    assert_close(values_of(restart), values_of(reference), rtol=1e-5)


def test_state_dict_describes_groups_and_per_parameter_state():
    first, second = make([1.0]), make([2.0])
    optimizer = optim.SGD([first, second], lr=0.1, momentum=0.9)
    fill_grad(first, [1.0])
    fill_grad(second, [1.0])
    optimizer.step()

    state = optimizer.state_dict()
    assert set(state) == {"state", "param_groups"}
    assert state["param_groups"][0]["lr"] == 0.1
    assert state["param_groups"][0]["momentum"] == 0.9
    assert len(state["state"]) == 2


def test_step_hooks_observe_each_call():
    param = make([1.0])
    optimizer = optim.SGD([param], lr=0.1)
    events = []
    optimizer.register_step_pre_hook(lambda opt, args, kwargs: events.append("pre"))
    optimizer.register_step_post_hook(lambda opt, args, kwargs: events.append("post"))

    fill_grad(param, [2.0])
    optimizer.step()
    assert events == ["pre", "post"]


def test_maximize_reverses_the_adaptive_update():
    param = make([1.0])
    optimizer = optim.Adam([param], lr=0.1, maximize=True)
    fill_grad(param, [2.0])
    optimizer.step()
    assert values_of(param)[0] > 1.0


# ---------------------------------------------------------------------------
# construction contracts
# ---------------------------------------------------------------------------


def test_optimizer_rejects_invalid_parameter_lists():
    with pytest.raises(ValueError):
        optim.SGD([], lr=0.1)
    param = make([1.0])
    with pytest.raises(ValueError):
        optim.SGD([param, param], lr=0.1)
    with pytest.raises(TypeError):
        optim.SGD([[1.0, 2.0]], lr=0.1)


def test_optimizer_rejects_invalid_hyperparameters():
    with pytest.raises(ValueError):
        optim.SGD([make([1.0])], lr=-0.1)
    with pytest.raises(ValueError):
        optim.Adam([make([1.0])], lr=0.1, betas=(1.0, 0.999))
    with pytest.raises(ValueError):
        optim.SGD([make([1.0])], lr=0.1, momentum=0.9, nesterov=True, dampening=0.5)


def test_sparse_adam_rejects_dense_gradients():
    param = make([1.0, 2.0])
    optimizer = optim.SparseAdam([param], lr=0.1)
    fill_grad(param, [1.0, 1.0])
    with pytest.raises(RuntimeError):
        optimizer.step()


def test_foreach_matches_the_single_tensor_path():
    plain = make([1.0])
    batched = make([1.0])
    plain_optimizer = optim.Adam([plain], lr=0.1)
    batched_optimizer = optim.Adam([batched], lr=0.1, foreach=True)
    for _ in range(3):
        fill_grad(plain, [2.0])
        fill_grad(batched, [2.0])
        plain_optimizer.step()
        batched_optimizer.step()
    assert_close(values_of(batched), values_of(plain))


def test_differentiable_learning_rate_receives_its_gradient():
    learning_rate = tp.tensor(0.1, dtype=tp.float64, requires_grad=True)
    base = make([1.0])
    param = base * 1.0
    optimizer = optim.SGD([param], lr=learning_rate, differentiable=True)

    fill_grad(param, [2.0])
    optimizer.step()
    param.sum().backward()

    assert learning_rate.grad is not None
    assert math.isclose(float(learning_rate.grad), -2.0, rel_tol=1e-5)
