"""Checks for stochastic weight averaging helpers.

The averaging functions are pure tensor updates, so each test compares them
with the closed-form running mean or exponential moving average.  The
``AveragedModel`` tests then verify that the helper wires the same update into
the shadow copy of a module and that the shadow copy round-trips through a
``state_dict``.
"""

import math

import pytest

import tensorplay as tp
from tensorplay import nn
from tensorplay.optim import lr_scheduler
from tensorplay.optim.swa_utils import (
    AveragedModel,
    SWALR,
    get_ema_avg_fn,
    get_ema_multi_avg_fn,
    get_swa_avg_fn,
    get_swa_multi_avg_fn,
    update_bn,
)


def tensor(values):
    return tp.tensor(values, dtype=tp.float32)


def values(value):
    return value.detach().tolist()


class SimpleNet(nn.Module):
    def __init__(self, inputs=3, outputs=2):
        super().__init__()
        self.fc = nn.Linear(inputs, outputs)

    def forward(self, x):
        return self.fc(x)


class BufferedNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)
        self.register_buffer("scale", tp.zeros(2))

    def forward(self, x):
        return self.fc(x)


class NormNet(nn.Module):
    def __init__(self, input_features=3, features=5):
        super().__init__()
        self.n_features = features
        self.fc1 = nn.Linear(input_features, features)
        self.bn = nn.BatchNorm1d(features)

    def compute_preactivation(self, x):
        return self.fc1(x)

    def forward(self, x):
        return self.bn(self.fc1(x))


def set_params(model, value):
    with tp.no_grad():
        for param in model.parameters():
            param.fill_(value)


# ---------------------------------------------------------------------------
# averaging functions
# ---------------------------------------------------------------------------


def test_ema_multi_avg_fn_matches_the_closed_form():
    ema = [tensor([0.0, 0.0])]
    update = get_ema_multi_avg_fn(decay=0.9)
    expected = [0.0, 0.0]

    for step, point in enumerate(([2.0, -4.0], [4.0, 4.0]), start=1):
        update(ema, [tensor(point)], step - 1)
        expected = [0.9 * e + 0.1 * p for e, p in zip(expected, point)]
        for got, want in zip(values(ema[0]), expected):
            assert math.isclose(got, want, rel_tol=1e-6)


def test_ema_avg_fn_accepts_out_of_place_values():
    update = get_ema_avg_fn(decay=0.8)
    result = update(tensor([1.0]), tensor([6.0]), 3)
    assert math.isclose(float(result), 0.8 * 1.0 + 0.2 * 6.0, rel_tol=1e-6)


def test_ema_averaging_rejects_out_of_range_decay():
    for decay in (-0.1, 1.1):
        with pytest.raises(ValueError, match="Invalid decay value"):
            get_ema_multi_avg_fn(decay)
        with pytest.raises(ValueError, match="Invalid decay value"):
            get_ema_avg_fn(decay)


def test_swa_multi_avg_fn_is_a_running_mean():
    averaged = [tensor([0.0, 0.0])]
    update = get_swa_multi_avg_fn()

    for step, point in enumerate(([1.0, 3.0], [3.0, 5.0], [5.0, 1.0]), start=1):
        update(averaged, [tensor(point)], step - 1)
        expected = [sum(p[i] for p in ([1.0, 3.0], [3.0, 5.0], [5.0, 1.0])[:step]) / step for i in (0, 1)]
        for got, want in zip(values(averaged[0]), expected):
            assert math.isclose(got, want, rel_tol=1e-6)


def test_swa_avg_fn_is_a_running_mean():
    update = get_swa_avg_fn()
    # A zero count replaces the average with the current point.
    first = update(tensor([2.0]), tensor([4.0]), 0)
    assert math.isclose(float(first), 4.0, rel_tol=1e-6)
    second = update(tensor([4.0]), tensor([6.0]), 2)
    assert math.isclose(float(second), 4.0 + (6.0 - 4.0) / 3, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# AveragedModel
# ---------------------------------------------------------------------------


def test_averaged_model_starts_as_a_copy_and_delegates_forward():
    model = SimpleNet()
    averaged = AveragedModel(model)
    assert averaged.n_averaged.item() == 0
    inputs = tp.randn(2, 3)
    assert tp.allclose(averaged(inputs), model(inputs))
    for shadow, live in zip(averaged.parameters(), model.parameters()):
        assert tp.allclose(shadow, live)


def test_averaged_model_swa_matches_the_running_mean():
    model = SimpleNet()
    averaged = AveragedModel(model)
    expected = [None, None]

    for step, point in enumerate((0.5, 1.5, -0.5), start=1):
        set_params(model, point)
        averaged.update_parameters(model)
        for index, shadow in enumerate(averaged.parameters()):
            mean = sum(p for p in (0.5, 1.5, -0.5)[:step]) / step
            assert tp.allclose(shadow.detach(), tp.full_like(shadow, mean))
        expected[0] = step

    assert averaged.n_averaged.item() == 3


def test_averaged_model_ema_matches_the_closed_form():
    model = SimpleNet()
    decay = 0.75
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay))
    ema = None

    for point in (0.5, 1.5, -0.5):
        set_params(model, point)
        averaged.update_parameters(model)
        ema = point if ema is None else decay * ema + (1 - decay) * point
        for shadow in averaged.parameters():
            assert tp.allclose(shadow.detach(), tp.full_like(shadow, ema))


def test_averaged_model_single_avg_fn_matches_multi_avg_fn():
    model_a = SimpleNet()
    model_b = SimpleNet()
    single = AveragedModel(model_a, avg_fn=get_ema_avg_fn(0.9))
    multi = AveragedModel(model_b, multi_avg_fn=get_ema_multi_avg_fn(0.9))
    for point in (1.0, 2.0, 4.0):
        set_params(model_a, point)
        set_params(model_b, point)
        single.update_parameters(model_a)
        multi.update_parameters(model_b)
    for left, right in zip(single.parameters(), multi.parameters()):
        assert tp.allclose(left, right, rtol=1e-6, atol=1e-7)


def test_averaged_model_use_buffers_averages_registered_buffers():
    model = BufferedNet()
    averaged = AveragedModel(model, use_buffers=True)

    with tp.no_grad():
        model.scale.fill_(0.0)
    averaged.update_parameters(model)
    with tp.no_grad():
        model.scale.fill_(2.0)
    averaged.update_parameters(model)

    assert tp.allclose(averaged.module.scale, tp.full_like(averaged.module.scale, 1.0))


def test_averaged_model_copies_buffers_when_they_are_not_averaged():
    model = BufferedNet()
    averaged = AveragedModel(model)
    with tp.no_grad():
        model.scale.fill_(7.0)
    averaged.update_parameters(model)
    assert tp.allclose(averaged.module.scale, tp.full_like(averaged.module.scale, 7.0))


def test_averaged_model_state_dict_round_trip():
    model = SimpleNet()
    averaged = AveragedModel(model)
    for point in (1.0, 2.0, 3.0):
        set_params(model, point)
        averaged.update_parameters(model)

    other = AveragedModel(SimpleNet())
    other.load_state_dict(averaged.state_dict())
    assert other.n_averaged.item() == averaged.n_averaged.item()
    for left, right in zip(averaged.parameters(), other.parameters()):
        assert tp.allclose(left, right)


def test_averaged_model_rejects_two_averaging_functions():
    with pytest.raises(AssertionError):
        AveragedModel(SimpleNet(), avg_fn=get_ema_avg_fn(), multi_avg_fn=get_ema_multi_avg_fn())


# ---------------------------------------------------------------------------
# batch-norm refresh
# ---------------------------------------------------------------------------


def _batches(count=20, features=3, batch_size=5):
    data = tp.randn(count, features)
    return [data[start : start + batch_size] for start in range(0, count, batch_size)]


def test_update_bn_matches_the_observed_statistics():
    model = NormNet(input_features=3, features=5)
    model.train()
    batches = _batches()

    batch_preactivations = [
        model.compute_preactivation(batch).detach() for batch in batches
    ]
    stacked = tp.cat(batch_preactivations, dim=0)
    mean = stacked.mean(dim=0)
    # Each batch contributes its unbiased variance to the cumulative average.
    variance = sum(
        ((batch - batch.mean(dim=0)) ** 2).sum(dim=0) / (batch.shape[0] - 1)
        for batch in batch_preactivations
    ) / len(batch_preactivations)

    update_bn(batches, model)

    assert tp.allclose(model.bn.running_mean, mean, rtol=1e-4, atol=1e-4)
    assert tp.allclose(model.bn.running_var, variance, rtol=1e-4, atol=1e-4)
    assert model.training


def test_update_bn_preserves_eval_mode_and_momentum():
    model = NormNet(input_features=3, features=5)
    model.bn.momentum = 0.3
    model.eval()
    update_bn(_batches(), model)
    assert not model.training
    assert model.bn.momentum == 0.3


def test_update_bn_is_a_no_op_without_batch_norm():
    model = SimpleNet()
    model.eval()
    update_bn([tp.randn(2, 3)], model)
    assert not model.training


def test_update_bn_accepts_tuple_batches():
    model = NormNet(input_features=3, features=5)
    model.train()
    inputs = _batches()
    paired = [(batch, tp.zeros(batch.shape[0])) for batch in inputs]
    update_bn(paired, model)


# ---------------------------------------------------------------------------
# SWALR annealing
# ---------------------------------------------------------------------------


def _make_optimizer(groups=1):
    params = [[tp.tensor([1.0], requires_grad=True)] for _ in range(groups)]
    return tp.optim.SGD(
        [{"params": group, "lr": 1.0} for group in params], lr=1.0
    )


def test_swalr_linear_anneal_matches_the_closed_form():
    optimizer = _make_optimizer()
    scheduler = SWALR(optimizer, swa_lr=0.1, anneal_epochs=4, anneal_strategy="linear")
    observed = [optimizer.param_groups[0]["lr"]]
    for step in range(1, 5):
        optimizer.step()
        scheduler.step()
        observed.append(optimizer.param_groups[0]["lr"])

    expected = []
    for step in range(5):
        alpha = min(1.0, step / 4)
        expected.append(0.1 * alpha + 1.0 * (1 - alpha))
    for got, want in zip(observed, expected):
        assert math.isclose(got, want, rel_tol=1e-5, abs_tol=1e-6)


def test_swalr_cosine_anneal_matches_the_closed_form():
    optimizer = _make_optimizer()
    scheduler = SWALR(optimizer, swa_lr=0.1, anneal_epochs=4, anneal_strategy="cos")
    observed = [optimizer.param_groups[0]["lr"]]
    for _ in range(4):
        optimizer.step()
        scheduler.step()
        observed.append(optimizer.param_groups[0]["lr"])

    expected = []
    for step in range(5):
        alpha = (1 - math.cos(math.pi * min(1.0, step / 4))) / 2
        expected.append(0.1 * alpha + 1.0 * (1 - alpha))
    for got, want in zip(observed, expected):
        assert math.isclose(got, want, rel_tol=1e-5, abs_tol=1e-6)


def test_swalr_supports_per_group_learning_rates():
    optimizer = _make_optimizer(groups=2)
    scheduler = SWALR(optimizer, swa_lr=[0.1, 0.2], anneal_epochs=2, anneal_strategy="linear")
    for _ in range(2):
        optimizer.step()
        scheduler.step()
    assert math.isclose(optimizer.param_groups[0]["lr"], 0.1, rel_tol=1e-5)
    assert math.isclose(optimizer.param_groups[1]["lr"], 0.2, rel_tol=1e-5)


def test_swalr_rejects_invalid_hyperparameters():
    optimizer = _make_optimizer(groups=2)
    with pytest.raises(ValueError, match="anneal_strategy must"):
        SWALR(optimizer, swa_lr=0.1, anneal_strategy="exponential")
    with pytest.raises(ValueError, match="anneal_epochs must"):
        SWALR(optimizer, swa_lr=0.1, anneal_epochs=-1)
    with pytest.raises(ValueError, match="anneal_epochs must"):
        SWALR(optimizer, swa_lr=0.1, anneal_epochs=1.5)
    with pytest.raises(ValueError, match="swa_lr has"):
        SWALR(_make_optimizer(groups=3), swa_lr=[0.1, 0.2])


def test_swalr_state_dict_round_trip_restores_the_schedule():
    optimizer = _make_optimizer()
    scheduler = SWALR(optimizer, swa_lr=0.1, anneal_epochs=4, anneal_strategy="linear")
    for _ in range(2):
        optimizer.step()
        scheduler.step()
    saved = scheduler.state_dict()

    fresh_optimizer = _make_optimizer()
    fresh_optimizer.param_groups[0]["lr"] = optimizer.param_groups[0]["lr"]
    restored = SWALR(fresh_optimizer, swa_lr=0.1, anneal_epochs=4, anneal_strategy="linear")
    restored.load_state_dict(saved)

    assert restored.last_epoch == scheduler.last_epoch
    for _ in range(2):
        optimizer.step()
        scheduler.step()
        fresh_optimizer.step()
        restored.step()
    assert math.isclose(
        fresh_optimizer.param_groups[0]["lr"],
        optimizer.param_groups[0]["lr"],
        rel_tol=1e-5,
        abs_tol=1e-6,
    )


def test_swalr_is_an_lr_scheduler():
    scheduler = SWALR(_make_optimizer(), swa_lr=0.1)
    assert isinstance(scheduler, lr_scheduler.LRScheduler)
