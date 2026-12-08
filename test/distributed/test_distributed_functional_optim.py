"""Functional optimizers that update parameters from explicit gradients.

Each class keeps its own one-group state instead of reading ``param.grad``, so
the update rules are compared against the matching local optimizer while the
step counters and momentum buffers stay visible.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.optim.functional_adadelta import _FunctionalAdadelta
from tensorplay.distributed.optim.functional_adagrad import _FunctionalAdagrad
from tensorplay.distributed.optim.functional_adam import _FunctionalAdam
from tensorplay.distributed.optim.functional_adamax import _FunctionalAdamax
from tensorplay.distributed.optim.functional_adamw import _FunctionalAdamW
from tensorplay.distributed.optim.functional_rmsprop import _FunctionalRMSprop
from tensorplay.distributed.optim.functional_rprop import _FunctionalRprop
from tensorplay.distributed.optim.functional_sgd import _FunctionalSGD
from tensorplay.distributed.optim.utils import as_functional_optim

from tensorplay.distributed.optim import utils as functional_utils


def parameter():
    return tp.nn.Parameter(tp.tensor([1.0, 2.0], dtype=tp.float32))


def gradient():
    return tp.tensor([0.5, -0.25], dtype=tp.float32)


def updated_values(optimizer, steps=2):
    value = parameter()
    instance = optimizer([value])
    for _ in range(steps):
        instance.step([gradient()])
    return value.tolist(), instance


OPTIMIZERS = [
    (
        "sgd",
        lambda params: _FunctionalSGD(params, lr=0.1),
        lambda params: tp.optim.SGD(params, lr=0.1),
    ),
    (
        "sgd-momentum",
        lambda params: _FunctionalSGD(params, lr=0.1, momentum=0.9),
        lambda params: tp.optim.SGD(params, lr=0.1, momentum=0.9),
    ),
    (
        "adam",
        lambda params: _FunctionalAdam(params, lr=0.01),
        lambda params: tp.optim.Adam(params, lr=0.01),
    ),
    (
        "adagrad",
        lambda params: _FunctionalAdagrad(params, lr=0.1),
        lambda params: tp.optim.Adagrad(params, lr=0.1),
    ),
    (
        "adadelta",
        lambda params: _FunctionalAdadelta(params, lr=1.0),
        lambda params: tp.optim.Adadelta(params, lr=1.0),
    ),
    (
        "adamax",
        lambda params: _FunctionalAdamax(params, lr=0.01),
        lambda params: tp.optim.Adamax(params, lr=0.01),
    ),
    (
        "rmsprop",
        lambda params: _FunctionalRMSprop(params, lr=0.01, momentum=0.1),
        lambda params: tp.optim.RMSprop(params, lr=0.01, momentum=0.1),
    ),
    (
        "rprop",
        lambda params: _FunctionalRprop(params, lr=0.01),
        lambda params: tp.optim.Rprop(params, lr=0.01),
    ),
]


@pytest.mark.parametrize(
    "functional_class,local_class",
    [entry[1:] for entry in OPTIMIZERS],
    ids=[entry[0] for entry in OPTIMIZERS],
)
def test_a_functional_step_matches_its_local_optimizer(functional_class, local_class):
    reference = parameter()
    local = local_class([reference])
    candidate = parameter()

    functional = functional_class([candidate])
    for _ in range(2):
        reference.grad = gradient()
        local.step()
        functional.step([gradient()])

    assert candidate.tolist() == reference.tolist()


@pytest.mark.parametrize(
    "functional_class,local_class",
    [entry[1:] for entry in OPTIMIZERS],
    ids=[entry[0] for entry in OPTIMIZERS],
)
def test_a_single_parameter_step_matches_the_batched_update(
    functional_class, local_class
):
    reference = parameter()
    local = local_class([reference])
    candidate = parameter()
    functional = functional_class([candidate])

    for _ in range(2):
        reference.grad = gradient()
        local.step()
        functional.step_param(candidate, gradient())

    assert candidate.tolist() == reference.tolist()


OPTION_VARIANTS = [
    (
        "sgd-weight-decay",
        lambda params: _FunctionalSGD(params, lr=0.1, weight_decay=0.01),
        lambda params: tp.optim.SGD(params, lr=0.1, weight_decay=0.01),
    ),
    (
        "sgd-nesterov",
        lambda params: _FunctionalSGD(params, lr=0.1, momentum=0.9, nesterov=True),
        lambda params: tp.optim.SGD(params, lr=0.1, momentum=0.9, nesterov=True),
    ),
    (
        "sgd-maximize",
        lambda params: _FunctionalSGD(params, lr=0.1, maximize=True),
        lambda params: tp.optim.SGD(params, lr=0.1, maximize=True),
    ),
    (
        "adam-weight-decay",
        lambda params: _FunctionalAdam(params, lr=0.01, weight_decay=0.01),
        lambda params: tp.optim.Adam(params, lr=0.01, weight_decay=0.01),
    ),
    (
        "adam-amsgrad",
        lambda params: _FunctionalAdam(params, lr=0.01, amsgrad=True),
        lambda params: tp.optim.Adam(params, lr=0.01, amsgrad=True),
    ),
    (
        "adam-maximize",
        lambda params: _FunctionalAdam(params, lr=0.01, maximize=True),
        lambda params: tp.optim.Adam(params, lr=0.01, maximize=True),
    ),
    (
        "rmsprop-centered",
        lambda params: _FunctionalRMSprop(params, lr=0.01, centered=True),
        lambda params: tp.optim.RMSprop(params, lr=0.01, centered=True),
    ),
    (
        "rmsprop-weight-decay",
        lambda params: _FunctionalRMSprop(params, lr=0.01, weight_decay=0.01),
        lambda params: tp.optim.RMSprop(params, lr=0.01, weight_decay=0.01),
    ),
    (
        "adagrad-weight-decay",
        lambda params: _FunctionalAdagrad(
            params, lr=0.1, weight_decay=0.01, lr_decay=0.5
        ),
        lambda params: tp.optim.Adagrad(
            params, lr=0.1, weight_decay=0.01, lr_decay=0.5
        ),
    ),
    (
        "adadelta-weight-decay",
        lambda params: _FunctionalAdadelta(params, lr=1.0, weight_decay=0.01),
        lambda params: tp.optim.Adadelta(params, lr=1.0, weight_decay=0.01),
    ),
]


@pytest.mark.parametrize(
    "functional_class,local_class",
    [entry[1:] for entry in OPTION_VARIANTS],
    ids=[entry[0] for entry in OPTION_VARIANTS],
)
def test_option_variants_match_their_local_optimizer(functional_class, local_class):
    values, _ = updated_values(functional_class)

    reference = parameter()
    local = local_class([reference])
    for _ in range(2):
        reference.grad = gradient()
        local.step()

    assert values == reference.tolist()


STATE_KEYS = [
    ("sgd", lambda params: _FunctionalSGD(params, lr=0.1), []),
    (
        "sgd-momentum",
        lambda params: _FunctionalSGD(params, lr=0.1, momentum=0.9),
        ["momentum_buffer"],
    ),
    (
        "adam",
        lambda params: _FunctionalAdam(params, lr=0.01),
        ["exp_avg", "exp_avg_sq", "step"],
    ),
    (
        "adagrad",
        lambda params: _FunctionalAdagrad(params, lr=0.1),
        ["step", "sum"],
    ),
    (
        "adadelta",
        lambda params: _FunctionalAdadelta(params, lr=1.0),
        ["acc_delta", "square_avg", "step"],
    ),
    (
        "adamax",
        lambda params: _FunctionalAdamax(params, lr=0.01),
        ["exp_avg", "exp_inf", "step"],
    ),
    (
        "rmsprop",
        lambda params: _FunctionalRMSprop(params, lr=0.01, momentum=0.1),
        ["momentum_buffer", "square_avg", "step"],
    ),
    (
        "rprop",
        lambda params: _FunctionalRprop(params, lr=0.01),
        ["prev", "step", "step_size"],
    ),
]


@pytest.mark.parametrize(
    "functional_class,expected",
    [entry[1:] for entry in STATE_KEYS],
    ids=[entry[0] for entry in STATE_KEYS],
)
def test_the_state_records_the_algorithm_buffers(functional_class, expected):
    value = parameter()
    functional = functional_class([value])

    functional.step([gradient()])

    assert sorted(functional.state[value]) == expected


def test_adam_counts_its_steps():
    value = parameter()
    functional = _FunctionalAdam([value], lr=0.01)

    functional.step([gradient()])
    functional.step([gradient()])

    assert functional.state[value]["step"].item() == 2


def test_sgd_stores_the_first_gradient_as_the_momentum_buffer():
    value = parameter()
    functional = _FunctionalSGD([value], lr=0.1, momentum=0.9)

    functional.step([gradient()])

    assert functional.state[value]["momentum_buffer"].tolist() == [0.5, -0.25]


def test_momentum_is_reused_on_the_next_step():
    value = parameter()
    functional = _FunctionalSGD([value], lr=0.1, momentum=0.9)

    functional.step([tp.ones(2)])
    functional.step([tp.ones(2)])

    assert functional.state[value]["momentum_buffer"].tolist() == pytest.approx(
        [1.9, 1.9]
    )


FUNCTIONAL_CLASSES = [
    ("sgd", _FunctionalSGD),
    ("adam", _FunctionalAdam),
    ("adamw", _FunctionalAdamW),
    ("adagrad", _FunctionalAdagrad),
    ("adadelta", _FunctionalAdadelta),
    ("adamax", _FunctionalAdamax),
    ("rmsprop", _FunctionalRMSprop),
    ("rprop", _FunctionalRprop),
]


@pytest.mark.parametrize(
    "functional_class", [entry[1] for entry in FUNCTIONAL_CLASSES],
    ids=[entry[0] for entry in FUNCTIONAL_CLASSES],
)
def test_an_empty_parameter_list_is_rejected(functional_class):
    with pytest.raises(ValueError, match="empty parameter list"):
        functional_class([])


@pytest.mark.parametrize(
    "optimizer_class",
    [
        tp.optim.SGD,
        tp.optim.Adam,
        tp.optim.AdamW,
        tp.optim.Adagrad,
        tp.optim.Adadelta,
        tp.optim.Adamax,
        tp.optim.RMSprop,
        tp.optim.Rprop,
    ],
)
def test_the_factory_allows_an_empty_parameter_list(optimizer_class):
    functional = as_functional_optim(optimizer_class, lr=0.1)

    assert functional.param_group["params"] == []


def test_registering_a_functional_optimizer_keeps_the_first_entry():
    class _Custom:
        pass

    functional_utils.functional_optim_map["custom"] = _Custom

    try:
        functional_utils.register_functional_optim("custom", object)
        assert functional_utils.functional_optim_map["custom"] is _Custom
    finally:
        functional_utils.functional_optim_map.pop("custom", None)


@pytest.mark.parametrize(
    "functional_class", [entry[1] for entry in FUNCTIONAL_CLASSES],
    ids=[entry[0] for entry in FUNCTIONAL_CLASSES],
)
def test_every_step_requires_one_gradient_per_parameter(functional_class):
    functional = functional_class([parameter()])

    with pytest.raises(ValueError, match="does not equal"):
        functional.step([])


SKIPPING_OPTIMIZERS = [
    ("sgd", lambda params: _FunctionalSGD(params, lr=0.1)),
    ("sgd-momentum", lambda params: _FunctionalSGD(params, lr=0.1, momentum=0.9)),
    ("adam", lambda params: _FunctionalAdam(params, lr=0.01)),
    ("adadelta", lambda params: _FunctionalAdadelta(params, lr=1.0)),
    ("adamax", lambda params: _FunctionalAdamax(params, lr=0.01)),
    ("rmsprop", lambda params: _FunctionalRMSprop(params, lr=0.01)),
    ("rprop", lambda params: _FunctionalRprop(params, lr=0.01)),
]


@pytest.mark.parametrize(
    "functional_class", [entry[1] for entry in SKIPPING_OPTIMIZERS],
    ids=[entry[0] for entry in SKIPPING_OPTIMIZERS],
)
def test_a_missing_gradient_leaves_the_parameter_and_state_alone(functional_class):
    value = parameter()
    functional = functional_class([value])

    functional.step([None])

    assert value.tolist() == [1.0, 2.0]
    assert value not in functional.state


def test_adagrad_prepares_state_when_it_is_constructed():
    value = parameter()

    functional = _FunctionalAdagrad([value], lr=0.1)

    assert sorted(functional.state[value]) == ["step", "sum"]
    assert functional.state[value]["sum"].tolist() == [0.0, 0.0]


def test_adagrad_rejects_a_step_without_gradients():
    # The step forwards every parameter but only the accumulated buffers for
    # parameters that received a gradient, so an all-missing step cannot be
    # paired up.
    functional = _FunctionalAdagrad([parameter()], lr=0.1)

    with pytest.raises(ValueError):
        functional.step([None])


EAGER_STATE_INITIALISERS = [
    ("adam", lambda params: _FunctionalAdam(params, lr=0.01)),
    ("adagrad", lambda params: _FunctionalAdagrad(params, lr=0.1)),
    ("adadelta", lambda params: _FunctionalAdadelta(params, lr=1.0)),
    ("adamax", lambda params: _FunctionalAdamax(params, lr=0.01)),
]


@pytest.mark.parametrize(
    "functional_class", [entry[1] for entry in EAGER_STATE_INITIALISERS],
    ids=[entry[0] for entry in EAGER_STATE_INITIALISERS],
)
def test_step_param_without_a_gradient_still_initialises_the_state(functional_class):
    value = parameter()
    functional = functional_class([value])

    functional.step_param(value, None)

    assert value.tolist() == [1.0, 2.0]
    assert value in functional.state


LAZY_STATE_INITIALISERS = [
    ("sgd", lambda params: _FunctionalSGD(params, lr=0.1)),
    ("rmsprop", lambda params: _FunctionalRMSprop(params, lr=0.01)),
    ("rprop", lambda params: _FunctionalRprop(params, lr=0.01)),
]


@pytest.mark.parametrize(
    "functional_class", [entry[1] for entry in LAZY_STATE_INITIALISERS],
    ids=[entry[0] for entry in LAZY_STATE_INITIALISERS],
)
def test_step_param_without_a_gradient_defers_the_state(functional_class):
    value = parameter()
    functional = functional_class([value])

    functional.step_param(value, None)

    assert value.tolist() == [1.0, 2.0]
    assert value not in functional.state


def test_adamw_step_is_not_wired_to_the_local_update():
    # The functional AdamW forwards a decoupled-weight-decay flag that the
    # local kernel does not accept, so the update raises before the parameter
    # changes.
    value = parameter()
    functional = _FunctionalAdamW([value], lr=0.01)

    with pytest.raises(TypeError, match="decoupled_weight_decay"):
        functional.step([gradient()])

    assert value.tolist() == [1.0, 2.0]
