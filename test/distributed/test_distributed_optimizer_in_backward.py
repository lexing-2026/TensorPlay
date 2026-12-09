"""Optimizer-in-backward and post-local-SGD wrappers."""

import pytest

import tensorplay as tp
from tensorplay.distributed.optim.apply_optimizer_in_backward import (
    _get_in_backward_optimizers,
    apply_optimizer_in_backward,
    param_to_acc_grad_map,
    param_to_optim_hook_handle_map,
)
from tensorplay.distributed.optim.post_localSGD_optimizer import (
    PostLocalSGDOptimizer,
)


class _Averager:
    def __init__(self, step=0):
        self.step = step
        self.calls = []

    def average_parameters(self, params):
        self.calls.append(params)


# --- optimizer in backward -------------------------------------------------

def test_applying_an_optimizer_registers_a_hook():
    parameter = tp.nn.Parameter(tp.ones((2,)))

    apply_optimizer_in_backward(tp.optim.SGD, [parameter], {"lr": 0.1})

    assert parameter in param_to_optim_hook_handle_map
    optimizers = _get_in_backward_optimizers(parameter)
    assert len(optimizers) == 1
    assert optimizers[0].param_groups[0]["lr"] == 0.1


def test_the_optimizer_runs_during_backward():
    module = tp.nn.Linear(2, 2)
    parameter = module.weight
    before = parameter.clone()

    apply_optimizer_in_backward(tp.optim.SGD, [parameter], {"lr": 0.5})
    module(tp.ones((1, 2))).sum().backward()

    assert not tp.allclose(parameter, before)
    assert parameter.grad is None


def test_gradients_are_cleared_even_with_several_optimizers():
    module = tp.nn.Linear(2, 2)
    parameter = module.weight

    apply_optimizer_in_backward(tp.optim.SGD, [parameter], {"lr": 0.1})
    apply_optimizer_in_backward(tp.optim.SGD, [parameter], {"lr": 0.2})
    module(tp.ones((1, 2))).sum().backward()

    assert len(_get_in_backward_optimizers(parameter)) == 2
    assert parameter.grad is None


def test_no_hook_is_registered_when_requested():
    parameter = tp.nn.Parameter(tp.ones((2,)))

    apply_optimizer_in_backward(
        tp.optim.SGD, [parameter], {"lr": 0.1}, register_hook=False
    )

    assert parameter not in param_to_optim_hook_handle_map
    assert len(_get_in_backward_optimizers(parameter)) == 1


def test_parameters_without_registration_have_no_optimizers():
    assert _get_in_backward_optimizers(tp.nn.Parameter(tp.ones(1))) == []


def test_every_parameter_in_the_iterable_receives_an_optimizer():
    module = tp.nn.Linear(3, 2)

    apply_optimizer_in_backward(tp.optim.SGD, module.parameters(), {"lr": 0.1})

    assert all(
        _get_in_backward_optimizers(parameter)
        for parameter in module.parameters()
    )
    assert param_to_acc_grad_map == {}


# --- post-local SGD --------------------------------------------------------

def test_the_wrapper_exposes_the_local_optimizer_state():
    module = tp.nn.Linear(2, 2)
    local = tp.optim.SGD(module.parameters(), lr=0.1)
    wrapper = PostLocalSGDOptimizer(local, _Averager())

    assert wrapper.state is local.state
    assert wrapper.param_groups is local.param_groups
    assert repr(wrapper) == repr(local)


def test_a_step_runs_the_local_optimizer_and_averages():
    module = tp.nn.Linear(2, 2)
    local = tp.optim.SGD(module.parameters(), lr=0.5)
    averager = _Averager()
    wrapper = PostLocalSGDOptimizer(local, averager)
    before = module.weight.clone()
    module(tp.ones((1, 2))).sum().backward()

    wrapper.step()

    assert not tp.allclose(module.weight, before)
    assert averager.calls == [wrapper.param_groups]


def test_zero_grad_clears_local_gradients():
    module = tp.nn.Linear(2, 2)
    wrapper = PostLocalSGDOptimizer(
        tp.optim.SGD(module.parameters(), lr=0.1), _Averager()
    )
    module(tp.ones((1, 2))).sum().backward()

    wrapper.zero_grad()

    assert all(parameter.grad is None for parameter in module.parameters())


def test_the_state_dict_records_the_averager_step():
    module = tp.nn.Linear(2, 2)
    averager = _Averager(step=12)
    wrapper = PostLocalSGDOptimizer(
        tp.optim.SGD(module.parameters(), lr=0.1), averager
    )

    assert wrapper.state_dict()["step"] == 12


def test_loading_restores_the_averager_step():
    module = tp.nn.Linear(2, 2)
    averager = _Averager(step=0)
    wrapper = PostLocalSGDOptimizer(
        tp.optim.SGD(module.parameters(), lr=0.1), averager
    )
    saved = wrapper.state_dict()
    saved["step"] = 33

    wrapper.load_state_dict(saved)

    assert averager.step == 33


def test_loading_without_a_step_warns_and_resets():
    module = tp.nn.Linear(2, 2)
    averager = _Averager(step=7)
    wrapper = PostLocalSGDOptimizer(
        tp.optim.SGD(module.parameters(), lr=0.1), averager
    )
    saved = wrapper.state_dict()
    del saved["step"]

    with pytest.warns(UserWarning, match="step counter"):
        wrapper.load_state_dict(saved)

    assert averager.step == 0


def test_adding_a_group_forwards_to_the_local_optimizer():
    module = tp.nn.Linear(2, 2)
    local = tp.optim.SGD(module.parameters(), lr=0.1)
    wrapper = PostLocalSGDOptimizer(local, _Averager())
    extra = tp.nn.Parameter(tp.ones(2))

    wrapper.add_param_group({"params": [extra], "lr": 0.3})

    assert len(local.param_groups) == 2
    assert local.param_groups[-1]["lr"] == 0.3
