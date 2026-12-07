"""Contracts shared by every optimizer implementation.

The suite builds each optimizer from its fixture and checks behaviour that does
not depend on the update formula: one step moves the parameters, repeated steps
reduce a quadratic objective, ``zero_grad`` clears gradients, parameter groups
expose their hyperparameters, an invalid configuration is rejected, and the
state dict round-trips through ``load_state_dict``.
"""

import tensorplay as tp
from tensorplay.testing._internal.common_optimizers import (
    OptimizerErrorEnum,
    get_error_inputs_for_all_optims,
    get_optim_infos,
    optims,
)
from tensorplay.testing._internal.common_parametrize import (
    instantiate_parametrized_tests,
)
from tensorplay.testing._internal.common_utils import TestCase


def _quadratic(params):
    return sum((parameter ** 2).sum() for parameter in params)


def _zero_gradients(params):
    for parameter in params:
        parameter.grad = None


class TestOptimizerContracts(TestCase):
    @optims(get_optim_infos())
    def test_construction_exposes_a_parameter_group(self, optim_info, dtype):
        optim_input = optim_info.optim_inputs_func("cpu", dtype)
        optimizer = optim_info.optim_cls(optim_input.params, **optim_input.kwargs)

        self.assertEqual(len(optimizer.param_groups), 1)
        group = optimizer.param_groups[0]
        self.assertIn("params", group)
        self.assertEqual(len(list(group["params"])), len(optim_input.params))

    @optims(get_optim_infos())
    def test_step_moves_parameters(self, optim_info, dtype):
        optim_input = optim_info.optim_inputs_func("cpu", dtype)
        params = optim_input.params
        optimizer = optim_info.optim_cls(params, **optim_input.kwargs)

        _quadratic(params).backward()
        before = [parameter.detach().clone() for parameter in params]
        optimizer.step()

        moved = any(
            not tp.equal(parameter.detach(), old)
            for parameter, old in zip(params, before)
        )
        self.assertTrue(moved, f"{optim_info.name} left every parameter unchanged")

    @optims(get_optim_infos())
    def test_repeated_steps_reduce_a_quadratic(self, optim_info, dtype):
        optim_input = optim_info.optim_inputs_func("cpu", dtype)
        params = optim_input.params
        optimizer = optim_info.optim_cls(params, **optim_input.kwargs)

        initial = _quadratic(params).item()
        for _ in range(30):
            optimizer.zero_grad(set_to_none=True)
            loss = _quadratic(params)
            loss.backward()
            optimizer.step()

        final = _quadratic(params).item()
        self.assertLess(
            final,
            initial,
            f"{optim_info.name} failed to reduce the objective "
            f"({initial} -> {final})",
        )

    @optims(get_optim_infos())
    def test_zero_grad_clears_every_gradient(self, optim_info, dtype):
        optim_input = optim_info.optim_inputs_func("cpu", dtype)
        params = optim_input.params
        optimizer = optim_info.optim_cls(params, **optim_input.kwargs)

        _quadratic(params).backward()
        self.assertTrue(any(parameter.grad is not None for parameter in params))

        optimizer.zero_grad(set_to_none=True)
        for parameter in params:
            self.assertIsNone(parameter.grad)

    @optims(get_optim_infos())
    def test_state_dict_roundtrips(self, optim_info, dtype):
        optim_input = optim_info.optim_inputs_func("cpu", dtype)
        params = optim_input.params
        optimizer = optim_info.optim_cls(params, **optim_input.kwargs)

        _quadratic(params).backward()
        optimizer.step()

        state = optimizer.state_dict()
        self.assertIn("state", state)
        self.assertIn("param_groups", state)

        # Loading the same state back must preserve the hyperparameters and
        # leave the optimizer able to take another step.
        optimizer.load_state_dict(state)
        loaded = optimizer.state_dict()
        self.assertEqual(
            loaded["param_groups"][0]["lr"],
            state["param_groups"][0]["lr"],
        )
        self.assertEqual(set(loaded["state"].keys()), set(state["state"].keys()))

        optimizer.zero_grad(set_to_none=True)
        _quadratic(params).backward()
        optimizer.step()

    @optims(get_optim_infos())
    def test_invalid_lr_is_rejected(self, optim_info, dtype):
        inputs = [
            error
            for error in get_error_inputs_for_all_optims("cpu", dtype)
            if error.error_on == OptimizerErrorEnum.CONSTRUCTION_ERROR
        ]
        # The fixtures are ordered per optimizer; pick the pair that belongs to
        # this optimizer, since the error objects do not carry the class.
        optim_names = [info.name for info in get_optim_infos()]
        position = optim_names.index(optim_info.name)
        own = inputs[position * 2 : position * 2 + 2]
        self.assertEqual(len(own), 2)

        for error in own:
            optim_input = error.optimizer_error_input
            with self.assertRaises(error.error_type):
                optim_info.optim_cls(optim_input.params, **optim_input.kwargs)


instantiate_parametrized_tests(TestOptimizerContracts)
