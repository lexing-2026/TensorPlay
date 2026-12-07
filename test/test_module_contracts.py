"""Generic contracts every ``nn`` module must satisfy.

Rather than testing one module's arithmetic, this suite walks the shared module
registry and checks the structural promises that hold for all of them: a fresh
instance can run its reference function, its state dict reloads into an equal
copy, ``train``/``eval`` reach every child, gradients land on parameters, and
``zero_grad`` clears them.

Each test rebuilds its module from the fixture so that one test's mutations
(running statistics, gradients, mode switches) never leak into the next.
"""

import copy

import tensorplay as tp
from tensorplay.testing import assert_close
from tensorplay.testing._internal.common_modules import (
    check_parameter_registration,
    check_state_dict_roundtrip,
    check_train_eval,
    count_parameters,
    get_module_infos,
    modules,
    named_parameters_no_duplicate,
    zero_grad,
)
from tensorplay.testing._internal.common_parametrize import (
    instantiate_parametrized_tests,
)
from tensorplay.testing._internal.common_utils import TestCase


class TestModuleContracts(TestCase):
    @modules(get_module_infos())
    def test_forward_matches_reference(self, module_info, module_input):
        module_input = module_info.make_input()
        module, args, kwargs = module_input.unpack()
        actual = module(*args, **kwargs)
        self.assertIsInstance(actual, tp.Tensor)

        if module_input.reference_fn is not None:
            expected = module_input.reference_fn(module, *args, **kwargs)
            assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    @modules(get_module_infos())
    def test_forward_output_is_finite(self, module_info, module_input):
        module, args, kwargs = module_info.make_input().unpack()
        output = module(*args, **kwargs)
        values = output.detach().float()
        self.assertTrue(tp.isfinite(values).all().item(), "forward produced a non-finite value")

    @modules(get_module_infos())
    def test_state_dict_roundtrip(self, module_info, module_input):
        module, _, _ = module_info.make_input().unpack()
        check_state_dict_roundtrip(self, module, copy.deepcopy(module))

    @modules(get_module_infos())
    def test_train_eval_propagates_to_children(self, module_info, module_input):
        module, _, _ = module_info.make_input().unpack()
        check_train_eval(self, module)

    @modules(get_module_infos())
    def test_parameters_are_registered_once(self, module_info, module_input):
        module, _, _ = module_info.make_input().unpack()
        unique = list(named_parameters_no_duplicate(module))
        registered = list(module.named_parameters())
        self.assertEqual(len(unique), len(registered))
        self.assertEqual(
            sorted(name for name, _ in unique),
            sorted(name for name, _ in registered),
        )
        self.assertEqual(
            count_parameters(module, trainable_only=False),
            sum(parameter.numel() for _, parameter in unique),
        )

    @modules(get_module_infos())
    def test_state_dict_keys_match_registered_state(self, module_info, module_input):
        module, _, _ = module_info.make_input().unpack()
        state_keys = set(module.state_dict().keys())
        parameter_keys = {name for name, _ in module.named_parameters()}
        buffer_keys = {name for name, _ in module.named_buffers()}
        self.assertEqual(state_keys, parameter_keys | buffer_keys)

    @modules(get_module_infos())
    def test_backward_reaches_parameters(self, module_info, module_input):
        module, args, kwargs = module_info.make_input().unpack()
        if not module_info.test_backward or count_parameters(module) == 0:
            self.skipTest(f"{module_info.name} has no trainable parameters")

        output = module(*args, **kwargs)
        output.sum().backward()
        gradients = [parameter.grad for _, parameter in named_parameters_no_duplicate(module)]
        self.assertTrue(
            any(gradient is not None for gradient in gradients),
            f"{module_info.name} backward left no parameter gradient",
        )

    @modules(get_module_infos())
    def test_zero_grad_clears_parameter_gradients(self, module_info, module_input):
        module, args, kwargs = module_info.make_input().unpack()
        if count_parameters(module) == 0:
            self.skipTest(f"{module_info.name} has no trainable parameters")

        module(*args, **kwargs).sum().backward()
        zero_grad(module)
        for name, parameter in named_parameters_no_duplicate(module):
            self.assertIsNone(parameter.grad, f"{name} kept a gradient after zero_grad")

    @modules(get_module_infos())
    def test_parameter_registration_count(self, module_info, module_input):
        module, _, _ = module_info.make_input().unpack()
        expected = len(list(module.parameters()))
        check_parameter_registration(self, module, expected)


instantiate_parametrized_tests(TestModuleContracts)
