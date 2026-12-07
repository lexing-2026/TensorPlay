"""Shared fixtures and invariants for ``nn`` module tests.

Three layers live here:

* :class:`ModuleInfo` / :class:`ModuleInput` describe one module and the
  arguments of a forward pass.
* :func:`modules` is a parametrizer that expands a test over a collection of
  module fixtures.
* Invariant helpers check structural properties every module should satisfy,
  independent of its forward math.

Example::

    class TestLinear(TestCase):
        @modules([linear_info()])
        def test_forward(self, module_info, module_input):
            module, args, kwargs = module_input.unpack()
            actual = module(*args, **kwargs)
            expected = module_input.reference_fn(module, *args, **kwargs)
            assert_close(actual, expected)
"""

from dataclasses import dataclass, field
from typing import Any, Callable

import tensorplay as tp

from tensorplay.testing._internal.common_parametrize import _TestParametrizer

__all__ = [
    "ModuleInput",
    "ModuleInfo",
    "FunctionInput",
    "modules",
    "get_module_common_name",
    "get_module_infos",
    "linear_info",
    "conv2d_info",
    "batch_norm2d_info",
    "relu_info",
    "mse_loss_info",
    "cross_entropy_loss_info",
    "softmax_info",
    "max_pool2d_info",
    "dropout_info",
    "named_parameters_no_duplicate",
    "zero_grad",
    "check_state_dict_roundtrip",
    "check_train_eval",
    "check_parameter_registration",
    "count_parameters",
]


@dataclass
class FunctionInput:
    """Callable-input description used by functional tests."""

    input_fn: Callable[[], tuple]
    desc: str = ""
    kwargs: dict[str, Any] = field(default_factory=dict)

    def unpack(self):
        return self.input_fn(), self.kwargs


@dataclass
class ModuleInput:
    """A live module plus the arguments of one forward pass."""

    module: Any
    args: tuple
    kwargs: dict[str, Any] = field(default_factory=dict)
    desc: str = ""
    reference_fn: Callable[..., Any] | None = None

    def unpack(self):
        return self.module, self.args, self.kwargs


@dataclass
class ModuleInfo:
    """A module constructor and a factory for representative inputs."""

    name: str
    module_fn: Callable[[], Any]
    input_fn: Callable[[Any], ModuleInput]
    test_backward: bool = True
    test_module_attributes: bool = True

    @property
    def formatted_name(self):
        return self.name

    def make_input(self):
        module = self.module_fn()
        return self.input_fn(module)


def linear_info():
    def input_fn(module):
        return ModuleInput(
            module=module,
            args=(tp.randn(3, 4),),
            desc="4 -> 3 linear on a batch of 3",
            reference_fn=lambda m, x: tp.nn.functional.linear(x, m.weight, m.bias),
        )

    return ModuleInfo(name="linear", module_fn=lambda: tp.nn.Linear(4, 3), input_fn=input_fn)


def conv2d_info():
    def input_fn(module):
        return ModuleInput(
            module=module,
            args=(tp.randn(2, 3, 8, 8),),
            desc="3 -> 5 channels, 3x3 kernel",
            reference_fn=lambda m, x: tp.nn.functional.conv2d(x, m.weight, m.bias),
        )

    return ModuleInfo(
        name="conv2d",
        module_fn=lambda: tp.nn.Conv2d(3, 5, 3),
        input_fn=input_fn,
    )


def batch_norm2d_info():
    def input_fn(module):
        return ModuleInput(
            module=module,
            args=(tp.randn(4, 3, 4, 4),),
            desc="3 channels, batch of 4",
        )

    return ModuleInfo(
        name="batch_norm2d",
        module_fn=lambda: tp.nn.BatchNorm2d(3),
        input_fn=input_fn,
    )


def relu_info():
    def input_fn(module):
        return ModuleInput(
            module=module,
            args=(tp.randn(16),),
            desc="1-D input",
        )

    return ModuleInfo(name="relu", module_fn=tp.nn.ReLU, input_fn=input_fn)


def mse_loss_info():
    def input_fn(module):
        return ModuleInput(
            module=module,
            args=(tp.randn(4, 3), tp.randn(4, 3)),
            desc="default reduction",
            reference_fn=lambda m, x, y: tp.nn.functional.mse_loss(
                x, y, reduction=m.reduction
            ),
        )

    return ModuleInfo(name="mse_loss", module_fn=tp.nn.MSELoss, input_fn=input_fn)


def cross_entropy_loss_info():
    def input_fn(module):
        target = tp.randint(0, 5, (4,))
        return ModuleInput(
            module=module,
            args=(tp.randn(4, 5), target),
            desc="4 samples over 5 classes",
        )

    return ModuleInfo(
        name="cross_entropy_loss",
        module_fn=tp.nn.CrossEntropyLoss,
        input_fn=input_fn,
    )


def softmax_info():
    def input_fn(module):
        return ModuleInput(
            module=module,
            args=(tp.randn(4, 5),),
            desc="dim=1",
            reference_fn=lambda m, x: tp.nn.functional.softmax(x, dim=m.dim),
        )

    return ModuleInfo(
        name="softmax",
        module_fn=lambda: tp.nn.Softmax(dim=1),
        input_fn=input_fn,
    )


def max_pool2d_info():
    def input_fn(module):
        return ModuleInput(
            module=module,
            args=(tp.randn(2, 3, 8, 8),),
            desc="3x3 kernel",
            reference_fn=lambda m, x: tp.nn.functional.max_pool2d(x, 3),
        )

    return ModuleInfo(
        name="max_pool2d",
        module_fn=lambda: tp.nn.MaxPool2d(3),
        input_fn=input_fn,
        test_backward=False,
    )


def dropout_info():
    def input_fn(module):
        return ModuleInput(
            module=module,
            args=(tp.randn(16),),
            desc="p=0.5, eval mode",
        )

    def module_fn():
        m = tp.nn.Dropout(p=0.5)
        m.eval()
        return m

    return ModuleInfo(
        name="dropout_eval",
        module_fn=module_fn,
        input_fn=input_fn,
        test_backward=False,
    )


def get_module_infos():
    """Returns one :class:`ModuleInfo` per available module fixture."""
    infos = []
    for factory in (
        linear_info,
        conv2d_info,
        batch_norm2d_info,
        relu_info,
        mse_loss_info,
        cross_entropy_loss_info,
        softmax_info,
        max_pool2d_info,
        dropout_info,
    ):
        try:
            infos.append(factory())
        except (AttributeError, TypeError):
            # A build without the module's backend simply omits that fixture.
            continue
    return infos


class modules(_TestParametrizer):
    """Parametrizer that expands a test over a collection of module fixtures.

    Usage::

        @modules(get_module_infos())
        def test_forward(self, module_info, module_input):
            ...
    """

    def __init__(self, module_info_iterable, allowed_dtypes=None):
        self.module_info_list = list(module_info_iterable)
        self.allowed_dtypes = set(allowed_dtypes) if allowed_dtypes is not None else None

    def _parametrize_test(self, test, generic_cls, device_cls=None):
        for info in self.module_info_list:
            module_input = info.make_input()
            yield (
                test,
                info.name,
                {"module_info": info, "module_input": module_input},
                [],
            )


def get_module_common_name(module_cls):
    """Returns a human-readable name for a module class."""
    name = getattr(module_cls, "__name__", str(module_cls))
    return name.lower().replace(".", "_")


def named_parameters_no_duplicate(module, memo=None):
    """Yields ``(name, parameter)`` pairs, skipping shared parameters."""
    if memo is None:
        memo = set()
    for name, param in module.named_parameters(recurse=False):
        if param is None or id(param) in memo:
            continue
        memo.add(id(param))
        yield name, param
    for child_name, child in module.named_children():
        for name, param in named_parameters_no_duplicate(child, memo):
            yield f"{child_name}.{name}", param


def count_parameters(module, trainable_only=True):
    """Returns the number of scalar parameters in ``module``."""
    total = 0
    for _, param in named_parameters_no_duplicate(module):
        if trainable_only and not param.requires_grad:
            continue
        total += param.numel()
    return total


def zero_grad(module, set_to_none=True):
    """Clears gradients on every unique parameter of ``module``."""
    for _, param in named_parameters_no_duplicate(module):
        if set_to_none:
            param.grad = None
        elif param.grad is not None:
            param.grad.zero_()


def check_state_dict_roundtrip(test_case, module, fresh_module=None):
    """Asserts that a state dict reloads into a fresh module unchanged."""
    state = module.state_dict()
    if fresh_module is None:
        try:
            fresh_module = type(module)()
        except TypeError as exc:
            raise TypeError(
                f"{type(module).__name__} needs constructor arguments; pass "
                "fresh_module= to check_state_dict_roundtrip"
            ) from exc
    result = fresh_module.load_state_dict(state)
    missing = getattr(result, "missing_keys", []) if result is not None else []
    unexpected = getattr(result, "unexpected_keys", []) if result is not None else []
    test_case.assertEqual(list(missing), [], "state dict has missing keys")
    test_case.assertEqual(list(unexpected), [], "state dict has unexpected keys")
    for key, value in state.items():
        test_case.assertTrue(
            tp.equal(fresh_module.state_dict()[key], value),
            f"state dict entry {key} did not round-trip",
        )


def check_train_eval(test_case, module):
    """Asserts that ``train``/``eval`` toggle training mode on all children."""
    module.train()
    test_case.assertTrue(module.training)
    for child in module.modules():
        test_case.assertTrue(child.training)
    module.eval()
    test_case.assertFalse(module.training)
    for child in module.modules():
        test_case.assertFalse(child.training)


def check_parameter_registration(test_case, module, expected_count):
    """Asserts the module exposes exactly ``expected_count`` unique parameters."""
    params = list(named_parameters_no_duplicate(module))
    test_case.assertEqual(
        len(params),
        expected_count,
        f"expected {expected_count} unique parameters, got {len(params)}",
    )
