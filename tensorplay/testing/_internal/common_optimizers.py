"""Optimizer test fixtures and a parametrizer for optimizer test suites.

An :class:`OptimizerInfo` bundles an optimizer class with a factory that
produces representative :class:`OptimizerInput` values.  A test then exercises
the optimizer generically:

    class TestStep(TestCase):
        @optims(get_optim_infos())
        def test_step(self, device, dtype, optim_info):
            optim_input = optim_info.optim_inputs_func(device)
            opt = optim_info.optim_cls(optim_input.params, **optim_input.kwargs)
            ...

Keeping inputs data (rather than closures) lets error-input tests reuse the
same fixtures and report the offending configuration by name.
"""

from enum import Enum
from typing import Any

import tensorplay as tp

from tensorplay.testing._internal.common_parametrize import _TestParametrizer

__all__ = [
    "OptimizerInput",
    "OptimizerInfo",
    "OptimizerErrorEnum",
    "ErrorOptimizerInput",
    "optims",
    "optim_inputs_func_sgd",
    "optim_inputs_func_adam",
    "optim_inputs_func_adamw",
    "optim_inputs_func_rmsprop",
    "optim_inputs_func_adagrad",
    "optim_inputs_func_adadelta",
    "optim_inputs_func_adamax",
    "optim_inputs_func_asgd",
    "optim_inputs_func_nadam",
    "optim_inputs_func_radam",
    "optim_inputs_func_rprop",
    "get_optim_infos",
    "get_error_inputs_for_all_optims",
]


class OptimizerInput:
    """Contains args / kwargs to be passed to an optimizer constructor."""

    __slots__ = ["params", "kwargs", "desc"]

    def __init__(self, params, kwargs, desc=""):
        self.params = params
        self.kwargs = kwargs
        self.desc = desc

    def __repr__(self):
        return f"params={self.params}, kwargs={self.kwargs}, desc={self.desc}"


class OptimizerErrorEnum(Enum):
    """Enumerates when an error is raised when testing optimizers."""

    CONSTRUCTION_ERROR = 0
    STEP_ERROR = 1


class ErrorOptimizerInput:
    """An :class:`OptimizerInput` paired with the error it must produce."""

    __slots__ = ["optimizer_error_input", "error_on", "error_type", "error_regex"]

    def __init__(
        self,
        optimizer_error_input,
        *,
        error_on=OptimizerErrorEnum.CONSTRUCTION_ERROR,
        error_type=RuntimeError,
        error_regex="",
    ):
        self.optimizer_error_input = optimizer_error_input
        self.error_on = error_on
        self.error_type = error_type
        self.error_regex = error_regex


class OptimizerInfo:
    """Optimizer information to be used in testing."""

    def __init__(
        self,
        optim_cls,
        *,
        optim_inputs_func,
        optim_error_inputs_func=None,
        supports_sparse=False,
        supports_param_groups=True,
        supports_complex=True,
        step_requires_closure=False,
        skips=(),
        decorators=None,
    ):
        self.optim_cls = optim_cls
        self.optim_inputs_func = optim_inputs_func
        self.optim_error_inputs_func = optim_error_inputs_func
        self.supports_sparse = supports_sparse
        self.supports_param_groups = supports_param_groups
        self.supports_complex = supports_complex
        self.step_requires_closure = step_requires_closure
        self.decorators = (*((decorators or ())), *skips)

    @property
    def name(self):
        return self.optim_cls.__name__

    def get_decorators(self, test_class, test_name, device, dtype, param_kwargs):
        return list(self.decorators)

    def __repr__(self):
        return f"OptimizerInfo(name={self.name})"


def _make_params(device="cpu", dtype=tp.float32, shape=(5, 5)):
    """Returns a single leaf parameter with a deterministic shape."""
    return [tp.nn.Parameter(tp.randn(*shape, device=device, dtype=dtype))]


def _input(params, kwargs, desc=""):
    return OptimizerInput(params=params, kwargs=kwargs, desc=desc)


def optim_inputs_func_sgd(device="cpu", dtype=tp.float32):
    return _input(_make_params(device, dtype), {"lr": 0.01, "momentum": 0.9}, "momentum")


def optim_inputs_func_adam(device="cpu", dtype=tp.float32):
    return _input(
        _make_params(device, dtype),
        {"lr": 0.01, "betas": (0.9, 0.999), "eps": 1e-8},
        "defaults",
    )


def optim_inputs_func_adamw(device="cpu", dtype=tp.float32):
    return _input(
        _make_params(device, dtype),
        {"lr": 0.01, "weight_decay": 1e-3},
        "weight_decay",
    )


def optim_inputs_func_rmsprop(device="cpu", dtype=tp.float32):
    return _input(
        _make_params(device, dtype),
        {"lr": 0.01, "alpha": 0.99, "momentum": 0.0},
        "defaults",
    )


def optim_inputs_func_adagrad(device="cpu", dtype=tp.float32):
    return _input(
        _make_params(device, dtype),
        {"lr": 0.01, "lr_decay": 1e-4, "weight_decay": 0.0},
        "defaults",
    )


def optim_inputs_func_adadelta(device="cpu", dtype=tp.float32):
    return _input(
        _make_params(device, dtype),
        {"lr": 1.0, "rho": 0.9, "eps": 1e-6},
        "defaults",
    )


def optim_inputs_func_adamax(device="cpu", dtype=tp.float32):
    return _input(
        _make_params(device, dtype),
        {"lr": 0.002, "betas": (0.9, 0.999), "eps": 1e-8},
        "defaults",
    )


def optim_inputs_func_asgd(device="cpu", dtype=tp.float32):
    return _input(
        _make_params(device, dtype),
        {"lr": 0.01, "lambd": 1e-4, "alpha": 0.75},
        "defaults",
    )


def optim_inputs_func_nadam(device="cpu", dtype=tp.float32):
    return _input(
        _make_params(device, dtype),
        {"lr": 0.002, "betas": (0.9, 0.999)},
        "defaults",
    )


def optim_inputs_func_radam(device="cpu", dtype=tp.float32):
    return _input(
        _make_params(device, dtype),
        {"lr": 0.002, "betas": (0.9, 0.999)},
        "defaults",
    )


def optim_inputs_func_rprop(device="cpu", dtype=tp.float32):
    return _input(
        _make_params(device, dtype),
        {"lr": 0.01, "etas": (0.5, 1.2)},
        "defaults",
    )


_INPUT_FUNCS = {
    "sgd": ("SGD", optim_inputs_func_sgd),
    "adam": ("Adam", optim_inputs_func_adam),
    "adamw": ("AdamW", optim_inputs_func_adamw),
    "rmsprop": ("RMSprop", optim_inputs_func_rmsprop),
    "adagrad": ("Adagrad", optim_inputs_func_adagrad),
    "adadelta": ("Adadelta", optim_inputs_func_adadelta),
    "adamax": ("Adamax", optim_inputs_func_adamax),
    "asgd": ("ASGD", optim_inputs_func_asgd),
    "nadam": ("NAdam", optim_inputs_func_nadam),
    "radam": ("RAdam", optim_inputs_func_radam),
    "rprop": ("Rprop", optim_inputs_func_rprop),
}


def get_optim_infos():
    """Returns an :class:`OptimizerInfo` for each available optimizer class."""
    infos = []
    for _, (cls_name, factory) in _INPUT_FUNCS.items():
        cls = getattr(tp.optim, cls_name, None)
        if cls is None:
            continue
        infos.append(OptimizerInfo(cls, optim_inputs_func=factory))
    return infos


def get_error_inputs_for_all_optims(device="cpu", dtype=tp.float32):
    """Returns :class:`ErrorOptimizerInput` values for invalid configurations.

    The errors covered are the ones every optimizer shares: a negative
    learning rate and an empty parameter list.
    """
    errors = []
    for info in get_optim_infos():
        errors.append(
            ErrorOptimizerInput(
                OptimizerInput(_make_params(device, dtype), {"lr": -1.0}, "negative lr"),
                error_type=ValueError,
            )
        )
        errors.append(
            ErrorOptimizerInput(
                OptimizerInput([], {"lr": 0.01}, "empty params"),
                error_type=ValueError,
            )
        )
    return errors


class optims(_TestParametrizer):
    """Parametrizer that expands a test over a collection of optimizers."""

    def __init__(self, optim_info_iterable, dtypes=None):
        self.optim_info_list = list(optim_info_iterable)
        self.dtypes = dtypes if dtypes is not None else [tp.float32]

    def _parametrize_test(self, test, generic_cls, device_cls=None):
        for info in self.optim_info_list:
            for dtype in self.dtypes:
                yield (
                    test,
                    info.name,
                    {"optim_info": info, "dtype": dtype},
                    [],
                )
