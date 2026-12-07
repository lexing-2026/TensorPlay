"""Core OpInfo data model.

An :class:`OpInfo` is a declarative description of one operator: the callable,
the dtypes it supports, a sample-input generator and an optional NumPy
reference.  Tests read the description instead of hard-coding operator lists:

    for op_info in get_opinfo_list():
        for sample in op_info.sample_inputs("cpu", tp.float32):
            actual = op_info.op(sample.input, *sample.args, **sample.kwargs)
            ...

The model is intentionally data-only.  It does not know how a test compares
results, which keeps it usable from correctness, gradient and serialization
suites alike.
"""

from dataclasses import dataclass, field
from typing import Any, Callable

import tensorplay as tp

__all__ = [
    "SampleInput",
    "ErrorInput",
    "DecorateInfo",
    "OpInfo",
    "UnaryUfuncInfo",
    "BinaryUfuncInfo",
    "ReductionOpInfo",
    "ReductionInfo",
]


class SampleInput:
    """One call to an operator.

    ``input`` is the first positional argument.  The remaining arguments may
    be given either naturally (``SampleInput(t, x, y=1)``) or as explicit
    ``args`` / ``kwargs`` containers; the two styles cannot be mixed.
    ``name`` identifies the variant in a test name.
    """

    __slots__ = ["input", "args", "kwargs", "name"]

    def __init__(self, input, *var_args, args=None, kwargs=None, name=None,
                 **var_kwargs):
        if args is not None or kwargs is not None:
            if var_args or var_kwargs:
                raise AssertionError(
                    "A SampleInput takes either *args/**kwargs or explicit "
                    "args=/kwargs=, not both"
                )
        elif var_args or var_kwargs:
            if name is not None:
                raise AssertionError(
                    "A naturally constructed SampleInput cannot carry a name"
                )
        self.input = input
        self.args = args if args is not None else var_args
        self.kwargs = kwargs if kwargs is not None else var_kwargs
        self.name = name or ""

    def __repr__(self):
        return (
            f"SampleInput(input={self.input}, args={self.args}, "
            f"kwargs={self.kwargs}, name={self.name!r})"
        )

    def call(self, op):
        return op(self.input, *self.args, **self.kwargs)


@dataclass
class ErrorInput:
    """An invalid call plus the error the operator must raise."""

    input: Any
    error_type: type = Exception
    error_regex: str = ""
    args: tuple = ()
    kwargs: dict[str, Any] = field(default_factory=dict)

    def call(self, op):
        return op(self.input, *self.args, **self.kwargs)


class DecorateInfo:
    """Applies ``decorators`` to a generated test when the filters match."""

    def __init__(self, *decorators, active_if=(), name=None):
        self.decorators = decorators
        self.active_if = active_if
        self.name = name

    def is_active(self, test_class, test_name, device, dtype, param_kwargs):
        if self.active_if and not self.active_if(test_class, test_name, device, dtype,
                                                 param_kwargs):
            return False
        if self.name is not None and test_name != self.name:
            return False
        return True


@dataclass
class OpInfo:
    """A declarative description of one operator."""

    name: str
    op: Callable
    sample_inputs_func: Callable
    ref: Callable | None = None
    dtypes: tuple = ()
    supports_autograd: bool = True
    supports_gradgrad: bool = True
    supports_forward_ad: bool = False
    supports_gradcheck: bool = True
    supports_out: bool = False
    check_output_dtype: bool = True
    is_reduction: bool = False
    domain: tuple | None = None
    skips: tuple = ()

    def get_op(self):
        """Returns the callable under test."""
        return self.op

    def supported_dtypes(self, device_type):
        """Returns the dtypes this operator supports.

        Every registered operator supports its declared dtypes on all
        backends; a backend-specific refinement would override this method.
        """
        return tuple(self.dtypes) if self.dtypes else (tp.float32, tp.float64)

    def sample_inputs(self, device="cpu", dtype=None, requires_grad=False):
        dtype = dtype if dtype is not None else self.default_dtype
        yield from self.sample_inputs_func(self, device, dtype, requires_grad)

    @property
    def default_dtype(self):
        return self.dtypes[0] if self.dtypes else tp.float32


@dataclass
class UnaryUfuncInfo(OpInfo):
    """An elementwise unary operator with an optional NumPy reference."""

    supports_out: bool = True

    def __post_init__(self):
        if not self.dtypes:
            self.dtypes = (tp.float32, tp.float64)


@dataclass
class BinaryUfuncInfo(OpInfo):
    """An elementwise binary operator with broadcasting variants."""

    supports_out: bool = True

    def __post_init__(self):
        if not self.dtypes:
            self.dtypes = (tp.float32, tp.float64)


@dataclass
class ReductionOpInfo(OpInfo):
    """A reduction operator exposed as a tensor method."""

    is_reduction: bool = True
    method_name: str = ""

    def __post_init__(self):
        if not self.method_name:
            self.method_name = self.name
        if not self.dtypes:
            self.dtypes = (tp.float32, tp.float64)


# Short alias retained for callers that prefer the shorter spelling.
ReductionInfo = ReductionOpInfo
