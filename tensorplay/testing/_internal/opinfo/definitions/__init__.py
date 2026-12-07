"""Operator definitions built from the public functional surface.

Only operators that exist in this build are registered, so importing the
definitions never fails on a reduced build.  Consumers iterate
:func:`get_opinfo_list` rather than importing individual names.
"""

import tensorplay as tp

from tensorplay.testing._internal.opinfo import refs
from tensorplay.testing._internal.opinfo import utils
from tensorplay.testing._internal.opinfo.core import (
    BinaryUfuncInfo,
    ReductionInfo,
    UnaryUfuncInfo,
)

__all__ = [
    "get_opinfo_list",
    "get_opinfo",
    "get_unary_opinfo_list",
    "get_binary_opinfo_list",
    "get_reduction_opinfo_list",
]

_DB = {}

_FLOAT_DT = (tp.float32, tp.float64)
_INT_DT = (tp.int32, tp.int64)

# (name, callable, domain) — the domain keeps inputs inside the real branch
# for operators whose derivative or value is undefined elsewhere.
_UNARY_SPECS = [
    ("abs", tp.abs, (-4.0, 4.0)),
    ("sin", tp.sin, (-4.0, 4.0)),
    ("cos", tp.cos, (-4.0, 4.0)),
    ("tanh", tp.tanh, (-4.0, 4.0)),
    ("exp", tp.exp, (-3.0, 3.0)),
    ("expm1", tp.expm1, (-3.0, 3.0)),
    ("log", tp.log, (0.01, 4.0)),
    ("log1p", tp.log1p, (0.01, 4.0)),
    ("sqrt", tp.sqrt, (0.01, 4.0)),
    ("reciprocal", tp.reciprocal, (0.1, 4.0)),
    ("square", tp.square, (-4.0, 4.0)),
    ("neg", tp.neg, (-4.0, 4.0)),
    ("floor", tp.floor, (-4.0, 4.0)),
    ("ceil", tp.ceil, (-4.0, 4.0)),
    ("round", tp.round, (-4.0, 4.0)),
    ("erf", tp.erf, (-4.0, 4.0)),
    ("sigmoid", tp.sigmoid, (-4.0, 4.0)),
    ("relu", tp.relu, (-4.0, 4.0)),
    ("hardshrink", tp.hardshrink, (-4.0, 4.0)),
    ("softshrink", tp.softshrink, (-4.0, 4.0)),
    ("rsqrt", tp.rsqrt, (0.1, 4.0)),
    ("trunc", tp.trunc, (-4.0, 4.0)),
    ("frac", tp.frac, (-4.0, 4.0)),
    ("sinh", tp.sinh, (-4.0, 4.0)),
    ("cosh", tp.cosh, (-4.0, 4.0)),
    ("tan", tp.tan, (-1.2, 1.2)),
    ("asin", tp.asin, (-0.99, 0.99)),
    ("acos", tp.acos, (-0.99, 0.99)),
    ("atan", tp.atan, (-4.0, 4.0)),
    ("asinh", tp.asinh, (-4.0, 4.0)),
    ("acosh", tp.acosh, (1.01, 4.0)),
    ("atanh", tp.atanh, (-0.99, 0.99)),
    ("log2", tp.log2, (0.01, 4.0)),
    ("log10", tp.log10, (0.01, 4.0)),
    ("exp2", tp.exp2, (-3.0, 3.0)),
]

_BINARY_SPECS = [
    ("add", tp.add, (-4.0, 4.0)),
    ("mul", tp.mul, (-4.0, 4.0)),
    ("sub", tp.sub, (-4.0, 4.0)),
    ("div", tp.div, (0.1, 4.0)),
    ("pow", tp.pow, (0.1, 4.0)),
    ("maximum", tp.maximum, (-4.0, 4.0)),
    ("minimum", tp.minimum, (-4.0, 4.0)),
    ("atan2", tp.atan2, (-4.0, 4.0)),
    ("remainder", tp.remainder, (-4.0, 4.0)),
    ("fmod", tp.fmod, (-4.0, 4.0)),
    ("floor_divide", tp.floor_divide, (0.5, 4.0)),
    ("hypot", tp.hypot, (-4.0, 4.0)),
    ("copysign", tp.copysign, (-4.0, 4.0)),
    ("logaddexp", tp.logaddexp, (-4.0, 4.0)),
]

_COMPARISON_SPECS = [
    ("eq", tp.eq),
    ("lt", tp.lt),
    ("le", tp.le),
    ("ne", tp.ne),
    ("gt", tp.gt),
    ("ge", tp.ge),
]

_BITWISE_SPECS = [
    ("bitwise_and", tp.bitwise_and),
    ("bitwise_or", tp.bitwise_or),
    ("bitwise_xor", tp.bitwise_xor),
]

_LOGICAL_SPECS = [
    ("logical_and", tp.logical_and),
    ("logical_or", tp.logical_or),
    ("logical_xor", tp.logical_xor),
]

_DIM_REDUCTION_SPECS = [
    ("logsumexp", (-2.0, 2.0)),
    ("cumsum", (-2.0, 2.0)),
    ("cumprod", (-1.5, 1.5)),
]

_INDEX_REDUCTION_SPECS = [
    ("count_nonzero", (-2.0, 2.0)),
    ("argmax", (-2.0, 2.0)),
    ("argmin", (-2.0, 2.0)),
    ("all", (-2.0, 2.0)),
    ("any", (-2.0, 2.0)),
]

_REDUCTION_SPECS = [
    ("sum", (-2.0, 2.0)),
    ("mean", (-2.0, 2.0)),
    ("amax", (-2.0, 2.0)),
    ("amin", (-2.0, 2.0)),
    ("prod", (-1.5, 1.5)),
    ("var", (-2.0, 2.0)),
    ("std", (-2.0, 2.0)),
]


def _add_unary(name, op, domain, dtypes=_FLOAT_DT, **flags):
    info = UnaryUfuncInfo(
        name=name,
        op=op,
        sample_inputs_func=utils.sample_inputs_elementwise_unary,
        dtypes=dtypes,
        ref=refs.unary_ref(name),
        domain=domain,
        **flags,
    )
    _DB[name] = info


def _add_binary(name, op, domain, *, dtypes=_FLOAT_DT,
                sample_inputs_func=None, **flags):
    info = BinaryUfuncInfo(
        name=name,
        op=op,
        sample_inputs_func=sample_inputs_func or utils.sample_inputs_elementwise_binary,
        dtypes=dtypes,
        ref=refs.binary_ref(name),
        domain=domain,
        **flags,
    )
    _DB[name] = info


def _reduction_op(method_name):
    def op(x, **kwargs):
        return getattr(x, method_name)(**kwargs)

    return op


def _add_reduction(name, domain, *, dtypes=_FLOAT_DT,
                   sample_inputs_func=None, **flags):
    info = ReductionInfo(
        name=f"tensor.{name}",
        op=_reduction_op(name),
        method_name=name,
        sample_inputs_func=sample_inputs_func or utils.sample_inputs_reduction,
        dtypes=dtypes,
        ref=refs.reduction_ref(name),
        domain=domain,
        **flags,
    )
    _DB[info.name] = info


for _name, _op, _domain in _UNARY_SPECS:
    _add_unary(_name, _op, _domain)

for _name, _op, _domain in _BINARY_SPECS:
    # floor_divide is piecewise constant, so a finite-difference check would
    # step across a discontinuity.
    _add_binary(
        _name,
        _op,
        _domain,
        supports_gradcheck=_name != "floor_divide",
    )

for _name, _op in _COMPARISON_SPECS:
    _add_binary(
        _name,
        _op,
        (-4.0, 4.0),
        supports_autograd=False,
        supports_gradcheck=False,
        check_output_dtype=False,
    )

for _name, _op in _BITWISE_SPECS:
    _add_binary(
        _name,
        _op,
        (0.0, 64.0),
        dtypes=_INT_DT,
        sample_inputs_func=utils.sample_inputs_binary_int,
        supports_autograd=False,
        supports_gradcheck=False,
    )

for _name, _op in _LOGICAL_SPECS:
    _add_binary(
        _name,
        _op,
        (0.0, 1.0),
        dtypes=(tp.bool,),
        supports_autograd=False,
        supports_gradcheck=False,
        check_output_dtype=False,
    )

for _name, _domain in _REDUCTION_SPECS:
    _add_reduction(_name, _domain)

for _name, _domain in _DIM_REDUCTION_SPECS:
    _add_reduction(
        _name,
        _domain,
        sample_inputs_func=utils.sample_inputs_reduction_dim,
    )

for _name, _domain in _INDEX_REDUCTION_SPECS:
    # These return positions or predicates rather than values, so they have
    # neither a gradient to check nor a value dtype to preserve.
    _add_reduction(
        _name,
        _domain,
        sample_inputs_func=utils.sample_inputs_reduction_dim,
        supports_autograd=False,
        supports_gradcheck=False,
        check_output_dtype=False,
    )


def get_opinfo_list():
    """Returns every registered :class:`OpInfo` in a stable order."""
    return [info for _, info in sorted(_DB.items())]


def get_unary_opinfo_list():
    return [info for info in get_opinfo_list() if isinstance(info, UnaryUfuncInfo)]


def get_binary_opinfo_list():
    return [info for info in get_opinfo_list() if isinstance(info, BinaryUfuncInfo)]


def get_reduction_opinfo_list():
    return [info for info in get_opinfo_list() if isinstance(info, ReductionInfo)]


def get_opinfo(name):
    """Returns the :class:`OpInfo` registered under ``name``."""
    try:
        return _DB[name]
    except KeyError:
        raise KeyError(f"no OpInfo registered for {name!r}") from None
