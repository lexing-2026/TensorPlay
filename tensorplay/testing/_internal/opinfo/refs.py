"""NumPy reference implementations for the registered operators.

Each helper returns ``None`` when NumPy is unavailable, which tells the test
layer to skip reference comparison rather than fail.
"""

import math

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised only in minimal builds
    np = None

__all__ = [
    "np_available",
    "unary_ref",
    "binary_ref",
    "reduction_ref",
]

_UNARY = {}
_BINARY = {}
_REDUCTION = {}


def _hardshrink(x, lambd=0.5):
    return np.where(np.abs(x) > lambd, x, 0.0)


def _softshrink(x, lambd=0.5):
    return np.where(
        x > lambd,
        x - lambd,
        np.where(x < -lambd, x + lambd, 0.0),
    )


if np is not None:
    _UNARY = {
        "abs": np.abs,
        "sin": np.sin,
        "cos": np.cos,
        "tanh": np.tanh,
        "exp": np.exp,
        "expm1": np.expm1,
        "log": np.log,
        "log1p": np.log1p,
        "sqrt": np.sqrt,
        "reciprocal": lambda x: 1.0 / x,
        "square": np.square,
        "neg": np.negative,
        "floor": np.floor,
        "ceil": np.ceil,
        "round": np.round,
        "erf": np.vectorize(math.erf),
        "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
        "relu": lambda x: np.maximum(x, 0),
        "hardshrink": _hardshrink,
        "softshrink": _softshrink,
        "rsqrt": lambda x: 1.0 / np.sqrt(x),
        "trunc": np.trunc,
        "frac": lambda x: x - np.trunc(x),
        "sinh": np.sinh,
        "cosh": np.cosh,
        "tan": np.tan,
        "asin": np.arcsin,
        "acos": np.arccos,
        "atan": np.arctan,
        "asinh": np.arcsinh,
        "acosh": np.arccosh,
        "atanh": np.arctanh,
        "log2": np.log2,
        "log10": np.log10,
        "exp2": np.exp2,
    }
    _BINARY = {
        "add": np.add,
        "mul": np.multiply,
        "sub": np.subtract,
        "div": np.divide,
        "pow": np.power,
        "maximum": np.maximum,
        "minimum": np.minimum,
        "atan2": np.arctan2,
        "remainder": np.remainder,
        "fmod": np.fmod,
        "eq": np.equal,
        "lt": np.less,
        "le": np.less_equal,
        "bitwise_and": np.bitwise_and,
        "bitwise_or": np.bitwise_or,
        "bitwise_xor": np.bitwise_xor,
        "floor_divide": np.floor_divide,
        "hypot": np.hypot,
        "copysign": np.copysign,
        "logaddexp": np.logaddexp,
        "ne": np.not_equal,
        "gt": np.greater,
        "ge": np.greater_equal,
        "logical_and": np.logical_and,
        "logical_or": np.logical_or,
        "logical_xor": np.logical_xor,
    }
    _REDUCTION = {
        "sum": lambda x, dim=None: np.sum(x, axis=dim),
        "mean": lambda x, dim=None: np.mean(x, axis=dim),
        "amax": lambda x, dim=None: np.max(x, axis=dim),
        "amin": lambda x, dim=None: np.min(x, axis=dim),
        "prod": lambda x, dim=None: np.prod(x, axis=dim),
        "var": lambda x, dim=None: np.var(x, axis=dim, ddof=1),
        "std": lambda x, dim=None: np.std(x, axis=dim, ddof=1),
        "logsumexp": lambda x, dim=None: np.log(np.sum(np.exp(x), axis=dim)),
        "cumsum": lambda x, dim=None: np.cumsum(x, axis=dim),
        "cumprod": lambda x, dim=None: np.cumprod(x, axis=dim),
        "count_nonzero": lambda x, dim=None: np.count_nonzero(x, axis=dim),
        "argmax": lambda x, dim=None: np.argmax(x, axis=dim),
        "argmin": lambda x, dim=None: np.argmin(x, axis=dim),
        "all": lambda x, dim=None: np.all(x, axis=dim),
        "any": lambda x, dim=None: np.any(x, axis=dim),
    }


def np_available():
    return np is not None


def unary_ref(name):
    """Returns the NumPy reference for a unary operator, or ``None``."""
    return _UNARY.get(name)


def binary_ref(name):
    """Returns the NumPy reference for a binary operator, or ``None``."""
    return _BINARY.get(name)


def reduction_ref(name):
    """Returns the NumPy reference for a reduction, or ``None``."""
    return _REDUCTION.get(name)
