"""The spelling of each element-wise operation in the tile language.

Every operation a region can contain is written here as the text that computes
it, and an operation with no text here has no form in this emitter: asking for
it raises, which is what decides whether a kernel can be written by this
backend or has to be handed to the other one.  That boundary is the point of
the module -- a silent approximation would be a wrong answer that compiles.

The arguments arrive already spelled, so an operation is written once and every
kernel that contains it prints it the same way.  Which buffer a load reads and
where a store writes are not spelled here: those are the kernel's business, and
they are answered by it.
"""

from __future__ import annotations

import math

import tensorplay as tp

from ...ops_handler import OP_NAMES
from ...loops import V
from ...ops_handler import OpsHandler
from ..common import OpOverrides

__all__ = ["TileLangOverrides", "supported_ops", "tl_dtype"]


#: The element-wise names this emitter writes, mapped to the text that writes
#: them.  Holes are filled by ``{0}``, ``{1}`` and so on, in argument order.
_TEMPLATES: dict[str, str] = {
    # Arithmetic.  Integer and floating point forms come out of the same text
    # because the language decides by operand type, which is what the region
    # already decided for it.
    "add": "({0} + {1})",
    "sub": "({0} - {1})",
    "mul": "({0} * {1})",
    "truediv": "({0} / {1})",
    # A quotient the region asked to round down is written as the call it is:
    # the operator is ambiguous about which of the integer divisions it means,
    # and the language will not pick one for us.
    "floordiv": "T.floordiv({0}, {1})",
    "mod": "T.floormod({0}, {1})",
    "pow": "T.pow({0}, {1})",
    "neg": "(-{0})",
    "abs": "T.abs({0})",
    "square": "({0} * {0})",
    "maximum": "T.max({0}, {1})",
    "fmaximum": "T.max({0}, {1})",
    "minimum": "T.min({0}, {1})",
    "fma": "T.fma({0}, {1}, {2})",
    "copysign": "T.copysign({0}, {1})",
    "hypot": "T.hypot({0}, {1})",
    "atan2": "T.atan2({0}, {1})",
    "ldexp": "T.ldexp({0}, {1})",
    # Comparisons and logic.
    "eq": "({0} == {1})",
    "ne": "({0} != {1})",
    "lt": "({0} < {1})",
    "le": "({0} <= {1})",
    "gt": "({0} > {1})",
    "ge": "({0} >= {1})",
    "and_": "({0} & {1})",
    "or_": "({0} | {1})",
    "xor": "({0} ^ {1})",
    "logical_and": "({0} & {1})",
    "logical_or": "({0} | {1})",
    "logical_xor": "({0} ^ {1})",
    "logical_not": "({0} == 0)",
    "bitwise_and": "({0} & {1})",
    "bitwise_or": "({0} | {1})",
    "bitwise_xor": "({0} ^ {1})",
    "bitwise_not": "(~{0})",
    "bitwise_left_shift": "({0} << {1})",
    "bitwise_right_shift": "({0} >> {1})",
    "lshift": "({0} << {1})",
    "rshift": "({0} >> {1})",
    # Transcendental functions.  Each name is the accelerator's own intrinsic
    # rather than a polynomial written out here, so the result is the one the
    # device computes.
    "exp": "T.exp({0})",
    "exp2": "T.exp2({0})",
    "expm1": "T.expm1({0})",
    "log": "T.log({0})",
    "log2": "T.log2({0})",
    "log10": "T.log10({0})",
    "log1p": "T.log1p({0})",
    "sqrt": "T.sqrt({0})",
    "rsqrt": "T.rsqrt({0})",
    "sigmoid": "T.sigmoid({0})",
    "tanh": "T.tanh({0})",
    "erf": "T.erf({0})",
    "sin": "T.sin({0})",
    "cos": "T.cos({0})",
    "tan": "T.tan({0})",
    "asin": "T.asin({0})",
    "acos": "T.acos({0})",
    "atan": "T.atan({0})",
    "sinh": "T.sinh({0})",
    "cosh": "T.cosh({0})",
    "asinh": "T.asinh({0})",
    "acosh": "T.acosh({0})",
    "atanh": "T.atanh({0})",
    "floor": "T.floor({0})",
    "ceil": "T.ceil({0})",
    "round": "T.round({0})",
    "trunc": "T.trunc({0})",
    "isnan": "T.isnan({0})",
    "isinf": "T.isinf({0})",
    "fmod": "T.fmod({0}, {1})",
    "truncdiv": "T.trunc({0} / {1})",
    "halide_clamp": "T.min(T.max({0}, {1}), {2})",
}

#: Operations that belong to a shape of body this writer does not write, however
#: they are spelled: each one describes work inside a reduction, a scan or a
#: sort, and a body containing one is not written here whatever its arithmetic.
_NOT_ELEMENT_WISE = frozenset(
    {
        "bucketize",
        "indirect_indexing",
        "masked_subblock",
        "ouput",
        "output",
        "placeholder",
        "reduction",
        "scan",
        "sort",
        "store_reduction",
        "subblock",
    }
)


def _answers_for(cls, name: str) -> bool:
    """Whether a handler has its own form for an operation.

    Its own form is either written here or inherited from the layer that
    decomposes an operation into others -- a decomposition counts, because the
    operations it asks for are ones this class writes and the layer calls back
    through this class for each of them.  What the base contract defines is not
    a form: it is the refusal that says there is none.
    """

    form = getattr(cls, name, None)
    if form is None or getattr(form, "is_unimplemented", False):
        return False
    return form != getattr(OpsHandler, name, object())


#: TensorPlay's element types, and the name the tile language gives each.
_DTYPE_NAMES = {
    tp.bool: "bool",
    tp.uint8: "uint8",
    tp.int8: "int8",
    tp.int16: "int16",
    tp.int32: "int32",
    tp.int64: "int64",
    tp.float16: "float16",
    tp.bfloat16: "bfloat16",
    tp.float32: "float32",
    tp.float64: "float64",
}


def tl_dtype(dtype) -> str:
    """The tile language's name for an element type.

    An element type with no name here is one this emitter does not write, and
    saying which one it was is more use than writing a kernel that reads the
    buffer wrongly.
    """

    name = _DTYPE_NAMES.get(dtype)
    if name is None:
        raise NotImplementedError(f"TileLang backend has no element type {dtype}")
    return name


#: The largest magnitude each narrow element type holds.  A literal outside it
#: is not that type's literal at all: the language refuses to round it, and a
#: rounded constant would be a wrong answer that compiles.
_CEILING: dict[str, float] = {
    "float16": 65504.0,
    "bfloat16": 3.3895313892515355e38,
    "float8_e4m3fn": 448.0,
    "float8_e5m2": 57344.0,
}


def _literal(value, dtype) -> str:
    """One constant, written so that it has the type the region gave it."""

    name = tl_dtype(dtype)
    if isinstance(value, bool):
        return f"T.{name}({int(value)})"
    if isinstance(value, int):
        return f"T.{name}({value})"
    as_float = float(value)
    if math.isinf(as_float) or math.isnan(as_float):
        # A Python literal cannot spell these, but the expression that
        # produces them can, and it has the type the constant has.
        text = (
            f"float('inf')"
            if math.isinf(as_float) and as_float > 0
            else f"float('-inf')"
            if math.isinf(as_float)
            else f"float('nan')"
        )
        return f"T.{name}({text})"
    ceiling = _CEILING.get(name)
    if ceiling is not None and abs(as_float) > ceiling:
        # The region folded a count like the number of points into a constant
        # of this type, and this type cannot hold it.  Writing it in a wider
        # type would change the type of the expression around it, so the body
        # is refused and goes to the other writer instead.
        raise NotImplementedError(
            f"the constant {as_float!r} is larger than {name} holds"
        )
    return f"T.{name}({as_float!r})"


def _template_op(template: str):
    """One operation, written from its template."""

    def impl(*args, **kwargs):
        if kwargs:
            # A template names its arguments by position; an operation that
            # arrives with named ones is not the operation this template
            # describes.
            raise NotImplementedError(
                f"TileLang backend cannot write a named-argument operation ({kwargs})"
            )
        return template.format(*args)

    return impl


class TileLangOverrides(OpOverrides):
    """Operations written in the tile language.

    Values that a kernel keeps are written by the kernel; what is written here
    is the expression itself, and the value it becomes is named by the layer
    that wraps this one.
    """

    # -- reads and writes -------------------------------------------------

    @staticmethod
    def load(name: str, index):
        return V.kernel.load(name, index)

    @staticmethod
    def store(name, index, value, mode=None) -> None:
        return V.kernel.store(name, index, value, mode=mode)

    # -- constants and indices --------------------------------------------

    @staticmethod
    def constant(value, dtype):
        return _literal(value, dtype)

    @staticmethod
    def index_expr(expr, dtype):
        return V.kernel.index_expr(expr, dtype)

    @staticmethod
    def value_expr(expr, dtype):
        return V.kernel.index_expr(expr, dtype)

    @staticmethod
    def identity(x):
        return x

    # -- selection --------------------------------------------------------

    @staticmethod
    def where(condition, input, other):
        return f"T.if_then_else({condition}, {input}, {other})"

    @staticmethod
    def masked(mask, body, other):
        return V.kernel.masked(mask, body, other)

    # -- types ------------------------------------------------------------

    @staticmethod
    def to_dtype(x, dtype, src_dtype=None, use_compute_types=True):
        name = tl_dtype(dtype)
        return f"T.Cast({name!r}, {x})"

    @staticmethod
    def to_dtype_bitcast(x, dtype, src_dtype):
        """The same bits, read as another type."""

        return f"T.reinterpret({tl_dtype(dtype)!r}, {x})"

    @staticmethod
    def signbit(x):
        """Whether a value's sign bit is set, which negative zero shares.

        Only a floating point value has a second sign for zero, so only a
        floating point value is asked which side of it a division falls on; an
        integer has the one sign, and comparing it is asking the same question.
        """

        name = tl_dtype(getattr(x, "dtype", None) or tp.float32)
        if not name.startswith(("float", "bfloat")):
            return f"({x} < T.{name}(0))"
        return (
            f"({x} == T.{name}(0) and T.{name}(1) / {x} < 0) or {x} < 0"
        )

    @staticmethod
    def sign(x):
        """The value's sign, in its own element type, with a zero standing for none."""

        name = tl_dtype(getattr(x, "dtype", None) or tp.float32)
        return (
            f"T.if_then_else({x} > T.{name}(0), T.{name}(1), "
            f"T.if_then_else({x} < T.{name}(0), T.{name}(-1), {x}))"
        )

    @staticmethod
    def relu(x):
        """A threshold at zero, in the element type of the value itself."""

        name = tl_dtype(getattr(x, "dtype", None) or tp.float32)
        return f"T.max({x}, T.{name}(0))"


# Bind one method per template.  An operation is spelled the same way in the
# graph as it is here, so the binding is mechanical; the base class keeps its
# refusal for everything that was not bound, which is what a node is checked
# against before it is written.
for _name, _template in _TEMPLATES.items():
    if _name not in OP_NAMES:
        raise AssertionError(f"TileLang backend names an operation with no contract: {_name}")
    if _name in TileLangOverrides.__dict__:
        raise AssertionError(f"TileLang backend writes {_name} twice")
    _impl = _template_op(_template)
    _impl.__name__ = _name
    setattr(TileLangOverrides, _name, staticmethod(_impl))


#: The names this emitter answers for, which is what a node is checked against
#: before any of it is written.  Computed after the bindings above, since a
#: template-bound operation is exactly what makes a name answerable here.
supported_ops: frozenset[str] = frozenset(
    name
    for name in OP_NAMES
    if name not in _NOT_ELEMENT_WISE and _answers_for(TileLangOverrides, name)
)
