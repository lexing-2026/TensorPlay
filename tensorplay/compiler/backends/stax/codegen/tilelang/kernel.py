"""One kernel, written as a tile programme.

The region hands over a flat iteration space and a body that says, for one
point of that space, what to read and what to write.  This turns that into the
form the tile language wants: a launch covering a block of the space, one
parallel loop over the block's points, and the body written per point inside
it, guarded by the bound of the space.

That is the whole difference from a flat pointer kernel: the index arithmetic
stays the index arithmetic the region wrote, because a point of the space is
named by it rather than by an offset into a pointer, and the tile language
turns the parallel loop into whatever the accelerator's threads are.

A body this class cannot write -- a reduction, a scan, a sort, an operation
with no spelling -- raises rather than approximating.  The caller decides what
that means: the region is handed to the other writer, or, when the run asked
for this backend strictly, the compile fails.
"""

from __future__ import annotations

import contextlib
import math

import sympy

from ...loops import V
from ..common import Kernel
from . import driver
from .overrides import TileLangOverrides, tl_dtype

__all__ = ["TileLangKernel", "UnsupportedTileLangKernel", "is_dense"]


class UnsupportedTileLangKernel(NotImplementedError):
    """A body this emitter has no form for."""


#: The name the flat point of the iteration space is written under.
_INDEX = "xindex"


class _SymPrinter(sympy.printing.str.StrPrinter):
    """Index arithmetic written as the Python the tile language reads.

    The region's indices are integer expressions over the loop variables; what
    comes out has to be Python that computes the same integers, which means a
    floor division stays a floor division and a remainder stays a remainder
    rather than becoming a rational and a library call.
    """

    def _print_Symbol(self, expr):  # noqa: N802 - sympy's naming
        if expr.name != _INDEX:
            raise UnsupportedTileLangKernel(
                f"index arithmetic refers to {expr.name!r}, which is not a loop variable"
            )
        return _INDEX

    def _print_Mod(self, expr):  # noqa: N802
        return "({} % {})".format(
            self._print(expr.args[0]), self._print(expr.args[1])
        )

    def _print_floor(self, expr):  # noqa: N802
        arg = expr.args[0]
        if isinstance(arg, sympy.Mul):
            numerator, denominator = [], []
            for factor in arg.args:
                if isinstance(factor, sympy.Rational):
                    denominator.append(factor.q)
                    numerator.append(factor.p)
                else:
                    numerator.append(factor)
            num = sympy.Mul(*numerator) if len(numerator) > 1 else numerator[0]
            den = math.prod(denominator) if denominator else 1
            return "({} // {})".format(self._print(num), self._print(sympy.Integer(den)))
        return "({} // 1)".format(self._print(arg))

    def _print_Max(self, expr):  # noqa: N802
        return "max({})".format(", ".join(self._print(a) for a in expr.args))

    def _print_Min(self, expr):  # noqa: N802
        return "min({})".format(", ".join(self._print(a) for a in expr.args))

    def _print_Infinity(self, expr):  # noqa: N802
        raise UnsupportedTileLangKernel("index arithmetic refers to infinity")


def is_dense(layout) -> bool:
    """Whether a buffer's elements are packed the way its shape alone says.

    A kernel declares a buffer by its shape, which is enough to find any element
    only when the elements are packed in that shape's order.  A buffer laid out
    some other way -- a transpose of one, say -- is a different set of addresses
    for the same shape, and the declaration would read the wrong ones, so those
    are left to the writer that can take a stride.
    """

    sizes, strides = layout.size, layout.stride
    if len(sizes) != len(strides):
        return False
    expected = 1
    for size, stride in reversed(list(zip(sizes, strides))):
        if not isinstance(size, (int, sympy.Integer)):
            return False
        if not isinstance(stride, (int, sympy.Integer)):
            return False
        size, stride = int(size), int(stride)
        if size != 1 and stride != expected:
            return False
        expected *= size
    return True


def simplify_index(expr: sympy.Expr) -> sympy.Expr:
    """One index expression, reduced as far as it can be.

    A point of the space is named by a flat index and by the coordinates that
    flat index decomposes into, and a buffer's offset is written in the
    coordinates.  Substituting the decomposition back leaves the two halves of
    the same division next to each other, which cancel; rewriting the
    remainder and floor terms into one another is what lets them.
    """

    rewritten = sympy.expand(expr.rewrite(sympy.floor))
    simplified = sympy.simplify(rewritten)
    if simplified.has(sympy.floor):
        # A form that still has a floor in it is the one that stays: the
        # rewrite above is only a way of reaching a cancellation, and an
        # expression with nothing to cancel comes out of it no simpler.
        return sympy.simplify(expr)
    return simplified


class TileLangKernel(Kernel):
    """A launch written as a tile programme.

    The kernel owns the flat point of the space, the mapping from that point to
    the coordinates of each body, and the spelling of the reads and writes the
    bodies ask for.
    """

    overrides = TileLangOverrides

    def __init__(self, numel, device) -> None:
        super().__init__()
        if not isinstance(numel, (int, sympy.Integer)):
            raise UnsupportedTileLangKernel(
                "the tile language needs a statically known number of elements, "
                f"and this region has {numel}"
            )
        self.numel = int(numel)
        self.device = device
        self.block = driver.block_size()
        self.threads = driver.threads()
        #: The point of the space, as index arithmetic sees it.
        self.symbol = sympy.Symbol(_INDEX, integer=True, nonnegative=True)
        #: Which coordinates a body's loop variables were mapped to.
        self._coordinates: dict[sympy.Symbol, sympy.Expr] = {}
        #: The explicit masks the body is being written under.
        self._masks: list[str] = []
        #: The bodies' own reads and writes, in the order they were asked for.
        self.tiling = {"x": self.numel}

    # -- the iteration space ----------------------------------------------

    def split_and_set_ranges(self, ranges):
        """Name the coordinates of one body, given its extents.

        The body was written in terms of one variable per extent, and it is
        going to be written again in terms of the single flat point, so each of
        those variables is given the arithmetic that recovers it from the flat
        point.  The mapping is what every index the body reads or writes is
        then reduced under.

        The extents arrive grouped the way the region grouped them, and the
        names come back in the same shape, because a body is written against
        that shape rather than against the flat list.
        """

        extents: list[int] = []
        for group in ranges:
            for extent in group:
                if not isinstance(extent, (int, sympy.Integer)):
                    raise UnsupportedTileLangKernel(
                        "the tile language needs statically known extents, and one "
                        f"is {extent}"
                    )
                extents.append(int(extent))

        # The innermost coordinate is the flat point's remainder, the one
        # outside it the next remainder up, and so on outwards -- the same
        # order in which the extents multiply into the size of the space.
        decompositions: list[sympy.Expr] = [sympy.S.Zero] * len(extents)
        inner = 1
        for position in reversed(range(len(extents))):
            decompositions[position] = (self.symbol // inner) % extents[position]
            inner *= extents[position]

        coordinates = []
        flat = 0
        for group in ranges:
            names = []
            for _extent in group:
                name = sympy.Symbol(f"i{flat}", integer=True, nonnegative=True)
                self._coordinates[name] = decompositions[flat]
                names.append(name)
                flat += 1
            coordinates.append(names)
        return coordinates

    def finalize_indexing(self, keys) -> None:
        """Nothing is precomputed: the coordinates are written where they are used."""

    def disable_reduction(self):
        """No body reaches here with a reduction: it is refused before writing."""

        return contextlib.nullcontext()

    # -- index arithmetic --------------------------------------------------

    def index_to_str(self, index: sympy.Expr) -> str:
        """One index, written for this kernel."""

        return self.print_index(index)

    def reduce_index(self, index: sympy.Expr) -> sympy.Expr:
        """An index, written in terms of the flat point and reduced.

        The body is written with the space's bound around it, so a remainder by
        the size of the space is the flat point itself: every point the body can
        be written for is inside it.  Dropping that remainder is what lets the
        coordinates fold back into the flat point where they came from it.
        """

        expr = index
        if self._coordinates:
            expr = expr.subs(self._coordinates)
        expr = expr.replace(
            lambda term: isinstance(term, sympy.Mod) and term.args[1] == self.numel,
            lambda term: term.args[0],
        )
        return simplify_index(expr)

    def print_index(self, index: sympy.Expr) -> str:
        """The Python that computes an index at one point of the space."""

        return _SymPrinter().doprint(self.reduce_index(index))

    def index_expr(self, expr, dtype):
        """One index used as a value."""

        text = self.print_index(sympy.sympify(expr))
        name = tl_dtype(dtype)
        return f"T.Cast({name!r}, {text})"

    def _element_indices(self, name: str, index: sympy.Expr) -> list[str]:
        """The coordinates of one buffer element, from its flat index.

        The region names the element by its offset inside the buffer, and the
        buffer is declared to the kernel with its own shape, so the offset has
        to be taken apart along the buffer's strides.  A dimension the whole
        space fits inside needs no remainder: every point of the space is
        already inside it.
        """

        buffer = V.graph.get_buffer(name)
        layout = buffer.get_layout()
        sizes = layout.size
        strides = layout.stride
        if len(sizes) == 0:
            raise UnsupportedTileLangKernel("a tensor with no extents cannot be written")
        expr = self.reduce_index(index)
        out = []
        for size, stride in zip(sizes, strides):
            if not isinstance(size, (int, sympy.Integer)) or not isinstance(
                stride, (int, sympy.Integer)
            ):
                raise UnsupportedTileLangKernel(
                    f"the tile language needs statically known layouts, and {name} has "
                    f"size {size} and stride {stride}"
                )
            size, stride = int(size), int(stride)
            if size == 1:
                out.append("0")
                continue
            position = expr // stride if stride != 1 else expr
            if self.numel > size * stride:
                # The offsets the space can produce reach past this dimension's
                # extent, so the coordinate is the offset taken modulo it.
                # Where they cannot -- the dimension spans the whole space --
                # the remainder would always be the offset itself.
                position = sympy.Mod(position, size)
            out.append(_SymPrinter().doprint(simplify_index(position)))
        return out

    # -- reads and writes --------------------------------------------------

    def _mask(self) -> str | None:
        if not self._masks:
            return None
        return " and ".join(f"({mask})" for mask in self._masks)

    def load(self, name: str, index: sympy.Expr):
        """One element read from a buffer, at the point being written."""

        dtype = V.graph.get_dtype(name)
        argument = self.args.input(name)
        coordinates = self._element_indices(name, index)
        text = f"{argument}[{', '.join(coordinates)}]"
        mask = self._mask()
        if mask is not None:
            # A read under a mask is only taken where the mask holds; the
            # element type's zero stands in where it does not, which is what a
            # masked read means.
            text = f"T.if_then_else({mask}, {text}, T.{tl_dtype(dtype)}(0))"
        return self.cse.generate(self.loads, text, dtype=dtype, shape=())

    def store(self, name, index, value, mode=None) -> None:
        """One element written to a buffer, at the point being written."""

        if mode not in (None, "store", "atomic_add"):
            raise UnsupportedTileLangKernel(f"the tile language backend cannot write {mode}")
        if mode == "atomic_add":
            raise UnsupportedTileLangKernel(
                "the tile language backend writes no accumulating stores"
            )
        argument = self.args.output(name)
        coordinates = self._element_indices(name, index)
        line = f"{argument}[{', '.join(coordinates)}] = {value}"
        mask = self._mask()
        if mask is not None:
            self.stores.writeline(f"if {mask}:")
            self.stores.writeline(f"    {line}")
        else:
            self.stores.writeline(line)

    def masked(self, mask, body, other):
        """A value computed under a condition.

        The condition is left in place rather than folded into the value, so a
        read inside the body is taken only where it holds; that is what makes
        the guard worth writing.
        """

        if mask is None:
            return body()
        self._masks.append(str(mask))
        try:
            value = body()
        finally:
            self._masks.pop()
        if other is None:
            return value
        dtype = getattr(value, "dtype", None)
        return self.cse.generate(
            self.compute,
            f"T.if_then_else({mask}, {value}, {other})",
            dtype=dtype,
            shape=(),
        )

    # -- the programme -----------------------------------------------------

    def _parameters(self) -> list[str]:
        """The buffers the kernel is called with, as it declares them."""

        _arg_defs, _call_args, precompile_args, _arg_types = self.args.python_argdefs()
        parameters = []
        for argument in precompile_args:
            offset = getattr(argument, "offset", None)
            if offset is not None and offset != sympy.S.Zero:
                raise UnsupportedTileLangKernel(
                    "the tile language backend cannot hand a kernel a buffer that "
                    "starts partway into another"
                )
            buffer = V.graph.get_buffer(argument.buffer)
            layout = buffer.get_layout()
            if not is_dense(layout):
                raise UnsupportedTileLangKernel(
                    f"the tile language declares {argument.buffer} by its shape, "
                    "which its layout does not match"
                )
            sizes = []
            for size in layout.size:
                if not isinstance(size, (int, sympy.Integer)):
                    raise UnsupportedTileLangKernel(
                        "the tile language needs statically known shapes, and "
                        f"{argument.buffer} has extent {size}"
                    )
                sizes.append(int(size))
            if not sizes:
                raise UnsupportedTileLangKernel("a tensor with no extents cannot be declared")
            dtype = tl_dtype(buffer.get_dtype())
            # A one-dimensional tensor is declared as a one-tuple, because the
            # language reads a bare number as an extent rather than a shape.
            shape = ", ".join(map(str, sizes))
            if len(sizes) == 1:
                shape += ","
            parameters.append(f"{argument.name}: T.Tensor(({shape}), {dtype!r})")
        return parameters

    def codegen_kernel(self) -> str:
        """The whole programme, as source."""

        target = driver.target_for_device(self.device)
        if target is None:
            raise UnsupportedTileLangKernel(
                f"the tile language has no target for device {self.device}"
            )
        parameters = self._parameters()
        grid = (self.numel + self.block - 1) // self.block
        lines = [
            *(self.loads.getvalue().splitlines()),
            *(self.compute.getvalue().splitlines()),
            *(self.stores.getvalue().splitlines()),
        ]
        body = "".join(f"{' ' * 16}{line}\n" for line in lines if line.strip())
        if self.numel % self.block:
            # The last launch covers more points than the space has, so the
            # body is written under the bound of the space rather than for a
            # block that fits inside it.
            body = "".join(
                f"{' ' * 20}{line}\n" for line in lines if line.strip()
            )
            body = f"{' ' * 16}if {_INDEX} < {self.numel}:\n" + body
        return (
            "import tilelang\n"
            "import tilelang.language as T\n"
            "\n"
            "\n"
            f"@tilelang.jit(target={target!r})\n"
            "def _kernel():\n"
            "    @T.prim_func\n"
            f"    def main({', '.join(parameters)}):\n"
            f"        with T.Kernel({grid}, threads={self.threads}) as bx:\n"
            f"            for i in T.Parallel({self.block}):\n"
            f"                {_INDEX} = bx * {self.block} + i\n"
            f"{body}"
            "    return main\n"
            "\n"
            "\n"
            "kernel = _kernel()\n"
        )

    def call_kernel(self, name: str, node=None, deallocate_ws: bool = True) -> None:
        """Hand the region's buffers to the compiled kernel.

        The kernel reads the accelerator's current work stream, and this
        compilation orders its own work on a stream of its own, so the two are
        put on the same one first: otherwise a kernel can read a buffer before
        the work that filled it has run.
        """

        wrapper = V.graph.wrapper_code
        _arg_defs, call_args, _precompile_args, _arg_types = self.args.python_argdefs()
        # The language reads the stream to launch on through the tensor
        # runtime's own notion of one, while this compilation keeps its own;
        # the two are brought together before every launch.  The stream is read
        # here rather than through the wrapper's shared variable: that variable
        # is written by whichever call reaches for the stream first, and a call
        # written here can be placed before a call that reaches for it later.
        device_index = self.device.index or 0
        wrapper.write_get_raw_stream_header()
        stream = f"{name}_stream"
        wrapper.writeline(f"{stream} = get_raw_stream({device_index})")
        bridge = (
            "from tensorplay.compiler.backends.stax.runtime.tilelang_launch "
            "import enter_stream as _tp_tilelang_stream"
        )
        if not wrapper.imports.contains(bridge):
            wrapper.imports.writeline(bridge)
        wrapper.writeline(
            f"_tp_tilelang_stream({stream}, {device_index}, {self.device.type!r})"
        )
        wrapper.writeline(f"{name}({', '.join(map(str, call_args))})")
