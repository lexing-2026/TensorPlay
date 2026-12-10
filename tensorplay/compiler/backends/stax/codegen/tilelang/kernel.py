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

import re

import sympy

from ...loops import V
from ...utils import IndentedBuffer
from ..common import Kernel
from . import driver
from .overrides import TileLangOverrides, tl_dtype

__all__ = ["TileLangKernel", "UnsupportedTileLangKernel", "is_dense"]


class UnsupportedTileLangKernel(NotImplementedError):
    """A body this emitter has no form for."""


#: The name the flat point of the iteration space is written under.
_INDEX = "xindex"

#: The name the reduced point is written under, for a body that folds one axis.
_RINDEX = "rindex"

#: The reduce call the language offers for each kind of fold.
_REDUCERS = {"sum": "T.reduce_sum", "max": "T.reduce_max", "min": "T.reduce_min"}

#: The value a fold starts from, so that padding a tile with it changes nothing.
_FOLD_IDENTITY = {
    "sum": "T.float32(0.0)",
    "max": "-T.infinity('float32')",
    "min": "T.infinity('float32')",
}

#: The tile a fold is filled into, and what is left of it once it is folded.
_TILE = "tile"
_REDUCED = "folded"

#: A name the kernel gave a computed value, which is what makes one part of a
#: body reachable from another.
_TEMP = re.compile(r"\b(tmp\d+)\b")

#: A line that writes a buffer element, so that a write to a buffer the kernel
#: was not handed can be left out.
_WRITE = re.compile(r"^([A-Za-z_]\w*)\[")


def _defined_names(*buffers) -> set[str]:
    """The values a part of a body named, so another part can be told it cannot."""

    names = set()
    for buffer in buffers:
        for line in buffer.getvalue().splitlines():
            assigned = line.split("=", 1)[0].strip() if "=" in line else ""
            names.update(_TEMP.findall(assigned))
    return names


def _defined_names_text(line: str) -> set[str]:
    """The values one line reaches for."""

    assigned, _, rest = line.partition("=")
    return set(_TEMP.findall(rest if rest else assigned))


class _SymPrinter(sympy.printing.str.StrPrinter):
    """Index arithmetic written as the Python the tile language reads.

    The region's indices are integer expressions over the loop variables; what
    comes out has to be Python that computes the same integers, which means a
    floor division stays a floor division and a remainder stays a remainder
    rather than becoming a rational and a library call.
    """

    def _print_Symbol(self, expr):  # noqa: N802 - sympy's naming
        if expr.name not in (_INDEX, _RINDEX):
            raise UnsupportedTileLangKernel(
                f"index arithmetic refers to {expr.name!r}, which is not a loop variable"
            )
        return expr.name

    def _print_Mod(self, expr):  # noqa: N802
        return "({} % {})".format(
            self._grouped(expr.args[0]), self._grouped(expr.args[1])
        )

    def _grouped(self, expr) -> str:
        """One operand, in parentheses when it is not a single term.

        An index is mostly sums and products of the loop variables, and both the
        division and the remainder bind tighter than an addition: written
        without the parentheses the arithmetic means something else.
        """

        text = self._print(expr)
        if isinstance(expr, (sympy.Add, sympy.Mul)):
            return f"({text})"
        return text

    def _print_floor(self, expr):  # noqa: N802
        """A rounded-down quotient as one integer division.

        The argument arrives as whatever the index arithmetic simplified to,
        which is often a sum of fractions of the loop variables rather than a
        product of one of them: ``floor(x/8 + r/65536)`` and the like.  Written
        out term by term that is Python's true division, which computes a float
        and is not the index at all, so the argument is put over one denominator
        and the division is written as a floor division of two integers.
        """

        numerator, denominator = sympy.fraction(sympy.together(expr.args[0]))
        return "({} // {})".format(
            self._grouped(numerator), self._grouped(denominator)
        )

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

    def __init__(self, numel, device, rnumel=None) -> None:
        super().__init__()
        if not isinstance(numel, (int, sympy.Integer)):
            raise UnsupportedTileLangKernel(
                "the tile language needs a statically known number of elements, "
                f"and this region has {numel}"
            )
        self.numel = int(numel)
        self.device = device
        self.rnumel = None
        if rnumel is not None:
            if not isinstance(rnumel, (int, sympy.Integer)):
                raise UnsupportedTileLangKernel(
                    "the tile language needs a statically known extent to fold, "
                    f"and this region folds {rnumel}"
                )
            self.rnumel = int(rnumel)
        self.block = driver.block_size()
        self.threads = driver.threads()
        if self.rnumel is not None:
            # A fold is written as a tile of outputs by the extent folded: the
            # whole tile has to live in registers, and what is left of it after
            # the fold is what the epilogue walks.
            self.block = driver.fold_block() or self._outputs_per_tile(
                self.numel, self.rnumel
            )
            self.block = min(self.block, self.numel)
            # The threads are asked for a share of the tile, so the share has to
            # divide it: a tile that cannot be dealt out evenly leaves the
            # language no layout to choose, and it says so rather than choosing
            # an uneven one.  A fold over a long axis is dealt out over more
            # threads than a pointwise launch uses, so that no thread is left
            # holding more of the tile than it can keep in registers.
            dealt = self.block * self._padded(self.rnumel)
            wanted = self.threads
            while wanted < 1024 and dealt // wanted > 32:
                wanted *= 2
            self.threads = driver.fold_threads() or self._threads_for(dealt, wanted)
        #: The points one launch covers, folding included.
        self.space = self.numel * (self.rnumel or 1)
        #: The point of the space, as index arithmetic sees it.
        self.symbol = sympy.Symbol(_INDEX, integer=True, nonnegative=True)
        #: The point of the folded axis, for a body that folds one.
        self.reduction_symbol = sympy.Symbol(
            _RINDEX, integer=True, nonnegative=True
        )
        #: Which coordinates a body's loop variables were mapped to.
        self._coordinates: dict[sympy.Symbol, sympy.Expr] = {}
        #: The explicit masks the body is being written under.
        self._masks: list[str] = []
        #: The fold being written: its kind, the types it is read and held in,
        #: and the value folded over the axis.
        self._reduction: tuple[str, object, object, str] | None = None
        #: Where the epilogue of a fold is written, once the fold has happened.
        self._epilogue = None
        #: The names the folded part of a body defined, which the epilogue may
        #: not reach for: they live inside the folded tile, not after it.
        self._folded_names: set[str] = set()
        #: The bodies' own reads and writes, in the order they were asked for.
        self.tiling = {"x": self.numel}

    @staticmethod
    def _padded(folded: int) -> int:
        """The folded extent a tile is written over, rounded to a vector."""

        return folded if folded % 4 == 0 else folded + 4 - folded % 4

    @staticmethod
    def _threads_for(tile: int, wanted: int) -> int:
        """The most threads the wanted count allows that deal the tile out evenly.

        Evenly is not enough on its own: a thread handed seven elements reads
        them one at a time, so a share that is a whole number of vectors is
        preferred, and a share that is merely whole is taken only when no such
        count exists.
        """

        fallback = None
        threads = 1
        while threads * 2 <= wanted:
            threads *= 2
        while threads >= 1:
            if tile % threads == 0:
                if (tile // threads) % 4 == 0:
                    return threads
                if fallback is None:
                    fallback = threads
            threads //= 2
        return fallback or 1

    @staticmethod
    def _outputs_per_tile(numel: int, rnumel: int) -> int:
        """How many outputs one launch folds, given how far each one folds.

        One.  A launch per output is what puts the most work in flight, and it
        leaves the fold a single row to reduce, so the threads that take part in
        it are only the ones it has to speak across.  Folding several outputs
        per launch was measured slower on every shape it was tried on.
        """

        return 1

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

        extents: list[list[int]] = []
        for group in ranges:
            counted = []
            for extent in group:
                if not isinstance(extent, (int, sympy.Integer)):
                    raise UnsupportedTileLangKernel(
                        "the tile language needs statically known extents, and one "
                        f"is {extent}"
                    )
                counted.append(int(extent))
            extents.append(counted)

        if self.rnumel is None:
            flat_extents = [extent for group in extents for extent in group]
            return self._split(flat_extents, self.symbol, ranges)

        if len(extents) != 2 or len(extents[1]) > 1:
            raise UnsupportedTileLangKernel(
                "a fold is written over one folded extent, and this body folds "
                f"{[len(group) for group in extents]} of them"
            )
        if not extents[1]:
            # The part written after the fold is one point per output: it has no
            # folded axis of its own, and its writes are the epilogue's.  A body
            # that still covers more points than the fold has outputs cannot be
            # written there -- the folded points are gone, so each of them would
            # be written once per output instead of once.
            covered = math.prod(extents[0]) if extents[0] else 1
            if covered != self.numel:
                raise UnsupportedTileLangKernel(
                    f"the part written after the fold covers {covered} points "
                    f"and the fold has {self.numel} outputs"
                )
            return [self._split(extents[0], self.symbol, [ranges[0]])[0], []]
        if extents[1][0] != self.rnumel:
            raise UnsupportedTileLangKernel(
                f"the body folds {extents[1][0]} elements and the region folds "
                f"{self.rnumel}"
            )
        # The outputs are the tile's first axis and the folded points its
        # second: the output coordinates come from the flat output point and the
        # folded coordinate *is* the point of the folded loop.
        outputs = self._split(extents[0], self.symbol, [ranges[0]])
        return [outputs[0], [self.reduction_symbol]]

    def _split(self, flat_extents, symbol, ranges) -> list[list[sympy.Symbol]]:
        """Name each extent's coordinate as arithmetic over one flat point."""

        decompositions: list[sympy.Expr] = [sympy.S.Zero] * len(flat_extents)
        inner = 1
        for position in reversed(range(len(flat_extents))):
            decompositions[position] = (symbol // inner) % flat_extents[position]
            inner *= flat_extents[position]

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
            lambda term: isinstance(term, sympy.Mod) and term.args[1] == self.space,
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
        if len(layout.size) == 0:
            raise UnsupportedTileLangKernel(
                "a result that is one number is not written by this writer: a "
                "kernel is handed tensors with extents, and the handle of a "
                "whole-tensor fold is not one"
            )
        expr = self.reduce_index(index)
        out = []
        for size, stride in zip(layout.size, layout.stride):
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
            if self.space > size * stride:
                # The offsets the space can produce reach past this dimension's
                # extent, so the coordinate is the offset taken modulo it.
                # Where they cannot -- the dimension spans the whole space --
                # the remainder would always be the offset itself.
                position = sympy.Mod(position, size)
            out.append(_SymPrinter().doprint(self._bounded_index(position)))
        return out

    def _bounded_index(self, expr: sympy.Expr) -> sympy.Expr:
        """An index with what the loops say about their points taken out.

        A folded point is inside the folded extent and an output point is inside
        the space, so a whole multiple of either extent, taken out of a point of
        that loop, is nothing and a remainder by it is the point itself.  Leaving
        those in the index hides from the language that a loop over the folded
        axis walks memory in order, which is the whole difference between a
        vector read and one element at a time.
        """

        point = self.symbol
        folded = self.reduction_symbol if self.rnumel is not None else None

        def whole(term) -> bool:
            return isinstance(term, sympy.floor) or term.func == sympy.floor

        replacements = {}
        for bound, name in ((self.numel, point), (self.rnumel, folded)):
            if name is None:
                continue
            replacements[sympy.Mod(name, bound)] = name
            replacements[sympy.floor(name / bound)] = sympy.S.Zero
        simplified = expr.xreplace(replacements)
        if simplified != expr:
            simplified = simplify_index(simplified)
        return simplified

    # -- reads and writes --------------------------------------------------

    def _mask(self) -> str | None:
        if not self._masks:
            return None
        return " and ".join(f"({mask})" for mask in self._masks)

    def _folds_point(self, index: sympy.Expr) -> bool:
        """Whether a point named by a body is inside the folded axis.

        After the fold, a body is written once per output and the folded points
        are gone: an element named by one of them no longer exists, and a writer
        that wrote it anyway would write one element of the fold for each output.
        """

        if self._reduction is None:
            return False
        return any(
            self.reduction_symbol in sympy.sympify(index).free_symbols
            or self.reduction_symbol in term.free_symbols
            for term in [index]
            if hasattr(term, "free_symbols")
        )

    def load(self, name: str, index: sympy.Expr):
        """One element read from a buffer, at the point being written."""

        if self._folds_point(index):
            raise UnsupportedTileLangKernel(
                f"the part of the body written after the fold reads {name} at a "
                "point of the folded axis, which is gone once the fold happens"
            )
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

        if name in V.graph.removed_buffers:
            # The result was folded into the body that reads it, so writing it
            # would be writing a buffer the programme does not have.
            return
        if mode not in (None, "store", "atomic_add"):
            raise UnsupportedTileLangKernel(f"the tile language backend cannot write {mode}")
        if mode == "atomic_add":
            raise UnsupportedTileLangKernel(
                "the tile language backend writes no accumulating stores"
            )
        if self._folds_point(index):
            raise UnsupportedTileLangKernel(
                f"the part of the body written after the fold writes {name} at a "
                "point of the folded axis, which is gone once the fold happens"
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

    # -- folds -------------------------------------------------------------

    def reduction(self, dtype, src_dtype, reduction_type, value):
        """The value one output folds out of its axis, written as a tile fold.

        The tile of outputs by the folded axis is filled first, then folded, and
        what the body writes after this point is written once per output rather
        than once per point of the tile.  So the writes move to their own
        buffers here: everything the body asked for before is the tile's fill,
        and everything it asks for after belongs to the epilogue.
        """

        if self.rnumel is None:
            raise UnsupportedTileLangKernel(
                "a body folds its axis, and the region it belongs to has none"
            )
        if self._reduction is not None:
            raise UnsupportedTileLangKernel(
                "a region is written with one fold; this one asks for another"
            )
        if reduction_type not in _REDUCERS:
            raise UnsupportedTileLangKernel(
                f"{reduction_type} has no fold in the tile language"
            )
        if self._masks:
            raise UnsupportedTileLangKernel(
                "a fold written under an explicit mask is not written here"
            )

        # A tile is folded in the type it is held in rather than in the type it
        # was read as: a narrow float accumulated in place loses the sum of a
        # long axis to rounding.
        held = tl_dtype(src_dtype)
        if getattr(src_dtype, "itemsize", 4) < 4:
            held = "float32"

        self._folded_names = _defined_names(self.loads, self.compute, self.stores)
        self._reduction = (str(reduction_type), dtype, held, str(value))
        self.loads_folded = self.loads
        self.compute_folded = self.compute
        self.loads = IndentedBuffer()
        self.compute = IndentedBuffer()
        self.stores = IndentedBuffer()

        folded = f"{_REDUCED}[i]"
        if held != tl_dtype(dtype):
            folded = f"T.Cast({tl_dtype(dtype)!r}, {folded})"
        return self.cse.generate(self.compute, folded, dtype=dtype, shape=())

    def store_reduction(self, name, index, value) -> None:
        """One output written, after its axis has been folded."""

        if self._reduction is None:
            raise UnsupportedTileLangKernel(
                "a fold was asked to write a result it never folded"
            )
        self.store(name, index, value)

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
                raise UnsupportedTileLangKernel(
                    "a result that is one number is not written by this writer"
                )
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
        if self.rnumel is None:
            body = self._body_block(
                [
                    *(self.loads.getvalue().splitlines()),
                    *(self.compute.getvalue().splitlines()),
                    *(self.stores.getvalue().splitlines()),
                ],
                indent=3,
            )
            return self._programme(
                target,
                parameters,
                grid,
                f"            for i in T.Parallel({self.block}):\n"
                f"                {_INDEX} = bx * {self.block} + i\n"
                f"{body}",
            )
        return self._folded_programme(target, parameters, grid)

    def _body_block(self, lines: list[str], *, indent: int) -> str:
        """Lines of a body, indented, under the bound of the space if it needs one.

        The last launch covers more points than the space has unless the space
        is a whole number of launches, so the body is written under the bound of
        the space rather than for a block that fits inside it.
        """

        bounded = self.numel % self.block
        pad = " " * (4 * (indent + (2 if bounded else 1)))
        text = "".join(f"{pad}{line}\n" for line in lines if line.strip())
        if bounded:
            return f"{' ' * (4 * (indent + 1))}if {_INDEX} < {self.numel}:\n{text}"
        return text

    def _programme(self, target, parameters, grid, body) -> str:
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
            f"{body}"
            "    return main\n"
            "\n"
            "\n"
            "kernel = _kernel()\n"
        )

    def _folded_programme(self, target, parameters, grid) -> str:
        """A programme that fills a tile over the folded axis, folds it, then writes.

        The tile is one launch's outputs by the whole folded axis: filling it is
        one parallel loop over both, folding it is one call the language lowers
        to whatever the target reduces with, and the epilogue is one loop over
        the outputs that survived the fold.
        """

        if self._reduction is None:
            raise UnsupportedTileLangKernel(
                "a fold region was reached without a fold in it"
            )
        _kind, _dtype, held, value = self._reduction
        block, folded = self.block, self.rnumel
        admit = self.numel % block == 0
        # A folded axis that does not fill a whole number of vectors is padded
        # rather than dealt out unevenly: the padding is the identity of the
        # fold, so it changes nothing but the shape the layout is chosen for.
        width = 4 if held != "float32" else 4
        padded = folded if folded % width == 0 else folded + width - folded % width

        fill = [
            *(self.loads_folded.getvalue().splitlines()),
            *(self.compute_folded.getvalue().splitlines()),
        ]
        if held != tl_dtype(_dtype):
            value = f"T.Cast({held!r}, {value})"
        fill.append(f"{_TILE}[i, r] = {value}")
        filled = [line.strip() for line in fill if line.strip()]
        if padded != folded:
            fill = [
                f"if r < {folded}:",
                *[f"    {line}" for line in filled],
                "else:",
                f"    {_TILE}[i, r] = {_FOLD_IDENTITY[_kind]}",
            ]
        else:
            fill = filled
        fill_text = "".join(f"                {line}\n" for line in fill if line.strip())
        if not admit:
            fill_text = f"                if {_INDEX} < {self.numel}:\n" + "".join(
                f"    {line}\n" for line in fill_text.splitlines()
            )

        declared = {parameter.split(":", 1)[0].strip() for parameter in parameters}
        after = [
            *(self.loads.getvalue().splitlines()),
            *(self.compute.getvalue().splitlines()),
            *(self.stores.getvalue().splitlines()),
        ]
        # A result the epilogue reads the folded value for is never written, and
        # its buffer is not handed to the kernel: writing it would name an
        # argument the programme does not have.
        after = [
            line
            for line in after
            if not (
                (written := _WRITE.match(line.strip()))
                and written.group(1) not in declared
            )
        ]
        for line in after:
            touched = _defined_names_text(line) & self._folded_names
            if touched:
                raise UnsupportedTileLangKernel(
                    "the epilogue of a fold reads a value the fold computed inside "
                    f"its tile ({', '.join(sorted(touched))}), which is not there "
                    "afterwards"
                )
        # The epilogue is written over the same tile as the fold rather than
        # over the outputs alone: the tile is what the layout gives the threads,
        # and one output per tile row is written out of it.
        after_text = "".join(f"                    {line}\n" for line in after if line.strip())
        if not admit:
            after_text = f"                    if {_INDEX} < {self.numel}:\n" + "".join(
                f"    {line}\n" for line in after_text.splitlines()
            )

        body = (
            f"            {_TILE} = T.alloc_fragment(({block}, {padded}), {held!r})\n"
            f"            {_REDUCED} = T.alloc_fragment(({block},), {held!r})\n"
            f"            for i, r in T.Parallel({block}, {padded}):\n"
            f"                {_INDEX} = bx * {block} + i\n"
            f"                {_RINDEX} = r\n"
            f"{fill_text}"
            f"            {_REDUCERS[_kind]}({_TILE}, {_REDUCED}, dim=1)\n"
            f"            for i, r in T.Parallel({block}, {padded}):\n"
            f"                if r == 0:\n"
            f"                    {_INDEX} = bx * {block} + i\n"
            f"{after_text}"
        )
        return self._programme(target, parameters, grid, body)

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
