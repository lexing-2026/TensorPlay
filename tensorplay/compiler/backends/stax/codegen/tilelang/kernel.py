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
from ..common import CSEVariable, Kernel, ValueRanges
from . import driver
from .overrides import TileLangOverrides, tl_dtype

__all__ = ["TileLangKernel", "UnsupportedTileLangKernel", "is_dense"]


class UnsupportedTileLangKernel(NotImplementedError):
    """A body this emitter has no form for."""


#: The name the flat point of the iteration space is written under.
_INDEX = "xindex"

#: The name the reduced point is written under, for a body that folds one axis.
_RINDEX = "rindex"

#: The name the output row of a launch is written under, for an epilogue that
#: answers every point the fold walked.
_ROW = "rowindex"

#: The reduce call the language offers for each kind of fold.
_REDUCERS = {
    "sum": "T.reduce_sum",
    "max": "T.reduce_max",
    "min": "T.reduce_min",
    # A fold over true-or-false is the largest of them, and a fold over
    # true-and-true is the smallest: one true holds either way.
    "any": "T.reduce_max",
    "all": "T.reduce_min",
}

#: The value a fold starts from, so that padding a tile with it changes nothing.
_FOLD_IDENTITY = {
    "sum": "T.float32(0.0)",
    "max": "-T.infinity('float32')",
    "min": "T.infinity('float32')",
    "any": "T.int32(0)",
    "all": "T.int32(1)",
}

#: The tile a fold is filled into, and what is left of it once it is folded.
_TILE = "tile"
_REDUCED = "folded"

#: The tile a walk along the folded axis is written into, point by point.
_WALKED = "walked"

#: The tile a fold of positions is filled into, and the position it settles on.
_WHERE = "found_at"
_FOUND = "found"

#: The position of a value that does not hold the answer: beyond the end of the
#: axis where the fold keeps the smallest position, and before the start of it
#: where the fold keeps the largest.
_FAR = {
    "min": "T.int32(2147483647)",
    "max": "T.int32(-1)",
}

#: A fold that answers a position: it folds the value one way and the position
#: it came from the other, which is the position of the first of equals.
_ARG_FOLDS = {
    "argmax": ("max", "min"),
    "argmin": ("min", "max"),
    "argmax_value": ("max", "min"),
    "argmin_value": ("min", "max"),
    "argmax_with_value": ("max", "min"),
    "argmin_with_value": ("min", "max"),
}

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


#: The names a body's own point is written under.
#: The block sizes the language emits a block-wide walk for.
_BLOCK_THREADS = (32, 64, 128, 256, 512, 1024)

_LOOP_VARIABLE = re.compile(rf"\b(?:{_INDEX}|{_RINDEX}|{_ROW})\b")


def _substituted(
    line: str,
    names: dict[str, str],
    local: dict[str, str],
    *,
    invariant: bool = False,
) -> str:
    """A line with the values a body that has already been written named.

    A value this body has already written here is referred to by the name it has
    here, so a chain of them stays a chain instead of unrolling into one long
    expression.  A value that is not here yet is written into the line -- unless
    only values that hold everywhere may be, in which case one that is tied to a
    point of its own body is refused.
    """

    assigned, sign, right = line.partition("=")
    if sign and _TEMP.fullmatch(assigned.strip()):
        return f"{assigned}{sign}{_substituted(right, names, local, invariant=invariant)}"
    for name in sorted(names, reverse=True):
        if name not in line:
            continue
        written = names[name]
        here = local.get(written)
        if here is None:
            if invariant and _LOOP_VARIABLE.search(written):
                raise UnsupportedTileLangKernel(
                    "a body written after a fold reads a value the fold computed "
                    f"at a point of its tile ({name}), which is not there afterwards"
                )
            here = f"({written})"
        line = re.sub(rf"\b{name}\b", here, line)
    return line


def _assigned(line: str) -> set[str]:
    """The values one line gives a name to."""

    assigned, sign, _ = line.partition("=")
    if not sign:
        return set()
    return set(_TEMP.findall(assigned))


def _needed(line: str) -> set[str]:
    """The values one line reaches for."""

    assigned, sign, rest = line.partition("=")
    return set(_TEMP.findall(rest if sign else assigned))


def _ordered(lines: list[str]) -> list[str]:
    """The lines, with each value written before the line that reaches for it.

    A read and the value it is taken under are written from two parts of a body,
    and the parts are not always written in the order they depend on each other:
    a read under a condition reaches for the condition, which is computed with
    the value.  Writing them in the order they are ready is what keeps the body
    a body.
    """

    defined = {name for line in lines for name in _assigned(line)}
    written: set[str] = set()
    out: list[str] = []
    pending = list(lines)
    while pending:
        for index, line in enumerate(pending):
            if _needed(line) & defined <= written:
                out.append(line)
                written |= _assigned(line)
                pending.pop(index)
                break
        else:
            # Nothing is ready, so the lines depend on each other in a circle or
            # on a value from outside the body; either way the order they came
            # in is the order they are written in.
            out.extend(pending)
            break
    return out


def _flatten(lines: list[str], names: dict[str, str], *, invariant: bool = False) -> list[str]:
    """A body's lines, with what an earlier body computed written into them.

    A body is a loop of its own, so the name it wrote is gone by the time the
    next one runs, and reading it would be reading a value from another point of
    the space.  Writing the value into the line that reaches for it gives the
    line the right value at the point that line is itself written at, which is
    what a second pass over the tile means.
    """

    out: list[str] = []
    local: dict[str, str] = {}
    for line in lines:
        line = _substituted(line, names, local, invariant=invariant)
        out.append(line)
        assigned = line.split("=", 1)[0].strip() if "=" in line else ""
        for name in _TEMP.findall(assigned):
            written = line.split("=", 1)[1].strip()
            names[name] = written
            local[written] = name
    return _ordered(out)



class _SymPrinter(sympy.printing.str.StrPrinter):
    """Index arithmetic written as the Python the tile language reads.

    The region's indices are integer expressions over the loop variables; what
    comes out has to be Python that computes the same integers, which means a
    floor division stays a floor division and a remainder stays a remainder
    rather than becoming a rational and a library call.
    """

    def _print_Symbol(self, expr):  # noqa: N802 - sympy's naming
        if expr.name not in (_INDEX, _RINDEX, _ROW):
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
        #: The points the body being written covers: one per output of the fold,
        #: or one per point of the space when the epilogue answers them all.
        self._points = self.numel
        #: Which axis of the answered space the fold walked, once it is settled.
        self._rows: int | None = None
        #: Whether the body being written walks the folded axis itself.
        self._body_folded = False
        #: The extents the tile was filled from, which is the folded space
        #: without the axis that was folded away, and the coordinate names the
        #: fill body was written with.
        self._fill_extents: list[int] | None = None
        self._fill_names: list[sympy.Symbol] = []
        #: The extents and coordinate names of a body that answers every folded
        #: point, and which axis of them the fold walked.
        self._epilogue_extents: list[int] | None = None
        self._epilogue_names: list[sympy.Symbol] = []
        #: The first place each body reads a buffer, by buffer name.  The two
        #: bodies read the same elements, which is what names the folded axis.
        self._seen: dict[str, sympy.Expr] = {}
        self._fill_index: dict[str, sympy.Expr] = {}
        self._epilogue_index: dict[str, sympy.Expr] = {}
        #: The folds this region has asked for, in the order it asked for them.
        self._folds: list[dict] = []
        #: Whether a walk along the folded axis was written here, in which case
        #: every point of it is an answer and none of them went away.
        self._walked = 0
        #: How long the axis a walk walks is, once one is written.
        self._walk_extent: int | None = None
        #: What an earlier fold's epilogue asked for, which is still work of
        #: this kernel and is kept until the whole body is written.
        self._pending: list[str] = []
        #: A buffer one fold answered, and where its answer is held: reading it
        #: back is reading that register.
        self._fold_values: dict[str, tuple[int, sympy.Expr]] = {}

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

        # A body starts here, so what the buffers hold belongs to the body
        # before it: for a region with folds that is an earlier fold's epilogue,
        # whose work is still work of this kernel and is written out with the
        # last one.
        if self._folds:
            self._pending.extend(self.loads.getvalue().splitlines())
            self._pending.extend(self.compute.getvalue().splitlines())
            self._pending.extend(self.stores.getvalue().splitlines())
            self.loads = IndentedBuffer()
            self.compute = IndentedBuffer()
            self.stores = IndentedBuffer()

        extents: list[list[int]] = []
        self._seen = {}
        self._body_folded = False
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
            # The part written after the fold is the epilogue, and it is written
            # over the points it asks for.  One point per output is the usual
            # case: the fold's answer is the whole answer.  The other case is a
            # body that answers every point it folded, one value per point --
            # a row centred on its own average -- and that body is written over
            # the tile the fold already filled, one launch per row.
            covered = math.prod(extents[0]) if extents[0] else 1
            if covered == self.numel:
                self._points = covered
                return [self._split(extents[0], self.symbol, [ranges[0]])[0], []]
            if covered == self.space:
                # Which axis of this space the fold walked is answered by what
                # the bodies read, not by their shapes, so the coordinates are
                # named now and the axis is settled once the body has been
                # written.
                self._points = covered
                self._epilogue_extents = extents[0]
                names = self._split(extents[0], self.symbol, [ranges[0]])[0]
                self._epilogue_names = names
                return [names, []]
            raise UnsupportedTileLangKernel(
                f"the part written after the fold covers {covered} points, and "
                f"the fold has {self.numel} outputs over {self.rnumel} points each"
            )
        if extents[1][0] != self.rnumel:
            raise UnsupportedTileLangKernel(
                f"the body folds {extents[1][0]} elements and the region folds "
                f"{self.rnumel}"
            )
        # The outputs are the tile's first axis and the folded points its
        # second: the output coordinates come from the flat output point and the
        # folded coordinate *is* the point of the folded loop.
        self._fill_extents = extents[0]
        outputs = self._split(extents[0], self.symbol, [ranges[0]])
        self._fill_names = outputs[0]
        self._body_folded = True
        return [outputs[0], [self.reduction_symbol]]

    def _row_axis(self) -> int:
        """Which axis of the answered space the fold walked.

        The folded axis is the axis of the answered space that is not an axis of
        the fold's own space, and a shape that repeats an extent leaves more than
        one place it could have sat.  What decides between them is the bodies'
        own reads: the same buffer read by the fill and by the epilogue is the
        same element, so the axis is the one whose coordinate makes the two
        reads name the same place.
        """

        extents = self._epilogue_extents
        if self._fill_extents is None or extents is None:
            raise UnsupportedTileLangKernel(
                "the part written after the fold answers every folded point, and "
                "the tile it would answer them from was never folded"
            )
        shared = sorted(set(self._fill_index) & set(self._epilogue_index))
        if not shared:
            raise UnsupportedTileLangKernel(
                "the part written after the fold answers every folded point, and "
                "nothing it reads was read before the fold, so which axis was "
                "folded is not written anywhere"
            )
        for position in range(len(extents)):
            if extents[position] != self.rnumel:
                continue
            if extents[:position] + extents[position + 1 :] != self._fill_extents:
                continue
            replacements = {}
            for offset, name in enumerate(self._epilogue_names):
                if offset < position:
                    replacements[name] = self._fill_names[offset]
                elif offset == position:
                    replacements[name] = self.reduction_symbol
                else:
                    replacements[name] = self._fill_names[offset - 1]
            agrees = all(
                sympy.expand(
                    self._epilogue_index[name].subs(replacements)
                    - self._fill_index[name]
                )
                == 0
                for name in shared
            )
            if agrees:
                return position
        raise UnsupportedTileLangKernel(
            "the part written after the fold answers every folded point, and "
            f"where the folded extent sat among {extents} is not one place"
        )

    def _held(self, text: str, dtype):
        """A value that is its own text, with no line written for it.

        A register the kernel allocated is named where it is declared, so a body
        that reaches for one refers to it by spelling it out rather than by
        naming a temporary the fold would have had to write.
        """

        return CSEVariable(text, ValueRanges.unknown(), dtype=dtype, shape=())

    def _point_of_row(self) -> sympy.Expr:
        """The point of the answered space, from the output row and the fold.

        The tile is one row of outputs by the whole folded extent, and the row is
        written with the coordinates the output has in the folded space, so the
        point is those coordinates put back together in the order the answered
        space keeps them.
        """

        extents = self._epilogue_extents
        axis = self._rows
        row = sympy.Symbol(_ROW, integer=True, nonnegative=True)
        # The strides are those of the answered space, folded axis included.
        strides = [1] * len(extents)
        inner = 1
        for position in reversed(range(len(extents))):
            strides[position] = inner
            inner *= extents[position]
        # The row is the output's point in the space the fold left, so it walks
        # that space with the folded axis taken out.
        coordinates: list[sympy.Expr] = [sympy.S.Zero] * len(extents)
        inner = 1
        for position in reversed(range(len(extents))):
            if position == axis:
                continue
            coordinates[position] = (row // inner) % extents[position]
            inner *= extents[position]
        coordinates[axis] = self.reduction_symbol
        return sum(
            coordinate * stride for coordinate, stride in zip(coordinates, strides)
        )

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
        for bound, name in ((self._points, point), (self.rnumel, folded)):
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
        A body that walks the folded axis itself is inside it again, which is how
        a second fold of the same space reads what it folds.
        """

        if not self._folds or self._body_folded or self._walked:
            # A walk leaves the tile it walked in place, so the points it
            # walked are points a body may still name.
            return False
        return any(
            self.reduction_symbol in sympy.sympify(index).free_symbols
            or self.reduction_symbol in term.free_symbols
            for term in [index]
            if hasattr(term, "free_symbols")
        )

    def load(self, name: str, index: sympy.Expr):
        """One element read from a buffer, at the point being written."""

        held_fold = self._fold_values.get(name)
        if held_fold is not None:
            fold, point = held_fold
            here = index.subs(self._coordinates) if self._coordinates else index
            if sympy.expand(here - point) == 0:
                return self._held(f"{_REDUCED}{fold}[i]", V.graph.get_dtype(name))
        if self._folds_point(index):
            raise UnsupportedTileLangKernel(
                f"the part of the body written after the fold reads {name} at a "
                "point of the folded axis, which is gone once the fold happens"
            )
        dtype = V.graph.get_dtype(name)
        argument = self.args.input(name)
        self._seen.setdefault(name, index)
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

        A region can fold more than one thing -- a row's average and then its
        spread -- and each fold keeps its own answer, which the body that asked
        for the second one reads back by name.
        """

        if self.rnumel is None:
            raise UnsupportedTileLangKernel(
                "a body folds its axis, and the region it belongs to has none"
            )
        arg = _ARG_FOLDS.get(reduction_type, (None, None))
        if reduction_type == "welford_reduce":
            # The mean and the spread around it, taken as a fold of the values
            # and then a fold of how far each of them lies from the mean: the
            # spread is measured from the mean rather than around zero, so a row
            # far from zero does not lose its spread to the magnitude.
            arg = ("sum", None)
        if reduction_type not in _REDUCERS and arg[0] is None:
            raise UnsupportedTileLangKernel(
                f"{reduction_type} has no fold in the tile language"
            )
        kind = arg[0] or reduction_type
        if self._masks:
            raise UnsupportedTileLangKernel(
                "a fold written under an explicit mask is not written here"
            )

        # A tile is folded in the type it is held in rather than in the type it
        # was read as: a narrow float accumulated in place loses the sum of a
        # long axis to rounding.
        held = tl_dtype(src_dtype)
        if kind in ("any", "all"):
            # A fold of a condition is a count of them that never passes one.
            held = "int32"
        elif getattr(src_dtype, "itemsize", 4) < 4:
            held = "float32"

        self._folded_names |= _defined_names(self.loads, self.compute, self.stores)
        # What the fill read is what the epilogue's own reads are measured
        # against, so the two lists are kept apart from here on.
        if not self._fill_index:
            self._fill_index = dict(self._seen)
        self._seen = {}
        self._folds.append(
            {
                "kind": str(kind),
                "walk": False,
                "found": arg[1],
                "dtype": dtype,
                "held": held,
                "value": str(value),
                "loads": self.loads,
                "compute": self.compute,
            }
        )
        self._reduction = (str(reduction_type), dtype, held, str(value))
        folded = len(self._folds) - 1
        self.loads = IndentedBuffer()
        self.compute = IndentedBuffer()
        self.stores = IndentedBuffer()

        # The fold's answer is a register, not a name: a body that reads it reads
        # the register, so nothing has to be written between the fold and its
        # readers.
        value_at = _REDUCED + f"{folded}[i]"
        if held != tl_dtype(dtype):
            value_at = f"T.Cast({tl_dtype(dtype)!r}, {value_at})"
        position_at = f"T.Cast({tl_dtype(dtype)!r}, {_FOUND}{folded}[i])"
        if reduction_type == "welford_reduce":
            return self._spread(dtype, src_dtype, held, folded, str(value))
        if arg[1] is None:
            return self._held(value_at, dtype)
        if reduction_type.endswith("_with_value"):
            return (self._held(value_at, dtype), self._held(position_at, dtype))
        if reduction_type.endswith("_value"):
            return self._held(value_at, dtype)
        return self._held(position_at, dtype)

    def _spread(self, dtype, src_dtype, held, folded, value: str):
        """The mean of a row, its spread, and how many values went into them.

        One fold answers the mean and a second answers the sum of the squares of
        what lies between each value and the mean.  The count is the length of
        the folded axis, which the caller divides the spread by.
        """

        count = int(self.rnumel)
        mean = f"({_REDUCED}{folded}[i] / T.{held}({float(count)}))"
        if held != tl_dtype(dtype):
            mean = f"T.Cast({tl_dtype(dtype)!r}, {mean})"
        off = self.cse.generate(
            self.compute, f"(({value}) - {mean})", dtype=dtype, shape=()
        )
        square = self.cse.generate(
            self.compute, f"({off} * {off})", dtype=dtype, shape=()
        )
        self._folds.append(
            {
                "kind": "sum",
                "walk": False,
                "found": None,
                "dtype": dtype,
                "held": held,
                "value": str(square),
                "loads": self.loads,
                "compute": self.compute,
            }
        )
        spread = len(self._folds) - 1
        self._reduction = ("sum", dtype, held, str(square))
        self.loads = IndentedBuffer()
        self.compute = IndentedBuffer()
        self.stores = IndentedBuffer()
        spread_at = _REDUCED + f"{spread}[i]"
        if held != tl_dtype(dtype):
            spread_at = f"T.Cast({tl_dtype(dtype)!r}, {spread_at})"
        return (
            self._held(mean, dtype),
            self._held(spread_at, dtype),
            self._held(f"T.{tl_dtype(dtype)}({float(count)})", dtype),
        )

    def scan(self, dtypes, combine_fn, values):
        """A walk along the folded axis, whose every point is an answer.

        The tile is filled the way a fold's is, and then walked instead of
        folded: the language's own running combination over the folded axis
        answers every point of it, and the body that asked for the walk reads
        its own point of the answer.
        """

        # The walk's own combination is the one the language has a running form
        # for, and it is the only operation the combining function names.
        named = set(getattr(getattr(combine_fn, "__code__", None), "co_names", ())) - {
            "ops"
        }
        if len(values) != 1 or named != {"add"}:
            raise UnsupportedTileLangKernel(
                "a walk combined with "
                f"{', '.join(sorted(named)) or combine_fn!r} is not written here"
            )
        if self.rnumel is None:
            raise UnsupportedTileLangKernel(
                "a walk goes along an axis, and the region it belongs to has none"
            )
        if self._masks:
            raise UnsupportedTileLangKernel(
                "a walk written under an explicit mask is not written here"
            )
        dtype = dtypes[0]
        if not dtype.is_floating_point:
            # The running form is defined over the floating types here; an
            # integer walk keeps its own accumulation in the other writer.
            raise UnsupportedTileLangKernel(
                f"a walk over {dtype} is not written here"
            )
        held = "float32" if getattr(dtype, "itemsize", 4) < 4 else tl_dtype(dtype)

        self._folded_names |= _defined_names(self.loads, self.compute, self.stores)
        if not self._fill_index:
            self._fill_index = dict(self._seen)
        self._seen = {}
        self._walk_extent = max(self._walk_extent or 1, self._padded(self.rnumel))
        self._folds.append(
            {
                "kind": "sum",
                "walk": True,
                "found": None,
                "dtype": dtype,
                "held": held,
                "value": str(values[0]),
                "loads": self.loads,
                "compute": self.compute,
            }
        )
        self._reduction = ("sum", dtype, held, str(values[0]))
        self._walked = len(self._folds)
        self.loads = IndentedBuffer()
        self.compute = IndentedBuffer()
        self.stores = IndentedBuffer()
        return (self._held(f"{_WALKED}{len(self._folds) - 1}[i, r]", dtype),)

    def store_reduction(self, name, index, value) -> None:
        """One output written, after its axis has been folded."""

        if self._reduction is None:
            raise UnsupportedTileLangKernel(
                "a fold was asked to write a result it never folded"
            )
        self.store(name, index, value)
        # A fold's answer is held in a register for as long as the kernel runs,
        # so a body that reads it back reads the register rather than the buffer
        # it was also written to.  That is what lets several folds of the same
        # row be written by one launch without a round trip through memory.
        latest = f"{_REDUCED}{len(self._folds) - 1}[i]"
        if str(value).strip() == latest:
            point = index.subs(self._coordinates) if self._coordinates else index
            self._fold_values[name] = (len(self._folds) - 1, point)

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
                _ordered(
                    [
                        *(self.loads.getvalue().splitlines()),
                        *(self.compute.getvalue().splitlines()),
                        *(self.stores.getvalue().splitlines()),
                    ]
                ),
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

    def _launch_threads(self) -> int:
        """The threads one launch runs with.

        A walk is a block-wide primitive: it takes part of the block's threads
        and the whole of the axis it walks, and the language only emits it for
        the block sizes below.  A walk therefore raises the launch to a block
        size that covers the axis it walks, and a launch without one keeps the
        share the fold asked for.
        """

        if not self._walked:
            return self.threads
        for threads in _BLOCK_THREADS:
            if threads >= self.threads:
                return threads
        return _BLOCK_THREADS[-1]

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
            f"        with T.Kernel({grid}, threads={self._launch_threads()}) as bx:\n"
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

        if not self._folds:
            raise UnsupportedTileLangKernel(
                "a fold region was reached without a fold in it"
            )
        block, folded = self.block, self.rnumel
        admit = self.numel % block == 0
        # A folded axis that does not fill a whole number of vectors is padded
        # rather than dealt out unevenly: the padding is the identity of the
        # fold, so it changes nothing but the shape the layout is chosen for.
        width = 4
        padded = folded if folded % width == 0 else folded + width - folded % width
        if self._walked:
            # A walk is dealt out over the block's threads, one share each, so
            # the axis it walks is padded to a share of them.  The padding of a
            # walk is the identity of its combination -- a zero for a running
            # sum -- so the points it adds change no answer.
            share = self._launch_threads()
            if padded % share:
                padded += share - padded % share
        # One tile serves every fold of the region, and it is held in the widest
        # type any of them accumulates in.
        held = (
            "float32"
            if any(fold["held"] == "float32" for fold in self._folds)
            else self._folds[0]["held"]
        )

        fills: list[str] = []
        # Tiles a walk answers every point of, which a fold has no use for.
        extra: list[str] = []
        # What each body wrote, so the next one can write the same value itself
        # instead of naming a temporary that no longer exists.
        written: dict[str, str] = {}
        for n, fold in enumerate(self._folds):
            value = str(fold["value"])
            if held != tl_dtype(fold["dtype"]):
                value = f"T.Cast({held!r}, {value})"
            fill = _flatten(
                [
                    *(fold["loads"].getvalue().splitlines()),
                    *(fold["compute"].getvalue().splitlines()),
                    f"{_TILE}[i, r] = {value}",
                ],
                written,
            )
            filled = [line.strip() for line in fill if line.strip()]
            if padded != folded:
                fill = [
                    f"if r < {folded}:",
                    *[f"    {line}" for line in filled],
                    "else:",
                    f"    {_TILE}[i, r] = {_FOLD_IDENTITY[fold['kind']]}",
                ]
            else:
                fill = filled
            text = "".join(f"                {line}\n" for line in fill if line.strip())
            if not admit:
                text = f"                if {_INDEX} < {self.numel}:\n" + "".join(
                    f"    {line}\n" for line in text.splitlines()
                )
            if fold["walk"]:
                # A walk answers every point of the axis it walks, so the tile
                # it filled is the walk's input and the walk's answer is read
                # point by point.
                fills.append(
                    f"            for i, r in T.Parallel({block}, {padded}):\n"
                    f"                {_INDEX} = bx * {block} + i\n"
                    f"                {_RINDEX} = r\n"
                    f"{text}"
                    f"            T.cumsum({_TILE}, {_WALKED}{n}, dim=1)\n"
                )
                extra.append(
                    f"            {_WALKED}{n} = T.alloc_fragment(({block}, {padded}), {fold['held']!r})\n"
                )
                continue
            fills.append(
                f"            for i, r in T.Parallel({block}, {padded}):\n"
                f"                {_INDEX} = bx * {block} + i\n"
                f"                {_RINDEX} = r\n"
                f"{text}"
                f"            {_REDUCERS[fold['kind']]}({_TILE}, {_REDUCED}{n}, dim=1)\n"
            )
            if fold["found"] is not None:
                far = _FAR[fold["found"]]
                # Where the answer was found: the position that holds it, and the
                # farthest position where it does not, so that the fold of
                # positions settles on the first position that does.
                fills.append(
                    f"            for i, r in T.Parallel({block}, {padded}):\n"
                    f"                {_RINDEX} = r\n"
                    f"                {_WHERE}{n}[i, r] = T.if_then_else(\n"
                    f"                    {_TILE}[i, r] == {_REDUCED}{n}[i],\n"
                    f"                    T.if_then_else(r < {folded}, r, {far}),\n"
                    f"                    {far},\n"
                    f"                )\n"
                    f"            {_REDUCERS[fold['found']]}({_WHERE}{n}, {_FOUND}{n}, dim=1)\n"
                )
        allocations = "".join(extra) + "".join(
            f"            {_REDUCED}{n} = T.alloc_fragment(({block},), {fold['held']!r})\n"
            + (
                f"            {_WHERE}{n} = T.alloc_fragment(({block}, {padded}), 'int32')\n"
                f"            {_FOUND}{n} = T.alloc_fragment(({block},), 'int32')\n"
                if fold["found"] is not None
                else ""
            )
            for n, fold in enumerate(self._folds)
        )

        declared = {parameter.split(":", 1)[0].strip() for parameter in parameters}
        after = _flatten(
            [
                *self._pending,
                *(self.loads.getvalue().splitlines()),
                *(self.compute.getvalue().splitlines()),
                *(self.stores.getvalue().splitlines()),
            ],
            written,
            invariant=True,
        )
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
        # The epilogue is written over the same tile as the fold rather than
        # over the outputs alone: the tile is what the layout gives the threads.
        # A body that answers every folded point is written over the whole tile,
        # and one that answers one point per output is written out of the tile's
        # first column, where each output's own point is.
        if self._walked and self._epilogue_extents is not None:
            # A walk leaves the tile it walked rather than a buffer, and what
            # follows decides the axis it walked from what the bodies read: with
            # the walk's own answer as its only read there is nothing to decide
            # it with, so the group goes whole to the writer that names the
            # points itself.
            raise UnsupportedTileLangKernel(
                "a walk followed by a part that answers every folded point is "
                "written by the other writer"
            )
        if self._epilogue_extents is not None:
            self._epilogue_index = dict(self._seen)
            self._rows = self._row_axis()
            head = [f"{_ROW} = bx * {block} + i", f"{_RINDEX} = r"]
            point = _SymPrinter().doprint(self._point_of_row())
            head.append(f"{_INDEX} = {point}")
            placed = [*head, *[line.strip() for line in after if line.strip()]]
            if padded != folded:
                placed = [f"if r < {folded}:", *[f"    {line}" for line in placed]]
            after_text = "".join(f"                    {line}\n" for line in placed)
            loop_head = f"            for i, r in T.Parallel({block}, {padded}):\n"
            tail = after_text
        elif self._walked:
            # A walk answers every point of the axis it walked, so what came
            # after it is written at every point rather than at the first one of
            # each output: the row is the answer, not a value read out of it.
            placed = [line.strip() for line in after if line.strip()]
            if padded != folded:
                placed = [f"if r < {folded}:", *[f"    {line}" for line in placed]]
            after_text = "".join(f"                {line}\n" for line in placed)
            loop_head = (
                f"            for i, r in T.Parallel({block}, {padded}):\n"
                f"                {_INDEX} = bx * {block} + i\n"
                f"                {_RINDEX} = r\n"
            )
            tail = after_text
        else:
            after_text = "".join(
                f"                    {line}\n" for line in after if line.strip()
            )
            if not admit:
                after_text = f"                    if {_INDEX} < {self.numel}:\n" + "".join(
                    f"    {line}\n" for line in after_text.splitlines()
                )
            loop_head = (
                f"            for i, r in T.Parallel({block}, {padded}):\n"
                f"                if r == 0:\n"
                f"                    {_INDEX} = bx * {block} + i\n"
            )
            tail = after_text

        body = (
            f"            {_TILE} = T.alloc_fragment(({block}, {padded}), {held!r})\n"
            f"{allocations}"
            f"{''.join(fills)}"
            f"{loop_head}"
            f"{tail}"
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
