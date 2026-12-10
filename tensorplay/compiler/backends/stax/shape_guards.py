"""Validate the layout relations and constraints used by generated kernels."""

from __future__ import annotations

import math

import sympy
from sympy.printing.pycode import PythonCodePrinter


class _GuardPrinter(PythonCodePrinter):
    def _print_FloorDiv(self, expr):
        left, right = map(self._print, expr.args)
        return f"(({left}) // ({right}))"

    def _print_ModularIndexing(self, expr):
        value, divisor, modulus = map(self._print, expr.args)
        return f"((({value}) // ({divisor})) % ({modulus}))"


class _Readings:
    """How the written-out check reads one value's metadata.

    The check runs on every call, so what it costs is how often it reaches
    into a value: every ``size()`` is a call that also builds a fresh sequence
    to be thrown away, and asking once per dimension pays that once per
    dimension.  Each value's sizes and strides are therefore read once, and
    the relations are written against what was read: a length, an entry, or
    nothing at all when a value's metadata is not consulted.
    """

    def __init__(self) -> None:
        self.declarations: list[str] = []
        self._names: dict[str, str] = {}

    def _declare(self, index: int, kind: str) -> str:
        key = f"{kind}{index}"
        name = self._names.get(key)
        if name is None:
            name = f"_{kind}{index}"
            self._names[key] = name
            self.declarations.append(f"    {name} = args[{index}].{kind}()")
        return name

    def sizes(self, index: int) -> str:
        return self._declare(index, "size")

    def strides(self, index: int) -> str:
        return self._declare(index, "stride")

    def size_at(self, index: int, dim: int) -> str:
        return f"{self.sizes(index)}[{dim}]"

    def stride_at(self, index: int, dim: int) -> str:
        return f"{self.strides(index)}[{dim}]"

    def rank(self, index: int) -> str:
        # The sizes of a value are as long as its rank, so the length of what
        # was read answers it rather than asking the same value again.
        return f"len({self.sizes(index)})"


class _Checks:
    """The conditions of one check, in the order they were found."""

    def __init__(self) -> None:
        self.items: list[str] = []
        self._seen: set[str] = set()

    def add(self, text: str) -> None:
        if text not in self._seen:
            self._seen.add(text)
            self.items.append(text)

    def relation(self, left: str, right: str) -> None:
        """Record ``left == right`` unless both sides are the same reading.

        A relation whose sides are one read of one value holds by
        construction -- the read that gave a dimension its value is the read
        being compared against it -- so recording it would only pay for the
        comparison.  The value is still checked against every other side
        expressed in terms of that dimension.
        """

        if left != right:
            self.add(f"{left} == ({right})")


def _guard_function(readings: _Readings, assignments: list[str], checks: _Checks):
    body = " and ".join(checks.items) or "True"
    source = "\n".join(
        ["def check(args):", *readings.declarations, *assignments, f"    return {body}"]
    )
    namespace = {"math": math}
    exec(compile(source, "<shape-guards>", "exec"), namespace)
    return namespace["check"], source


def build_capture_guard(module):
    """Check the decisions and fixed dimensions used during shape capture."""

    dims = module.meta.get("symbolic_dims")
    if dims is None:
        return None
    printer = _GuardPrinter()
    positions = {node.target: i for i, node in enumerate(module.graph.placeholders)}
    replacements = {}
    assignments = []
    readings = _Readings()
    checks = _Checks()
    for symbol in dims.symbols:
        name, axis, scale, offset = dims.source(symbol)
        replacement = sympy.Symbol(f"capture_{len(replacements)}")
        replacements[symbol] = replacement
        read = readings.size_at(positions[name], axis)
        assignments.append(f"    {replacement} = ({read} - {offset}) // {scale}")
        # The declaration also bounds the symbol and ties every site that
        # reads it to one exact size.  Without these checks a declared max
        # (or an even-size relation such as ``2 * Dim("half")``) would be
        # ignored by a region whose first example happened to satisfy it.
        spec = dims.symbols[symbol].spec
        lower = getattr(spec, "min", None)
        upper = getattr(spec, "max", None)
        if lower:
            checks.add(f"{replacement} >= {lower}")
        if upper is not None:
            checks.add(f"{replacement} <= {upper}")
        for site_name, axes in dims.sites.items():
            if site_name not in positions:
                continue
            for site_axis, (expression, _example) in axes.items():
                if symbol not in expression.free_symbols:
                    continue
                checks.relation(
                    readings.size_at(positions[site_name], site_axis),
                    printer.doprint(expression.xreplace(replacements)),
                )
    for guard in dims.guards:
        expression = guard.fact.xreplace(replacements)
        if expression.free_symbols - set(replacements.values()):
            raise NotImplementedError("shape decision depends on an unbound dimension")
        checks.add(f"({printer.doprint(expression)})")
    for name, axis, size in module.meta.get("static_shape_dims", ()):
        checks.relation(readings.size_at(positions[name], axis), str(size))
    return _guard_function(readings, assignments, checks)[0]


def build_input_guard(graph):
    """Compile a check over input metadata, without retaining sample tensors."""

    printer = _GuardPrinter()
    readings = _Readings()
    checks = _Checks()
    bindings = {}
    layouts = []
    scalars = []
    for index, name in enumerate(graph.graph_input_names):
        value = graph.graph_inputs.get(name)
        if isinstance(value, sympy.Symbol):
            bindings.setdefault(value, f"args[{index}]")
        if isinstance(value, sympy.Basic):
            scalars.append((index, value))
        if not hasattr(value, "get_size"):
            continue
        sizes, strides = value.get_size(), value.get_stride()
        layouts.append((index, sizes, strides))
        checks.relation(readings.rank(index), str(len(sizes)))
        for kind, expressions in (("size", sizes), ("stride", strides)):
            for dim, expr in enumerate(expressions):
                if isinstance(expr, sympy.Symbol) and expr not in bindings:
                    bindings[expr] = (
                        readings.size_at(index, dim)
                        if kind == "size"
                        else readings.stride_at(index, dim)
                    )
        offset = graph.graph_input_storage_offsets[name]
        checks.relation(f"args[{index}].storage_offset()", printer.doprint(offset))

    def rendered(expr):
        missing = sympy.sympify(expr).free_symbols - bindings.keys()
        if missing:
            raise NotImplementedError(f"shape constraint has unbound symbols: {missing}")
        return printer.doprint(expr)

    for index, sizes, strides in layouts:
        for kind, expressions in (("size", sizes), ("stride", strides)):
            for dim, expr in enumerate(expressions):
                left = (
                    readings.size_at(index, dim)
                    if kind == "size"
                    else readings.stride_at(index, dim)
                )
                if not (isinstance(expr, sympy.Symbol) and bindings.get(expr) == left):
                    checks.relation(left, rendered(expr))
                if kind == "size" and sympy.sympify(expr).free_symbols:
                    checks.add(f"{left} >= 2")
    for index, expression in scalars:
        checks.relation(f"args[{index}]", rendered(expression))
        if expression.free_symbols:
            checks.add(f"args[{index}] >= 2")
    for guard in graph.shape_env.guards:
        checks.add(f"({rendered(guard.expr)})")
    for assertions in graph.shape_env.deferred_runtime_asserts.values():
        for assertion in assertions:
            checks.add(f"({rendered(assertion.expr)})")
    assignments = [f"    {symbol} = {source}" for symbol, source in bindings.items()]
    check, source = _guard_function(readings, assignments, checks)
    capture_guard = build_capture_guard(graph.module)

    def validate(args):
        try:
            return bool(check(args)) and (capture_guard is None or bool(capture_guard(args)))
        except (AttributeError, IndexError, TypeError, ValueError, ZeroDivisionError):
            return False

    validate.source = source
    return validate
