"""Symbolic guard validation: turning recorded scalar guards into solver
expressions and checking that one set implies another.
"""

import math
import operator

import pytest
import sympy

from tensorplay.graph import Graph, GraphModule, symbolic_trace
from tensorplay.graph.experimental import validator as validator_module
from tensorplay.graph.experimental.validator import (
    BisectValidationException,
    bisect,
    PopulateValidator,
    SympyToZ3,
    TranslationValidator,
    translation_validation_enabled,
    translation_validation_timeout,
    ValidationException,
    z3op,
    z3str,
)

n = sympy.Symbol("n")
x = sympy.Symbol("x")


def _assertion_target(value):
    return value


_assertion_target._tensorplay_assertion = True


def _scalar_graph(symbol=None):
    graph = Graph()
    placeholder = graph.placeholder("x")
    if symbol is not None:
        placeholder.meta["symbol"] = symbol
    total = graph.call_function(operator.add, (placeholder, 1))
    graph.output(total)
    return GraphModule(None, graph, None)


# --- representation of truth values ---------------------------------------------------------


def test_comparisons_and_connectives_count_as_truth_values():
    translation = TranslationValidator()
    assert translation.to_z3_boolean_expr(sympy.Ge(n, 0)) == sympy.Ge(n, 0)
    assert translation.to_z3_boolean_expr(sympy.true) is sympy.true
    combined = sympy.And(sympy.Ge(n, 0), sympy.Le(n, 4))
    assert translation.to_z3_boolean_expr(combined) == combined
    boolean_symbol = sympy.Symbol("p", boolean=True)
    assert translation.to_z3_boolean_expr(boolean_symbol) is boolean_symbol


def test_numbers_and_untyped_symbols_are_not_truth_values():
    translation = TranslationValidator()
    with pytest.raises(TypeError, match="expected boolean expression"):
        translation.to_z3_boolean_expr(sympy.Symbol("p"))
    with pytest.raises(TypeError, match="expected boolean expression"):
        translation.to_z3_boolean_expr(sympy.Integer(3))


def test_z3str_prefers_a_sexpr_rendering():
    class WithSexpr:
        def sexpr(self):
            return "(and true false)"

    assert z3str(WithSexpr()) == "(and true false)"
    assert z3str(7) == "7"


# --- variables ------------------------------------------------------------------------------


def test_variables_are_registered_once_with_their_type():
    translation = TranslationValidator()
    first = translation.add_var(n, int)
    assert first is translation.z3var(n)
    assert translation.add_var(n, int) is first
    assert first.is_integer is True

    real = translation.add_var(sympy.Symbol("r"), float)
    assert real.is_real is True
    boolean = translation.add_var(sympy.Symbol("b"), bool)
    assert boolean.assumptions0.get("boolean") is True


def test_unknown_types_and_variables_are_rejected():
    translation = TranslationValidator()
    with pytest.raises(TypeError, match="unsupported symbolic type"):
        translation.add_var(n, str)
    with pytest.raises(KeyError, match="symbol n is not registered"):
        translation.z3var(n)


# --- expression translation -----------------------------------------------------------------


def test_scalar_operations_translate_to_symbolic_forms():
    translation = SympyToZ3(TranslationValidator())
    assert translation.constant(3, int) == sympy.Integer(3)
    assert translation.to_dtype(2, float) == sympy.Float(2)
    assert translation.to_dtype(2.9, int) == sympy.Integer(2)
    assert translation.trunc_to_int(sympy.Rational(7, 2), int) == sympy.Integer(3)
    assert translation.floor_to_int(sympy.Rational(7, 2), int) == sympy.Integer(3)
    assert translation.ceil_to_int(sympy.Rational(7, 2), int) == sympy.Integer(4)
    assert translation.round_to_int(sympy.Rational(3, 2), int) == sympy.Integer(2)


def test_arithmetic_operations_translate_to_symbolic_forms():
    translation = SympyToZ3(TranslationValidator())
    assert translation.int_truediv(x, 2) == x / 2
    assert translation.truediv(x, 2) == x / 2
    assert translation.floordiv(x, 2) == sympy.floor(x / 2)
    assert translation.div(x, 2) == sympy.floor(x / 2)
    assert translation.pow(x, 2) == x**2
    assert translation.pow_by_natural(x, 3) == x**3
    assert translation.mod(x, 3) == sympy.Mod(x, 3)
    assert translation.python_mod(x, 3) == sympy.Mod(x, 3)


def test_attribute_lookup_maps_names_to_symbolic_operations():
    translation = SympyToZ3(TranslationValidator())
    assert translation.and_(sympy.true, sympy.false) == sympy.false
    assert translation.or_(sympy.true, sympy.false) == sympy.true
    assert translation.not_(sympy.false) == sympy.true
    assert translation.minimum(1, 2) == sympy.Integer(1)
    assert translation.maximum(1, 2) == sympy.Integer(2)
    assert translation.floor(x) == sympy.floor(x)
    assert translation.ceil(x) == sympy.ceiling(x)
    assert translation.add(1, 2) == 3
    assert translation.mul(2, 3) == 6
    with pytest.raises(AttributeError):
        translation.unknown_operation


def test_running_an_expression_returns_it_unsimplified():
    translation = SympyToZ3(TranslationValidator())
    assert translation.run(x + 1) == x + 1


# --- lifting scalar callables ---------------------------------------------------------------


def test_lifted_operators_accept_numbers_and_symbols():
    translation = TranslationValidator()
    add = z3op(operator.add, translation)
    assert add(1, 2) == 3
    assert add(x, 3) == x + 3
    assert z3op(math.floor, translation)(sympy.Rational(7, 3)) == sympy.Integer(2)
    assert z3op(max, translation)(x, 3) == sympy.Max(x, 3)


def test_lifted_operators_cover_boolean_connectives():
    translation = TranslationValidator()
    assert z3op(operator.and_, translation)(sympy.Ge(x, 0), sympy.Le(x, 2)) == sympy.And(
        sympy.Ge(x, 0), sympy.Le(x, 2)
    )
    assert z3op(operator.or_, translation)(sympy.Ge(x, 0), sympy.Le(x, 2)) == sympy.Or(
        sympy.Ge(x, 0), sympy.Le(x, 2)
    )
    assert z3op(operator.not_, translation)(sympy.Ge(x, 0)) == sympy.Not(sympy.Ge(x, 0))


def test_lifted_rounding_matches_nearest_integer_rules():
    translation = TranslationValidator()
    rounded = z3op(round, translation)
    assert rounded(sympy.Rational(3, 2)) == sympy.Integer(2)
    assert rounded(sympy.Rational(5, 2)) == sympy.Integer(3)
    assert rounded(sympy.Rational(1234, 1000), 2) == sympy.Rational(123, 100)
    assert z3op(math.trunc, translation)(sympy.Rational(-7, 2)) == sympy.Integer(-3)


def test_lifted_operators_pass_keywords_through():
    translation = TranslationValidator()

    def scaled(value, factor=1):
        return value * factor

    lifted = z3op(scaled, translation)
    assert lifted(2) == 2
    assert lifted(2, factor=3) == 6


# --- validation -----------------------------------------------------------------------------


def test_consistent_guards_pass_silently():
    translation = TranslationValidator()
    translation.add_target_expr(sympy.Ge(n, 0))
    translation.add_source_expr(sympy.Ge(n, 0))
    assert translation.validate() is None


def test_stronger_target_implies_the_source_guard():
    translation = TranslationValidator()
    translation.add_source_expr(sympy.Ge(n, 0))
    translation.add_target_expr(sympy.And(sympy.Ge(n, 0), sympy.Le(n, 4)))
    assert translation.validate() is None


def test_weaker_target_raises_with_the_failing_guard():
    translation = TranslationValidator()
    translation.add_target_expr(sympy.Ge(n, 0))
    translation.add_source_expr(sympy.Ge(n, 1))
    with pytest.raises(ValidationException) as info:
        translation.validate()
    assert sorted(map(str, info.value.failed_source_exprs)) == ["n >= 1"]
    assert info.value.target_exprs == {sympy.Ge(n, 0)}
    message = str(info.value)
    assert message.startswith("symbolic validation failed.")
    assert "Failed source expressions:" in message
    assert "==> n >= 1" in message


def test_validation_without_both_sides_does_nothing():
    translation = TranslationValidator()
    translation.add_target_expr(sympy.Ge(n, 0))
    assert translation.validate() is None
    empty = TranslationValidator()
    assert empty.validate() is None


def test_assertions_are_recorded_and_reported_with_the_failure():
    translation = TranslationValidator()
    translation.add_assertion(sympy.Ge(n, 0))
    assert translation._assertions == {sympy.Ge(n, 0)}
    translation.add_target_expr(sympy.Ge(n, 0))
    translation.add_source_expr(sympy.Ge(n, 1))
    with pytest.raises(ValidationException) as info:
        translation.validate()
    assert info.value.assertions == {sympy.Ge(n, 0)}
    assert "Assertions:" in str(info.value)
    assert "==> n >= 0" in str(info.value)


# --- recording state through a graph --------------------------------------------------------


def test_populated_graph_records_symbols_and_evaluates_scalars():
    graph_module = _scalar_graph()
    translation = TranslationValidator()
    result = PopulateValidator(graph_module.graph, translation).run()
    # Placeholders enter the validator as integer-valued symbols.
    expected = sympy.Symbol("x", integer=True)
    assert result == expected + 1
    assert expected in translation.symbols


def test_population_uses_a_symbol_recorded_on_the_node():
    symbol = sympy.Symbol("count", integer=True)
    graph_module = _scalar_graph(symbol=symbol)
    translation = TranslationValidator()
    assert PopulateValidator(graph_module.graph, translation).run() == symbol + 1
    assert symbol in translation.symbols


def test_assertion_nodes_register_as_source_expressions():
    graph = Graph()
    placeholder = graph.placeholder("x")
    graph.call_function(_assertion_target, (sympy.Ge(sympy.Symbol("x"), 0),))
    graph.output(placeholder)
    graph_module = GraphModule(None, graph, None)

    translation = TranslationValidator()
    PopulateValidator(graph_module.graph, translation).run()
    assert sympy.Ge(sympy.Symbol("x"), 0) in translation._source_exprs


# --- configuration and bisecting ------------------------------------------------------------


def test_configuration_flags_are_read_from_the_config_module(monkeypatch):
    monkeypatch.setattr(validator_module.config, "translation_validation", True, raising=False)
    monkeypatch.setattr(
        validator_module.config, "translation_validation_timeout", 30, raising=False
    )
    assert translation_validation_enabled() is True
    assert translation_validation_timeout() == 30

    monkeypatch.setattr(validator_module.config, "translation_validation", False, raising=False)
    assert translation_validation_enabled() is False


def test_bisect_ignores_an_environment_without_events():
    assert bisect(object()) is None


def test_bisect_uses_the_recorded_validator():
    class Environment:
        def __init__(self, translation):
            self.events = ["guard"]
            self.validator = translation

    translation = TranslationValidator()
    translation.add_target_expr(sympy.Ge(n, 0))
    translation.add_source_expr(sympy.Ge(n, 1))
    with pytest.raises(ValidationException):
        bisect(Environment(translation))

    consistent = TranslationValidator()
    consistent.add_target_expr(sympy.Ge(n, 0))
    consistent.add_source_expr(sympy.Ge(n, 0))
    assert bisect(Environment(consistent)) is None


def test_bisect_falls_back_to_the_environment_hook():
    calls = []

    class Environment:
        events = ["guard"]

        def validate(self):
            calls.append(True)

    bisect(Environment())
    assert calls == [True]


def test_bisect_exception_describes_the_failing_node():
    failing = ValidationException({}, {}, {}, {})
    traced = symbolic_trace(lambda value: value + 1)
    node = traced.graph.nodes[1]

    error = BisectValidationException(failing, sympy.Ge(n, 0), "tracing", node)
    assert error.validation_exc is failing
    assert error.expr == sympy.Ge(n, 0)
    assert error.failed_action == "tracing"
    assert error.traced_node is node
    message = str(error)
    assert message.startswith("symbolic validation failed while tracing: n >= 0")
    assert "Failure occurred at node:" in message
    assert "symbolic validation failed." in message
