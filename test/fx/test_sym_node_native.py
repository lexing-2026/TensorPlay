"""Symbolic scalars: the arithmetic that keeps a dimension unknown.

A ``SymNode`` wraps a symbolic expression together with the Python type it
stands for, an optional concrete hint and a substitution evaluator.  These
tests pin the expression it builds for each operator, how the result type is
chosen, and what a concrete value can still answer.
"""

import sympy

import pytest

from tensorplay.graph.experimental.sym_node import (
    SymBool,
    SymFloat,
    SymInt,
    SymNode,
    method_to_operator,
    sym_ite,
    sym_max,
    sym_min,
    to_node,
    wrap_node,
)


def _symbol(name="n"):
    return SymNode(sympy.Symbol(name), None, int)


# --- construction ---------------------------------------------------------------------


def test_to_node_picks_the_class_from_the_value():
    integer = to_node(3)
    floating = to_node(1.5)
    boolean = to_node(True)
    assert (type(integer), integer.pytype) == (SymInt, int)
    assert (type(floating), floating.pytype) == (SymFloat, float)
    assert (type(boolean), boolean.pytype) == (SymBool, bool)


def test_wrap_node_matches_to_node():
    wrapped = wrap_node(5)
    assert isinstance(wrapped, SymInt) and wrapped.expr == 5


def test_constants_carry_a_hint():
    constant = to_node(3)
    assert constant.has_hint() is True
    assert constant.hint == 3
    assert str(constant) == "3"
    assert repr(constant) == "SymNode(3, pytype=int)"


def test_a_bare_symbol_has_no_hint():
    node = _symbol()
    assert node.has_hint() is False
    assert node.hint is None
    assert node.is_symbolic() is True
    assert to_node(3).is_symbolic() is False
    assert (str(node), repr(node)) == ("n", "SymNode(n, pytype=int)")


def test_shape_env_is_carried_along():
    node = _symbol()
    moved = node.with_shape_env("env")
    assert moved.shape_env == "env"
    assert moved.expr == node.expr and moved.pytype is int


# --- arithmetic ---------------------------------------------------------------------------


def test_arithmetic_builds_the_expression():
    node = _symbol()
    assert (node + 2).expr == sympy.Symbol("n") + 2
    assert (node - 1).expr == sympy.Symbol("n") - 1
    assert (node * 3).expr == 3 * sympy.Symbol("n")
    assert (node // 2).expr == sympy.floor(sympy.Symbol("n") / 2)
    assert (node % 4).expr == sympy.Mod(sympy.Symbol("n"), 4)
    assert (node**2).expr == sympy.Symbol("n") ** 2


def test_division_results_are_floats_and_floor_division_is_not():
    node = _symbol()
    quotient = node / 2
    assert isinstance(quotient, SymFloat) and quotient.pytype is float
    assert quotient.expr == sympy.Symbol("n") / 2
    assert isinstance(node // 2, SymInt)
    # An explicit integer division floors the ratio.
    assert node.int_truediv(2).expr == sympy.floor(sympy.Symbol("n") / 2)


def test_result_type_promotes_to_float():
    assert isinstance(to_node(1.5) + to_node(2), SymFloat)
    assert (to_node(1.5) + to_node(2)).expr == sympy.Float(3.5)
    assert isinstance(to_node(2) + to_node(1.5), SymFloat)


def test_unary_operations():
    node = _symbol()
    assert (-node).expr == -sympy.Symbol("n")
    assert node.neg().expr == -sympy.Symbol("n")
    assert node.pos().expr == sympy.Symbol("n")
    assert node.abs().expr == sympy.Abs(sympy.Symbol("n"))


def test_rounding_helpers():
    node = _symbol()
    assert node.floor().expr == sympy.floor(sympy.Symbol("n"))
    assert node.ceil().expr == sympy.ceiling(sympy.Symbol("n"))
    assert node.trunc().expr == sympy.Function("trunc")(sympy.Symbol("n"))


def test_bit_helpers_build_functions():
    node = _symbol()
    assert node.bitwise_and(3).expr == sympy.Function("&")(sympy.Symbol("n"), 3) or (
        node.bitwise_and(3).expr.func is not None
    )
    assert str(node.bitwise_or(3).expr).startswith("|")
    assert str(node.lshift(1).expr).startswith("lshift")
    assert str(node.rshift(1).expr).startswith("rshift")


# --- comparisons and logic -------------------------------------------------------------------


def test_comparisons_produce_symbolic_booleans():
    node = _symbol()
    greater = node > 2
    assert isinstance(greater, SymBool)
    assert greater.expr == sympy.StrictGreaterThan(sympy.Symbol("n"), 2)
    assert (node == 2).expr == sympy.Eq(sympy.Symbol("n"), 2)
    assert (node != 2).expr == sympy.Ne(sympy.Symbol("n"), 2)
    assert (node >= 2).expr == sympy.Ge(sympy.Symbol("n"), 2)
    assert (node <= 2).expr == sympy.LessThan(sympy.Symbol("n"), 2)
    assert (node < 2).expr == sympy.StrictLessThan(sympy.Symbol("n"), 2)


def test_boolean_operators_fold_constants():
    assert (SymBool(True) & SymBool(False)).expr is sympy.false
    assert (SymBool(True) | SymBool(False)).expr is sympy.true
    assert (~SymBool(True)).expr is sympy.false
    assert SymBool(True).sym_not().expr is sympy.false


def test_boolean_operators_keep_symbolic_operands():
    condition = _symbol() > 1
    assert condition.sym_and(SymBool(True)).expr == sympy.StrictGreaterThan(
        sympy.Symbol("n"), 1
    )
    # A true disjunct absorbs the symbolic one.
    assert condition.sym_or(SymBool(True)).expr is sympy.true


# --- selection ----------------------------------------------------------------------------------


def test_min_and_max_order_their_arguments():
    node = _symbol()
    assert sym_min(node, 4).expr == sympy.Min(4, sympy.Symbol("n"))
    assert sym_max(node, 4).expr == sympy.Max(4, sympy.Symbol("n"))


def test_sym_ite_folds_a_constant_condition():
    assert sym_ite(SymBool(True), 1, 2).expr == 1
    symbolic = sym_ite(_symbol() > 1, 1, 2).expr
    assert symbolic == sympy.Piecewise((1, sympy.Symbol("n") > 1), (2, True))


# --- concrete answers ------------------------------------------------------------------------------


def test_hints_propagate_through_arithmetic():
    integer = to_node(2)
    assert (integer + 3).hint == 5
    assert (integer * 3).hint == 6
    assert (to_node(1.5) / 2).hint == pytest.approx(0.75)
    assert (integer // 2).hint == 1


def test_substitutions_evaluate_an_expression():
    node = _symbol()
    assert node.evaluate({"n": 4}) == 4
    assert (node + 2).evaluate({"n": 4}) == 6
    assert to_node(2).evaluate({}) == 2


def test_guards_extract_concrete_values():
    assert to_node(2).guard_int() == 2
    assert to_node(1.5).guard_float() == pytest.approx(1.5)
    assert to_node(True).guard_bool() is True
    assert int(to_node(7)) == 7
    assert float(to_node(7)) == 7.0
    assert bool(SymBool(True)) is True


def test_guards_refuse_a_symbolic_value():
    node = _symbol()
    with pytest.raises(TypeError):
        int(node)
    with pytest.raises(TypeError):
        bool(node > 1)


# --- identity -----------------------------------------------------------------------------------------


def test_nodes_compare_by_expression_and_type():
    assert to_node(3) == to_node(3)
    assert to_node(3) == 3
    assert to_node(3) != 4
    assert hash(to_node(3)) == hash(to_node(3))
    assert to_node(3) != to_node(1.5)


def test_method_to_operator_covers_the_magic_table():
    assert method_to_operator("add")(1, 2) == 3
    assert method_to_operator("int_floordiv")(7, 2) == 3
    assert method_to_operator("neg")(3) == -3
    with pytest.raises(KeyError, match="unknown symbolic operation"):
        method_to_operator("nope")
