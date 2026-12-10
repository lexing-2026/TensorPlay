"""Narrow rearrangement of shape expressions: pull one symbol onto the left of a
comparison, or decline rather than guess.
"""

import sympy

from tensorplay.graph.experimental.sympy_functions import FloorDiv
from tensorplay.graph.experimental.sympy_solve import (
    INEQUALITY_TYPES,
    _try_isolate_lhs,
    mirror_rel_op,
    try_solve,
)

x, y, a, b, c = sympy.symbols("x y a b c")


# --- mirrored comparisons -------------------------------------------------------------------


def test_mirror_maps_each_comparison_to_the_one_that_swaps_its_sides():
    assert mirror_rel_op(sympy.Eq) is sympy.Eq
    assert mirror_rel_op(sympy.Ne) is sympy.Ne
    assert mirror_rel_op(sympy.Ge) is sympy.Le
    assert mirror_rel_op(sympy.Gt) is sympy.Lt
    assert mirror_rel_op(sympy.Le) is sympy.Ge
    assert mirror_rel_op(sympy.Lt) is sympy.Gt
    assert mirror_rel_op(sympy.Add) is None


def test_inequality_types_cover_the_ordering_comparisons():
    assert set(INEQUALITY_TYPES) == {sympy.Gt, sympy.Ge, sympy.Lt, sympy.Le}


# --- solving --------------------------------------------------------------------------------


def test_a_symbol_already_alone_is_returned_with_the_other_side():
    result = try_solve(sympy.Eq(x, 3), x)
    assert result == (sympy.Eq(x, 3), sympy.Integer(3))


def test_a_symbol_buried_in_a_sum_is_freed():
    assert try_solve(sympy.Eq(x + 2, 5), x) == (sympy.Eq(x, 3), sympy.Integer(3))


def test_a_scaled_symbol_is_freed_by_dividing():
    assert try_solve(sympy.Eq(2 * x, 6), x) == (sympy.Eq(x, 3), sympy.Integer(3))


def test_the_other_side_is_mirrored_when_the_symbol_sits_there():
    assert try_solve(sympy.Eq(3, x), x) == (sympy.Eq(x, 3), sympy.Integer(3))


def test_dividing_an_inequality_by_a_negative_number_reverses_it():
    assert try_solve(sympy.Ge(-2 * x, 4), x) == (sympy.Le(x, -2), sympy.Integer(-2))


def test_dividing_an_inequality_by_a_positive_number_keeps_it():
    assert try_solve(sympy.Ge(2 * x, 4), x) == (sympy.Ge(x, 2), sympy.Integer(2))


def test_a_factor_of_unknown_sign_is_not_divided_through():
    assert try_solve(sympy.Ge(y * x, 4), x) is None


def test_an_expression_that_is_not_a_comparison_is_declined():
    assert try_solve(sympy.Symbol("z"), x) is None
    assert try_solve(sympy.Add(x, 1), x) is None


def test_a_symbol_on_both_sides_has_no_unique_answer():
    assert try_solve(sympy.Eq(x, x + 1), x) is None


def test_zero_trials_still_reports_an_already_isolated_symbol():
    assert try_solve(sympy.Eq(x, 3), x, trials=0) == (sympy.Eq(x, 3), sympy.Integer(3))


# --- whole-number division ------------------------------------------------------------------


def test_division_by_a_positive_number_becomes_a_pair_of_bounds():
    # a // 2 == 3 means a lies in [6, 8).
    assert _try_isolate_lhs(sympy.Eq(FloorDiv(a, 2), 3), a, True) == sympy.And(
        sympy.Ge(a, 6), sympy.Lt(a, 8)
    )


def test_difference_from_a_quotient_becomes_the_outside_range():
    assert _try_isolate_lhs(sympy.Ne(FloorDiv(a, 2), 3), a, True) == sympy.Or(
        sympy.Ge(a, 8), sympy.Lt(a, 6)
    )


def test_a_strict_lower_bound_needs_the_next_quotient():
    # a // 2 > 3 means a >= 8.
    assert _try_isolate_lhs(sympy.Gt(FloorDiv(a, 2), 3), a, True) == sympy.Ge(a, 8)
    # a // 2 >= 3 means a >= 6.
    assert _try_isolate_lhs(sympy.Ge(FloorDiv(a, 2), 3), a, True) == sympy.Ge(a, 6)


def test_upper_bounds_use_the_same_pair_of_endpoints():
    # a // 2 < 3 means a < 6; a // 2 <= 3 means a < 8.
    assert _try_isolate_lhs(sympy.Lt(FloorDiv(a, 2), 3), a, True) == sympy.Lt(a, 6)
    assert _try_isolate_lhs(sympy.Le(FloorDiv(a, 2), 3), a, True) == sympy.Lt(a, 8)


def test_division_needs_a_known_positive_divisor_and_an_integer_quotient():
    unknown_divisor = sympy.Eq(FloorDiv(a, b), 3)
    assert _try_isolate_lhs(unknown_divisor, a, True) == unknown_divisor
    symbolic_quotient = sympy.Gt(FloorDiv(a, 2), c)
    assert _try_isolate_lhs(symbolic_quotient, a, True) == symbolic_quotient


def test_division_can_be_switched_off():
    unchanged = sympy.Eq(FloorDiv(a, 2), 3)
    assert _try_isolate_lhs(unchanged, a, False) == unchanged


def test_solving_through_a_division_ends_with_the_bounds_rather_than_the_symbol():
    # The rearranged form is a pair of bounds, so there is no single right-hand
    # side to report.
    assert try_solve(sympy.Eq(FloorDiv(a, 2), 3), a) is None
    assert try_solve(sympy.Ge(FloorDiv(a, 2), 3), a) == (sympy.Ge(a, 6), sympy.Integer(6))
