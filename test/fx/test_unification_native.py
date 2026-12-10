"""Logic variables, unification, and the pattern dispatch built on them.

This layer backs shape refinement: a variable stands for an unknown dimension,
``unify`` records what it must be, and ``reify`` substitutes the answers back
into a structure.  The tests exercise each of those on plain Python values.
"""

from collections import OrderedDict

import pytest

from tensorplay.graph.experimental.unification.core import reify, unify
from tensorplay.graph.experimental.unification.match import (
    Dispatcher,
    VarDispatcher,
    edge,
    match,
    ordering,
    supercedes,
)
from tensorplay.graph.experimental.unification.more import (
    reify_object,
    unifiable,
    unify_object,
)
from tensorplay.graph.experimental.unification.multipledispatch.conflict import (
    AmbiguityWarning,
    ambiguities,
    ambiguous,
    consistent,
    super_signature,
    supercedes as type_supercedes,
)
from tensorplay.graph.experimental.unification import unification_tools as tools
from tensorplay.graph.experimental.unification import utils
from tensorplay.graph.experimental.unification.variable import (
    Var,
    isvar,
    var,
    variables,
    vars as make_vars,
)


# --- variables --------------------------------------------------------------------------


def test_variables_compare_by_token():
    first, second = var("a"), var("a")
    assert str(first) == "~a" and repr(first) == "~a"
    assert first == second and hash(first) == hash(second)
    assert first != var("b")
    assert isinstance(first, Var) and first.is_type_variable


def test_generated_variables_are_distinct():
    generated = make_vars(3)
    assert len(set(generated)) == 3
    assert all(str(item).startswith("~_") for item in generated)
    assert make_vars(0) == []
    with pytest.raises(ValueError, match="non-negative"):
        make_vars(-1)


def test_isvar_recognises_registered_values():
    assert isvar(var("a")) is True
    assert isvar(3) is False
    # An unhashable value cannot be a registered variable.
    assert isvar([1]) is False

    marker = object()
    assert isvar(marker) is False
    with variables(marker):
        assert isvar(marker) is True
    assert isvar(marker) is False


# --- unification -----------------------------------------------------------------------


def test_matching_literals_unify_with_no_bindings():
    assert unify(1, 1) == {}
    assert unify(1, 2) is False
    assert unify("a", 1) is False


def test_variables_bind_in_either_position():
    assert unify(var("a"), 1) == {var("a"): 1}
    assert unify(1, var("a")) == {var("a"): 1}


def test_structures_unify_elementwise():
    a = var("a")
    assert unify((1, a), (1, 2)) == {a: 2}
    assert unify([1, a], [1, 2]) == {a: 2}
    assert unify({"k": a}, {"k": 3}) == {a: 3}
    assert unify(slice(1, a), slice(1, 2)) == {a: 2}


def test_structures_reject_shape_mismatches():
    assert unify((1, 2), (1, 2, 3)) is False
    assert unify({"x": 1}, {"y": 1}) is False
    assert unify([1, 2], (1, 2)) is False


def test_one_variable_cannot_take_two_values():
    a = var("a")
    assert unify((a, a), (1, 1)) == {a: 1}
    assert unify((a, a), (1, 2)) is False


def test_occurs_check_blocks_infinite_types():
    a = var("a")
    assert unify(a, (a,)) is False
    assert unify(a, [1, {"k": a}]) is False


def test_bindings_compose_across_calls():
    a, b = var("a"), var("b")
    substitutions = unify(a, b)
    assert substitutions == {a: b}
    assert unify(b, 5, substitutions) == {a: b, b: 5}


def test_reify_substitutes_through_every_container():
    a, b = var("a"), var("b")
    filled = {a: 1, b: 2}
    assert reify(a, filled) == 1
    assert reify((a, [b], {"k": a}, slice(a, b)), filled) == (
        1,
        [2],
        {"k": 1},
        slice(1, 2, None),
    )
    assert reify(a, {}) is a


def test_reify_follows_binding_chains():
    a, b = var("a"), var("b")
    assert reify(a, {a: b, b: 3}) == 3


# --- unifiable objects --------------------------------------------------------------------


class _Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y


def test_unifiable_marks_the_class():
    @unifiable
    class Marked:
        pass

    assert Marked.__unifiable__ is True


def test_objects_unify_through_their_fields():
    @unifiable
    class Point(_Point):
        pass

    a = var("a")
    pattern = Point(a, 2)
    assert unify_object(Point(1, 2), pattern, {}) == {a: 1}
    assert unify_object(Point(1, 2), Point(1, 3), {}) is False
    # Fields of two different classes are never unified.
    assert unify_object(Point(1, 2), _Point(1, 2), {}) is False


def test_reify_object_copies_fields():
    @unifiable
    class Point(_Point):
        pass

    a = var("a")
    pattern = Point(a, 2)
    clone = reify_object(pattern, {a: 7})
    assert (clone.x, clone.y) == (7, 2)
    assert clone is not pattern
    assert (pattern.x, pattern.y) == (a, 2)
    assert reify_object(3, {a: 7}) == 3


# --- small utilities ------------------------------------------------------------------------


def test_hashable_and_freeze():
    assert utils.hashable(1) is True
    assert utils.hashable([1]) is False
    assert utils.freeze([1, [2, 3]]) == (1, (2, 3))
    assert utils.freeze({"a": (1,)}) == (("a", (1,)),)
    assert utils.freeze(5) == 5


def test_transitive_get_follows_the_chain():
    a, b = var("a"), var("b")
    assert utils.transitive_get(a, {a: b, b: 3}) == 3
    assert utils.transitive_get(a, {}) is a


def test_raises_detects_the_expected_error():
    assert utils.raises(ValueError, lambda: int("x")) is True
    assert utils.raises(ValueError, lambda: 1) is False


def test_reverse_dict_inverts_and_orders():
    inverted = utils.reverse_dict({1: [2, 3], 2: [3]})
    assert isinstance(inverted, OrderedDict)
    assert dict(inverted) == {2: (1,), 3: (1, 2)}


# --- mapping helpers ------------------------------------------------------------------------


def test_mapping_builders():
    assert tools.merge({1: 2}, {3: 4}) == {1: 2, 3: 4}
    assert tools.merge({1: 2}, {1: 3}) == {1: 3}
    assert tools.merge_with(sum, {1: 2}, {1: 3}) == {1: 5}
    assert tools.assoc({1: 2}, 3, 4) == {1: 2, 3: 4}
    assert tools.assoc({1: 2}, 1, 9) == {1: 9}
    assert tools.dissoc({1: 2, 3: 4}, 1) == {3: 4}


def test_mapping_transforms():
    assert tools.valmap(lambda value: value * 2, {1: 2}) == {1: 4}
    assert tools.keymap(str, {1: 2}) == {"1": 2}
    assert tools.itemmap(lambda item: (item[1], item[0]), {1: 2}) == {2: 1}
    assert tools.valfilter(lambda value: value > 1, {1: 2, 3: 1}) == {1: 2}
    assert tools.keyfilter(lambda key: key > 1, {1: 2, 3: 1}) == {3: 1}
    assert tools.itemfilter(lambda item: item[1] > 1, {1: 2, 3: 1}) == {1: 2}


def test_grouping_and_first():
    assert tools.groupby(lambda value: value % 2, [1, 2, 3, 4]) == {1: [1, 3], 0: [2, 4]}
    assert tools.groupby(0, [(1, 2), (1, 3)]) == {1: [(1, 2), (1, 3)]}
    assert tools.first([5, 6]) == 5


def test_nested_updates():
    assert tools.assoc_in({"a": {"b": 1}}, ["a", "c"], 2) == {"a": {"b": 1, "c": 2}}
    assert tools.update_in({"a": 1}, ["a"], lambda value: value + 1) == {"a": 2}
    assert tools.update_in({}, ["a"], lambda value: value + 1, 0) == {"a": 1}


def test_lookups_with_defaults():
    assert tools.get_in({"a": {"b": 2}}, ["a", "b"]) == 2
    assert tools.get_in({"a": 1}, ["x"]) is None
    assert tools.get_in({"a": 1}, ["x"], default=9) == 9
    assert tools.getter("k")({"k": 3}) == 3
    assert tools.getter(0)([7]) == 7


# --- pattern dispatch ---------------------------------------------------------------------


def test_dispatcher_prefers_the_specific_pattern():
    dispatcher = Dispatcher("f")
    dispatcher.add((1,), lambda value: ("one", value))
    dispatcher.add((var("y"),), lambda value: ("var", value))
    dispatcher.add((1, 2), lambda first, second: ("pair", first, second))
    assert dispatcher.ordering == [(1,), (1, 2), (var("y"),)]
    assert dispatcher(1) == ("one", 1)
    assert dispatcher(5) == ("var", 5)
    assert dispatcher(1, 2) == ("pair", 1, 2)


def test_dispatcher_reports_an_unmatched_call():
    dispatcher = Dispatcher("f")
    dispatcher.add((1,), lambda value: value)
    with pytest.raises(NotImplementedError, match="no match found for f"):
        dispatcher(1, 2)


def test_var_dispatcher_passes_bindings_as_keywords():
    dispatcher = VarDispatcher("h")
    dispatcher.add((var("y"),), lambda y: ("bound", y))
    assert dispatcher(99) == ("bound", 99)


def test_match_decorator_registers_extra_signatures():
    @match(var("z"))
    def describe(z):
        return ("any", z)

    describe.register(0)(lambda z: ("zero", z))
    assert describe(3) == ("any", 3)
    assert describe(0) == ("zero", 0)


def test_pattern_ordering_prefers_less_general_signatures():
    assert supercedes((1,), (var("q"),)) is True
    assert supercedes((var("q"),), (1,)) is False
    assert edge((1,), (var("q"),)) is True
    assert ordering([(var("q"),), (1,), (1, 2)]) == [(1,), (1, 2), (var("q"),)]


# --- type signatures --------------------------------------------------------------------------


def test_type_supercedes_and_consistency():
    assert type_supercedes((int,), (object,)) is True
    assert type_supercedes((object,), (int,)) is False
    assert type_supercedes((int,), (int,)) is True
    assert consistent((int, int), (int, object)) is True
    assert consistent((int,), (str,)) is False


def test_ambiguous_signatures_are_detected():
    assert ambiguous((int, object), (object, int)) is True
    assert ambiguous((int, int), (int, object)) is False
    found = ambiguities([(int, object), (object, int)])
    assert {frozenset(pair) for pair in found} == {
        frozenset({(int, object), (object, int)})
    }
    # A signature that refines both removes the ambiguity.
    assert ambiguities([(int, object), (object, int), (int, int)]) == set()


def test_super_signature_generalises():
    assert super_signature([(int, int), (int, object)]) == [int, int]


def test_ambiguity_warning_is_a_warning():
    assert issubclass(AmbiguityWarning, Warning)
