"""Helpers that describe how a module and its example inputs vary, plus the
constant integer node used where a value must still expose symbolic operations.
"""

import pytest

import tensorplay as tp
from tensorplay.graph.experimental._constant_symnode import ConstantIntNode
from tensorplay.graph.experimental._dynamism import (
    _flatten_with_paths,
    clone_and_convert_to_meta,
    module_to_nested_dict,
    normalize_source_name,
    track_dynamism_across_examples,
)


class _RecordingNode:
    """Stand-in for a symbolic node; records the value it is handed."""

    def __init__(self):
        self.calls = []

    def add(self, other):
        self.calls.append(("add", other))
        return "add"

    def mul(self, other):
        self.calls.append(("mul", other))
        return "mul"

    def neg(self):
        self.calls.append(("neg", None))
        return self

    def eq(self, other):
        self.calls.append(("eq", other))
        return "eq"

    def ne(self, other):
        self.calls.append(("ne", other))
        return "ne"

    def lt(self, other):
        self.calls.append(("lt", other))
        return "lt"

    def gt(self, other):
        self.calls.append(("gt", other))
        return "gt"

    def le(self, other):
        self.calls.append(("le", other))
        return "le"

    def ge(self, other):
        self.calls.append(("ge", other))
        return "ge"


class _Holding(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = tp.nn.Linear(2, 3)
        self.block = tp.nn.Sequential(tp.nn.ReLU())
        self.scale = 2.5
        self.flag = True
        self.table = tp.ones(2, 3)


# --- source names and flattening ------------------------------------------------------------


def test_source_names_switch_to_subscripts():
    assert normalize_source_name("L.self.foo.bar") == "L['self']['foo']['bar']"
    assert normalize_source_name("x") == "x"
    assert normalize_source_name("L.9bad") == "L.9bad"


def test_flattening_reports_every_leaf_with_its_path():
    flattened = _flatten_with_paths({"a": [1, tp.ones(2)], "b": 2.5})
    assert [path for path, _ in flattened] == [("a", 0), ("a", 1), ("b",)]
    assert flattened[0][1] == 1
    assert flattened[1][1].shape == (2,)
    assert _flatten_with_paths(7) == [((), 7)]


# --- module description ---------------------------------------------------------------------


def test_module_to_nested_dict_describes_parameters_and_children():
    description = module_to_nested_dict(_Holding())
    assert set(description) == {"_parameters", "_modules", "scale", "table"}
    # Parameters owned by a child live in that child's entry, not at the top.
    assert description["_parameters"] == {}
    assert description["scale"] == 2.5
    # A bool is a flag rather than a numeric value, so it is not recorded.
    assert "flag" not in description
    assert set(description["_modules"]) == {"linear", "block"}
    linear = description["_modules"]["linear"]
    assert set(linear["_parameters"]) == {"weight", "bias"}
    assert linear["_parameters"]["weight"].shape == (3, 2)
    assert linear["in_features"] == 2
    assert linear["out_features"] == 3


def test_module_to_nested_dict_keeps_tensors_and_nested_children():
    description = module_to_nested_dict(tp.nn.Sequential(tp.nn.Linear(2, 3), tp.nn.ReLU()))
    assert set(description["_modules"]) == {"0", "1"}
    assert description["_modules"]["0"]["_parameters"]["weight"].shape == (3, 2)
    assert description["_modules"]["1"] == {"_parameters": {}, "_modules": {}}


# --- dynamism tracking ----------------------------------------------------------------------


def test_constant_shapes_are_reported_as_static():
    tracked = track_dynamism_across_examples([{"x": tp.ones(2, 3)}, {"x": tp.ones(2, 3)}])
    assert tracked == {"x": {"L['x']": (False, False)}}


def test_varying_dimension_is_marked():
    tracked = track_dynamism_across_examples([{"x": tp.ones(2, 3)}, {"x": tp.ones(5, 3)}])
    assert tracked == {"x": {"L['x']": (True, False)}}


def test_positional_inputs_are_keyed_by_index():
    tracked = track_dynamism_across_examples(
        [(tp.ones(2, 3), 1), (tp.ones(2, 5), 2)]
    )
    assert tracked == {0: {"L[0]": (False, True)}, 1: {"L[1]": (True,)}}


def test_scalars_count_as_a_single_dimension():
    tracked = track_dynamism_across_examples([1, 1])
    # Top-level leaves carry an empty path and are skipped.
    assert tracked == {}


def test_state_dict_entries_are_expanded_through_the_self_key():
    module = tp.nn.Linear(2, 3)
    tracked = track_dynamism_across_examples([{"self": module}, {"self": module}])
    assert set(tracked) == {"self"}
    entries = tracked["self"]
    # Parameter entries are reached through the described sub-dictionary, and
    # the same tensor is also visible as a plain attribute.
    assert entries["L['self']['_parameters']['weight']"] == (False, False)
    assert entries["L['self']['_parameters']['bias']"] == (False,)
    assert entries["L['self']['weight']"] == (False, False)
    assert entries["L['self']['in_features']"] == (False,)


# --- meta conversion ------------------------------------------------------------------------


def test_meta_conversion_moves_tensors_and_leaves_the_rest():
    converted = clone_and_convert_to_meta({"w": tp.ones(2, 3), "n": 4, "s": [tp.zeros(1)]})
    assert converted["w"].device.type == "meta"
    assert converted["w"].shape == (2, 3)
    assert converted["n"] == 4
    assert converted["s"][0].device.type == "meta"
    # The source value is untouched.
    source = tp.ones(2)
    clone_and_convert_to_meta(source)
    assert source.device.type == "cpu"


# --- constant integer node ------------------------------------------------------------------


def test_constant_node_reports_a_plain_integer():
    node = ConstantIntNode(3)
    assert node.val == 3
    assert node.is_constant() is True
    assert node.maybe_as_int() == 3
    assert node.is_int() is True
    assert node.is_float() is False
    assert node.is_bool() is False
    assert node.is_nested_int() is False
    assert node.is_symbolic() is False
    assert node.clone() is node
    assert node.constant_int() == 3
    assert node.guard_int() == 3


def test_constant_node_renders_as_the_bare_number():
    node = ConstantIntNode(-2)
    assert str(node) == "-2"
    assert repr(node) == "-2"
    assert node._graph_repr() == "-2"


def test_constant_node_accepts_only_ints():
    with pytest.raises(TypeError, match="expected int, got bool"):
        ConstantIntNode(True)
    with pytest.raises(TypeError, match="expected int, got float"):
        ConstantIntNode(1.0)


def test_constant_node_delegates_operations_to_the_symbolic_side():
    other = _RecordingNode()

    left = ConstantIntNode(3)
    assert left.add(other) == "add"
    assert left.mul(other) == "mul"
    assert other.calls == [("add", left), ("mul", left)]

    left = ConstantIntNode(3)
    assert left.eq(other) == "eq"
    assert left.ne(other) == "ne"
    assert other.calls[-2:] == [("eq", left), ("ne", left)]


def test_constant_node_swaps_ordered_comparisons():
    node = ConstantIntNode(3)
    for method, expected in (("gt", "lt"), ("lt", "gt"), ("le", "ge"), ("ge", "le")):
        other = _RecordingNode()
        assert getattr(node, method)(other) == expected
        assert other.calls == [(expected, node)]


def test_constant_node_subtraction_goes_through_negation():
    other = _RecordingNode()
    assert ConstantIntNode(3).sub(other) == "add"
    # Subtracting means adding the constant to the negated operand, so the plain
    # integer is handed over rather than the node.
    assert other.calls == [("neg", None), ("add", 3)]
