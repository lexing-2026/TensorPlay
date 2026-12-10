"""Tree flattening and captured external values.

Two small, dependency-free helpers sit under the graph subsystem: one turns a
nested argument structure into a flat leaf list plus a specification that can
rebuild it, and one remembers the non-tensor values a capture was handed so
code generated for that capture can still name them by position.  The tests
below cover both, including the shapes that must be rejected rather than
silently rebuilt into the wrong structure.
"""

import pytest

from collections import namedtuple

from tensorplay.graph._pytree import (
    SUPPORTED_NODES,
    _deregister_pytree_node,
    register_pytree_node,
    tree_flatten,
    tree_flatten_spec,
    tree_unflatten,
)
from tensorplay.graph.capture_inputs import (
    clear_capture_inputs,
    get_capture_inputs,
    get_external_object_by_index,
    set_capture_inputs,
)

Point = namedtuple("Point", ["x", "y"])


# ---------------------------------------------------------------------------
# Flattening
# ---------------------------------------------------------------------------


def test_nested_structures_flatten_in_read_order():
    value = {"a": [1, (2, 3)], "b": 4}
    leaves, spec = tree_flatten(value)
    assert leaves == [1, 2, 3, 4]
    assert spec.type is dict
    assert spec.context == ("a", "b")
    assert spec.num_children == 2
    assert spec.children()[0].type is list


def test_named_tuples_keep_their_own_type():
    leaves, spec = tree_flatten(Point(1, [2, 3]))
    assert leaves == [1, 2, 3]
    assert spec.type is Point
    rebuilt = tree_unflatten(leaves, spec)
    assert isinstance(rebuilt, Point)
    assert rebuilt == Point(1, [2, 3])


def test_leaf_spec_is_a_marker():
    leaves, spec = tree_flatten(5)
    assert leaves == [5]
    assert spec.is_leaf()
    assert spec.num_children == 0
    assert repr(spec) == "*"


def test_container_spec_renders_its_children():
    _, spec = tree_flatten({"k": [1, 2]})
    text = repr(spec)
    assert "TreeSpec" in text
    assert "<class 'dict'>" in text
    assert "('k',)" in text


def test_two_structures_with_the_same_shape_share_a_spec():
    first = tree_flatten({"a": [1], "b": (2, 3)})[1]
    second = tree_flatten({"a": [4], "b": (5, 6)})[1]
    third = tree_flatten({"a": [4], "b": [5, 6]})[1]
    assert first == second
    assert first != third


# ---------------------------------------------------------------------------
# Rebuilding
# ---------------------------------------------------------------------------


def test_rebuild_restores_every_container_kind():
    value = {"a": [1, (2, 3)], "b": Point(4, [5])}
    leaves, spec = tree_flatten(value)
    rebuilt = tree_unflatten(leaves, spec)
    assert rebuilt == value
    assert isinstance(rebuilt["b"], Point)


def test_rebuild_reports_leaf_count_mismatches():
    _, spec = tree_flatten([1, 2])
    with pytest.raises(ValueError, match="not enough leaves"):
        tree_unflatten([1], spec)
    with pytest.raises(ValueError, match="too many leaves"):
        tree_unflatten([1, 2, 3], spec)


# ---------------------------------------------------------------------------
# Registered node types
# ---------------------------------------------------------------------------


class Box:
    def __init__(self, items, label=None):
        self.items = list(items)
        self.label = label

    def __eq__(self, other):
        return isinstance(other, Box) and (self.items, self.label) == (
            other.items,
            other.label,
        )


@pytest.fixture
def registered_box():
    register_pytree_node(
        Box,
        lambda value: (list(value.items), value.label),
        lambda items, label: Box(items, label),
    )
    try:
        yield Box
    finally:
        _deregister_pytree_node(Box)


def test_registered_types_flatten_through_their_own_rule(registered_box):
    leaves, spec = tree_flatten(Box([1, [2]], "tag"))
    assert leaves == [1, 2]
    assert spec.type is Box
    assert spec.context == "tag"
    assert tree_unflatten(leaves, spec) == Box([1, [2]], "tag")


def test_deregistered_types_are_leaves_again(registered_box):
    _deregister_pytree_node(Box)
    leaves, spec = tree_flatten(Box([1]))
    assert len(leaves) == 1 and leaves[0].label is None
    assert spec.is_leaf()


# ---------------------------------------------------------------------------
# Flattening against a known specification
# ---------------------------------------------------------------------------


def test_flatten_spec_reads_a_dict_by_the_keys_it_was_captured_with():
    _, spec = tree_flatten({"a": 1, "b": 2})
    assert tree_flatten_spec({"b": 20, "a": 10}, spec) == [10, 20]


def test_flatten_spec_reads_sequences_positionally():
    value = [[1, 2], (3, 4)]
    _, spec = tree_flatten(value)
    assert tree_flatten_spec([[10, 20], (30, 40)], spec) == [10, 20, 30, 40]


def test_flatten_spec_handles_named_tuples():
    _, spec = tree_flatten(Point(1, 2))
    assert tree_flatten_spec(Point(5, 6), spec) == [5, 6]


def test_flatten_spec_rejects_a_different_shape():
    # A named tuple spec falls back to a real flatten, so the rebuilt spec is
    # compared against the expected one and a mismatch is reported.
    _, spec = tree_flatten(Point(1, 2))
    with pytest.raises(RuntimeError, match="tree specification mismatch"):
        tree_flatten_spec([1, 2], spec)


def test_flatten_spec_rejects_a_different_child_count():
    _, spec = tree_flatten([1, 2, 3])
    # The length check happens after the children are read, so a shorter
    # sequence raises a plain lookup error rather than silently truncating.
    with pytest.raises((IndexError, ValueError)):
        tree_flatten_spec([1, 2], spec)


def test_flatten_spec_of_a_leaf_is_the_value():
    _, spec = tree_flatten(7)
    assert tree_flatten_spec(9, spec) == [9]


def test_sequence_types_register_their_spec_readers():
    for kind in (dict, list, tuple, namedtuple):
        assert kind in SUPPORTED_NODES


# ---------------------------------------------------------------------------
# Captured external values
# ---------------------------------------------------------------------------


@pytest.fixture
def no_captured_values():
    clear_capture_inputs()
    yield
    clear_capture_inputs()


def test_no_values_are_recorded_outside_a_capture(no_captured_values):
    assert get_capture_inputs() == []
    with pytest.raises(IndexError, match="no value at position 0"):
        get_external_object_by_index(0)


def test_values_are_read_back_in_the_order_they_were_given(no_captured_values):
    pool, stream = object(), object()
    set_capture_inputs([pool, stream])
    assert get_capture_inputs() == [pool, stream]
    assert get_external_object_by_index(0) is pool
    assert get_external_object_by_index(1) is stream


def test_a_second_capture_replaces_the_first(no_captured_values):
    set_capture_inputs(["first"])
    set_capture_inputs(["second", "extra"])
    assert get_capture_inputs() == ["second", "extra"]


def test_the_returned_list_is_a_copy(no_captured_values):
    set_capture_inputs(["value"])
    returned = get_capture_inputs()
    returned.append("leaked")
    assert get_capture_inputs() == ["value"]


def test_positions_outside_the_recorded_values_are_refused(no_captured_values):
    set_capture_inputs(["only"])
    with pytest.raises(IndexError, match="handed 1 value"):
        get_external_object_by_index(1)
    with pytest.raises(IndexError, match="no value at position -1"):
        get_external_object_by_index(-1)


def test_clearing_forgets_the_values(no_captured_values):
    set_capture_inputs(["value"])
    clear_capture_inputs()
    assert get_capture_inputs() == []


def test_assignment_takes_a_snapshot_of_the_list(no_captured_values):
    values = ["value"]
    set_capture_inputs(values)
    values.append("later")
    assert get_capture_inputs() == ["value"]
