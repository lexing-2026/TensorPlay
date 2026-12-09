"""Walking, reading and writing nested checkpoint state dictionaries."""

import tensorplay as tp
from tensorplay.distributed.checkpoint._traverse import (
    _keep_visiting_tensors,
    _print_nested,
    get_element,
    print_tensor,
    set_element,
    traverse_state_dict,
)


def collect(state_dict, keep_traversing=_keep_visiting_tensors):
    visited = []
    traverse_state_dict(
        state_dict,
        lambda path, value: visited.append((path, type(value).__name__)),
        keep_traversing=keep_traversing,
    )
    return visited


# --- traversal -------------------------------------------------------------


def test_flat_values_are_visited_by_key():
    assert collect({"a": 1, "b": "x"}) == [(("a",), "int"), (("b",), "str")]


def test_nested_mappings_are_flattened_into_dotted_paths():
    assert collect({"a": {"b": {"c": 1}}}) == [(("a", "b", "c"), "int")]


def test_a_list_of_scalars_is_visited_as_one_value():
    assert collect({"a": [1, 2]}) == [(("a",), "list")]


def test_a_list_of_lists_is_visited_as_one_value():
    assert collect({"a": [[1, 2], [3]]}) == [(("a",), "list")]


def test_a_list_holding_a_mapping_is_walked_by_index():
    assert collect({"a": [1, {"b": 2}]}) == [
        (("a", 0), "int"),
        (("a", 1, "b"), "int"),
    ]


def test_an_empty_list_is_visited_as_one_value():
    assert collect({"a": []}) == [(("a",), "list")]


def test_tuples_are_treated_as_opaque_values():
    assert collect({"a": (1, 2)}) == [(("a",), "tuple")]


def test_tensors_terminate_the_walk():
    assert collect({"a": tp.arange(2)}) == [(("a",), "TensorBase")]


def test_tensors_inside_lists_are_visited_at_their_index():
    assert collect({"a": [tp.arange(1)]}) == [(("a", 0), "TensorBase")]


def test_a_custom_predicate_can_descend_into_lists():
    assert collect({"a": [1]}, keep_traversing=lambda value: True) == [(("a", 0), "int")]


def test_a_custom_predicate_does_not_descend_into_tensors():
    assert collect({"a": tp.arange(1)}, keep_traversing=lambda value: False) == [
        (("a",), "TensorBase")
    ]


def test_a_missing_predicate_leaves_lists_terminal():
    assert collect({"a": [1]}, keep_traversing=None) == [(("a",), "list")]


def test_values_exposing_write_items_are_not_split():
    class Virtual:
        def __create_write_items__(self):
            return []

    assert collect({"a": Virtual()}) == [(("a",), "Virtual")]


def test_traversal_does_not_mutate_the_state_dict():
    state = {"a": {"b": 1}}
    collect(state)

    assert state == {"a": {"b": 1}}


# --- writing elements ------------------------------------------------------


def test_a_single_key_is_written_at_the_root():
    root = {}

    set_element(root, ("a",), 1)

    assert root == {"a": 1}


def test_missing_mappings_are_created_along_the_path():
    root = {}

    set_element(root, ("a", "b", "c"), 2)

    assert root == {"a": {"b": {"c": 2}}}


def test_lists_are_extended_with_placeholders():
    root = {}

    set_element(root, ("a", 2), 5)

    assert root == {"a": [None, None, 5]}


def test_mixed_mapping_and_list_paths_are_created():
    root = {}

    set_element(root, ("a", 0, "b"), 2)

    assert root == {"a": [{"b": 2}]}


def test_list_elements_can_hold_mappings():
    root = [{}]

    set_element(root, (0, "a"), 1)

    assert root == [{"a": 1}]


def test_existing_values_are_overwritten():
    root = {"a": {"b": 1}}

    set_element(root, ("a", "b"), 2)

    assert root == {"a": {"b": 2}}


def test_a_list_root_can_be_extended():
    root = [None]

    set_element(root, (2,), 7)

    assert root == [None, None, 7]


def test_an_integer_root_key_needs_a_list_root():
    root = {}

    try:
        set_element(root, (0,), 5)
    except AttributeError as error:
        assert "append" in str(error)
    else:  # pragma: no cover - documents required behaviour
        raise AssertionError("a mapping root cannot be indexed by an integer")


# --- reading elements ------------------------------------------------------


def test_values_are_read_from_nested_paths():
    root = {"a": {"b": 2}}

    assert get_element(root, ("a", "b")) == 2


def test_an_empty_path_returns_the_root():
    root = {"a": 1}

    assert get_element(root, ()) is root


def test_missing_mapping_keys_return_the_default():
    assert get_element({"a": 1}, ("b",), "fallback") == "fallback"
    assert get_element({"a": 1}, ("a", "b"), "fallback") == "fallback"


def test_integer_indices_outside_a_list_return_the_default():
    assert get_element([1], (3,), "fallback") == "fallback"
    assert get_element({"a": 1}, ("a", 0), "fallback") == "fallback"


def test_the_default_is_none_when_not_given():
    assert get_element({}, ("a",)) is None


# --- printing --------------------------------------------------------------


def test_tensors_are_described_by_shape():
    lines = []

    print_tensor(("a",), tp.arange(4), print_fun=lines.append)

    assert lines == ["('a',) Tensor size: (4,)"]


def test_sharded_values_report_each_local_shard():
    class Shard:
        tensor = tp.arange(2)
        metadata = type("Metadata", (), {"shard_offsets": [0]})()

    class Sharded:
        def size(self):
            return (10,)

        def local_shards(self):
            return [Shard()]

    lines = []

    print_tensor(("s",), Sharded(), print_fun=lines.append)

    assert lines == [
        "('s',) ShardedTensor size: (10,)",
        "[0]  Tensor size: (2,)",
    ]


def test_distributed_values_recurse_into_their_local_part():
    class Distributed:
        device_mesh = "mesh"

        def size(self):
            return (4,)

        def to_local(self):
            return tp.arange(2)

    lines = []

    print_tensor(("d",), Distributed(), print_fun=lines.append)

    assert lines == [
        "('d',) DistributedTensor size: (4,)",
        " Tensor size: (2,)",
    ]


def test_other_values_report_their_type():
    lines = []

    print_tensor(("x",), {"k": 1}, print_fun=lines.append)

    assert lines == ["('x',) Type: <class 'dict'>"]


def test_nested_printing_accepts_a_custom_prefix():
    lines = []

    _print_nested(tp.arange(1), prefix="<root> ", print_fun=lines.append)

    assert lines == ["<root>  Tensor size: (1,)"]
