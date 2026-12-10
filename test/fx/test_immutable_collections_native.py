"""Immutable argument containers.

Graphs hold their arguments in containers that cannot be changed after the
node has been recorded: a node's argument tuple is part of what makes the
graph reproducible, so any in-place edit of the containers nested inside it
would silently change a graph that has already been captured.  The tests below
cover the read-side behaviour that has to keep working, the writes that have to
be refused, and the flatten/rebuild path the containers take part in.
"""

import copy
import operator
import pickle

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphModule
from tensorplay.graph._pytree import (
    SUPPORTED_NODES,
    SUPPORTED_NODES_EXACT_MATCH,
    tree_flatten,
    tree_flatten_spec,
    tree_unflatten,
)
from tensorplay.graph.immutable_collections import immutable_dict, immutable_list


LIST_WRITES = [
    ("append", (4,), {}),
    ("extend", ([4],), {}),
    ("insert", (0, 4), {}),
    ("pop", (), {}),
    ("pop", (0,), {}),
    ("remove", (1,), {}),
    ("reverse", (), {}),
    ("sort", (), {}),
    ("clear", (), {}),
    ("__setitem__", (0, 4), {}),
    ("__delitem__", (0,), {}),
    ("__iadd__", ([4],), {}),
    ("__imul__", (2,), {}),
]

DICT_WRITES = [
    ("clear", (), {}),
    ("pop", ("a",), {}),
    ("popitem", (), {}),
    ("setdefault", ("c", 3), {}),
    ("update", ({"c": 3},), {}),
    ("__setitem__", ("c", 3), {}),
    ("__delitem__", ("a",), {}),
    ("__ior__", ({"c": 3},), {}),
]


@pytest.mark.parametrize("name,args,kwargs", LIST_WRITES)
def test_list_write_operations_are_refused(name, args, kwargs):
    value = immutable_list([1, 2, 3])
    with pytest.raises(TypeError, match="do not support mutation"):
        getattr(value, name)(*args, **kwargs)
    assert list(value) == [1, 2, 3]


@pytest.mark.parametrize("name,args,kwargs", DICT_WRITES)
def test_dict_write_operations_are_refused(name, args, kwargs):
    value = immutable_dict({"a": 1, "b": 2})
    with pytest.raises(TypeError, match="do not support mutation"):
        getattr(value, name)(*args, **kwargs)
    assert dict(value) == {"a": 1, "b": 2}


def test_containers_read_like_the_plain_ones():
    values = immutable_list([1, 2, 3, 4])
    assert values[0] == 1
    assert values[-1] == 4
    assert list(values[1:3]) == [2, 3]
    assert list(values) == [1, 2, 3, 4]
    assert len(values) == 4
    assert values == [1, 2, 3, 4]
    assert 2 in values

    mapping = immutable_dict({"a": 1, "b": 2})
    assert mapping["a"] == 1
    assert mapping.get("missing", 0) == 0
    assert sorted(mapping.keys()) == ["a", "b"]
    assert sorted(mapping.items()) == [("a", 1), ("b", 2)]
    assert mapping == {"a": 1, "b": 2}
    assert "a" in mapping


def test_containers_hash_by_content_and_serve_as_keys():
    first = immutable_list([1, 2])
    second = immutable_list([1, 2])
    assert hash(first) == hash(second)
    assert hash(first) == hash((1, 2))
    assert {first: "value"}[second] == "value"

    mapping = immutable_dict({"a": 1})
    assert hash(mapping) == hash(immutable_dict({"a": 1}))
    assert {mapping: "value"}[immutable_dict({"a": 1})] == "value"


def test_unhashable_element_still_raises():
    value = immutable_list([[1, 2]])
    with pytest.raises(TypeError, match="unhashable"):
        hash(value)


def test_containers_survive_a_pickle_roundtrip():
    values = immutable_list([1, [2, 3]])
    mapping = immutable_dict({"a": immutable_list([1]), "b": 2})

    loaded_values = pickle.loads(pickle.dumps(values))
    loaded_mapping = pickle.loads(pickle.dumps(mapping))

    assert isinstance(loaded_values, immutable_list)
    assert loaded_values == [1, [2, 3]]
    assert isinstance(loaded_mapping, immutable_dict)
    assert loaded_mapping["a"] == immutable_list([1])


def test_containers_flatten_and_rebuild_through_the_tree_spec():
    values = immutable_list([1, immutable_list([2, 3])])
    leaves, spec = tree_flatten(values)
    assert leaves == [1, 2, 3]
    assert spec.type is immutable_list
    rebuilt = tree_unflatten(leaves, spec)
    assert isinstance(rebuilt, immutable_list)
    assert rebuilt == [1, immutable_list([2, 3])]

    mapping = immutable_dict({"a": 1, "b": immutable_dict({"c": 2})})
    leaves, spec = tree_flatten(mapping)
    assert leaves == [1, 2]
    assert spec.context == ("a", "b")
    rebuilt = tree_unflatten(leaves, spec)
    assert isinstance(rebuilt, immutable_dict)
    assert dict(rebuilt) == {"a": 1, "b": immutable_dict({"c": 2})}


def test_containers_register_a_flatten_spec_reader():
    assert immutable_list in SUPPORTED_NODES
    assert immutable_dict in SUPPORTED_NODES

    values = immutable_list([10, 20])
    _, spec = tree_flatten(values)
    assert tree_flatten_spec(immutable_list([10, 20]), spec) == [10, 20]

    mapping = immutable_dict({"a": 1, "b": 2})
    _, spec = tree_flatten(mapping)
    # The spec reads by key, so a dict built in another order still flattens
    # to the leaves the spec was captured with.
    assert tree_flatten_spec(immutable_dict({"b": 2, "a": 1}), spec) == [1, 2]
    assert SUPPORTED_NODES_EXACT_MATCH[immutable_dict](
        immutable_dict({"b": 2, "a": 1}), spec
    ) is False


def test_graph_arguments_keep_their_container_type():
    graph = Graph()
    x = graph.placeholder("x")
    packed = graph.call_function(operator.neg, (immutable_list([x, x]),))
    assert isinstance(packed.args[0], immutable_list)
    packed.update_kwarg("extra", immutable_dict({"k": 1}))
    assert isinstance(packed.kwargs["extra"], immutable_dict)


def test_codegen_names_the_container_constructor():
    graph = Graph()
    graph.placeholder("x")
    combined = graph.call_function(
        operator.add,
        (immutable_list([1, 2]), immutable_list([3, 4])),
    )
    graph.output(combined)

    code = graph.python_code(root_module="self").src
    assert "immutable_list([1, 2])" in code
    assert "immutable_list([3, 4])" in code

    module = GraphModule(None, graph)
    assert module(tp.tensor([0.0])) == [1, 2, 3, 4]


def test_node_copy_and_deepcopy_keep_container_types():
    graph = Graph()
    x = graph.placeholder("x")
    packed = graph.call_function(operator.neg, (immutable_list([x, x]),))
    graph.output(packed)

    target = Graph()
    copied = target.node_copy(packed, lambda value: value)
    assert isinstance(copied.args[0], immutable_list)

    copied_graph = copy.deepcopy(graph)
    copied_node = copied_graph.nodes[1]
    assert isinstance(copied_node.args[0], immutable_list)
    assert copied_node.args[0] == immutable_list([copied_graph.nodes[0]] * 2)
