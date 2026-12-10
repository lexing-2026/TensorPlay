"""Partitioning a graph by the source each node was decomposed from.

A node records its origin either as a ``(scope, source)`` pair on
``source_fn`` / ``source_fn_stack`` or as a bare source on ``source``.  Nodes
sharing both the source and the scope form one partition; the partition then
exposes the values it receives from outside, the results other nodes read, and
the parameter reads it owns.  These tests build graphs directly so each
metadata layout can be exercised on its own.
"""

import operator

import tensorplay as tp
from tensorplay.graph import Graph
from tensorplay.graph.passes.utils import (
    SourcePartition,
    check_subgraphs_connected,
    get_source_partitions,
)


class _Linear(tp.nn.Module):
    pass


class _ReLU(tp.nn.Module):
    pass


def _mark(node, source=None, stack=None, scope=None):
    if stack is not None:
        node.meta["source_fn_stack"] = stack
    if source is not None:
        node.meta["source"] = source
    if scope is not None:
        node.meta["source_scope"] = scope
    return node


def _single(graph, source):
    return get_source_partitions(graph, [source])[source][0]


def _names(nodes):
    return [node.name for node in nodes]


# ---------------------------------------------------------------------------
# grouping
# ---------------------------------------------------------------------------


def test_nodes_are_grouped_by_the_module_type_they_came_from():
    graph = Graph()
    x = graph.placeholder("x")
    first = _mark(
        graph.call_function(operator.add, (x, 1)),
        stack=[("linear1", _Linear)],
    )
    second = _mark(
        graph.call_function(operator.add, (first, 1)),
        stack=[("linear1", _Linear)],
    )
    graph.output(second)

    partitions = get_source_partitions(graph, [_Linear])

    assert list(partitions) == [_Linear]
    assert len(partitions[_Linear]) == 1
    assert _names(partitions[_Linear][0].nodes) == ["add", "add_0"]


def test_a_bare_source_metadata_entry_is_understood():
    graph = Graph()
    x = graph.placeholder("x")
    node = _mark(graph.call_function(operator.neg, (x,)), source=_ReLU)
    graph.output(node)

    assert len(get_source_partitions(graph, [_ReLU])[_ReLU]) == 1


def test_a_scope_metadata_entry_separates_repeated_modules():
    graph = Graph()
    x = graph.placeholder("x")
    first = _mark(
        graph.call_function(operator.neg, (x,)),
        source=_Linear,
        scope="block_a",
    )
    second = _mark(
        graph.call_function(operator.neg, (x,)),
        source=_Linear,
        scope="block_b",
    )
    graph.output((first, second))

    partitions = get_source_partitions(graph, [_Linear])[_Linear]

    assert len(partitions) == 2
    assert {partition.nodes[0].meta["source_scope"] for partition in partitions} == {
        "block_a",
        "block_b",
    }


def test_a_source_stack_scope_separates_repeated_modules():
    graph = Graph()
    x = graph.placeholder("x")
    first = _mark(
        graph.call_function(operator.neg, (x,)),
        stack=[("block_a.linear", _Linear)],
    )
    second = _mark(
        graph.call_function(operator.neg, (x,)),
        stack=[("block_b.linear", _Linear)],
    )
    graph.output((first, second))

    assert len(get_source_partitions(graph, [_Linear])[_Linear]) == 2


def test_the_innermost_source_on_the_stack_wins():
    graph = Graph()
    x = graph.placeholder("x")
    node = _mark(
        graph.call_function(operator.neg, (x,)),
        stack=[("outer", _ReLU), ("inner", _Linear)],
        source=_ReLU,
    )
    graph.output(node)

    partitions = get_source_partitions(graph, [_Linear, _ReLU])

    assert list(partitions) == [_Linear]
    assert partitions[_Linear][0].source is _Linear


def test_a_source_pair_supplies_the_type_and_the_scope():
    graph = Graph()
    x = graph.placeholder("x")
    first = _mark(
        graph.call_function(operator.neg, (x,)),
        stack=[("shared", _Linear)],
    )
    second = _mark(
        graph.call_function(operator.neg, (x,)),
        stack=[("shared", _Linear)],
    )
    graph.output((first, second))

    partition = _single(graph, _Linear)

    assert _names(partition.nodes) == ["neg", "neg_0"]


def test_unrelated_sources_and_missing_metadata_are_ignored():
    graph = Graph()
    x = graph.placeholder("x")
    plain = graph.call_function(operator.neg, (x,))
    known = _mark(graph.call_function(operator.add, (plain, 1)), source=_Linear)
    graph.output(known)

    assert get_source_partitions(graph, [_ReLU]) == {}
    assert get_source_partitions(graph, []) == {}


def test_several_wanted_sources_each_get_their_partitions():
    graph = Graph()
    x = graph.placeholder("x")
    linear = _mark(graph.call_function(operator.neg, (x,)), source=_Linear)
    relu = _mark(graph.call_function(operator.abs, (linear,)), source=_ReLU)
    graph.output(relu)

    partitions = get_source_partitions(graph, [_Linear, _ReLU])

    assert set(partitions) == {_Linear, _ReLU}
    assert len(partitions[_Linear]) == 1
    assert len(partitions[_ReLU]) == 1


# ---------------------------------------------------------------------------
# filtering
# ---------------------------------------------------------------------------


def test_filter_fn_rejects_a_partition_containing_a_filtered_node():
    graph = Graph()
    x = graph.placeholder("x")
    neg = _mark(graph.call_function(operator.neg, (x,)), source=_Linear)
    abs_ = _mark(graph.call_function(operator.abs, (neg,)), source=_Linear)
    graph.output(abs_)

    # A partition has to be runnable as a unit, so one rejected node discards
    # the partition instead of leaving a hole in it.
    assert (
        get_source_partitions(
            graph, [_Linear], filter_fn=lambda node: node.target is not operator.abs
        )
        == {}
    )


def test_filter_fn_can_empty_out_a_source():
    graph = Graph()
    x = graph.placeholder("x")
    node = _mark(graph.call_function(operator.neg, (x,)), source=_Linear)
    graph.output(node)

    assert get_source_partitions(graph, [_Linear], filter_fn=lambda node: False) == {}


# ---------------------------------------------------------------------------
# partition boundaries
# ---------------------------------------------------------------------------


def test_inputs_are_the_values_the_partition_reads_from_outside():
    graph = Graph()
    x = graph.placeholder("x")
    outside = graph.call_function(operator.mul, (x, 3))
    inside = _mark(graph.call_function(operator.add, (outside, 1)), source=_Linear)
    graph.output(inside)

    partition = _single(graph, _Linear)

    assert _names(partition.input_nodes) == ["mul"]
    assert _names(partition.nodes) == ["add"]


def test_parameter_reads_are_not_boundary_inputs():
    graph = Graph()
    x = graph.placeholder("x")
    weight = _mark(graph.get_attr("weight"), source=_Linear)
    inside = _mark(
        graph.call_function(operator.add, (x, weight)), source=_Linear
    )
    graph.output(inside)

    partition = _single(graph, _Linear)

    assert _names(partition.input_nodes) == ["x"]
    assert _names(partition.params) == ["weight"]


def test_parameter_reads_are_not_reported_as_outputs():
    graph = Graph()
    x = graph.placeholder("x")
    weight = _mark(graph.get_attr("weight"), source=_Linear)
    inside = _mark(
        graph.call_function(operator.add, (x, weight)), source=_Linear
    )
    graph.output(inside)

    partition = _single(graph, _Linear)

    assert _names(partition.output_nodes) == ["add"]


def test_results_read_by_any_outside_node_are_outputs():
    graph = Graph()
    x = graph.placeholder("x")
    first = _mark(graph.call_function(operator.neg, (x,)), source=_Linear)
    second = _mark(graph.call_function(operator.abs, (first,)), source=_Linear)
    outside = graph.call_function(operator.mul, (second, 2))
    graph.output((first, outside))

    partition = _single(graph, _Linear)

    assert {node.target for node in partition.output_nodes} == {
        operator.neg,
        operator.abs,
    }


def test_keyword_arguments_are_boundary_inputs_too():
    def combine(value, shift=None):
        return value + shift

    graph = Graph()
    x = graph.placeholder("x")
    shift = graph.call_function(operator.neg, (x,))
    inside = _mark(
        graph.call_function(combine, (x,), {"shift": shift}), source=_Linear
    )
    graph.output(inside)

    partition = _single(graph, _Linear)

    assert {node.target for node in partition.input_nodes} == {operator.neg, "x"}


# ---------------------------------------------------------------------------
# connectivity
# ---------------------------------------------------------------------------


def _linear_then_relu():
    graph = Graph()
    x = graph.placeholder("x")
    linear = _mark(graph.call_function(operator.neg, (x,)), source=_Linear)
    relu = _mark(graph.call_function(operator.abs, (linear,)), source=_ReLU)
    graph.output(relu)
    return get_source_partitions(graph, [_Linear, _ReLU])


def test_connectivity_follows_the_direction_of_the_edge():
    partitions = _linear_then_relu()

    assert check_subgraphs_connected(
        partitions[_Linear][0], partitions[_ReLU][0]
    )
    assert not check_subgraphs_connected(
        partitions[_ReLU][0], partitions[_Linear][0]
    )


def test_separate_branches_are_not_connected():
    graph = Graph()
    x = graph.placeholder("x")
    left = _mark(graph.call_function(operator.neg, (x,)), source=_Linear)
    right = _mark(graph.call_function(operator.abs, (x,)), source=_ReLU)
    graph.output((left, right))

    partitions = get_source_partitions(graph, [_Linear, _ReLU])

    assert not check_subgraphs_connected(
        partitions[_Linear][0], partitions[_ReLU][0]
    )
    assert not check_subgraphs_connected(
        partitions[_ReLU][0], partitions[_Linear][0]
    )


def test_an_empty_partition_is_never_connected():
    empty = SourcePartition([], _Linear)

    assert not check_subgraphs_connected(empty, empty)
