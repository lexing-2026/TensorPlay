"""Use-def subgraph matching.

A pattern is a graph; the matcher looks for positions where its operations, its
literal arguments and its attribute reads line up with the target graph.
"""

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.passes.utils.matcher_utils import SubgraphMatcher
from tensorplay.graph.passes.utils.matcher_with_name_node_map_utils import (
    SubgraphMatcherWithNameNodeMap,
)


class _LargeWithAttributes(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self._weight = tp.nn.Parameter(tp.ones(3, 3))
        self._bias = tp.nn.Parameter(tp.ones(3, 3))

    def forward(self, x):
        return tp.addmm(self._bias, x, self._weight)


class _PatternWithAttributes(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self._weight_1 = tp.nn.Parameter(tp.ones(5, 5))
        self._bias_1 = tp.nn.Parameter(tp.ones(5, 5))

    def forward(self, x):
        return tp.addmm(self._bias_1, x, self._weight_1)


def test_attribute_reads_match_by_kind_not_by_name():
    """Parameters are opaque: any tensor-valued attribute can stand in."""

    large_graph = symbolic_trace(_LargeWithAttributes()).graph
    pattern_graph = symbolic_trace(_PatternWithAttributes()).graph

    matches = SubgraphMatcher(pattern_graph).match(large_graph)

    assert len(matches) == 1


def test_attribute_reads_of_different_kinds_do_not_match():
    class TensorAttribute(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = tp.ones(3, 3)

        def forward(self, x):
            return x * self.scale

    class IntAttribute(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = 3

        def forward(self, x):
            return x * self.scale

    pattern_graph = symbolic_trace(TensorAttribute()).graph
    target_graph = symbolic_trace(IntAttribute()).graph

    assert SubgraphMatcher(pattern_graph).match(target_graph) == []


def test_list_arguments_containing_pattern_values_match():
    def original(x, y):
        return tp.reshape(x, [5, y.shape[0]])

    def pattern(x, y, z):
        return tp.reshape(x, [z, y.shape[0]])

    target_graph = symbolic_trace(original).graph
    pattern_graph = symbolic_trace(pattern).graph

    matches = SubgraphMatcher(pattern_graph).match(target_graph)

    assert len(matches) == 1


def test_list_arguments_with_a_different_length_do_not_match():
    def original(x, y):
        return tp.reshape(x, [1, y.shape[0], y.shape[1]])

    def pattern(x, y, b):
        return tp.reshape(x, [b, y.shape[0]])

    target_graph = symbolic_trace(original).graph
    pattern_graph = symbolic_trace(pattern).graph

    assert SubgraphMatcher(pattern_graph).match(target_graph) == []


def test_literals_are_compared_unless_ignored():
    def original(x):
        return x + 1

    def pattern(x):
        return x + 2

    target_graph = symbolic_trace(original).graph
    pattern_graph = symbolic_trace(pattern).graph

    assert SubgraphMatcher(pattern_graph).match(target_graph) == []
    assert len(SubgraphMatcher(pattern_graph, ignore_literals=True).match(target_graph)) == 1


def test_a_graph_matches_itself():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = tp.nn.MaxPool2d(kernel_size=2)

        def forward(self, x):
            return self.pool(x)

    graph = symbolic_trace(M()).graph

    matches = SubgraphMatcher(graph).match(graph)

    assert len(matches) == 1
    assert matches[0].anchors
    assert matches[0].returning_nodes


def test_variadic_arguments_differing_in_a_literal_need_ignore_literals():
    class Pool(tp.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.pool = tp.nn.MaxPool2d(kernel_size=2, **kwargs)

        def forward(self, x):
            return self.pool(x)

    pattern_graph = symbolic_trace(Pool()).graph
    target_graph = symbolic_trace(Pool(stride=1)).graph

    assert SubgraphMatcher(pattern_graph).match(target_graph) == []
    assert (
        len(SubgraphMatcher(pattern_graph, ignore_literals=True).match(target_graph)) == 1
    )


def test_matched_nodes_are_exposed_by_name():
    class M(tp.nn.Module):
        def forward(self, x, weight):
            conv = tp.conv2d(x, weight)
            relu = tp.relu(conv)
            return relu, relu * 2

    pattern_graph = symbolic_trace(M()).graph
    matcher = SubgraphMatcherWithNameNodeMap(pattern_graph)

    matches = matcher.match(pattern_graph)

    assert len(matches) == 1
    names = matches[0].name_node_map
    assert set(names) == {"x", "weight", "conv2d", "relu", "mul"}
    # The map points at nodes of the target graph, so metadata written through
    # it lands on that graph.
    names["relu"].meta["custom_annotation"] = "annotation"
    assert any(
        node.meta.get("custom_annotation") == "annotation"
        for node in pattern_graph.nodes
    )


def test_overlapping_matches_are_dropped_by_default():
    def pattern(x):
        return tp.relu(tp.sigmoid(x))

    target_graph = symbolic_trace(pattern).graph

    overlapping = SubgraphMatcher(
        target_graph, remove_overlapping_matches=False
    ).match(target_graph)
    deduplicated = SubgraphMatcher(target_graph).match(target_graph)

    assert len(deduplicated) == 1
    assert len(overlapping) >= len(deduplicated)


def test_a_pattern_with_dead_code_is_rejected():
    def pattern(x):
        unused = tp.relu(x)
        return tp.sigmoid(x)

    pattern_graph = symbolic_trace(pattern).graph

    with pytest.raises(AssertionError):
        SubgraphMatcher(pattern_graph)
