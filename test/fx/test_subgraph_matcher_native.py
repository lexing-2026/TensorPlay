"""Structural subgraph matching over use-def graphs.

A match pairs every node of a pattern with a node whose operation and inputs
agree with it, allows placeholders to stand for arbitrary producers, and keeps
each sink of a multi-output pattern consistent with the same mapping.  The
tests below check the search itself, the patterns it rejects, and the knobs
that relax argument comparison or change which matches are reported.
"""

import copy
import operator

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, symbolic_trace
from tensorplay.graph.passes.utils import (
    InternalMatch,
    SubgraphMatcher,
    SubgraphMatcherWithNameNodeMap,
)


def _pattern(fn):
    return symbolic_trace(fn).graph


def _trace(fn):
    return symbolic_trace(fn).graph


def _pairs(match):
    return {(source.name, target.name) for source, target in match.nodes_map.items()}


def _target_of(match, pattern_name):
    source = next(
        node for node in match.nodes_map if node.name == pattern_name
    )
    return match.nodes_map[source]


# ---------------------------------------------------------------------------
# a single sink
# ---------------------------------------------------------------------------


def test_one_matching_sink_produces_one_match():
    pattern = _pattern(lambda x: x + 1)
    graph = _trace(lambda x: x + 1)

    matches = SubgraphMatcher(pattern).match(graph)

    assert len(matches) == 1
    assert _pairs(matches[0]) == {("x", "x"), ("add", "add")}


def test_a_match_reports_its_placeholders_and_returned_nodes():
    pattern = _pattern(lambda x: x + 1)
    graph = _trace(lambda x: x + 1)

    match = SubgraphMatcher(pattern).match(graph)[0]

    assert [node.name for node in match.placeholder_nodes] == ["x"]
    assert [node.name for node in match.returning_nodes] == ["add"]
    assert isinstance(match, InternalMatch)


def test_a_pattern_that_matches_no_operation_reports_nothing():
    pattern = _pattern(lambda x: x * 3)
    graph = _trace(lambda x: x + 1)

    assert SubgraphMatcher(pattern).match(graph) == []


def test_a_repeated_pattern_operand_must_map_to_one_node():
    pattern = _pattern(lambda x: x + x)
    graph = _trace(lambda x, y: x + y)

    assert SubgraphMatcher(pattern).match(graph) == []


def test_a_pattern_finds_nested_matches_inside_a_larger_graph():
    pattern = _pattern(lambda x: x + 1)

    def larger(x):
        scaled = x * 7
        shifted = scaled + 1
        return shifted * 2

    matches = SubgraphMatcher(pattern).match(_trace(larger))

    assert len(matches) == 1
    assert _target_of(matches[0], "x").target is operator.mul


def test_each_independent_occurrence_is_reported():
    pattern = _pattern(lambda x: x + 1)

    def twice(x):
        first = x + 1
        second = x + 1
        return first + second

    assert len(SubgraphMatcher(pattern).match(_trace(twice))) == 2


def test_overlapping_matches_share_a_node_and_are_dropped_by_default():
    def pattern(x):
        first = x + 1
        return first + 1

    def graph(x):
        first = x + 1
        second = first + 1
        return second + 1

    matches = SubgraphMatcher(_pattern(pattern)).match(_trace(graph))

    assert len(matches) == 1


def test_overlapping_matches_can_be_kept_on_request():
    def pattern(x):
        first = x + 1
        return first + 1

    def graph(x):
        first = x + 1
        second = first + 1
        return second + 1

    matches = SubgraphMatcher(
        _pattern(pattern), remove_overlapping_matches=False
    ).match(_trace(graph))

    assert len(matches) == 2


# ---------------------------------------------------------------------------
# literal arguments
# ---------------------------------------------------------------------------


def test_literal_arguments_are_compared_by_value():
    pattern = _pattern(lambda x: x + 2)
    graph = _trace(lambda x: x + 1)

    assert SubgraphMatcher(pattern).match(graph) == []


def test_ignore_literals_turns_them_into_wildcards():
    pattern = _pattern(lambda x: x + 2)
    graph = _trace(lambda x: x + 1)

    matches = SubgraphMatcher(pattern, ignore_literals=True).match(graph)

    assert len(matches) == 1


def test_constant_containers_are_compared_elementwise():
    def pattern(x):
        return tp.reshape(x, [2, 2])

    def same(x):
        return tp.reshape(x, [2, 2])

    def other(x):
        return tp.reshape(x, [4])

    assert len(SubgraphMatcher(_pattern(pattern)).match(_trace(same))) == 1
    assert SubgraphMatcher(_pattern(pattern)).match(_trace(other)) == []


# ---------------------------------------------------------------------------
# placeholders and outputs
# ---------------------------------------------------------------------------


def test_a_placeholder_stands_for_any_producer_by_default():
    pattern = _pattern(lambda x: x + 1)

    def graph(x):
        doubled = x * 2
        return doubled + 1

    matches = SubgraphMatcher(pattern).match(_trace(graph))

    assert len(matches) == 1
    assert _target_of(matches[0], "x").target is operator.mul


def test_match_placeholder_rejects_non_placeholder_sources():
    pattern = _pattern(lambda x: x + 1)

    def graph(x):
        doubled = x * 2
        return doubled + 1

    assert (
        SubgraphMatcher(pattern, match_placeholder=True).match(_trace(graph)) == []
    )


def test_match_output_requires_the_whole_graph_to_end_the_same_way():
    pattern = _pattern(lambda x: x + 1)

    assert len(
        SubgraphMatcher(pattern, match_output=True).match(_trace(lambda x: x + 1))
    ) == 1
    assert (
        SubgraphMatcher(pattern, match_output=True).match(_trace(lambda x: x * 5))
        == []
    )


# ---------------------------------------------------------------------------
# multiple sinks
# ---------------------------------------------------------------------------


def test_a_pattern_with_several_outputs_is_matched():
    def pattern(x):
        first = x + 1
        second = first * 2
        return first, second

    def graph(x):
        first = x + 1
        second = first * 2
        return first, second

    matches = SubgraphMatcher(_pattern(pattern)).match(_trace(graph))

    assert len(matches) == 1
    assert {node.name for node in matches[0].returning_nodes} == {"add", "mul"}


# ---------------------------------------------------------------------------
# rejected patterns and helper types
# ---------------------------------------------------------------------------


def test_an_empty_pattern_is_rejected():
    with pytest.raises(ValueError, match="empty pattern"):
        SubgraphMatcher(Graph())


def test_a_pattern_with_dead_code_is_rejected():
    graph = Graph()
    x = graph.placeholder("x")
    graph.call_function(operator.neg, (x,))
    graph.output(graph.call_function(operator.add, (x, 1)))

    with pytest.raises(AssertionError, match="dead code"):
        SubgraphMatcher(graph)


def test_dead_code_may_survive_only_when_it_has_an_effect():
    graph = Graph()
    x = graph.placeholder("x")
    effect = graph.call_function(operator.neg, (x,))
    effect.meta["side_effect"] = True
    graph.output(graph.call_function(operator.add, (x, 1)))

    assert effect.is_impure() is True
    # The effectful node is not dead, so the pattern is accepted even though
    # nothing reads its result.
    SubgraphMatcher(graph)


def test_a_copy_of_a_match_owns_its_mappings():
    pattern = _pattern(lambda x: x + 1)
    match = SubgraphMatcher(pattern).match(_trace(lambda x: x + 1))[0]

    duplicate = copy.copy(match)
    duplicate.nodes_map.clear()
    duplicate.name_node_map["extra"] = None

    assert match.nodes_map
    assert match.name_node_map == {}


def test_the_name_node_map_variant_exposes_pattern_names():
    def pattern(x):
        shifted = x + 1
        return shifted * 2

    def graph(x):
        shifted = x + 1
        return shifted * 2

    matches = SubgraphMatcherWithNameNodeMap(_pattern(pattern)).match(_trace(graph))

    assert len(matches) == 1
    assert set(matches[0].name_node_map) == {"x", "add", "mul"}
    assert matches[0].name_node_map["mul"].name == "mul"
