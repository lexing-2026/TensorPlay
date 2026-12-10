"""Reusable pass helpers: graph comparison and lifting, subgraph matching,
source grouping, and the device-graph capability filter.

The matcher decides whether a rewrite fires at all, and the cudagraph filter
decides which nodes may be captured, so both are checked against traced graphs.
"""

import copy
import inspect
import operator

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphModule, symbolic_trace
from tensorplay.graph.passes.backends.cudagraphs import (
    CudaGraphsSupport,
    partition_cudagraphs,
)
from tensorplay.graph.passes.utils.common import (
    HolderModule,
    compare_graphs,
    lift_subgraph_as_module,
)
from tensorplay.graph.passes.utils.matcher_utils import SubgraphMatcher
from tensorplay.graph.passes.utils.matcher_with_name_node_map_utils import (
    SubgraphMatcherWithNameNodeMap,
)
from tensorplay.graph.passes.utils.source_matcher_utils import (
    check_subgraphs_connected,
    get_source_partitions,
)

_SIGNATURE = inspect.Signature(
    [inspect.Parameter("x", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
)


class _Root(tp.nn.Module):
    def __init__(self, weight=None):
        super().__init__()
        if weight is not None:
            self.w = weight


class _Source:
    """Stand-in for a leaf module type recorded in node metadata."""

    pass


def _attribute_graph(attr):
    graph = Graph()
    x = graph.placeholder("x")
    w = graph.get_attr(attr)
    graph.output(graph.call_function(operator.add, (x, w)))
    return graph


# --- common helpers -----------------------------------------------------------------------


def test_holder_module_exposes_the_given_attributes():
    holder = HolderModule({"w": 1, "b": 2})
    assert (holder.w, holder.b) == (1, 2)
    assert not hasattr(holder, "missing")
    assert not hasattr(HolderModule(), "anything")


def test_compare_graphs_matches_structure_not_names():
    graph = _attribute_graph("w")
    assert compare_graphs(graph, copy.deepcopy(graph)) is True
    assert compare_graphs(graph, _attribute_graph("other")) is False
    assert compare_graphs(graph, symbolic_trace(lambda x: x.exp()).graph) is False


def test_lift_subgraph_as_module_carries_attributes_over():
    module = GraphModule(_Root(weight=tp.tensor([3.0])), _attribute_graph("w"), _SIGNATURE)
    assert module(tp.tensor([1.0])).item() == 4.0
    lifted, mapping = lift_subgraph_as_module(module, copy.deepcopy(module.graph), "comp")
    assert mapping == {"w": "comp.w"}
    assert lifted(tp.tensor([1.0])).item() == 4.0


def test_lifting_reports_missing_attributes():
    # The module binding rejects the reference before lifting is attempted.
    with pytest.raises(RuntimeError, match="missing attribute 'nope'"):
        GraphModule(_Root(), _attribute_graph("nope"), _SIGNATURE)


def test_lift_subgraph_as_module_without_a_root_keeps_no_mapping():
    module = GraphModule(None, _attribute_graph("nope"), _SIGNATURE)
    _, mapping = lift_subgraph_as_module(module, copy.deepcopy(module.graph))
    assert mapping == {}


# --- subgraph matching ----------------------------------------------------------------------


def _plain_pattern():
    graph = Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    graph.output(graph.call_function(operator.mul, (x, y)))
    return graph


def test_matcher_maps_a_connected_subgraph():
    pattern = symbolic_trace(lambda x: x.exp()).graph
    target = symbolic_trace(lambda x: x.exp().mul(2.0))
    matches = SubgraphMatcher(pattern).match(target.graph)
    assert len(matches) == 1
    (match,) = matches
    assert {source.name: target.name for source, target in match.nodes_map.items()} == {
        "x": "x",
        "exp": "exp",
    }
    assert [node.name for node in match.anchors] == ["exp"]


def test_matcher_reports_no_match_for_a_different_op():
    pattern = symbolic_trace(lambda x: x.exp()).graph
    target = symbolic_trace(lambda x: x.sin()).graph
    assert SubgraphMatcher(pattern).match(target) == []


def test_matcher_compares_literals_unless_told_to_ignore_them():
    pattern = symbolic_trace(lambda x: x + 2.0).graph
    target = symbolic_trace(lambda x: x + 3.0).graph
    assert SubgraphMatcher(pattern).match(target) == []
    assert len(SubgraphMatcher(pattern, ignore_literals=True).match(target)) == 1


def test_match_placeholder_requires_real_placeholders():
    pattern = _plain_pattern()
    target = Graph()
    a = target.placeholder("a")
    neg = target.call_function(operator.neg, (a,))
    target.output(target.call_function(operator.mul, (neg, a)))
    assert len(SubgraphMatcher(pattern).match(target)) == 1
    assert SubgraphMatcher(pattern, match_placeholder=True).match(target) == []


def test_matcher_rejects_empty_and_dead_patterns():
    with pytest.raises(ValueError, match="empty pattern"):
        SubgraphMatcher(Graph())

    graph = Graph()
    x = graph.placeholder("x")
    graph.call_function(operator.neg, (x,))
    graph.output(x)
    with pytest.raises(AssertionError, match="dead code"):
        SubgraphMatcher(graph)


def test_matcher_keeps_disjoint_occurrences_of_the_same_pattern():
    pattern = symbolic_trace(lambda x: x.mul(2.0)).graph
    target = symbolic_trace(lambda x: x.mul(2.0).mul(2.0))
    matches = SubgraphMatcher(pattern).match(target.graph)
    assert len(matches) == 2
    assert all(match.nodes_map for match in matches)


def test_name_node_map_exposes_pattern_names():
    pattern = symbolic_trace(lambda x: x.exp()).graph
    target = symbolic_trace(lambda x: x.exp().mul(2.0))
    matcher = SubgraphMatcherWithNameNodeMap(pattern)
    matches = matcher.match(target.graph)
    assert {name: node.name for name, node in matches[0].name_node_map.items()} == {
        "x": "x",
        "exp": "exp",
    }
    assert len(matcher.match(target.graph, node_name_match="exp")) == 1


# --- source grouping -----------------------------------------------------------------------


def _with_sources(graph, sources):
    for node, source in zip(
        [node for node in graph.nodes if node.op == "call_method"], sources
    ):
        node.meta["source_fn_stack"] = source
    return graph


def test_source_partitions_group_nodes_by_module_and_scope():
    graph = symbolic_trace(lambda x: x.exp().sin()).graph
    _with_sources(graph, [[("scope", _Source)], [("scope", _Source)]])
    partitions = get_source_partitions(graph, [_Source])
    (partition,) = partitions[_Source]
    assert [node.name for node in partition.nodes] == ["exp", "sin"]
    assert [node.name for node in partition.input_nodes] == ["x"]
    assert [node.name for node in partition.output_nodes] == ["sin"]
    assert partition.params == []


def test_source_partitions_respect_scopes_and_filters():
    graph = symbolic_trace(lambda x: x.exp().sin()).graph
    _with_sources(graph, [[("first", _Source)], [("second", _Source)]])
    partitions = get_source_partitions(graph, [_Source])
    assert [[node.name for node in part.nodes] for part in partitions[_Source]] == [
        ["exp"],
        ["sin"],
    ]
    filtered = get_source_partitions(graph, [_Source], filter_fn=lambda n: n.name == "exp")
    assert [[node.name for node in part.nodes] for part in filtered[_Source]] == [["exp"]]
    # A source nobody asked for yields nothing.
    assert get_source_partitions(graph, []) == {}


def test_source_partition_connection_is_directional():
    graph = symbolic_trace(lambda x: x.exp().sin()).graph
    _with_sources(graph, [[("first", _Source)], [("second", _Source)]])
    first, second = get_source_partitions(graph, [_Source])[_Source]
    assert check_subgraphs_connected(first, second) is True
    assert check_subgraphs_connected(second, first) is False


# --- device-graph capability ---------------------------------------------------------------


def test_cuda_graph_support_needs_device_values():
    support = CudaGraphsSupport()
    module = symbolic_trace(lambda x: x.exp())
    exp = module.graph.nodes[1]
    exp.meta["val"] = tp.ones(2, device="cpu")
    assert support.is_node_supported({}, exp) is False
    assert support.is_node_supported({}, module.graph.nodes[0]) is False

    getitem = module.graph.call_function(operator.getitem, (exp, 0))
    assert support.is_node_supported({}, getitem) is True


def test_partition_cudagraphs_leaves_cpu_regions_alone():
    module = symbolic_trace(lambda x: x.exp().mul(2.0))
    fused = partition_cudagraphs(module, [tp.ones(2)])
    assert fused is module
    assert [node.name for node in module.graph.nodes] == ["x", "exp", "mul", "output"]
    assert module(tp.ones(2)).sum().item() == pytest.approx(10.873126983642578)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="no accelerator available")
def test_partition_cudagraphs_fuses_device_regions():
    module = symbolic_trace(lambda x: x.exp().mul(2.0))
    fused = partition_cudagraphs(module, [tp.ones(2).to("cuda")])
    assert [node.name for node in fused.graph.nodes] == ["x", "fused_0", "output"]
    assert fused(tp.ones(2).to("cuda")).sum().item() == pytest.approx(10.873126983642578)
