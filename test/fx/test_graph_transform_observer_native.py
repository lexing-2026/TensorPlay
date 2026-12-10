"""Observing a transformation by the nodes it adds and removes.

Two cases are covered: a subgraph replacement driven from the outside, and the
same observation applied through the helper wrappers.  The observer only records
what a clean exit leaves behind, so a failing transformation reports nothing.
"""

import pytest

import tensorplay as tp
from tensorplay.graph import subgraph_rewriter, symbolic_trace
from tensorplay.graph.passes.graph_transform_observer import GraphTransformObserver


class _NegateThenAdd(tp.nn.Module):
    def forward(self, x):
        value = tp.neg(x)
        return tp.add(value, value)


def _negate(x):
    return tp.neg(x)


def _relu(x):
    return tp.relu(x)


def _cos(x):
    return tp.cos(x)


def test_replacement_is_visible_as_created_and_erased_nodes():
    traced = symbolic_trace(_NegateThenAdd())
    with GraphTransformObserver(traced, "replace_neg_with_relu") as observer:
        subgraph_rewriter.replace_pattern(traced, _negate, _relu)
    assert "relu" in observer.created_nodes
    assert "neg" in observer.erased_nodes

    # The observer removes its own hooks, so no bookkeeping is left behind.
    assert traced._create_node_hooks == []
    assert traced._erase_node_hooks == []
    assert traced._replace_hooks == []


def test_pass_count_advances_per_observation():
    traced = symbolic_trace(_NegateThenAdd())
    before = GraphTransformObserver.get_current_pass_count()
    with GraphTransformObserver(traced, "first"):
        pass
    with GraphTransformObserver(traced, "second"):
        pass
    assert GraphTransformObserver.get_current_pass_count() == before + 2


def test_a_failing_transformation_reports_nothing():
    traced = symbolic_trace(_NegateThenAdd())

    class Boom(RuntimeError):
        pass

    with pytest.raises(Boom):
        with GraphTransformObserver(traced, "explodes") as observer:
            traced.graph.call_function(tp.exp, (traced.graph.nodes[0],))
            raise Boom("stop")

    assert observer.created_nodes == set()
    assert observer.erased_nodes == set()


def test_module_pass_wrapper_returns_the_pass_result():
    traced = symbolic_trace(_NegateThenAdd())
    observer = GraphTransformObserver(traced, "wrapped")

    def rename_output(graph_module):
        graph_module.graph.nodes[-1].name = "renamed_output"
        return "result"

    assert observer.apply_gm_pass(rename_output) == "result"
    assert traced.graph.nodes[-1].name == "renamed_output"
    assert observer.created_nodes == {"renamed_output"}
    assert observer.erased_nodes == {"output"}


def test_graph_pass_wrapper_hands_over_the_graph():
    traced = symbolic_trace(_NegateThenAdd())
    observer = GraphTransformObserver(traced, "wrapped")

    def add_node(graph):
        graph.call_function(tp.exp, (graph.nodes[0],))
        return len(list(graph.nodes))

    count = observer.apply_graph_pass(add_node)
    assert count == len(list(traced.graph.nodes))
    # The wrapper counts the node it added.
    assert any(name.startswith("exp") for name in observer.created_nodes)


def test_successive_replacements_chain_through_the_observer():
    traced = symbolic_trace(_NegateThenAdd())
    with GraphTransformObserver(traced, "neg_to_relu"):
        subgraph_rewriter.replace_pattern(traced, _negate, _relu)
    with GraphTransformObserver(traced, "relu_to_cos") as second:
        subgraph_rewriter.replace_pattern(traced, _relu, _cos)
    assert any(name.startswith("cos") for name in second.created_nodes)
    assert any(name.startswith("relu") for name in second.erased_nodes)
