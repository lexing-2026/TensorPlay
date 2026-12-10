"""Observing a transformation by the nodes it adds and removes.

Two cases are covered: a subgraph replacement driven from the outside, and the
same observation applied through the helper wrappers.  The observer only records
what a clean exit leaves behind, so a failing transformation reports nothing.
"""

import copy
import os
import tempfile

import pytest

import tensorplay as tp
from tensorplay.graph import subgraph_rewriter, symbolic_trace
from tensorplay.graph.passes.graph_transform_observer import GraphTransformObserver
from tensorplay.graph.traceback import NodeSourceAction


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


def test_graph_round_trip_is_written_next_to_the_pass():
    traced = symbolic_trace(_NegateThenAdd())
    log_url = tempfile.mkdtemp()

    with GraphTransformObserver(traced, "replace_neg_with_relu", log_url=log_url) as observer:
        subgraph_rewriter.replace_pattern(traced, _negate, _relu)
        assert "relu" in observer.created_nodes
        assert "neg" in observer.erased_nodes

    current = GraphTransformObserver.get_current_pass_count()
    assert os.path.isfile(
        os.path.join(log_url, f"pass_{current}_replace_neg_with_relu_input_graph.dot")
    )
    assert os.path.isfile(
        os.path.join(log_url, f"pass_{current}_replace_neg_with_relu_output_graph.dot")
    )


def test_observer_hooks_are_released_after_the_pass():
    traced = symbolic_trace(_NegateThenAdd())

    with GraphTransformObserver(traced, "replace_neg_with_relu") as observer:
        subgraph_rewriter.replace_pattern(traced, _negate, _relu)
        assert "relu" in observer.created_nodes
        assert "neg" in observer.erased_nodes

    assert traced._replace_hooks == []
    assert traced._create_node_hooks == []
    assert traced._erase_node_hooks == []
    assert traced._deepcopy_hooks == []


def test_replacement_is_recorded_as_the_origin_of_the_new_node():
    traced = symbolic_trace(_NegateThenAdd())

    with GraphTransformObserver(traced, "replace_neg_with_relu"):
        subgraph_rewriter.replace_pattern(traced, _negate, _relu)

    relu = next(node for node in traced.graph.nodes if node.name == "relu")
    origin = relu.meta["from_node"]
    assert len(origin) == 1
    assert origin[0].name == "neg"
    assert origin[0].target == str(tp.neg)
    assert origin[0].pass_name == "replace_neg_with_relu"
    assert origin[0].graph_id == id(traced.graph)
    assert origin[0].action == [NodeSourceAction.REPLACE, NodeSourceAction.CREATE]


def test_successive_replacements_form_a_chain():
    traced = symbolic_trace(_NegateThenAdd())

    with GraphTransformObserver(traced, "replace_neg_with_relu"):
        subgraph_rewriter.replace_pattern(traced, _negate, _relu)
    with GraphTransformObserver(traced, "replace_relu_with_cos"):
        subgraph_rewriter.replace_pattern(traced, _relu, _cos)

    cos = next(node for node in traced.graph.nodes if node.name == "cos")
    origin = cos.meta["from_node"]
    assert len(origin) == 1
    assert origin[0].name == "relu"
    assert origin[0].target == str(tp.relu)
    assert origin[0].pass_name == "replace_relu_with_cos"
    assert origin[0].action == [NodeSourceAction.REPLACE, NodeSourceAction.CREATE]

    earlier = origin[0].from_node
    assert len(earlier) == 1
    assert earlier[0].name == "neg"
    assert earlier[0].target == str(tp.neg)
    assert earlier[0].pass_name == "replace_neg_with_relu"


def test_a_copy_taken_while_observing_starts_without_hooks():
    traced = symbolic_trace(_NegateThenAdd())

    with GraphTransformObserver(traced, "copy"):
        copied = copy.deepcopy(traced)

    assert [node.name for node in copied.graph.nodes] == [
        node.name for node in traced.graph.nodes
    ]
    assert copied._replace_hooks == []
    assert copied._create_node_hooks == []
    assert copied._erase_node_hooks == []
    assert copied._deepcopy_hooks == []


def test_replacing_every_use_records_the_origin_once():
    class M(tp.nn.Module):
        def forward(self, x):
            shared = tp.add(x, 1)
            return tp.mul(shared, 2), tp.mul(shared, 3)

    traced = symbolic_trace(M())
    add = next(node for node in traced.graph.nodes if node.name == "add")

    with GraphTransformObserver(traced, "rewrite_add"):
        with traced.graph.inserting_before(add):
            replacement = traced.graph.call_function(tp.add, add.args)
        add.replace_all_uses_with(replacement)
        replacement.name = "new_add"

    assert len(replacement.meta["from_node"]) == 1
    assert replacement.meta["from_node"][0].name == "add"
    assert replacement.meta["from_node"][0].pass_name == "rewrite_add"
