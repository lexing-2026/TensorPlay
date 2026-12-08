"""Common subexpression elimination over graph modules.

Two calls with the same target and the same arguments can share a result only
when both are pure: a later write must not show through the merged node, and a
call that changes random state must run every time it appears.  The tests below
cover the merge itself, the key used to decide it, and the cases where the pass
must leave the graph alone.
"""

import inspect
import operator

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphModule
from tensorplay.graph.passes.dialect.common.cse_pass import CSEPass, get_CSE_banned_ops


def _gm_from_graph(graph, root=None, params=("x",)):
    signature = inspect.Signature(
        [
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in params
        ]
    )
    return GraphModule(root, graph, signature)


def _scaled(x, scale=1):
    return x * scale


def _select(values, index=0):
    return values[index]


def _nodes_with_target(module, target):
    return [node for node in module.graph.nodes if node.target is target]


def test_identical_pure_calls_are_merged_into_one():
    graph = Graph()
    x = graph.placeholder("x")
    first = graph.call_function(operator.add, (x, 1))
    second = graph.call_function(operator.add, (x, 1))
    total = graph.call_function(operator.add, (first, second))
    graph.output(total)
    module = _gm_from_graph(graph)

    result = CSEPass()(module)

    assert result.modified is True
    assert result.graph_module is not module
    assert len(_nodes_with_target(result.graph_module, operator.add)) == 2


def test_cse_preserves_the_computed_value():
    graph = Graph()
    x = graph.placeholder("x")
    first = graph.call_function(operator.mul, (x, 3))
    second = graph.call_function(operator.mul, (x, 3))
    total = graph.call_function(operator.add, (first, second))
    graph.output(total)
    module = _gm_from_graph(graph)

    result = CSEPass()(module)

    value = tp.tensor([1.0, 2.0])
    assert tp.allclose(result.graph_module(value), module(value))


def test_cse_reports_no_change_when_every_call_is_distinct():
    graph = Graph()
    x = graph.placeholder("x")
    a = graph.call_function(operator.add, (x, 1))
    b = graph.call_function(operator.mul, (x, 2))
    graph.output(graph.call_function(operator.add, (a, b)))
    module = _gm_from_graph(graph)

    result = CSEPass()(module)

    assert result.modified is False
    assert result.graph_module is module


def test_different_literal_arguments_are_not_merged():
    graph = Graph()
    x = graph.placeholder("x")
    a = graph.call_function(operator.add, (x, 1))
    b = graph.call_function(operator.add, (x, 2))
    graph.output(graph.call_function(operator.add, (a, b)))
    module = _gm_from_graph(graph)

    assert CSEPass()(module).modified is False


def test_different_keyword_arguments_are_not_merged():
    graph = Graph()
    x = graph.placeholder("x")
    a = graph.call_function(_scaled, (x,), {"scale": 2})
    b = graph.call_function(_scaled, (x,), {"scale": 3})
    graph.output(graph.call_function(operator.add, (a, b)))
    module = _gm_from_graph(graph)

    assert CSEPass()(module).modified is False


def test_identical_keyword_arguments_are_merged():
    graph = Graph()
    x = graph.placeholder("x")
    a = graph.call_function(_scaled, (x,), {"scale": 2})
    b = graph.call_function(_scaled, (x,), {"scale": 2})
    graph.output(graph.call_function(operator.add, (a, b)))
    module = _gm_from_graph(graph)

    result = CSEPass()(module)

    assert result.modified is True
    assert len(_nodes_with_target(result.graph_module, _scaled)) == 1


def test_nested_literal_arguments_are_compared_by_value():
    graph = Graph()
    x = graph.placeholder("x")
    a = graph.call_function(_select, ([1, 2], 1))
    b = graph.call_function(_select, ([1, 2], 1))
    graph.output(graph.call_function(operator.add, (a, b)))
    module = _gm_from_graph(graph)

    result = CSEPass()(module)

    assert result.modified is True
    assert result.graph_module(tp.tensor([0.0])) == 4


def test_pure_method_calls_are_merged():
    graph = Graph()
    x = graph.placeholder("x")
    a = graph.call_method("view", (x, (2,)))
    b = graph.call_method("view", (x, (2,)))
    graph.output(graph.call_function(operator.add, (a, b)))
    module = _gm_from_graph(graph)

    result = CSEPass()(module)

    assert result.modified is True
    methods = [node for node in result.graph_module.graph.nodes if node.op == "call_method"]
    assert len(methods) == 1


# ---------------------------------------------------------------------------
# calls that must not be merged
# ---------------------------------------------------------------------------


def test_mutating_methods_are_left_untouched():
    graph = Graph()
    x = graph.placeholder("x")
    graph.call_method("add_", (x, 1))
    graph.call_method("add_", (x, 1))
    graph.output(x)
    module = _gm_from_graph(graph)

    result = CSEPass()(module)

    assert result.modified is False
    assert result.graph_module is module
    assert len(
        [node for node in module.graph.nodes if node.target == "add_"]
    ) == 2


def test_random_targets_are_not_merged_when_banned():
    banned = get_CSE_banned_ops()
    assert tp.rand in banned
    assert tp.randn in banned

    graph = Graph()
    x = graph.placeholder("x")
    a = graph.call_function(tp.rand, ([4],))
    b = graph.call_function(tp.rand, ([4],))
    graph.output((a, b))
    module = _gm_from_graph(graph)

    result = CSEPass(banned_ops=banned)(module)

    assert result.modified is False
    assert len(_nodes_with_target(module, tp.rand)) == 2


def test_a_custom_ban_set_is_honored():
    graph = Graph()
    x = graph.placeholder("x")
    a = graph.call_function(operator.add, (x, 1))
    b = graph.call_function(operator.add, (x, 1))
    graph.output(graph.call_function(operator.add, (a, b)))
    module = _gm_from_graph(graph)

    result = CSEPass(banned_ops={operator.add})(module)

    assert result.modified is False


def test_a_write_anywhere_disables_the_pass():
    graph = Graph()
    x = graph.placeholder("x")
    a = graph.call_function(operator.add, (x, 1))
    b = graph.call_function(operator.add, (x, 1))
    graph.call_method("mul_", (x, 2.0))
    graph.output(graph.call_function(operator.add, (a, b)))
    module = _gm_from_graph(graph)

    result = CSEPass()(module)

    assert result.modified is False
    assert result.graph_module is module


def test_module_calls_are_copied_without_merging():
    class Root(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.act = tp.nn.ReLU()

    root = Root()
    graph = Graph()
    x = graph.placeholder("x")
    a = graph.call_module("act", (x,))
    b = graph.call_module("act", (x,))
    graph.output(graph.call_function(operator.add, (a, b)))
    module = _gm_from_graph(graph, root=root)

    result = CSEPass()(module)

    assert result.modified is False
    assert len([node for node in module.graph.nodes if node.op == "call_module"]) == 2
