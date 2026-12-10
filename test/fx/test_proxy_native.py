"""Symbolic values built from a raw node.

While the frontend records a program, every value is a stand-in that names a
node rather than holding data.  Python's operators, attribute reads, calls and
container protocols are what make those stand-ins usable inside an ordinary
program, and each of them has to record the right node instead of computing a
result.  The tests below drive a stand-in over a bare graph-appending tracer,
so every recorded node is visible without a capture in the middle.
"""

import copy
import operator

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphCaptureError, GraphModule
from tensorplay.graph.proxy import GraphAppendingTracer, Proxy, TraceError


def _stand_in():
    graph = Graph()
    node = graph.placeholder("x")
    return graph, Proxy(node, GraphAppendingTracer(graph))


def _recorded(graph):
    return [
        node.target if node.op != "placeholder" else node.op for node in graph.nodes
    ][1:]


BINARY_CASES = [
    (operator.add, lambda p, other: p + other),
    (operator.sub, lambda p, other: p - other),
    (operator.mul, lambda p, other: p * other),
    (operator.truediv, lambda p, other: p / other),
    (operator.floordiv, lambda p, other: p // other),
    (operator.mod, lambda p, other: p % other),
    (operator.pow, lambda p, other: p**other),
    (operator.matmul, lambda p, other: p @ other),
    (operator.lt, lambda p, other: p < other),
    (operator.le, lambda p, other: p <= other),
    (operator.eq, lambda p, other: p == other),
    (operator.ne, lambda p, other: p != other),
    (operator.gt, lambda p, other: p > other),
    (operator.ge, lambda p, other: p >= other),
]

REFLECTED_CASES = [
    (operator.add, lambda p, other: other + p),
    (operator.sub, lambda p, other: other - p),
    (operator.mul, lambda p, other: other * p),
    (operator.truediv, lambda p, other: other / p),
    (operator.floordiv, lambda p, other: other // p),
    (operator.mod, lambda p, other: other % p),
    (operator.pow, lambda p, other: other**p),
]

UNARY_CASES = [
    (operator.neg, lambda p: -p),
    (operator.pos, lambda p: +p),
    (operator.abs, lambda p: abs(p)),
]


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target,apply", BINARY_CASES)
def test_binary_operators_record_the_matching_node(target, apply):
    graph, proxy = _stand_in()
    result = apply(proxy, 2)
    assert isinstance(result, Proxy)
    assert result.node.op == "call_function"
    assert result.node.target is target
    assert result.node.args == (proxy.node, 2)


@pytest.mark.parametrize("target,apply", REFLECTED_CASES)
def test_reflected_operators_put_the_constant_first(target, apply):
    graph, proxy = _stand_in()
    result = apply(proxy, 2)
    assert result.node.target is target
    assert result.node.args == (2, proxy.node)


@pytest.mark.parametrize("target,apply", UNARY_CASES)
def test_unary_operators_take_the_single_operand(target, apply):
    graph, proxy = _stand_in()
    result = apply(proxy)
    assert result.node.target is target
    assert result.node.args == (proxy.node,)


def test_a_compound_expression_records_its_operands_in_order():
    graph, proxy = _stand_in()
    result = proxy * 2 + 1
    assert result.node.target is operator.add
    assert _recorded(graph) == [operator.mul, operator.add]
    mul, add = graph.nodes[1], graph.nodes[2]
    assert add.args == (mul, 1)


def test_a_recorded_expression_runs_as_the_eager_arithmetic():
    graph, proxy = _stand_in()
    out = proxy * 2 + 1
    graph.output(out)
    module = GraphModule(None, graph)
    value = tp.tensor([1.0, 3.0])
    assert tp.allclose(module(value), value * 2 + 1)


# ---------------------------------------------------------------------------
# Protocol refusals
# ---------------------------------------------------------------------------


def test_a_stand_in_cannot_decide_a_python_branch():
    graph, proxy = _stand_in()
    with pytest.raises(TraceError, match="control flow"):
        bool(proxy)


def test_numeric_extraction_is_refused_without_an_example():
    graph, proxy = _stand_in()
    with pytest.raises(GraphCaptureError, match=r"int\(Proxy\)"):
        int(proxy)
    with pytest.raises(GraphCaptureError, match=r"float\(Proxy\)"):
        float(proxy)


def test_length_is_refused_without_an_example():
    graph, proxy = _stand_in()
    with pytest.raises(GraphCaptureError, match=r"len\(Proxy\)"):
        len(proxy)


# ---------------------------------------------------------------------------
# Containers, attributes and calls
# ---------------------------------------------------------------------------


def test_tuple_unpacking_records_one_index_read_per_element():
    graph, proxy = _stand_in()
    first, second = proxy
    assert first.node.target is operator.getitem
    assert first.node.args == (proxy.node, 0)
    assert second.node.args == (proxy.node, 1)


def test_subscript_reads_record_a_getitem():
    graph, proxy = _stand_in()
    result = proxy[2]
    assert result.node.target is operator.getitem
    assert result.node.args == (proxy.node, 2)


def test_attribute_reads_become_a_getattr_call():
    graph, proxy = _stand_in()
    attr = proxy.weight
    assert attr.node.op == "call_function"
    assert attr.node.target is getattr
    assert attr.node.args == (proxy.node, "weight")


def test_attribute_calls_record_a_method_call_on_the_receiver():
    graph, proxy = _stand_in()
    result = proxy.relu(1, alpha=2)
    assert result.node.op == "call_method"
    assert result.node.target == "relu"
    assert result.node.args == (proxy.node, 1)
    assert result.node.kwargs == {"alpha": 2}


def test_calling_a_stand_in_records_a_call_method():
    graph, proxy = _stand_in()
    result = proxy(3)
    assert result.node.op == "call_method"
    assert result.node.target == "__call__"
    assert result.node.args == (proxy.node, 3)


# ---------------------------------------------------------------------------
# Copying
# ---------------------------------------------------------------------------


def test_a_copied_stand_in_records_into_its_own_graph():
    graph, proxy = _stand_in()
    copied = copy.deepcopy(proxy)
    assert copied.node is not proxy.node
    before = len(graph.nodes)
    copied + 1
    assert len(graph.nodes) == before
    assert copied.node.graph is not graph
