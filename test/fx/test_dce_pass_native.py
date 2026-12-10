"""Removing operations whose results nobody reads -- except the ones with effects.

Dead code elimination keeps the input list intact and keeps every operation that
changes something observable, so a graph that runs after the pass behaves exactly
like one that did not.
"""

from typing import Any, List

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.node import register_effectful_op


class _ImpureReLU(tp.nn.ReLU):
    _is_impure = True


def _has_nodes_without_users(graph_module, is_impure=None) -> bool:
    for node in graph_module.graph.nodes:
        if (node.is_impure() if is_impure is None else is_impure(node)):
            continue
        if len(node.users) == 0:
            return True
    return False


def _placeholder_count(graph_module) -> int:
    return sum(1 for node in graph_module.graph.nodes if node.op == "placeholder")


def _run_dce_and_test(
    module, expect_dce_changes: bool, custom: bool = False, sample=None
) -> List[str]:
    """Trace, eliminate, and check the graph still answers like the module."""

    def _custom_is_impure(node) -> bool:
        if node.is_impure():
            return True
        name = getattr(node.target, "__name__", "")
        return node.op == "call_function" and name == "add"

    traced = symbolic_trace(module)
    predicate = _custom_is_impure if custom else None

    assert _has_nodes_without_users(traced, predicate) is expect_dce_changes

    placeholders_before = _placeholder_count(traced)
    changed = traced.graph.eliminate_dead_code(predicate) != 0
    assert changed is expect_dce_changes

    assert not _has_nodes_without_users(traced, predicate)
    assert _placeholder_count(traced) == placeholders_before

    traced.recompile()
    value = tp.tensor([1.5]) if sample is None else sample
    inputs = [value] * placeholders_before
    expected = module(*[value.clone() for value in inputs])
    actual = traced(*[value.clone() for value in inputs])
    assert tp.allclose(actual, expected), (actual, expected)
    return [node.name for node in traced.graph.nodes]


def test_simple():
    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr_1 = tp.nn.Parameter(tp.tensor([-0.9]))

        def forward(self, x):
            unused = x + 1
            return x + self.attr_1

    _run_dce_and_test(_Module(), expect_dce_changes=True)


def test_dead_chain():
    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr_1 = tp.nn.Parameter(tp.tensor([-0.9]))

        def forward(self, x):
            a = x + 1
            unused = a * 7
            return x + self.attr_1

    _run_dce_and_test(_Module(), expect_dce_changes=True)


def test_dead_getattr():
    """A dead chain that reads an attribute releases the read too."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr_1 = tp.nn.Parameter(tp.tensor([-0.9]))

        def forward(self, x):
            a = x + 1
            unused = a * self.attr_1
            return x + 11

    nodes = _run_dce_and_test(_Module(), expect_dce_changes=True)
    assert "attr_1" not in nodes


def test_dead_placeholder():
    """An unused input stays: removing it would change the signature."""

    class _Module(tp.nn.Module):
        def forward(self, x, y):
            return x + 7

    _run_dce_and_test(_Module(), expect_dce_changes=False)


def test_dead_placeholder_with_user():
    """The unused input stays, but the operation reading it does not."""

    class _Module(tp.nn.Module):
        def forward(self, x, y):
            unused = y + 2
            return x + 7

    _run_dce_and_test(_Module(), expect_dce_changes=True)


def test_keep_module_with_side_effects():
    """A module declaring itself effectful is kept even with no readers."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.relu = _ImpureReLU()

        def forward(self, a):
            unused = self.relu(a)
            return a * 2

    nodes = _run_dce_and_test(_Module(), expect_dce_changes=False)
    traced_calls = [name for name in nodes if name.startswith("relu")]
    assert traced_calls


def test_keep_assert():
    class _Module(tp.nn.Module):
        def forward(self, a):
            tp._assert(tp.equal(a, a), "a must equal a")
            return a * 2

    _run_dce_and_test(_Module(), expect_dce_changes=False)


def test_keep_setitem():
    class _Module(tp.nn.Module):
        def forward(self, a):
            a[0, 0, 0, 0] *= 2.0
            return a * 2

    _run_dce_and_test(
        _Module(), expect_dce_changes=False, sample=tp.randn(2, 2, 2, 2)
    )


def test_impure_nodes_args():
    """An in-place call is a call_method ending in an underscore."""

    class _Module(tp.nn.Module):
        def forward(self, a):
            a.add_(1)
            return a * 2

    _run_dce_and_test(_Module(), expect_dce_changes=False)


def test_impure_random():
    """A random draw is observable even when its result is not read."""

    class _Module(tp.nn.Module):
        def forward(self, a):
            unused = tp.rand([10])
            return a * 2

    _run_dce_and_test(_Module(), expect_dce_changes=False)


def test_impure_kwargs():
    """A call writing through ``out=`` keeps its write."""

    class _Module(tp.nn.Module):
        def forward(self, a):
            b = a + 1
            tp.add(b, b, out=a, alpha=2)
            return a

    _run_dce_and_test(_Module(), expect_dce_changes=False)


def test_impure_inplace_flag():
    """``inplace=True`` names the same kind of write as an underscore suffix."""

    class _Module(tp.nn.Module):
        def forward(self, a):
            b = a + 1
            tp.nn.functional.relu(b, inplace=True)
            return a

    _run_dce_and_test(_Module(), expect_dce_changes=False)


def test_impure_custom():
    """A caller can declare an ordinary operation effectful."""

    class _Module(tp.nn.Module):
        def forward(self, a):
            b = a + 1
            unused = tp.add(b, b)
            return a

    _run_dce_and_test(_Module(), expect_dce_changes=False, custom=True)


def _registered_op(name):
    @tp.library.custom_op(f"dce_{name}::{name}", mutates_args=())
    def op(x: tp.Tensor) -> tp.Tensor:
        return x.clone()

    @op.register_fake
    def _(x):
        return x.clone()

    return op


def test_an_effectful_operator_survives_elimination():
    """An operator registered as effectful keeps its node even with no users."""

    check_op = _registered_op("check_op")

    class M(tp.nn.Module):
        def forward(self, x):
            check_op(x)
            return x

    handle = register_effectful_op(check_op)
    try:
        graph = symbolic_trace(M()).graph
        calls = [node for node in graph.nodes if node.target is check_op]
        assert len(calls) == 1
        assert len(calls[0].users) == 0

        graph.eliminate_dead_code()
        assert len([node for node in graph.nodes if node.target is check_op]) == 1
    finally:
        handle.destroy()


def test_a_plain_operator_is_eliminated():
    """Without the registration the same userless call is dead code."""

    plain_op = _registered_op("plain_op")

    class M(tp.nn.Module):
        def forward(self, x):
            plain_op(x)
            return x

    graph = symbolic_trace(M()).graph
    graph.eliminate_dead_code()
    assert not [node for node in graph.nodes if node.target is plain_op]


def _collective_module(op):
    """A module whose collective result nobody reads."""

    class _Collectives(tp.nn.Module):
        def forward(self, a, b, c):
            d = a * b
            e = a * c
            future = op(e, "sum", "0")
            return future * 0 + d

    return _Collectives()


def test_keep_collectives():
    """A collective runs on every rank, so pruning its unused result would hang them."""

    class _Unused(tp.nn.Module):
        def forward(self, a, b, c):
            d = a * b
            e = a * c
            tp.ops.tp_collectives.all_reduce(e, "sum", "0")
            return d

    graph = symbolic_trace(_Unused()).graph
    collectives = [
        node for node in graph.nodes if node.target is tp.ops.tp_collectives.all_reduce
    ]
    assert len(collectives) == 1
    assert len(collectives[0].users) == 0

    assert graph.eliminate_dead_code() == 0
    assert [node for node in graph.nodes if node.target is tp.ops.tp_collectives.all_reduce]


def test_keep_collectives_no_overload():
    """The name is resolved per call, so the same guarantee holds for that spelling."""

    class _Unused(tp.nn.Module):
        def forward(self, a, b, c):
            d = a * b
            e = a * c
            getattr(tp.ops, "tp_collectives").all_gather(e, "0")
            return d

    graph = symbolic_trace(_Unused()).graph
    gather = tp.ops.tp_collectives.all_gather
    assert [node for node in graph.nodes if node.target is gather]

    assert graph.eliminate_dead_code() == 0
    assert [node for node in graph.nodes if node.target is gather]


def test_collective_result_stays_while_its_input_is_still_live():
    """Keeping the call also keeps the value it was handed."""

    graph = symbolic_trace(_collective_module(tp.ops.tp_collectives.all_reduce)).graph
    before = len(list(graph.nodes))

    assert graph.eliminate_dead_code() == 0
    assert len(list(graph.nodes)) == before


def test_side_effectful_packet_only_registration():
    """A registration made on the operator object alone is enough."""

    from tensorplay.graph import node as node_module

    packet_op = _registered_op("packet_only_op")

    class M(tp.nn.Module):
        def forward(self, x):
            packet_op(x)
            return x

    node_module._side_effectful_functions.add(packet_op)
    try:
        graph = symbolic_trace(M()).graph
        graph.eliminate_dead_code()
        assert [node for node in graph.nodes if node.target is packet_op]
    finally:
        node_module._side_effectful_functions.discard(packet_op)

    graph = symbolic_trace(M()).graph
    graph.eliminate_dead_code()
    assert not [node for node in graph.nodes if node.target is packet_op]

