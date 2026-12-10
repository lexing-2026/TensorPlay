"""Removing operations whose results nobody reads -- except the ones with effects.

Dead code elimination keeps the input list intact and keeps every operation that
changes something observable, so a graph that runs after the pass behaves exactly
like one that did not.
"""

from typing import Any, List

import tensorplay as tp
from tensorplay.graph import symbolic_trace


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
