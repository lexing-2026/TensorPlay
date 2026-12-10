"""Common subexpression elimination over a captured graph.

Two identical pure calls produce the same value, so the second one becomes a
read of the first.  The pass reports whether anything changed, and running it a
second time changes nothing further.
"""

import random
from typing import Any, Optional

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.experimental.proxy_tensor import make_graph
from tensorplay.graph.passes.dialect.common.cse_pass import (
    CSEPass,
    get_CSE_banned_ops,
)

_P_DEFAULT = CSEPass(banned_ops=get_CSE_banned_ops())


def _check(f, sample, delta: int, check_value: bool = True, graph_input: bool = False,
           pass_to_use: Optional[CSEPass] = None) -> None:
    """Run the pass over ``f`` and verify the node count, idempotence, results.

    ``delta`` is how many nodes the pass must remove; ``-1`` accepts any
    non-increase.
    """

    graph_module = f if graph_input else make_graph(f)(sample)
    if pass_to_use is None:
        pass_to_use = _P_DEFAULT

    result = pass_to_use(graph_module)
    folded = result.graph_module
    before = len(graph_module.graph.nodes)
    after = len(folded.graph.nodes)

    assert (after < before) == result.modified

    if delta == -1:
        assert before >= after, (before, after)
    else:
        assert before == after + delta, (before, after, delta)

    # A second pass finds nothing left to merge.
    assert len(pass_to_use(folded).graph_module.graph.nodes) == after

    if check_value:
        expected = graph_module(sample)
        actual = folded(sample)
        if expected is None:
            assert actual is None
        else:
            assert tp.allclose(actual, expected), (actual, expected)


def test_nochange():
    """The same expression evaluated at different points stays separate."""

    def f(x):
        a = x + 1
        b = x + a
        a = x
        d = x + a
        return b + d

    _check(f, tp.randn(2, 2), 0)


def test_empty():
    def f(x):
        pass

    _check(f, tp.randn(2, 2), 0)


def test_immutable_list_type():
    def f(x):
        a = x.sum(dim=1)
        b = x.sum(dim=1)
        c = x.sum()
        d = x.sum()
        return a + b + c + d

    _check(f, tp.randn(2, 2), 2)


def test_immutable_list_multiple_entries():
    def f(x):
        a = x.sum(dim=[0, 1])
        b = x.sum(dim=[0, 1])
        c = x.sum(dim=1)
        d = x.sum(dim=1)
        return a + b + c + d

    _check(f, tp.randn(2, 2), 2)


def test_simple():
    def f(x):
        a = x.cos()
        b = x.cos()
        c = a + a
        d = b + b
        return c + d

    _check(f, tp.randn(2, 2), 2)


def test_simple_2():
    def f(x):
        a = x.cos().sin()
        b = x.cos().sin()
        c = a + a
        d = b + b
        return c + d

    _check(f, tp.randn(1), 3)


def test_two_args_default():
    """An argument left out and the same argument stated at its default agree."""

    def f(x):
        a = x.sum(dim=1)
        b = x.sum(dim=1, keepdim=False)
        c = x.sum(dim=1, keepdim=False)
        d = x.sum(dim=1)
        return a + b + c + d

    _check(f, tp.randn(2, 2), 3)


def test_two_args():
    def f(x):
        a = x.sum(dim=1)
        b = x.sum(dim=1, keepdim=True)
        c = x.sum(dim=1, keepdim=True)
        d = x.sum(dim=1)
        return a + b + c + d

    _check(f, tp.randn(2, 2), 2)


def test_simple_multiple_same_ops():
    def f(x):
        a = x.sum()
        b = x.sum()
        c = x.sum()
        d = x.sum()
        return a + b + c + d

    _check(f, tp.randn(2, 2), 3)


def test_nested_immutable_list_type():
    def f(x):
        a = tp.cat((x, x))
        b = tp.cat((x, x))
        return a + b

    _check(f, tp.randn(2, 2), 1)


def test_kwarg():
    def f(x):
        a = tp.ones_like(x)
        b = tp.ones_like(x)
        return a + b

    _check(f, tp.randn(2, 2), 1)


def test_random():
    """A randomly built graph is only ever merged, never increased."""

    def f(x):
        values = [x]
        operations = [tp.clone, tp.cos, tp.tanh, tp.nn.functional.gelu]
        for _ in range(100):
            values.append(random.choice(operations)(random.choice(values)))
        return values[-1]

    traced = symbolic_trace(f)
    traced.graph.eliminate_dead_code()
    traced.recompile()
    sample = tp.randn(2, 2)

    for _ in range(5):
        _check(traced, sample, -1, graph_input=True)


def test_banned_list():
    """An operation named in the banned set is never merged."""

    def f(x):
        a = x + 1
        b = x + 1
        return a + b

    sample = tp.randn(2, 2)
    packet = next(
        node.target
        for node in make_graph(f)(sample).graph.nodes
        if node.op == "call_function"
    ).overloadpacket
    _check(f, sample, 0, pass_to_use=CSEPass(banned_ops=[packet]))
    _check(f, sample, 1)


def test_rand_like():
    def f(x):
        a = tp.rand_like(x)
        b = tp.rand_like(x)
        return a + b

    _check(f, tp.randn(2, 2), 0, check_value=False)


def test_rand_n():
    def f(x):
        a = tp.randn(4)
        b = tp.randn(4)
        return a + b

    _check(f, tp.randn(2, 2), 0, check_value=False)


def test_in_place_write_blocks_the_pass():
    """A graph holding an in-place write is left untouched: a later write could
    show through a merged read."""

    def f(x):
        y = x + 1
        y.add_(1)
        a = x.cos()
        b = x.cos()
        return a + b + y

    graph_module = make_graph(f)(tp.randn(2, 2))
    result = _P_DEFAULT(graph_module)
    assert not result.modified
    assert result.graph_module is graph_module
