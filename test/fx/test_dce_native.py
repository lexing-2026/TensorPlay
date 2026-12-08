"""Dead-code elimination semantics for graph modules.

A node may be dropped only when nothing that survives reads it and calling it
changed nothing observable.  These tests pin down both halves: unused pure
nodes go away, while placeholders, assertions, mutation and random sampling
stay no matter who reads them.
"""

import inspect
import operator

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphModule, Tracer
from tensorplay.graph.node import is_random_function
from tensorplay.graph.passes import DeadCodeElimination, PassManager


def _gm_from_graph(graph, params=("x",)):
    signature = inspect.Signature(
        [
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in params
        ]
    )
    return GraphModule(None, graph, signature)


def _node_named(module, name):
    return next(node for node in module.graph.nodes if node.name == name)


def _run_to_fixpoint(module):
    return PassManager([DeadCodeElimination()])(module)


class _LeafWithSideEffect(tp.nn.ReLU):
    _is_impure = True


class _LeafTracer(Tracer):
    def is_leaf_module(self, module, qualname):
        if isinstance(module, _LeafWithSideEffect):
            return True
        return super().is_leaf_module(module, qualname)


# ---------------------------------------------------------------------------
# unused pure results
# ---------------------------------------------------------------------------


def test_a_single_unused_node_is_removed():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr_1 = tp.nn.Parameter(tp.tensor([-0.9]))

        def forward(self, x):
            unused = x + 1
            return x + self.attr_1

    module = Tracer().trace(M())
    assert any(node.target is operator.add and len(node.users) == 0 for node in module.graph.nodes)

    removed = module.graph.eliminate_dead_code()

    assert removed == 1
    assert all(
        node.op != "call_function" or len(node.users) > 0
        for node in module.graph.nodes
    )
    module.recompile()
    x = tp.tensor([1.5])
    assert tp.allclose(module(x), M()(x))


def test_a_dead_chain_is_removed_in_one_pass():
    class M(tp.nn.Module):
        def forward(self, x):
            a = x + 1
            b = a * 7
            c = b - 3
            return x * 2

    module = Tracer().trace(M())
    removed = module.graph.eliminate_dead_code()

    assert removed == 3
    assert [node.op for node in module.graph.nodes] == [
        "placeholder",
        "call_function",
        "output",
    ]
    assert module.graph.eliminate_dead_code() == 0


def test_a_dead_parameter_read_is_removed():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr_1 = tp.nn.Parameter(tp.tensor([-0.9]))

        def forward(self, x):
            unused = x + 1
            also_unused = unused * self.attr_1
            return x + 11

    module = Tracer().trace(M())
    removed = module.graph.eliminate_dead_code()

    assert removed == 3
    assert not any(node.op == "get_attr" for node in module.graph.nodes)


def test_a_used_parameter_read_survives():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr_1 = tp.nn.Parameter(tp.tensor([-0.9]))

        def forward(self, x):
            return x + self.attr_1

    module = Tracer().trace(M())
    assert module.graph.eliminate_dead_code() == 0
    assert any(node.op == "get_attr" for node in module.graph.nodes)


def test_removed_nodes_are_detached_from_the_graph():
    graph = Graph()
    x = graph.placeholder("x")
    dead = graph.call_function(operator.neg, (x,))
    graph.output(x)
    module = _gm_from_graph(graph)

    assert module.graph.eliminate_dead_code() == 1
    assert dead.graph is None
    assert not dead.users
    assert dead.args == ()


def test_dce_reports_zero_when_nothing_is_unused():
    graph = Graph()
    x = graph.placeholder("x")
    y = graph.call_function(operator.neg, (x,))
    graph.output(y)
    module = _gm_from_graph(graph)

    result = module.graph.eliminate_dead_code()
    assert result == 0


def test_dce_keeps_the_graph_topologically_sorted():
    graph = Graph()
    x = graph.placeholder("x")
    dead = graph.call_function(operator.neg, (x,))
    live = graph.call_function(operator.abs, (x,))
    graph.output(live)
    module = _gm_from_graph(graph)

    assert dead is not live
    assert module.graph.eliminate_dead_code() == 1
    module.graph.lint()


# ---------------------------------------------------------------------------
# placeholders and outputs
# ---------------------------------------------------------------------------


def test_placeholders_are_kept_even_without_readers():
    class M(tp.nn.Module):
        def forward(self, x, y):
            return x + 7

    module = Tracer().trace(M())
    removed = module.graph.eliminate_dead_code()

    assert removed == 0
    assert [node.name for node in module.graph.placeholders] == ["x", "y"]


def test_a_dead_reader_of_a_placeholder_is_removed_but_the_placeholder_stays():
    class M(tp.nn.Module):
        def forward(self, x, y):
            unused = y + 2
            return x + 7

    module = Tracer().trace(M())
    assert module.graph.eliminate_dead_code() == 1

    assert [node.name for node in module.graph.placeholders] == ["x", "y"]


# ---------------------------------------------------------------------------
# observable effects
# ---------------------------------------------------------------------------


def test_effects_marked_by_metadata_are_kept():
    graph = Graph()
    x = graph.placeholder("x")
    effect = graph.call_function(operator.neg, (x,))
    effect.meta["side_effect"] = True
    graph.output(x)
    module = _gm_from_graph(graph)

    assert module.graph.eliminate_dead_code() == 0
    assert any(node is effect for node in module.graph.nodes)


def test_an_assertion_survives_dce():
    class M(tp.nn.Module):
        def forward(self, a):
            tp._assert(tp.equal(a, a), "a must equal a")
            return a * 2

    module = Tracer().trace(M())
    assert any(
        getattr(node.target, "__name__", None) == "_assert"
        for node in module.graph.nodes
    )
    assert module.graph.eliminate_dead_code() == 0
    assert any(
        getattr(node.target, "__name__", None) == "_assert"
        for node in module.graph.nodes
    )


def test_an_in_place_method_survives_dce():
    class M(tp.nn.Module):
        def forward(self, a):
            unused = a + 1
            a.mul_(2.0)
            return a

    module = Tracer().trace(M())
    assert module.graph.eliminate_dead_code() == 1
    assert any(
        node.op == "call_method" and node.target.endswith("_")
        for node in module.graph.nodes
    )


def test_a_module_flagged_impure_survives_dce():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.relu = _LeafWithSideEffect()

        def forward(self, a):
            unused = self.relu(a)
            return a * 2

    module = _LeafTracer().trace(M())
    assert module.graph.eliminate_dead_code() == 0
    assert any(node.op == "call_module" for node in module.graph.nodes)


def test_a_plain_module_result_is_eliminated():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.relu = tp.nn.ReLU()

        def forward(self, a):
            unused = self.relu(a)
            return a * 2

    module = _LeafTracer().trace(M())
    assert module.graph.eliminate_dead_code() == 1
    assert not any(node.op == "call_module" for node in module.graph.nodes)


# ---------------------------------------------------------------------------
# random sampling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target",
    [
        tp.rand,
        tp.randn,
        tp.randint,
        tp.randperm,
        tp.rand_like,
        tp.randn_like,
        tp.randint_like,
        tp.normal,
        tp.poisson,
        tp.bernoulli,
        tp.multinomial,
    ],
)
def test_sampling_entry_points_are_impure(target):
    graph = Graph()
    x = graph.placeholder("x")
    node = graph.call_function(target, (x,))
    graph.output(x)

    assert is_random_function(target)
    assert node.is_impure() is True


def test_random_sampling_survives_dce():
    class M(tp.nn.Module):
        def forward(self, a):
            unused = tp.rand([10])
            return a * 2

    module = Tracer().trace(M())
    assert module.graph.eliminate_dead_code() == 0
    assert any(node.target is tp.rand for node in module.graph.nodes)


def test_random_purity_can_be_waived_explicitly():
    graph = Graph()
    x = graph.placeholder("x")
    noise = graph.call_function(tp.rand, ([10],))
    graph.output(x)

    assert noise.is_impure() is True
    assert noise.is_impure(impure_random=False) is False


# ---------------------------------------------------------------------------
# pass integration
# ---------------------------------------------------------------------------


def test_the_pass_manager_reports_whether_dce_changed_the_graph():
    graph = Graph()
    x = graph.placeholder("x")
    dead = graph.call_function(operator.neg, (x,))
    graph.output(x)
    module = _gm_from_graph(graph)

    result = _run_to_fixpoint(module)
    assert result.modified is True
    assert dead not in list(module.graph.nodes)

    second = _run_to_fixpoint(module)
    assert second.modified is False


def test_dce_is_idempotent_after_recompile():
    graph = Graph()
    x = graph.placeholder("x")
    dead = graph.call_function(operator.neg, (x,))
    live = graph.call_function(operator.abs, (x,))
    graph.output(live)
    module = _gm_from_graph(graph)

    assert module.graph.eliminate_dead_code() == 1
    module.recompile()
    assert module.graph.eliminate_dead_code() == 0
    assert tp.allclose(module(tp.tensor([-2.0])), tp.tensor([2.0]))
