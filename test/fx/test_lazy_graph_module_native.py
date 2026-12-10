"""Deferred code generation for graph modules.

When the deferred mode is enabled, tracing returns a module that only builds its
executor when the graph is executed or its generated code is read.  Editing the
graph in between must still take effect, and the deferred state must survive
pickling.
"""

import pickle

import pytest

import tensorplay as tp
from tensorplay.graph import GraphModule, symbolic_trace
from tensorplay.graph._lazy_graph_module import (
    _LazyGraphModule,
    _force_skip_lazy_graph_module,
    _get_graph_module_cls,
    _make_graph_module,
    _unwrap_lazy_graph_module,
    _use_lazy_graph_module,
)


class _Sin(tp.nn.Module):
    def forward(self, x):
        return x.sin()


@pytest.fixture
def deferred():
    with _use_lazy_graph_module(True):
        yield


def _swap_sin_for_cos(graph_module):
    for node in graph_module.graph.nodes:
        if node.target == "sin":
            node.target = "cos"


def test_tracing_defers_code_generation(deferred):
    graph_module = symbolic_trace(_Sin())

    assert isinstance(graph_module, _LazyGraphModule)
    assert graph_module._needs_recompile()

    x = tp.randn(2, 3)
    assert tp.allclose(graph_module(x), x.sin())
    assert not graph_module._needs_recompile()


def test_editing_the_graph_before_first_call_takes_effect(deferred):
    graph_module = symbolic_trace(_Sin())
    _swap_sin_for_cos(graph_module)
    graph_module.recompile()
    assert graph_module._needs_recompile()

    x = tp.randn(2, 3)
    assert tp.allclose(graph_module(x), x.cos())
    assert "cos()" in graph_module.print_readable(False)


def test_calling_forward_directly_realizes_the_executor(deferred):
    graph_module = symbolic_trace(_Sin())
    _swap_sin_for_cos(graph_module)
    graph_module.recompile()

    x = tp.randn(2, 3)
    assert tp.allclose(graph_module.forward(x), x.cos())


def test_multiple_recompiles_each_take_effect(deferred):
    graph_module = symbolic_trace(_Sin())
    x = tp.randn(2, 3)

    assert tp.allclose(graph_module(x), x.sin())
    assert not graph_module._needs_recompile()

    _swap_sin_for_cos(graph_module)
    # Editing the graph alone does not request a rebuild.
    assert not graph_module._needs_recompile()
    graph_module.recompile()
    assert graph_module._needs_recompile()

    assert tp.allclose(graph_module(x), x.cos())
    assert not graph_module._needs_recompile()


def test_reading_code_realizes_the_executor(deferred):
    graph_module = symbolic_trace(_Sin())
    assert graph_module._needs_recompile()

    assert "sin" in graph_module.code
    assert not graph_module._needs_recompile()


def test_rendering_the_module_realizes_the_executor(deferred):
    graph_module = symbolic_trace(_Sin())
    assert graph_module._needs_recompile()

    assert "sin" in str(graph_module)
    assert not graph_module._needs_recompile()


def test_recapture_settles_the_original_module(deferred):
    graph_module = symbolic_trace(_Sin())
    assert graph_module._needs_recompile()

    retraced = symbolic_trace(graph_module)

    # Retracing reads the original's graph, so the original is materialized and
    # only the new module is still deferred.
    assert not graph_module._needs_recompile()
    assert isinstance(retraced, _LazyGraphModule)
    assert retraced._needs_recompile()
    x = tp.randn(2, 3)
    assert tp.allclose(retraced(x), x.sin())


def test_a_saved_forward_compiles_once(deferred, monkeypatch):
    calls = []
    original = GraphModule.recompile

    def counting_recompile(self):
        calls.append(1)
        return original(self)

    monkeypatch.setattr(GraphModule, "recompile", counting_recompile)

    graph_module = symbolic_trace(_Sin())
    saved_forward = graph_module.forward

    x = tp.rand(2, 3)
    for _ in range(10):
        saved_forward(x)

    assert len(calls) == 1


def test_pickle_keeps_the_module_deferred(deferred):
    graph_module = symbolic_trace(_Sin())

    restored = pickle.loads(pickle.dumps(graph_module))

    assert isinstance(restored, _LazyGraphModule)
    assert "sin" in restored.code
    x = tp.randn(2, 3)
    assert tp.allclose(restored(x), x.sin())


def test_make_graph_module_honours_the_requested_class(deferred):
    graph_module = symbolic_trace(_Sin())
    assert isinstance(graph_module, _LazyGraphModule)

    plain = _make_graph_module(
        graph_module,
        graph_module.graph,
        class_name="MyGraphModule",
        graph_module_cls=GraphModule,
    )
    assert not isinstance(plain, _LazyGraphModule)
    assert type(plain) is GraphModule
    assert plain._class_name == "MyGraphModule"

    deferred_module = _make_graph_module(graph_module, graph_module.graph)
    assert isinstance(deferred_module, _LazyGraphModule)

    with _use_lazy_graph_module(False):
        plain_again = _make_graph_module(graph_module, graph_module.graph)
        assert not isinstance(plain_again, _LazyGraphModule)


def test_unwrap_returns_an_eager_module(deferred):
    graph_module = symbolic_trace(_Sin())
    _swap_sin_for_cos(graph_module)
    graph_module.recompile()

    unwrapped = _unwrap_lazy_graph_module(graph_module)

    assert type(unwrapped) is GraphModule
    x = tp.randn(2, 3)
    assert tp.allclose(unwrapped(x), x.cos())
    # Unwrapping already settled the source module.
    assert not graph_module._needs_recompile()


def test_from_graphmodule_converts_an_eager_module():
    eager = symbolic_trace(_Sin())
    assert type(eager) is GraphModule

    lazy = _LazyGraphModule.from_graphmodule(eager)

    assert isinstance(lazy, _LazyGraphModule)
    assert lazy._needs_recompile()
    x = tp.randn(2, 3)
    assert tp.allclose(lazy(x), x.sin())


def test_force_skip_wins_over_an_enabling_block(monkeypatch):
    """The skip block suppresses the flag for blocks entered inside it."""

    with _use_lazy_graph_module(True):
        assert _get_graph_module_cls() is _LazyGraphModule

    with _force_skip_lazy_graph_module():
        with _use_lazy_graph_module(True):
            assert _get_graph_module_cls() is GraphModule
            assert type(symbolic_trace(_Sin())) is GraphModule
        assert _get_graph_module_cls() is GraphModule

    with _use_lazy_graph_module(True):
        assert _get_graph_module_cls() is _LazyGraphModule


def test_flag_is_restored_after_the_context():
    assert _get_graph_module_cls() is GraphModule
    with _use_lazy_graph_module(True):
        assert _get_graph_module_cls() is _LazyGraphModule
    assert _get_graph_module_cls() is GraphModule
