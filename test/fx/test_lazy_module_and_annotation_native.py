"""Deferred code generation, schema-driven type annotation, and the small
container that carries forward-state into the backward stage.

The lazy module defers executor creation until code or a call needs it, and the
annotator writes return annotations onto the graph it produces rather than onto
the input module, so each is checked at its own output.
"""

import inspect

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphModule, symbolic_trace
from tensorplay.graph._lazy_graph_module import (
    _force_skip_lazy_graph_module,
    _get_graph_module_cls,
    _LazyGraphModule,
    _make_graph_module,
    _unwrap_lazy_graph_module,
    _use_lazy_graph_module,
)
from tensorplay.graph.experimental._backward_state import BackwardState
from tensorplay.graph.experimental.schema_type_annotation import AnnotateTypesWithSchema

_SIGNATURE = inspect.Signature(
    [inspect.Parameter("x", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
)


class _Marker:
    pass


class _Leaf(tp.nn.Module):
    def forward(self, x) -> _Marker:
        return x.exp()


class _Root(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.leaf = _Leaf()


def _annotated_body(value) -> _Marker:
    return value


def _two_step_graph():
    graph = Graph()
    x = graph.placeholder("x")
    module_call = graph.call_module("leaf", (x,))
    function_call = graph.call_function(_annotated_body, (module_call,))
    graph.output(function_call)
    return graph


# --- lazy graph modules --------------------------------------------------------------------


def test_graph_module_class_follows_the_flag():
    assert _get_graph_module_cls() is GraphModule
    with _use_lazy_graph_module(True):
        assert _get_graph_module_cls() is _LazyGraphModule
        with _force_skip_lazy_graph_module():
            # The skip applies to modules created while it is active, which
            # requires it to enclose the request rather than sit inside it.
            assert _get_graph_module_cls() is _LazyGraphModule
        assert _get_graph_module_cls() is _LazyGraphModule
    assert _get_graph_module_cls() is GraphModule

    with _force_skip_lazy_graph_module():
        with _use_lazy_graph_module(True):
            assert _get_graph_module_cls() is GraphModule
    assert _get_graph_module_cls() is GraphModule


def test_make_graph_module_honours_the_request():
    source = symbolic_trace(lambda x: x.exp())
    assert type(_make_graph_module(source.root, source.graph, source.signature)) is GraphModule
    with _use_lazy_graph_module(True):
        lazy = _make_graph_module(source.root, source.graph, source.signature)
    assert isinstance(lazy, _LazyGraphModule)


def test_lazy_module_compiles_on_demand():
    source = symbolic_trace(lambda x: x.exp())
    lazy = _LazyGraphModule.from_graphmodule(source)
    assert lazy._needs_recompile() is True
    assert "exp" in lazy.code
    assert lazy._needs_recompile() is False
    assert lazy(tp.ones(2)).sum().item() == pytest.approx(5.436563491821289)


def test_from_graphmodule_is_idempotent():
    source = symbolic_trace(lambda x: x.exp())
    lazy = _LazyGraphModule.from_graphmodule(source)
    assert _LazyGraphModule.from_graphmodule(lazy) is lazy


def test_force_recompile_installs_the_executor():
    lazy = _LazyGraphModule.from_graphmodule(symbolic_trace(lambda x: x.exp()))
    _LazyGraphModule.force_recompile(lazy)
    assert lazy._needs_recompile() is False
    # A plain module is left alone.
    source = symbolic_trace(lambda x: x.exp())
    assert _LazyGraphModule.force_recompile(source) is None


def test_unwrap_returns_a_plain_module():
    source = symbolic_trace(lambda x: x.exp())
    assert _unwrap_lazy_graph_module(source) is source

    lazy = _LazyGraphModule.from_graphmodule(source)
    lazy.meta["tag"] = "kept"
    plain = _unwrap_lazy_graph_module(lazy)
    assert type(plain) is GraphModule
    assert plain.meta["tag"] == "kept"
    assert plain(tp.ones(2)).sum().item() == pytest.approx(5.436563491821289)


def test_lazy_module_str_and_forward_trigger_compilation():
    lazy = _LazyGraphModule.from_graphmodule(symbolic_trace(lambda x: x.exp()))
    assert "forward" in str(lazy)
    assert lazy._needs_recompile() is False


# --- schema annotation ----------------------------------------------------------------------


def test_return_annotation_lookup():
    lookup = AnnotateTypesWithSchema._return_annotation
    assert lookup(_annotated_body) is _Marker
    assert lookup(len) is None
    assert lookup(3) is None


def test_annotations_land_on_the_transformed_graph():
    module = GraphModule(_Root(), _two_step_graph(), _SIGNATURE)
    transformer = AnnotateTypesWithSchema(module)
    transformer.run()
    typed = {node.name: node.type for node in transformer.new_graph.nodes}
    assert typed["leaf"] is _Marker
    assert typed["_annotated_body"] is _Marker
    assert typed["x"] is None
    # The input module is left untouched; the transform owns its output graph.
    assert all(node.type is None for node in module.graph.nodes)


def test_flags_disable_each_kind_of_annotation():
    module = GraphModule(_Root(), _two_step_graph(), _SIGNATURE)
    transformer = AnnotateTypesWithSchema(
        module, annotate_functionals=False, annotate_modules=False
    )
    transformer.run()
    assert all(node.type is None for node in transformer.new_graph.nodes)


def test_existing_types_are_not_overwritten():
    module = GraphModule(_Root(), _two_step_graph(), _SIGNATURE)
    module.graph.nodes[1].type = str
    transformer = AnnotateTypesWithSchema(module)
    transformer.run()
    assert transformer.new_graph.nodes[1].type is str


# --- backward state ------------------------------------------------------------------------------


def test_backward_state_holds_a_proxy_and_extra_attributes():
    state = BackwardState()
    assert state.proxy is None

    state = BackwardState(proxy="p", name="stage")
    assert state.proxy == "p"
    assert state.name == "stage"
