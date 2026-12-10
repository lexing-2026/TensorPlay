import operator

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphModule, symbolic_trace
from tensorplay.graph.interpreter import Transformer
from tensorplay.graph.proxy import GraphAppendingTracer, Proxy
from tensorplay.graph._graph_pickler import (
    GraphPickler,
    Options,
    patch_pytree_map_over_slice,
)
from tensorplay.graph._lazy_graph_module import (
    _LazyGraphModule,
    _get_graph_module_cls,
    _unwrap_lazy_graph_module,
    _use_lazy_graph_module,
)


def _make_graph() -> GraphModule:
    graph = Graph()
    value = graph.placeholder("value")
    sliced = graph.call_function(operator.getitem, (value, slice(0, 2)))
    shifted = graph.call_function(operator.add, (sliced, 1))
    shifted.meta["kept"] = {"size": 2}
    shifted.meta["stack_trace"] = "process-local"
    graph.output(shifted)
    return GraphModule(None, graph)


def test_graph_pickler_roundtrip_rebuilds_topology_and_metadata() -> None:
    module = _make_graph()
    restored = GraphPickler.loads(GraphPickler.dumps(module))

    assert isinstance(restored, GraphModule)
    assert restored(tp.tensor([1.0, 2.0, 3.0])).tolist() == [2.0, 3.0]
    nodes = list(restored.graph.nodes)
    assert nodes[2].args[0] is nodes[1]
    assert nodes[2].meta == {"kept": {"size": 2}, "stack_trace": "process-local"}
    assert restored.graph.output_node.args[0] is nodes[2]


def test_graph_pickler_roundtrip_supports_graph_root_and_c_targets() -> None:
    module = _make_graph()
    graph = GraphPickler.loads(GraphPickler.dumps(module.graph))

    assert isinstance(graph, Graph)
    assert graph.output_node.args[0] is list(graph.nodes)[2]

    c_graph = Graph()
    created = c_graph.call_function(tp.empty, ((2,),))
    c_graph.output(created)
    restored_c_graph = GraphPickler.loads(GraphPickler.dumps(c_graph))
    assert restored_c_graph.nodes[0].target is not None
    assert restored_c_graph.nodes[0].target.__name__ == "empty"


def test_graph_pickler_options_and_debug_path() -> None:
    graph = _make_graph().graph
    raw_node = next(iter(graph.nodes))

    try:
        GraphPickler.dumps(raw_node)
    except AssertionError as exc:
        assert "raw Node" in str(exc)
    else:
        raise AssertionError("raw nodes must be rejected by default")

    assert GraphPickler.loads(
        GraphPickler.dumps(raw_node, Options(ignore_raw_node=True))
    ) is None
    assert GraphPickler.debug_dumps(
        {"good": 1, "bad": [lambda value: value]}, verbose=False
    ) == "root['bad'][0]"


def test_graph_pickler_slice_registration_is_scoped() -> None:
    from tensorplay.utils import _pytree

    assert slice not in _pytree.SUPPORTED_NODES
    with patch_pytree_map_over_slice():
        assert slice in _pytree.SUPPORTED_NODES
    assert slice not in _pytree.SUPPORTED_NODES


def test_lazy_graph_module_defers_and_recompiles_on_demand() -> None:
    module = _LazyGraphModule(None, _make_graph().graph)
    assert module._compiled_forward is None
    assert module._lazy_needs_recompile
    assert module(tp.tensor([1.0, 2.0, 3.0])).tolist() == [2.0, 3.0]
    assert not module._lazy_needs_recompile
    assert module._compiled_forward is not None

    plain = _unwrap_lazy_graph_module(module)
    assert type(plain) is GraphModule
    assert plain(tp.tensor([2.0, 3.0, 4.0])).tolist() == [3.0, 4.0]


def test_lazy_graph_module_selection_is_scoped() -> None:
    assert _get_graph_module_cls() is GraphModule
    with _use_lazy_graph_module(True):
        assert _get_graph_module_cls() is _LazyGraphModule
    assert _get_graph_module_cls() is GraphModule


def test_transformer_preserves_placeholder_defaults_and_node_metadata() -> None:
    graph = Graph()
    value = graph.placeholder("value", type_expr=int, default_value=3)
    value.meta["source"] = "input"
    result = graph.call_function(operator.add, (value, 1), type_expr=int)
    result.meta["source"] = "add"
    graph.output(result)

    transformed = Transformer(GraphModule(None, graph)).transform()

    placeholder = transformed.graph.placeholders[0]
    output_value = list(transformed.graph.nodes)[1]
    assert placeholder.args == (3,)
    assert placeholder.type is int
    assert placeholder.meta["source"] == "input"
    assert output_value.type is int
    assert output_value.meta["source"] == "add"
    assert transformed() == 4


def test_graph_appending_tracer_builds_native_proxy_nodes() -> None:
    graph = Graph()
    value = graph.placeholder("value")
    proxy = Proxy(value, GraphAppendingTracer(graph))
    result = (proxy + 1).node
    graph.output(result)

    assert result.op == "call_function"
    assert result.args == (value, 1)


def _debug(value, **kwargs):
    return GraphPickler.debug_dumps(value, verbose=False, **kwargs)


def test_debug_path_of_a_picklable_object_is_none() -> None:
    assert _debug([1, 2, 3]) is None
    assert _debug(frozenset([1, 2, 3])) is None


def test_debug_path_of_a_lambda_at_the_root() -> None:
    bad = lambda value: value  # noqa: E731
    assert "root" in _debug(bad)


def test_debug_path_through_a_list() -> None:
    assert "root[1]" in _debug([1, lambda value: value, 3])


def test_debug_path_through_a_dict() -> None:
    assert "root['bad']" in _debug({"good": 1, "bad": lambda value: value})


def test_debug_path_is_reported_all_the_way_down() -> None:
    nested = {"level1": {"level2": {"level3": [1, 2, lambda value: value]}}}
    path = _debug(nested)
    assert "level3" in path
    assert "[2]" in path


def test_debug_path_through_a_tuple() -> None:
    assert "root[2]" in _debug((1, 2, lambda value: value))


def test_debug_path_stops_at_the_depth_limit() -> None:
    def build(depth):
        return (lambda value: value) if depth == 0 else [build(depth - 1)]

    assert "depth_limit" in _debug(build(100), max_depth=5)


def test_debug_path_through_an_object_attribute() -> None:
    class _Container:
        def __init__(self):
            self.good = 1
            self.bad = lambda value: value

    assert "bad" in _debug(_Container())


def test_debug_path_of_a_graph_itself_is_none() -> None:
    """A whole graph module, and its graph, serialize; only bare nodes do not."""

    module = _make_graph()
    assert _debug(module) is None
    assert _debug(module.graph) is None
    assert _debug(list(module.graph.nodes)) is not None


# --- unpicklable leaves ---------------------------------------------------------------------


def test_a_dataclass_field_can_hold_the_unpicklable_value() -> None:
    import dataclasses

    @dataclasses.dataclass
    class Payload:
        good: int
        bad: object

    path = GraphPickler.debug_dumps(Payload(good=1, bad=lambda value: value), verbose=False)
    assert "bad" in path


def test_a_set_member_can_be_unpicklable() -> None:
    class Member:
        def __init__(self) -> None:
            self.hook = lambda value: value

    path = GraphPickler.debug_dumps({Member()}, verbose=False)
    assert path.startswith("root[")


def test_a_generator_is_reported_at_its_key() -> None:
    def counter():
        yield 1

    assert "data" in GraphPickler.debug_dumps({"data": counter()}, verbose=False)


def test_verbose_debug_output_names_the_walk(capsys) -> None:
    GraphPickler.debug_dumps([1, lambda value: value], verbose=True)
    assert "Walking:" in capsys.readouterr().out


# --- lambda defaults ------------------------------------------------------------------------


class _AddOne(tp.nn.Module):
    def forward(self, x):
        return x + 1


def test_a_lambda_with_default_arguments_survives_a_round_trip() -> None:
    module = symbolic_trace(_AddOne())
    defaults = [1, 2, 3]
    fn = lambda x, y=defaults: x + sum(y)  # noqa: E731
    for node in module.graph.nodes:
        node.meta["fn_with_defaults"] = fn

    restored = GraphPickler.loads(
        GraphPickler.dumps(module, Options(node_metadata_key_filter=None))
    )

    assert isinstance(restored, GraphModule)
    for node in restored.graph.nodes:
        assert "fn_with_defaults" in node.meta
        assert node.meta["fn_with_defaults"](10) == 16


def test_an_inner_function_keeps_its_closure_values() -> None:
    def make_adder(delta):
        return lambda value: value + delta

    module = symbolic_trace(_AddOne())
    fn = make_adder(7)
    for node in module.graph.nodes:
        node.meta["adder"] = fn

    restored = GraphPickler.loads(
        GraphPickler.dumps(module, Options(node_metadata_key_filter=None))
    )

    node = next(n for n in restored.graph.nodes if "adder" in n.meta)
    assert node.meta["adder"](3) == 10


# --- metadata filters -----------------------------------------------------------------------


def test_the_default_filter_drops_provenance_stacks() -> None:
    from tensorplay.graph._graph_pickler import _node_metadata_key_filter_safe

    assert not _node_metadata_key_filter_safe("source_fn_stack")
    assert not _node_metadata_key_filter_safe("nn_module_stack")
    assert not _node_metadata_key_filter_safe("fwd_source_fn_stack")


def test_the_default_filter_keeps_ordinary_metadata() -> None:
    from tensorplay.graph._graph_pickler import _node_metadata_key_filter_safe

    assert _node_metadata_key_filter_safe("val")
    assert _node_metadata_key_filter_safe("tensor_meta")
    assert _node_metadata_key_filter_safe("stack_trace")
    assert _node_metadata_key_filter_safe("example_value")


def test_node_data_applies_the_default_filter() -> None:
    from tensorplay.graph._graph_pickler import _NodePickleData

    module = symbolic_trace(_AddOne())
    for node in module.graph.nodes:
        node.meta["source_fn_stack"] = "dropped"
        node.meta["nn_module_stack"] = "dropped"
        node.meta["keep_this"] = "kept"

    mapping: dict = {}
    for node in module.graph.nodes:
        mapping[node] = _NodePickleData(node, mapping, Options())

    for node in module.graph.nodes:
        assert "source_fn_stack" not in mapping[node].meta
        assert "nn_module_stack" not in mapping[node].meta
        assert mapping[node].meta["keep_this"] == "kept"


def test_a_custom_filter_selects_the_keys_to_keep() -> None:
    from tensorplay.graph._graph_pickler import _NodePickleData

    module = symbolic_trace(_AddOne())
    for node in module.graph.nodes:
        node.meta["allowed_key"] = "kept"
        node.meta["blocked_key"] = "dropped"
        node.meta["val"] = "dropped"

    options = Options(node_metadata_key_filter=lambda key: key.startswith("allowed_"))
    mapping: dict = {}
    for node in module.graph.nodes:
        mapping[node] = _NodePickleData(node, mapping, options)

    for node in module.graph.nodes:
        assert "allowed_key" in mapping[node].meta
        assert "blocked_key" not in mapping[node].meta
        assert "val" not in mapping[node].meta


def test_no_filter_keeps_every_key() -> None:
    from tensorplay.graph._graph_pickler import _NodePickleData

    module = symbolic_trace(_AddOne())
    for node in module.graph.nodes:
        node.meta["source_fn_stack"] = "kept"
        node.meta["nn_module_stack"] = "kept"
        node.meta["custom_key"] = "kept"

    mapping: dict = {}
    for node in module.graph.nodes:
        mapping[node] = _NodePickleData(node, mapping, Options(node_metadata_key_filter=None))

    for node in module.graph.nodes:
        assert set(mapping[node].meta) >= {
            "source_fn_stack",
            "nn_module_stack",
            "custom_key",
        }


# --- node state -----------------------------------------------------------------------------


def test_node_state_keeps_the_declared_type() -> None:
    module = symbolic_trace(_AddOne())
    node = next(node for node in module.graph.nodes if node.op == "call_function")
    node.type = tp.Tensor

    state = node.__getstate__()

    assert state["type"] is tp.Tensor


# --- raw node references --------------------------------------------------------------------


def _module_with_raw_node_meta():
    module = symbolic_trace(_AddOne())
    node = next(n for n in module.graph.nodes if n.op == "call_function")
    node.meta["raw_ref"] = node
    return module


def test_a_raw_node_in_metadata_is_rejected_by_default() -> None:
    with pytest.raises(AssertionError, match="raw Node"):
        GraphPickler.dumps(_module_with_raw_node_meta())


def test_a_raw_node_can_be_replaced_by_none() -> None:
    restored = GraphPickler.loads(
        GraphPickler.dumps(_module_with_raw_node_meta(), Options(ignore_raw_node=True))
    )

    assert isinstance(restored, GraphModule)
    node = next(n for n in restored.graph.nodes if n.op == "call_function")
    assert node.meta.get("raw_ref") is None


# --- weak references ------------------------------------------------------------------------


class _WeakrefTarget:
    def __init__(self, **kwargs) -> None:
        self.__dict__.update(kwargs)


def _module_with_meta(key, value):
    module = symbolic_trace(_AddOne())
    node = next(n for n in module.graph.nodes if n.op == "call_function")
    node.meta[key] = value
    return module, node


def test_a_live_weakref_is_rebuilt() -> None:
    import weakref

    target = _WeakrefTarget(key="value")
    module, node = _module_with_meta("weak_ref", weakref.ref(target))
    node.meta["strong_ref"] = target

    restored = GraphPickler.loads(
        GraphPickler.dumps(module, Options(node_metadata_key_filter=None))
    )

    rebuilt = next(n for n in restored.graph.nodes if n.op == "call_function")
    assert isinstance(rebuilt.meta["weak_ref"], weakref.ref)
    assert rebuilt.meta["weak_ref"]().key == "value"


def test_a_dead_weakref_becomes_a_callable_returning_none() -> None:
    import weakref

    target = _WeakrefTarget()
    module, _ = _module_with_meta("weak_ref", weakref.ref(target))
    del target

    restored = GraphPickler.loads(
        GraphPickler.dumps(module, Options(node_metadata_key_filter=None))
    )

    rebuilt = next(n for n in restored.graph.nodes if n.op == "call_function")
    assert rebuilt.meta["weak_ref"]() is None


def test_a_keyed_weakref_is_rebuilt() -> None:
    import weakref

    registry = weakref.WeakValueDictionary()
    target = _WeakrefTarget(val=42)
    registry["k"] = target
    module, node = _module_with_meta("weak_ref", registry.data["k"])
    node.meta["strong_ref"] = target

    restored = GraphPickler.loads(
        GraphPickler.dumps(module, Options(node_metadata_key_filter=None))
    )

    rebuilt = next(n for n in restored.graph.nodes if n.op == "call_function")
    assert isinstance(rebuilt.meta["weak_ref"], weakref.ref)
    assert rebuilt.meta["weak_ref"]().val == 42


def test_a_weakref_in_module_state_is_rebuilt() -> None:
    import weakref

    module = symbolic_trace(_AddOne())
    target = _WeakrefTarget(key="value")
    module._weak_cache = weakref.ref(target)
    module._strong_cache = target

    restored = GraphPickler.loads(
        GraphPickler.dumps(module, Options(node_metadata_key_filter=None))
    )

    assert isinstance(restored._weak_cache, weakref.ref)
    assert restored._weak_cache().key == "value"


def test_a_weakref_and_a_strong_ref_share_the_same_object() -> None:
    import weakref

    target = _WeakrefTarget(key="value")
    module, node = _module_with_meta("weak_ref", weakref.ref(target))
    node.meta["strong_ref"] = target

    restored = GraphPickler.loads(
        GraphPickler.dumps(module, Options(node_metadata_key_filter=None))
    )

    rebuilt = next(n for n in restored.graph.nodes if n.op == "call_function")
    assert isinstance(rebuilt.meta["weak_ref"], weakref.ref)
    assert rebuilt.meta["weak_ref"]() is rebuilt.meta["strong_ref"]
