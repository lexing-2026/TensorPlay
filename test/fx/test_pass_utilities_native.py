"""Utilities the pass layer leans on: size accounting, backend support probes,
target replacement, canonical naming, lowering attributes, and transform
observation.

These helpers are the vocabulary every backend partitions and rewrites graphs
with, so the tests pin the contracts rather than any single pass built on top:
which metadata a size reads, when a support predicate refuses a node, which
names a canonicalisation rewrites, and what an observer records around a
callback.
"""

import operator
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphModule, symbolic_trace
from tensorplay.graph.passes import ShapeProp
from tensorplay.graph.passes.canonicalize import rename_nodes_to_canonical
from tensorplay.graph.passes.graph_manipulation import (
    get_size_of_all_nodes,
    get_size_of_node,
    get_tensor_meta,
    replace_target_nodes_with,
)
from tensorplay.graph.passes.graph_transform_observer import GraphTransformObserver
from tensorplay.graph.passes.operator_support import (
    OpSupports,
    OperatorSupport,
    OperatorSupportBase,
    any_chain,
    chain,
    create_op_support,
)
from tensorplay.graph.passes.param_fetch import (
    default_matching,
    extract_attrs_for_lowering,
    lift_lowering_attrs_to_nodes,
)
from tensorplay.graph.passes.split_utils import (
    Component,
    HolderModule,
    getattr_recursive,
    setattr_recursive,
)
from tensorplay.graph.passes.tools_common import (
    get_acc_ops_name,
    get_node_target,
    is_node_output_tensor,
    legalize_graph,
    stable_topological_sort,
)


def _trace(fn):
    return symbolic_trace(fn)


def _module_graph(values, build):
    """A graph whose single callable node is ``build(graph, placeholder)``."""

    graph = Graph()
    placeholder = graph.create_node("placeholder", "x")
    call = build(graph, placeholder)
    graph.output((call,))
    return GraphModule(values, graph), call


def _linear_module_graph():
    return _module_graph(
        {"lin": tp.nn.Linear(3, 4)},
        lambda graph, placeholder: graph.create_node("call_module", "lin", (placeholder,)),
    )


class _Inner(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = tp.nn.Linear(2, 2)


class _Outer(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = _Inner()
        self.scale = 3


# --- size accounting ----------------------------------------------------------


def test_size_of_node_reads_propagated_values():
    gm = _trace(lambda x: x * 2.0)
    ShapeProp([tp.ones(2, 3)])(gm)
    placeholder, mul = gm.graph.nodes[0], gm.graph.nodes[1]
    # 2 * 3 = 6 elements of four bytes each.
    assert get_size_of_node(gm, placeholder).output_size == 24
    assert get_size_of_node(gm, mul).output_size == 24
    # A plain call has no parameters to add on top of its output.
    assert get_size_of_node(gm, mul).total_size == 24


def test_size_of_node_without_metadata_assumes_one_element():
    gm = _trace(lambda x: x * 2.0)
    mul = gm.graph.nodes[1]
    # Nothing was propagated, so the accounting falls back to a single
    # eight-byte element rather than inventing a shape.
    assert get_size_of_node(gm, mul).output_size == 8
    assert get_size_of_node(gm, mul).total_size == 8


def test_size_of_module_call_adds_its_parameters():
    gm, call = _linear_module_graph()
    ShapeProp([tp.ones(2, 3)])(gm)
    size = get_size_of_node(gm, call)
    assert size.output_size == 2 * 4 * 4  # 32
    # Weight 4*3*4 = 48 and bias 4*4 = 16 ride along with the output.
    assert size.total_size == 32 + 48 + 16


def test_size_of_all_nodes_records_each_size_and_skips_output():
    gm, call = _linear_module_graph()
    ShapeProp([tp.ones(2, 3)])(gm)
    sizes = get_size_of_all_nodes(gm)
    # The placeholder and the module call, but never the output node.
    assert len(sizes) == 2
    assert gm.graph.nodes[-1].op == "output"
    # The output node keeps its untouched default instead of a recorded size.
    assert gm.graph.nodes[-1].size_bytes is None
    assert gm.graph.nodes[-1] not in sizes
    assert call.size_bytes == sizes[call]
    assert gm.graph.nodes[0].size_bytes == sizes[gm.graph.nodes[0]]


def test_get_tensor_meta_prefers_tensor_meta_then_value():
    gm = _trace(lambda x: x)
    node = gm.graph.nodes[0]
    assert get_tensor_meta(node) is None
    value = tp.ones(3)
    node.meta["val"] = value
    assert get_tensor_meta(node) is value
    record = SimpleNamespace(shape=(3,), dtype=tp.float32)
    node.meta["tensor_meta"] = record
    assert get_tensor_meta(node) is record


# --- target replacement --------------------------------------------------------


def test_replace_target_changes_behaviour_and_keeps_names():
    gm = _trace(lambda x: operator.add(x, 1.0) * 3.0)
    before = [node.name for node in gm.graph.nodes]
    replace_target_nodes_with(
        gm, "call_function", operator.add, "call_function", operator.sub
    )
    assert [node.name for node in gm.graph.nodes] == before
    assert gm.graph.nodes[1].target is operator.sub
    gm.graph.lint()
    gm.recompile()
    assert "x - 1.0" in gm.code
    got = gm(tp.tensor([1.0, 2.0]))
    assert [float(item) for item in got] == [0.0, 3.0]


def test_replace_target_leaves_other_nodes_untouched():
    gm = _trace(lambda x: operator.add(x, 1.0) * 3.0)
    mul_before = gm.graph.nodes[2]
    replace_target_nodes_with(
        gm, "call_function", operator.add, "call_function", operator.sub
    )
    assert len(list(gm.graph.nodes)) == 4
    assert gm.graph.nodes[2].target is operator.mul
    assert gm.graph.nodes[2].name == mul_before.name


# --- backend support predicates -------------------------------------------------


def test_operator_support_base_is_abstract():
    with pytest.raises(TypeError):
        OperatorSupportBase()


@pytest.mark.parametrize("op", ["placeholder", "get_attr"])
def test_operator_support_accepts_non_callable_nodes(op):
    if op == "placeholder":
        gm, _ = _linear_module_graph()
        node = gm.graph.nodes[0]
    else:
        gm, node = _module_graph(
            {"w": tp.ones(3)},
            lambda graph, placeholder: graph.create_node("get_attr", "w"),
        )
    assert node.op == op
    assert OperatorSupport({}).is_node_supported({}, node) is True


def test_operator_support_matches_targets_only_when_declared():
    gm = _trace(lambda x: x * 2.0)
    mul = gm.graph.nodes[1]
    target = get_node_target({}, mul)
    assert OperatorSupport({}).is_node_supported({}, mul) is False
    assert OperatorSupport({target: None}).is_node_supported({}, mul) is True


def _value_node():
    """A callable node with one tensor argument and one tensor keyword."""

    graph = Graph()
    placeholder = graph.create_node("placeholder", "x")
    node = graph.create_node("call_function", operator.add, (placeholder,), {"other": placeholder})
    graph.output((node,))
    GraphModule({}, graph)
    placeholder.meta["val"] = tp.ones(3)
    node.meta["val"] = tp.ones(3)
    return node, get_node_target({}, node)


def test_operator_support_checks_argument_dtypes():
    node, target = _value_node()
    allowed = {target: (((tp.float32,),), {})}
    denied = {target: (((tp.int64,),), {})}
    assert OperatorSupport(allowed).is_node_supported({}, node) is True
    assert OperatorSupport(denied).is_node_supported({}, node) is False


def test_operator_support_checks_keyword_dtypes():
    node, target = _value_node()
    allowed = {target: ((None,), {"other": (tp.float32,)})}
    denied = {target: ((None,), {"other": (tp.int64,)})}
    assert OperatorSupport(allowed).is_node_supported({}, node) is True
    assert OperatorSupport(denied).is_node_supported({}, node) is False


def test_operator_support_ignores_undeclared_keywords():
    node, target = _value_node()
    support = {target: ((None,), {"missing": (tp.int64,)})}
    assert OperatorSupport(support).is_node_supported({}, node) is True


def test_create_op_support_wraps_a_predicate():
    node, _ = _value_node()
    assert create_op_support(lambda _subs, n: n is node).is_node_supported({}, node)
    assert not create_op_support(lambda _subs, n: n is not node).is_node_supported({}, node)
    # The wrapper reports a plain boolean even when the predicate is truthy
    # but not a bool.
    assert create_op_support(lambda _subs, n: "yes").is_node_supported({}, node) is True


def test_chain_requires_every_predicate():
    node, target = _value_node()
    accept = OperatorSupport({target: None})
    reject = OperatorSupport({})
    assert chain(accept, accept).is_node_supported({}, node) is True
    assert chain(accept, reject).is_node_supported({}, node) is False


def test_any_chain_accepts_one_predicate():
    node, target = _value_node()
    accept = OperatorSupport({target: None})
    reject = OperatorSupport({})
    assert any_chain(reject, accept).is_node_supported({}, node) is True
    assert any_chain(reject, reject).is_node_supported({}, node) is False


def test_decline_if_node_in_names():
    node, _ = _value_node()
    assert OpSupports.decline_if_node_in_names({node.name}).is_node_supported({}, node) is False
    assert OpSupports.decline_if_node_in_names(set()).is_node_supported({}, node) is True


def test_decline_if_input_dtype():
    node, _ = _value_node()
    assert OpSupports.decline_if_input_dtype(tp.float32).is_node_supported({}, node) is False
    assert OpSupports.decline_if_input_dtype(tp.int64).is_node_supported({}, node) is True


# --- shared inspection helpers ---------------------------------------------------


def test_get_acc_ops_name_for_strings_functions_classes_and_instances():
    assert get_acc_ops_name("already.qualified") == "already.qualified"
    assert get_acc_ops_name(operator.add) == "_operator.add"
    name = get_acc_ops_name(tp.nn.ReLU)
    assert name.endswith(".ReLU") and name.startswith("tensorplay.")
    instance = get_acc_ops_name(tp.nn.ReLU())
    assert instance == name


def test_get_node_target_resolves_each_callable_kind():
    gm, call = _linear_module_graph()
    assert get_node_target({"lin": gm.lin}, call) == get_acc_ops_name(tp.nn.Linear)
    method_graph = Graph()
    placeholder = method_graph.create_node("placeholder", "x")
    method = method_graph.create_node("call_method", "relu", (placeholder,))
    method_graph.output((method,))
    assert get_node_target({}, method) == "relu"
    function = _trace(lambda x: operator.mul(x, 2.0)).graph.nodes[1]
    assert get_node_target({}, function) == "_operator.mul"


def test_get_node_target_rejects_nodes_without_a_callable():
    gm = _trace(lambda x: x)
    with pytest.raises(AssertionError, match="expected a callable node"):
        get_node_target({}, gm.graph.nodes[0])
    with pytest.raises(TypeError, match="method targets must be strings"):
        get_node_target({}, SimpleNamespace(op="call_method", target=1234))
    with pytest.raises(TypeError, match="module targets must be strings"):
        get_node_target({}, SimpleNamespace(op="call_module", target=1234))


def test_is_node_output_tensor_reads_meta_then_declared_type():
    graph = Graph()
    bare = graph.create_node("placeholder", "x")
    assert is_node_output_tensor(bare) is False
    bare.meta["val"] = tp.ones(3)
    assert is_node_output_tensor(bare) is True
    record = graph.create_node("placeholder", "y")
    record.meta["tensor_meta"] = SimpleNamespace(shape=(3,))
    assert is_node_output_tensor(record) is True
    typed = graph.create_node("placeholder", "z")
    typed.type = tp.Tensor
    assert is_node_output_tensor(typed) is True
    scalar = graph.create_node("placeholder", "n")
    scalar.type = int
    assert is_node_output_tensor(scalar) is False


def test_stable_topological_sort_keeps_a_valid_graph_in_place():
    gm = _trace(lambda x: operator.sub(operator.mul(operator.add(x, 1.0), 2.0), 1.0))
    names = [node.name for node in gm.graph.nodes]
    result = stable_topological_sort(gm)
    assert result is gm
    assert [node.name for node in gm.graph.nodes] == names
    assert [float(item) for item in gm(tp.tensor([1.0]))] == [3.0]


def test_stable_topological_sort_orders_a_node_subset():
    gm = _trace(lambda x: operator.sub(operator.mul(operator.add(x, 1.0), 2.0), 1.0))
    ordered = stable_topological_sort(list(reversed(list(gm.graph.nodes))))
    assert [node.name for node in ordered] == [node.name for node in gm.graph.nodes]


def test_legalize_graph_rebuilds_in_dependency_order():
    gm = _trace(lambda x: operator.sub(operator.mul(operator.add(x, 1.0), 2.0), 1.0))
    names = [node.name for node in gm.graph.nodes]
    result = legalize_graph(gm)
    assert result is gm
    assert [node.name for node in gm.graph.nodes] == names
    gm.graph.lint()
    assert [float(item) for item in gm(tp.tensor([1.0]))] == [3.0]


# --- canonical naming -----------------------------------------------------------


def _shuffled_names_graph():
    graph = Graph()
    placeholder = graph.create_node("placeholder", "x")
    add = graph.create_node("call_function", operator.add, (placeholder, 1.0), name="foo")
    mul = graph.create_node("call_function", operator.mul, (add, 2.0), name="bar")
    graph.output((mul,))
    return GraphModule({}, graph)


def test_rename_nodes_to_canonical_reports_and_applies_renames():
    gm = _shuffled_names_graph()
    assert [node.name for node in gm.graph.nodes] == ["x", "foo", "bar", "output"]
    renamed = rename_nodes_to_canonical(gm.graph)
    assert renamed == {"foo": "add", "bar": "mul"}
    assert [node.name for node in gm.graph.nodes] == ["x", "add", "mul", "output"]
    # Code is regenerated on demand, so the stale text still holds old names.
    assert "foo" in gm.code
    gm.recompile()
    assert "add = x + 1.0" in gm.code


def test_rename_nodes_to_canonical_can_skip_operations():
    gm = _shuffled_names_graph()
    renamed = rename_nodes_to_canonical(gm.graph, skip_ops=frozenset({"call_function"}))
    assert renamed == {}
    assert [node.name for node in gm.graph.nodes] == ["x", "foo", "bar", "output"]


# --- lowering attributes ----------------------------------------------------------


def test_extract_attrs_for_lowering_reads_known_modules():
    linear = tp.nn.Linear(3, 4)
    attrs = extract_attrs_for_lowering(linear)
    assert attrs["name"].endswith(".Linear")
    assert attrs["weight"] is linear.weight
    assert attrs["bias"] is linear.bias
    relu = tp.nn.ReLU(inplace=True)
    assert extract_attrs_for_lowering(relu) == {
        "name": extract_attrs_for_lowering(tp.nn.ReLU())["name"],
        "inplace": True,
    }


def test_extract_attrs_for_lowering_rejects_unknown_modules():
    with pytest.raises(RuntimeError, match="no lowering attribute specification"):
        extract_attrs_for_lowering(tp.nn.Sigmoid())


def test_default_matching_returns_the_name():
    assert default_matching("Linear", 1) == "Linear"
    assert default_matching("Linear", 99) == "Linear"


def test_lift_lowering_attrs_attaches_to_module_calls_only():
    gm, call = _linear_module_graph()
    lift_lowering_attrs_to_nodes(gm)
    attrs = call.meta["attrs_for_lowering"]
    assert attrs["name"] == "tensorplay.nn.modules.linear.Linear"
    assert attrs["weight"].shape == (4, 3)
    assert all("attrs_for_lowering" not in node.meta for node in gm.graph.nodes if node is not call)


def test_lift_lowering_attrs_reports_missing_or_unknown_modules():
    gm, _ = _module_graph(
        None,
        lambda graph, placeholder: graph.create_node("call_module", "ghost", (placeholder,)),
    )
    with pytest.raises(RuntimeError, match="missing module target 'ghost'"):
        lift_lowering_attrs_to_nodes(gm)
    gm, _ = _module_graph(
        {"sigm": tp.nn.Sigmoid()},
        lambda graph, placeholder: graph.create_node("call_module", "sigm", (placeholder,)),
    )
    with pytest.raises(RuntimeError, match="no lowering attribute specification"):
        lift_lowering_attrs_to_nodes(gm)


# --- splitting helpers --------------------------------------------------------------


def test_getattr_recursive_walks_modules_and_plain_attributes():
    outer = _Outer()
    assert getattr_recursive(outer, "inner") is outer.inner
    assert getattr_recursive(outer, "inner.lin") is outer.inner.lin
    assert getattr_recursive(outer, "inner.lin.weight") is outer.inner.lin.weight
    assert getattr_recursive(outer, "scale") == 3
    assert getattr_recursive(outer, "missing") is None
    assert getattr_recursive(outer, "inner.missing") is None


def test_setattr_recursive_writes_through_nesting():
    outer = _Outer()
    setattr_recursive(outer, "scale", 5)
    assert outer.scale == 5
    setattr_recursive(outer, "inner.lin.bias", tp.nn.Parameter(tp.zeros(2)))
    assert outer.inner.lin.bias.shape == (2,)
    with pytest.raises(AttributeError, match="missing parent attribute 'missing'"):
        setattr_recursive(outer, "missing.deep", 1)


def test_holder_module_exposes_container_views():
    outer = _Outer()
    holder = HolderModule({"a": outer, "t": tp.ones(2)})
    assert list(dict(holder.named_children())) == ["a"]
    assert len(list(holder.children())) == 1
    assert [name for name, _ in holder.named_modules()] == ["", "a", "a.inner", "a.inner.lin"]
    assert holder.t.shape == (2,)
    holder.add_module("m", _Inner())
    assert list(dict(holder.named_children())) == ["a", "m"]


def test_component_starts_empty():
    component = Component(graph=Graph(), order=0, name="part")
    assert component.input_placeholders == []
    assert component.getattr_maps == {}
    assert component.constructor_args == []
    assert component.gm is None
    assert component.nodes == []


# --- transform observation -----------------------------------------------------------


def test_observer_records_created_and_erased_nodes():
    gm = _trace(lambda x: operator.add(operator.mul(x, 2.0), 3.0))
    before_count = GraphTransformObserver.get_current_pass_count()
    with GraphTransformObserver(gm, "trim") as observer:
        mul = [node for node in gm.graph.nodes if node.op == "call_function"][0]
        add = list(mul.users)[0]
        add.args = (mul.args[0], add.args[1])
        mul.graph.erase_node(mul)
    assert observer.erased_nodes == {"mul"}
    assert observer.created_nodes == set()
    assert GraphTransformObserver.get_current_pass_count() == before_count + 1


def test_observer_skips_bookkeeping_when_the_callback_raises():
    gm = _trace(lambda x: x * 2.0)
    with pytest.raises(ValueError, match="boom"):
        with GraphTransformObserver(gm, "boom") as observer:
            raise ValueError("boom")
    assert observer.created_nodes == set()
    assert observer.erased_nodes == set()


def test_observer_wraps_pass_callables():
    gm = _trace(lambda x: x * 2.0)

    def append_relu(module):
        graph = module.graph
        with graph.inserting_after(graph.nodes[-2]):
            relu = graph.create_node("call_function", tp.nn.functional.relu, (graph.nodes[-2],))
        graph.output_node.args = (relu,)
        graph.lint()
        return "done"

    observer = GraphTransformObserver(gm, "append_relu")
    assert observer.apply_gm_pass(append_relu) == "done"
    assert observer.created_nodes == {"relu"}
    graph_observer = GraphTransformObserver(gm, "again")
    assert graph_observer.apply_graph_pass(lambda graph: "graph") == "graph"
