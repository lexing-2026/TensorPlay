"""Annotation and in-place rewriting passes: indexing metadata, per-node values,
and the safety rules that decide when a binary may mutate its operand.

The passes here are consumed by later stages (fusion, lowering, memory
planning), so the tests describe the metadata they publish and the conditions
under which they refuse a rewrite rather than a particular backend.
"""

import operator
import typing


import tensorplay as tp
from tensorplay.graph import Graph, symbolic_trace
from tensorplay.graph.passes.annotate_getitem_nodes import annotate_getitem_nodes
from tensorplay.graph.passes.fake_tensor_prop import FakeTensorProp, TensorMetadata
from tensorplay.graph.passes.reinplace import reinplace


def _getitem_graph(producer_type, index):
    graph = Graph()
    placeholder = graph.create_node("placeholder", "value")
    placeholder.type = producer_type
    getitem = graph.create_node("call_function", operator.getitem, (placeholder, index))
    graph.output((getitem,))
    return graph, getitem


def _ops(gm):
    return [(node.name, getattr(node.target, "__name__", node.target)) for node in gm.graph.nodes]


# --- getitem annotation -------------------------------------------------------


def test_getitem_on_a_tuple_takes_the_element_type():
    graph, getitem = _getitem_graph(tuple[int, str], 1)
    annotate_getitem_nodes(graph)
    assert getitem.type is str
    assert getitem.meta["getitem_index"] == 1


def test_getitem_on_a_variable_length_tuple_takes_the_element_type():
    graph, getitem = _getitem_graph(tuple[int, ...], 3)
    annotate_getitem_nodes(graph)
    assert getitem.type is int
    assert getitem.meta["getitem_index"] == 3


def test_getitem_beyond_the_tuple_leaves_the_type_unknown():
    graph, getitem = _getitem_graph(tuple[int, str], 5)
    annotate_getitem_nodes(graph)
    assert getitem.type is None
    # No type means no index annotation either.
    assert "getitem_index" not in getitem.meta


def test_getitem_on_a_list_takes_the_element_type():
    graph, getitem = _getitem_graph(list[str], 0)
    annotate_getitem_nodes(graph)
    assert getitem.type is str
    assert getitem.meta["getitem_index"] == 0


def test_getitem_on_a_named_tuple_reads_the_field_annotation():
    class Record(typing.NamedTuple):
        first: int
        second: str

    graph, getitem = _getitem_graph(Record, "second")
    annotate_getitem_nodes(graph)
    assert getitem.type is str
    assert getitem.meta["getitem_index"] == "second"


def test_getitem_annotation_skips_untyped_producers_and_other_nodes():
    graph = Graph()
    untyped = graph.create_node("placeholder", "value")
    getitem = graph.create_node("call_function", operator.getitem, (untyped, 0))
    add = graph.create_node("call_function", operator.add, (getitem, 1.0))
    graph.output((add,))
    annotate_getitem_nodes(graph)
    assert getitem.type is None
    assert "getitem_index" not in getitem.meta
    assert "getitem_index" not in add.meta


def test_getitem_annotation_skips_a_literal_producer():
    graph = Graph()
    add = graph.create_node("call_function", operator.add, ((1, "tag"), 0))
    graph.output((add,))
    annotate_getitem_nodes(graph)
    assert add.type is None
    assert "getitem_index" not in add.meta


# --- value propagation ----------------------------------------------------------


def test_fake_tensor_prop_attaches_values_to_every_computed_node():
    gm = symbolic_trace(lambda x: (x * 2.0, x.sum()))
    outputs = FakeTensorProp(gm).run(tp.ones(2, 2))
    assert isinstance(outputs, tuple) and len(outputs) == 2
    for node in gm.graph.nodes[:-1]:
        assert node.meta["val"] is not None
        assert node.meta["tensor_meta"] is not None
        assert node.meta["tensor_shape"] == node.meta["tensor_meta"].shape
    # The region output holds a tuple, which carries a value but no tensor
    # metadata.
    assert gm.graph.nodes[-1].meta["val"] == outputs
    assert gm.graph.nodes[-1].meta.get("tensor_meta") is None


def test_fake_tensor_prop_metadata_fields():
    gm = symbolic_trace(lambda x: x * 2.0)
    FakeTensorProp(gm).run(tp.ones(2, 3))
    metadata = gm.graph.nodes[1].meta["tensor_meta"]
    assert isinstance(metadata, TensorMetadata)
    assert metadata.shape == (2, 3)
    assert metadata.dtype == tp.float32
    assert metadata.requires_grad is False
    assert metadata.stride == (3, 1)
    assert TensorMetadata._fields == (
        "shape",
        "dtype",
        "requires_grad",
        "stride",
        "memory_format",
    )


def test_fake_tensor_prop_records_a_scalar_shape():
    gm = symbolic_trace(lambda x: x.sum())
    FakeTensorProp(gm).run(tp.ones(2, 2))
    sum_node = gm.graph.nodes[1]
    assert sum_node.meta["tensor_shape"] == ()
    assert sum_node.meta["tensor_meta"].stride == ()


def test_fake_tensor_prop_values_match_a_direct_call():
    gm = symbolic_trace(lambda x: x * 2.0)
    sample = tp.tensor([[1.0, 2.0], [3.0, 4.0]])
    outputs = FakeTensorProp(gm).run(sample)
    direct = gm(sample)
    assert [float(item) for item in outputs.reshape(-1)] == [
        float(item) for item in direct.reshape(-1)
    ]


# --- in-place rewriting -----------------------------------------------------------


def test_reinplace_rewrites_a_binary_reading_a_computed_value():
    gm = symbolic_trace(lambda x: x.exp() * 2.0)
    result = reinplace(gm, tp.ones(3))
    assert result is gm
    assert _ops(gm)[1:3] == [("exp", "exp"), ("mul", "mul_")]
    # The rewritten node mutates the producer, so the region returns it.
    assert "exp.mul_(2.0)" in gm.code
    direct = tp.ones(3).exp() * 2.0
    got = gm(tp.ones(3))
    assert [float(item) for item in got] == [float(item) for item in direct]


def test_reinplace_leaves_operations_reading_an_input_alone():
    gm = symbolic_trace(lambda x: x + x * 2.0)
    reinplace(gm, tp.ones(3))
    # Both arithmetic nodes read the placeholder first, which the caller still
    # owns and may observe.
    assert _ops(gm) == [("x", "x"), ("mul", "mul"), ("add", "add"), ("output", "output")]
    assert [float(item) for item in gm(tp.ones(3))] == [3.0, 3.0, 3.0]


def test_reinplace_requires_a_single_later_use():
    gm = symbolic_trace(lambda x: (lambda t: t * 2.0 + t)(x.exp()))
    reinplace(gm, tp.ones(3))
    ops = _ops(gm)
    # ``exp`` feeds two nodes, so neither may mutate it; the following add
    # reads a single-use product and can rewrite instead.
    assert ("mul", "mul") in ops
    assert ("add", "add_") in ops


def test_reinplace_tolerates_a_later_view():
    gm = symbolic_trace(lambda x: (lambda t: (t.reshape(3, 1), t * 2.0)[1])(x.exp()))
    reinplace(gm, tp.ones(3))
    ops = _ops(gm)
    assert ("mul", "mul_") in ops
    # The view became dead once its result stopped being used.
    assert all(name != "reshape" for name, _ in ops)


def test_reinplace_tolerates_a_later_getitem():
    gm = symbolic_trace(lambda x: (lambda t: (t[0], t * 2.0)[1])(x.exp()))
    reinplace(gm, tp.ones(3))
    assert ("mul", "mul_") in _ops(gm)


def test_reinplace_refuses_when_the_result_shape_changes():
    gm = symbolic_trace(lambda x: x.sum() * x)
    reinplace(gm, tp.ones(3))
    # The product broadcasts the scalar, so mutating the scalar cannot hold
    # the result.
    assert ("mul", "mul") in _ops(gm)


def test_reinplace_leaves_an_in_place_method_untouched():
    gm = symbolic_trace(lambda x: x.relu_())
    before = _ops(gm)
    reinplace(gm)
    assert _ops(gm) == before


def test_reinplace_without_samples_still_rewrites_by_structure():
    gm = symbolic_trace(lambda x: x.exp() * 2.0)
    reinplace(gm)
    assert ("mul", "mul_") in _ops(gm)
