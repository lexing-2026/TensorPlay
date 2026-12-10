"""Partition fusion primitives: ordering, admission, extraction and splicing.

These are the mechanics every partitioning pass sits on, so the tests drive
them directly on small graphs and check the rewritten module still computes the
same values.
"""

import inspect
import operator

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphModule, symbolic_trace
from tensorplay.graph.passes.utils.fuser_utils import (
    erase_nodes,
    fuse_as_graphmodule,
    fuse_by_partitions,
    insert_subgm,
    legalize_graph,
    topo_sort,
    validate_partition,
)

_SIGNATURE = inspect.Signature(
    [inspect.Parameter("x", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
)


class _Root(tp.nn.Module):
    pass


def _products():
    """``a * 2 + b * 3`` with two independent products."""
    return symbolic_trace(
        lambda a, b: operator.add(operator.mul(a, 2.0), operator.mul(b, 3.0))
    )


def _by_name(module, *names):
    lookup = {node.name: node for node in module.graph.nodes}
    return [lookup[name] for name in names]


def _splice(module, nodes, name, **kwargs):
    sub_gm, inputs, outputs = fuse_as_graphmodule(module, nodes, name, **kwargs)
    insert_subgm(module, sub_gm, inputs, outputs, nodes[-1])
    erase_nodes(module, nodes)
    legalize_graph(module)
    return sub_gm


# --- ordering and admission ---------------------------------------------------------------


def test_topo_sort_preserves_producer_order():
    module = _products()
    nodes = list(module.graph.nodes)
    assert [node.name for node in topo_sort(nodes)] == [node.name for node in nodes]
    # Ties are broken by input position, so a reversed subset still lists
    # producers before the consumers that read them.
    shuffled = topo_sort(list(reversed(nodes)))
    positions = {node: index for index, node in enumerate(shuffled)}
    for node in shuffled:
        for user in node.users:
            if user in positions:
                assert positions[node] < positions[user]


def test_topo_sort_rejects_a_cycle():
    graph = Graph()
    x = graph.placeholder("x")
    first = graph.call_function(operator.neg, (x,))
    second = graph.call_function(operator.neg, (first,))
    graph.output(second)
    first.args = (second,)
    with pytest.raises(AssertionError, match="dependency cycle"):
        topo_sort([first, second])


def test_validate_partition_rejects_a_cut_that_drops_an_intermediate():
    graph = Graph()
    x = graph.placeholder("x")
    neg = graph.call_function(operator.neg, (x,))
    absolute = graph.call_function(operator.abs, (neg,))
    squared = graph.call_function(operator.pow, (absolute, 2))
    graph.output(squared)
    # Leaving `absolute` out would need it both inside and outside.
    assert validate_partition([neg, squared]) is False
    assert validate_partition([neg, absolute, squared]) is True
    assert validate_partition([squared]) is True


# --- extraction -------------------------------------------------------------------------------


def test_fuse_as_graphmodule_exposes_the_boundaries():
    module = _products()
    nodes = _by_name(module, "mul", "mul_0")
    sub_gm, inputs, outputs = fuse_as_graphmodule(module, nodes, "pair")
    assert [node.name for node in inputs] == ["a", "b"]
    assert [node.name for node in outputs] == ["mul", "mul_0"]
    assert sub_gm.meta["fused_name"] == "pair"
    assert sub_gm.meta["original_inputs"] == tuple(inputs)
    assert [node.name for node in sub_gm.graph.nodes] == [
        "a",
        "b",
        "mul",
        "mul_0",
        "output",
    ]
    assert sub_gm(tp.ones(2), tp.ones(2))[0].sum().item() == pytest.approx(4.0)


def test_fuse_as_graphmodule_rejects_bad_partitions():
    module = _products()
    with pytest.raises(ValueError, match="empty partition"):
        fuse_as_graphmodule(module, [], "none")

    other = symbolic_trace(lambda value: value.exp())
    with pytest.raises(AssertionError, match="does not belong to the graph module"):
        fuse_as_graphmodule(module, [other.graph.nodes[0]], "foreign")


def test_single_output_partition_is_returned_directly():
    graph = Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_function(operator.neg, (x,)))
    module = GraphModule(_Root(), graph, _SIGNATURE)
    sub_gm, inputs, outputs = fuse_as_graphmodule(module, [graph.nodes[1]], "single")
    assert [node.name for node in inputs] == ["x"]
    assert len(outputs) == 1
    assert sub_gm.graph.output_node.args == (sub_gm.graph.nodes[1],)


def test_always_return_tuple_wraps_a_single_output():
    graph = Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_function(operator.neg, (x,)))
    module = GraphModule(_Root(), graph, _SIGNATURE)
    sub_gm, _, _ = fuse_as_graphmodule(
        module, [graph.nodes[1]], "single", always_return_tuple=True
    )
    assert isinstance(sub_gm.graph.output_node.args[0], tuple)


# --- splicing -----------------------------------------------------------------------------------


def test_splicing_replaces_the_partition_with_a_module_call():
    module = symbolic_trace(lambda x: x.exp().mul(2.0))
    _splice(module, _by_name(module, "exp"), "pair")
    assert [node.name for node in module.graph.nodes] == ["x", "pair", "mul", "output"]
    assert "self.pair(x)" in module.code
    assert module(tp.ones(4)).sum().item() == pytest.approx(2.718281828459045 * 2 * 4, rel=1e-6)


def test_splicing_multi_output_partition_inserts_getitems():
    module = symbolic_trace(lambda a, b: (operator.mul(a, 2.0), operator.mul(b, 3.0)))
    nodes = _by_name(module, "mul", "mul_0")
    _splice(module, nodes, "pair")
    assert any(node.op == "call_function" and node.target is operator.getitem for node in module.graph.nodes)
    got = module(tp.ones(2), tp.ones(2))
    assert [item.sum().item() for item in got] == [pytest.approx(4.0), pytest.approx(6.0)]


def test_submodule_names_avoid_existing_attributes():
    graph = Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_function(operator.neg, (x,)))
    root = _Root()
    root.fused_0 = "already taken"
    module = GraphModule(root, graph, _SIGNATURE)
    _splice(module, [graph.nodes[1]], "fused_0")
    assert [node.name for node in module.graph.nodes] == ["x", "fused_0_1", "output"]
    assert module(tp.tensor([1.0])).item() == pytest.approx(-1.0)


def test_fuse_by_partitions_handles_maps_and_prefixes():
    module = _products()
    first, second = _by_name(module, "mul", "mul_0")
    fused = fuse_by_partitions(module, [{first: 0}, {second: 1}], prefix="part_")
    assert fused is module
    assert [node.name for node in module.graph.nodes] == [
        "a",
        "b",
        "part_0",
        "part_1",
        "add",
        "output",
    ]
    assert module(tp.ones(2), tp.ones(2)).sum().item() == pytest.approx(10.0)


def test_fuse_by_partitions_skips_empty_entries():
    module = symbolic_trace(lambda x: x.exp())
    before = [node.name for node in module.graph.nodes]
    assert fuse_by_partitions(module, []) is module
    assert [node.name for node in module.graph.nodes] == before
