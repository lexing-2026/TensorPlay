"""Experimental graph rewrites that trade several operations for one: merging
matrix products that share an operand, and lifting constant regions out of the
main graph so they are evaluated once.

Both transforms are structure-driven, so the tests check the shape of the
rewritten graph, the values it still produces, and the cases each transform
declines.
"""

import operator

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphModule, symbolic_trace
from tensorplay.graph.experimental.const_fold import (
    FoldedGraphModule,
    get_unique_attr_name_in_module,
    split_const_subgraphs,
)
from tensorplay.graph.experimental.merge_matmul import (
    are_nodes_independent,
    may_depend_on,
    merge_matmul,
    split_result_tensors,
)


def _ops(gm):
    return [(node.name, getattr(node.target, "__name__", node.target)) for node in gm.graph.nodes]


def _matmul_count(gm):
    return sum(
        1
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target in {tp.matmul, operator.matmul}
    )


def _floats(value):
    return [float(item) for item in value.reshape(-1)]


class _SharedOperand(tp.nn.Module):
    """Two products that share their right operand and read distinct inputs."""

    def __init__(self):
        super().__init__()
        self.c = tp.randn(4, 5)

    def forward(self, x, y):
        return x @ self.c + y @ self.c


class _DistinctOperands(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.c = tp.randn(4, 5)
        self.d = tp.randn(4, 5)

    def forward(self, x, y):
        return x @ self.c + y @ self.d


class _ConstantRoot(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = tp.tensor([1.0, 2.0])
        self.w2 = tp.tensor([3.0, 4.0])


def _constant_graph():
    graph = Graph()
    placeholder = graph.create_node("placeholder", "x")
    w1 = graph.create_node("get_attr", "w1")
    w2 = graph.create_node("get_attr", "w2")
    total = graph.create_node("call_function", operator.add, (w1, w2))
    product = graph.create_node("call_function", operator.mul, (placeholder, total))
    graph.output((product,))
    return GraphModule(_ConstantRoot(), graph)


# --- dependency probing ------------------------------------------------------------


def test_may_depend_on_a_node_itself():
    gm = symbolic_trace(lambda x: x.exp())
    node = gm.graph.nodes[1]
    assert may_depend_on(node, node) is True


def test_may_depend_on_reaches_upstream_but_not_downstream():
    gm = symbolic_trace(lambda x: (x.exp() * 2.0).sum())
    placeholder, exp, mul = gm.graph.nodes[0], gm.graph.nodes[1], gm.graph.nodes[2]
    assert may_depend_on(mul, placeholder) is True
    assert may_depend_on(mul, exp) is True
    assert may_depend_on(placeholder, mul) is False
    assert may_depend_on(exp, mul) is False


def test_may_depend_on_a_placeholder_has_no_inputs():
    gm = symbolic_trace(lambda x: x.exp())
    get_attr = gm.graph.nodes[-2]
    assert may_depend_on(gm.graph.nodes[0], get_attr) is False


def test_may_depend_on_stops_at_the_search_depth():
    gm = symbolic_trace(lambda x: (x.exp() * 2.0).sum())
    placeholder, mul = gm.graph.nodes[0], gm.graph.nodes[2]
    # Exhausting the budget reports a possible dependency instead of missing
    # one.
    assert may_depend_on(mul, placeholder, search_depth=0) is True


def test_are_nodes_independent():
    gm = symbolic_trace(lambda x: (x.exp(), x.sum()))
    placeholder, exp, total = gm.graph.nodes[0], gm.graph.nodes[1], gm.graph.nodes[2]
    # Siblings built from the same input do not depend on each other, while
    # a node and its producer do.
    assert are_nodes_independent([exp, total]) is True
    assert are_nodes_independent([placeholder, exp]) is False


# --- matrix product merging -----------------------------------------------------------


def test_merge_matmul_turns_two_products_into_one():
    gm = symbolic_trace(_SharedOperand())
    sample = tp.ones(3, 4)
    expected = _floats(gm(sample, sample))
    result = merge_matmul(gm)
    assert result is gm
    assert _matmul_count(gm) == 1
    ops = [name for name, _ in _ops(gm)]
    assert "cat" in ops and "split_result_tensors" in ops
    assert any(name.startswith("getitem") for name in ops)
    gm.graph.lint()
    assert _floats(gm(sample, sample)) == expected


def test_merge_matmul_is_idempotent():
    gm = symbolic_trace(_SharedOperand())
    merge_matmul(gm)
    ops = _ops(gm)
    merge_matmul(gm)
    assert _ops(gm) == ops


def test_merge_matmul_keeps_products_with_distinct_operands():
    gm = symbolic_trace(_DistinctOperands())
    before = _ops(gm)
    merge_matmul(gm)
    assert _matmul_count(gm) == 2
    assert [name for name, _ in _ops(gm)] == [name for name, _ in before]


def test_merge_matmul_still_merges_products_with_dependent_operands():
    class Dependent(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.c = tp.randn(4, 5)

        def forward(self, x):
            return x.exp() @ self.c + x @ self.c

    gm = symbolic_trace(Dependent())
    sample = tp.ones(3, 4)
    expected = _floats(gm(sample))
    merge_matmul(gm)
    # The products themselves do not consume each other, so one merged product
    # computed after both operands is sound.
    assert _matmul_count(gm) == 1
    assert "cat" in [name for name, _ in _ops(gm)]
    assert _floats(gm(sample)) == expected


def test_split_result_tensors_splits_by_leading_dimension():
    value = tp.randn(5, 2)
    parts = split_result_tensors(value, [tp.randn(3, 2), tp.randn(2, 2)])
    assert isinstance(parts, tuple)
    assert [tuple(part.shape) for part in parts] == [(3, 2), (2, 2)]


# --- constant folding -----------------------------------------------------------------


def test_split_const_subgraphs_replaces_the_constant_region():
    gm = _constant_graph()
    folded = split_const_subgraphs(gm)
    assert isinstance(folded, FoldedGraphModule)
    assert folded.const_folded_attrs_name == "_constant_values"
    assert folded.const_subgraph_module is not None
    # The addition disappeared; the product reads the folded attribute.
    assert [name for name, _ in _ops(gm)] == ["x", "_constant_values", "mul", "output"]
    assert folded.has_folding_been_run is False


def test_split_const_subgraphs_folds_on_first_call_only():
    gm = _constant_graph()
    folded = split_const_subgraphs(gm)
    sample = tp.tensor([1.0, 1.0])
    assert _floats(folded(tp.tensor([1.0, 1.0]))[0]) == [4.0, 6.0]
    assert folded.has_folding_been_run is True
    assert getattr(folded.root, "_constant_values").shape == (2,)
    # Folding writes the value once; evaluating the region again is refused.
    with pytest.raises(RuntimeError, match="constant folding has already run"):
        folded.run_folding()
    assert _floats(folded(sample)[0]) == [4.0, 6.0]


def test_split_const_subgraphs_without_constants_is_a_plain_module():
    gm = symbolic_trace(lambda x: x * 2.0)
    folded = split_const_subgraphs(gm)
    assert folded.const_subgraph_module is None
    assert folded.const_folded_attrs_name is None
    assert folded.has_folding_been_run is False
    assert _floats(folded(tp.ones(2))) == [2.0, 2.0]
    assert folded.has_folding_been_run is True


def test_split_const_subgraphs_honours_the_skip_predicate():
    gm = _constant_graph()
    before = _ops(gm)
    folded = split_const_subgraphs(gm, skip_folding_node_fn=lambda node: True)
    assert folded.const_subgraph_module is None
    assert _ops(gm) == before
    assert _floats(folded(tp.tensor([1.0, 1.0]))[0]) == [4.0, 6.0]


def test_folded_module_without_a_region_marks_itself_run():
    gm = symbolic_trace(lambda x: x * 2.0)
    folded = FoldedGraphModule(gm.root, gm.graph)
    folded.run_folding()
    assert folded.has_folding_been_run is True
    # Nothing to fold, so repeating the request is harmless.
    folded.run_folding()
    assert folded.has_folding_been_run is True


def test_get_unique_attr_name_sanitises_and_avoids_collisions():
    gm = symbolic_trace(lambda x: x)
    assert get_unique_attr_name_in_module(gm, "1 bad-name") == "_1_bad_name"
    assert get_unique_attr_name_in_module(gm, "") == "constant"
    assert get_unique_attr_name_in_module(gm, "fresh") == "fresh"

    class Occupied(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.boom = tp.ones(2)

        def forward(self, x):
            return x + self.boom

    busy = symbolic_trace(Occupied())
    assert get_unique_attr_name_in_module(busy, "boom") == "boom_1"
    busy.root.boom_1 = tp.ones(2)
    assert get_unique_attr_name_in_module(busy, "boom") == "boom_2"
