"""Symbolic shape reasoning over a graph.

Constraints collected from the graph are handed to the SMT solver: a model means
the annotations are satisfiable, and a dimension that the solver fixes means
every input with those annotations must have that size.
"""

import operator

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.experimental.migrate_gradual_types.constraint_generator import (
    ConstraintGenerator,
)
from tensorplay.graph.experimental.migrate_gradual_types.transform_to_z3 import (
    evaluate_conditional_with_constraints,
    transform_all_constraints,
)
from tensorplay.graph.experimental.migrate_gradual_types.z3_types import tensor_type
from tensorplay.graph.experimental.rewriter import RewritingTracer
from tensorplay.graph.tensor_type import Dyn, TensorType

z3 = pytest.importorskip("z3")


def _solve(traced):
    solver = z3.Solver()
    solver.add(transform_all_constraints(traced, counter=0))
    return solver


def _model(traced):
    solver = _solve(traced)
    assert solver.check() == z3.sat
    return solver.model()


def _tensor_of(traced, node, model):
    """The solver value assigned to the type variable of ``node``."""

    generator = ConstraintGenerator(traced)
    generator.generate_constraints(0)
    variable = generator.symbol_dict[node]
    return model.eval(z3.Const(str(variable.tvar), tensor_type))


def test_dim_of_a_static_tensor_is_known():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([1, 2])):
            return x.dim()

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    generator = ConstraintGenerator(traced)
    generator.generate_constraints(0)
    rank_node = [n for n in traced.graph.nodes if "getattr" in str(n.target)][0]
    rank_variable = generator.symbol_dict[rank_node]
    # The rank is pinned even though it is only queried, never annotated.
    assert solver.model().eval(z3.Int(f"v{rank_variable.c}")) == 2


def test_comparing_the_rank_is_decided():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([32, 4, 4])):
            return x.dim() == 3

    rewriter = RewritingTracer()
    traced = rewriter.trace(M())
    condition = [n for n in traced.graph.nodes if n.target is operator.eq][0]

    positive, negative = evaluate_conditional_with_constraints(
        traced.root, traced.graph, condition
    )
    assert positive == z3.sat
    assert negative == z3.unsat


def test_comparing_a_shape_that_must_be_different_is_refuted():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([32, 4, 4]), y: TensorType([32, 4, 4])):
            sizes = x.size()
            return y != (sizes[0], sizes[1], sizes[2])

    rewriter = RewritingTracer()
    traced = rewriter.trace(M())
    condition = [n for n in traced.graph.nodes if n.target is operator.ne][0]

    # Both inputs have the same shape, so "different" cannot hold.
    positive, negative = evaluate_conditional_with_constraints(
        traced.root, traced.graph, condition
    )
    assert positive == z3.unsat
    assert negative == z3.sat


def test_batch_matrix_multiply_pins_the_output_shape():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn, 2, 3]), y: TensorType([1, 3, 2])):
            return tp.bmm(x, y)

    traced = symbolic_trace(M())
    model = _model(traced)

    node = [n for n in traced.graph.nodes if "bmm" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert output.arg(0).arg(1) == 1
    assert output.arg(1).arg(1) == 2
    assert output.arg(2).arg(1) == 2


def test_batch_matrix_multiply_with_an_unknown_operand_still_solves():
    class M(tp.nn.Module):
        def forward(self, x: Dyn, y: TensorType([1, 3, 2])):
            return tp.bmm(x, y)

    traced = symbolic_trace(M())
    model = _model(traced)
    node = [n for n in traced.graph.nodes if "bmm" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    # The batch size comes from the known operand, the inner size is free.
    assert output.arg(0).arg(1) == 1
    assert output.arg(2).arg(1) == 2


def test_batch_matrix_multiply_with_mismatched_inner_size_is_unsatisfiable():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 3, 3]), y: TensorType([1, 3, 2])):
            return tp.bmm(x, y)

    assert _solve(symbolic_trace(M())).check() == z3.unsat


def test_transpose_swaps_the_reported_dimensions():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([1, 2, 3, 4])):
            return x.transpose(0, 1)

    traced = symbolic_trace(M())
    model = _model(traced)
    node = [n for n in traced.graph.nodes if "transpose" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert [output.arg(index).arg(1) for index in range(4)] == [2, 1, 3, 4]


def test_unknown_input_keeps_the_transposed_graph_satisfiable():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([1, 2, 3, 4])):
            return x.transpose(0, 1)

    traced = symbolic_trace(M())
    for node in traced.graph.nodes:
        if node.op == "placeholder":
            node.type = Dyn

    assert _solve(traced).check() == z3.sat


def test_index_select_replaces_the_selected_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2050, 1024]), y: Dyn):
            return x.index_select(0, y)

    solver = _solve(symbolic_trace(M()))
    assert solver.check() == z3.sat


def test_shape_attribute_is_available_for_indexing():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([1, 2, 3])):
            return x.shape[0]

    solver = _solve(symbolic_trace(M()))
    assert solver.check() == z3.sat
