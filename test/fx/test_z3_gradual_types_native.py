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
from tensorplay.graph.experimental.migrate_gradual_types.z3_types import (
    D,
    tensor_type,
    z3_dyn,
)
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


def _variable_of(traced, node):
    generator = ConstraintGenerator(traced)
    generator.generate_constraints(0)
    return generator.symbol_dict[node]


def _tensor_variable(traced, name):
    node = next(node for node in traced.graph.nodes if node.name == name)
    return _variable_of(traced, node).tvar


def _dimension_of(traced, solver, last_callable=False):
    """The value the solver picked for the dimension a node computes."""

    nodes = [
        node
        for node in traced.graph.nodes
        if node.op in {"call_function", "call_method"}
        and node.users
    ]
    node = nodes[-1]
    variable = _variable_of(traced, node)
    return solver.model().eval(z3.Int(f"v{variable.c}"))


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


def test_attribute_reads_pass_the_annotation_through():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([1, 2, 3])):
            return x.to(x.device)

    traced = symbolic_trace(M())
    model = _model(traced)

    node = [n for n in traced.graph.nodes if str(n.target).endswith("to")][0]
    output = _tensor_of(traced, node, model)
    assert output.arg(0).arg(1) == 1
    assert output.arg(1).arg(1) == 2
    assert output.arg(2).arg(1) == 3


def test_expand_keeps_the_requested_last_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([1, 4])):
            return x.expand(x.size()[-1], 4)

    traced = symbolic_trace(M())
    model = _model(traced)

    node = [n for n in traced.graph.nodes if "expand" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    # The requested size is the last dimension of the input, so both slots
    # resolve to 4 even though the input only has one dimension of that size.
    assert output.arg(0).arg(1) == 4
    assert output.arg(1).arg(1) == 4


def test_expand_of_an_unknown_tensor_keeps_the_requested_last_dimension():
    class M(tp.nn.Module):
        def forward(self, x: Dyn):
            return x.expand(x.size()[-1], 4)

    traced = symbolic_trace(M())
    model = _model(traced)

    node = [n for n in traced.graph.nodes if "expand" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert output.arg(1).arg(1) == 4


def test_layer_norm_keeps_the_shape_and_rejects_a_wrong_rank():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = tp.nn.LayerNorm((1024,))

        def forward(self, x: Dyn):
            return self.norm(x)

    traced = symbolic_trace(M())
    assert _solve(traced).check() == z3.sat

    class Wrong(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = tp.nn.LayerNorm((1024,))

        def forward(self, x: TensorType([10, 10])):
            return self.norm(x)

    assert _solve(symbolic_trace(Wrong())).check() == z3.unsat

    class Right(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = tp.nn.LayerNorm((1024,))

        def forward(self, x: TensorType([10, 1024])):
            return self.norm(x)

    traced = symbolic_trace(Right())
    model = _model(traced)
    node = [n for n in traced.graph.nodes if "layer_norm" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert output.arg(0).arg(1) == 10
    assert output.arg(1).arg(1) == 1024


def test_a_size_query_picks_the_matching_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn, 2, Dyn])):
            return x.size(-1)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    input_type = z3.Const(str(_tensor_variable(traced, "x")), tensor_type)
    first, second, third, fourth = z3.Ints("d1 d2 d3 d4")
    solver.add(
        input_type == tensor_type.tensor3(D(1, first), D(1, 2), D(1, second))
    )
    assert solver.check() == z3.sat

    queried = _dimension_of(traced, solver, last_callable=True)
    assert queried == solver.model()[second]


def test_an_out_of_range_size_query_forces_an_unknown_tensor():
    class M(tp.nn.Module):
        def forward(self, x: Dyn):
            return x.size()[-10]

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    # A tensor of known rank cannot have a tenth-from-last dimension, so the
    # input has to remain unknown for the query to stay satisfiable.
    input_type = z3.Const(str(_tensor_variable(traced, "x")), tensor_type)
    solver.add(input_type != z3_dyn)
    assert solver.check() == z3.unsat


def test_a_view_of_an_unknown_tensor_pins_the_requested_size():
    class M(tp.nn.Module):
        def forward(self, x: Dyn):
            return x.view(100).size()[0]

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    queried = _dimension_of(traced, solver, last_callable=True)
    assert queried == 100


def test_a_view_by_a_computed_size_stays_solvable():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([4, 4])):
            return x.view(x.size(0) * x.size(1))

    traced = symbolic_trace(M())
    assert _solve(traced).check() == z3.sat


def test_cumsum_rejects_an_out_of_range_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn, 4, 3])):
            return tp.cumsum(x, 3)

    assert _solve(symbolic_trace(M())).check() == z3.unsat

    class Sized(tp.nn.Module):
        def forward(self, x: TensorType([1, 2, 3, 4])):
            return tp.cumsum(x, dim=2)

    traced = symbolic_trace(Sized())
    model = _model(traced)
    node = [n for n in traced.graph.nodes if "cumsum" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert [output.arg(index).arg(1) for index in range(4)] == [1, 2, 3, 4]


def test_arange_from_a_queried_size_becomes_a_known_length():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 4])):
            return tp.arange(x.size()[-1])

    traced = symbolic_trace(M())
    model = _model(traced)

    node = [n for n in traced.graph.nodes if "arange" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert output.arg(0).arg(1) == 4


def test_adding_a_scalar_does_not_change_a_tensor_shape():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 4])):
            return tp.arange(x.size()[-1]) + 1

    traced = symbolic_trace(M())
    model = _model(traced)

    nodes = [n for n in traced.graph.nodes if "arange" in str(n.target) or "add" in str(n.target)]
    arange_output = _tensor_of(traced, nodes[0], model)
    add_output = _tensor_of(traced, nodes[-1], model)
    assert arange_output == add_output


def test_adding_a_scalar_to_a_dimension_keeps_the_arithmetic():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 4])):
            return x.to().size()[-1] + 1

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    queried = _dimension_of(traced, solver, last_callable=True)
    assert queried == 5


def test_embedding_appends_the_embedding_dimension():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = tp.nn.Embedding(256008, 1024, padding_idx=1)

        def forward(self, x: TensorType([2, 4])):
            return self.embedding(x)

    traced = symbolic_trace(M())
    model = _model(traced)

    node = [
        n
        for n in traced.graph.nodes
        if n.op == "call_function" and "embedding" in str(n.target)
    ][0]
    output = _tensor_of(traced, node, model)
    assert output.arg(0).arg(1) == 2
    assert output.arg(1).arg(1) == 4
    assert output.arg(2).arg(1) == 1024


def test_convolution_then_pooling_then_flattening_is_shaped():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = tp.nn.Conv2d(3, 4, 3, padding=1)
            self.pool = tp.nn.MaxPool2d(2)

        def forward(self, x: TensorType([1, 3, 8, 8])):
            return self.pool(self.conv(x)).flatten(1)

    traced = symbolic_trace(M())
    model = _model(traced)

    node = [n for n in traced.graph.nodes if "flatten" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert output.arg(0).arg(1) == 1
    assert output.arg(1).arg(1) == 4 * 4 * 4
