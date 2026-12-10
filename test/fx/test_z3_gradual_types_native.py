"""Symbolic shape reasoning over a graph.

Constraints collected from the graph are handed to the SMT solver: a model means
the annotations are satisfiable, and a dimension that the solver fixes means
every input with those annotations must have that size.
"""

import operator

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.experimental.migrate_gradual_types.constraint import (
    BinConstraintT,
    DVar,
    T,
    TVar,
)
from tensorplay.graph.experimental.migrate_gradual_types.constraint_generator import (
    ConstraintGenerator,
)
from tensorplay.graph.experimental.migrate_gradual_types.constraint_transformation import (
    transform_constraint,
)
from tensorplay.graph.experimental.migrate_gradual_types.operation import (
    op_consistency,
    op_matching,
    op_precision,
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


def _call_node(traced, name):
    """The single node calling the function with this name."""

    return next(
        node
        for node in traced.graph.nodes
        if getattr(node.target, "__name__", str(node.target)) == name
    )


def _shape_of(traced, name):
    model = _model(traced)
    output = _tensor_of(traced, _call_node(traced, name), model)
    return [output.arg(index).arg(1).as_long() for index in range(output.num_args())]


def _conditional(module, name):
    """Solve the branch a comparison node selects and the one it rejects."""

    tracer = RewritingTracer()
    traced = tracer.trace(module)
    node = next(
        node
        for node in traced.graph.nodes
        if getattr(node.target, "__name__", "") == name
    )
    positive, negative = evaluate_conditional_with_constraints(
        tracer.root, traced.graph, node
    )
    return positive, negative


def _typed(traced, name):
    """The solver constant standing for the type of the placeholder ``name``."""

    return z3.Const(str(_tensor_variable(traced, name)), tensor_type)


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


@pytest.mark.parametrize(
    "left, right, satisfiable",
    [
        ([Dyn], [Dyn, Dyn], True),
        ([2], [3], False),
        ([1], [3, 4], True),
        ([2, 3], [3], True),
        ([2, 3], [4], False),
        ([2, 1], [1, 3], True),
    ],
)
def test_addition_broadcasts_or_is_rejected(left, right, satisfiable):
    class M(tp.nn.Module):
        def forward(self, x: TensorType(left), y: TensorType(right)):
            return tp.add(x, y)

    result = _solve(symbolic_trace(M())).check()
    assert (result == z3.sat) is satisfiable


@pytest.mark.parametrize(
    "left, right, expected",
    [
        ([1], [3, 4], [3, 4]),
        ([2, 3], [3], [2, 3]),
        ([2, 1], [1, 3], [2, 3]),
    ],
)
def test_addition_reports_the_broadcast_shape(left, right, expected):
    class M(tp.nn.Module):
        def forward(self, x: TensorType(left), y: TensorType(right)):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    model = _model(traced)
    node = [n for n in traced.graph.nodes if "add" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert [output.arg(index).arg(1) for index in range(len(expected))] == expected


def test_addition_of_two_unknown_tensors_stays_satisfiable():
    class M(tp.nn.Module):
        def forward(self, x: Dyn, y: Dyn):
            return tp.add(x, y)

    assert _solve(symbolic_trace(M())).check() == z3.sat


@pytest.mark.parametrize(
    "index, expected",
    [
        ((None, None), [1, 1, 4, 4]),
        ((None, slice(None, None, None), None, slice(None, None, None)), [1, 4, 1, 4]),
        ((slice(None, None, None), slice(None, None, None)), [4, 4]),
    ],
)
def test_indexing_with_new_axes_and_spans_keeps_the_rank(index, expected):
    class M(tp.nn.Module):
        def forward(self, x: TensorType([4, 4])):
            return x[index]

    traced = symbolic_trace(M())
    model = _model(traced)
    node = [n for n in traced.graph.nodes if "getitem" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert [output.arg(position).arg(1) for position in range(len(expected))] == expected


def test_comparing_a_queried_dimension_with_a_literal():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn, 4])):
            return x.size()[-1] > 1

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat


def test_comparing_a_tensor_with_a_literal_keeps_its_shape():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 3])):
            return x > 1

    traced = symbolic_trace(M())
    model = _model(traced)
    node = [n for n in traced.graph.nodes if getattr(n.target, "__name__", "") == "gt"][0]
    output = _tensor_of(traced, node, model)
    assert output.arg(0).arg(1) == 2
    assert output.arg(1).arg(1) == 3


def test_masked_fill_keeps_the_shape():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 3])):
            return x.masked_fill(x > 1, 0)

    traced = symbolic_trace(M())
    model = _model(traced)
    node = [n for n in traced.graph.nodes if "masked_fill" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert output.arg(0).arg(1) == 2
    assert output.arg(1).arg(1) == 3


def test_an_inferred_view_dimension_stays_free():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 4])):
            return x.view(-1, 8)

    assert _solve(symbolic_trace(M())).check() == z3.sat


def test_flattening_merges_the_requested_dimensions():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 3, 4, 5])):
            return x.flatten(1, 3)

    traced = symbolic_trace(M())
    model = _model(traced)
    node = [n for n in traced.graph.nodes if "flatten" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert output.arg(0).arg(1) == 2
    assert output.arg(1).arg(1) == 3 * 4 * 5


def test_flattening_an_unknown_span_becomes_unknown():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 3, Dyn, 5])):
            return x.flatten(1, 3)

    traced = symbolic_trace(M())
    model = _model(traced)
    node = [n for n in traced.graph.nodes if "flatten" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert output.arg(0).arg(1) == 2
    assert output.arg(1).arg(0) == 0


def test_flattening_over_an_out_of_range_span_is_unsatisfiable():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 3, Dyn])):
            return x.flatten(10, 0)

    assert _solve(symbolic_trace(M())).check() == z3.unsat


def test_a_precise_unknown_is_not_restricted():
    transformed, _ = transform_constraint(BinConstraintT(Dyn, TVar("x"), op_precision), 0)
    assert transformed == T()


def test_a_partially_known_type_gains_one_constraint_per_dimension():
    transformed, _ = transform_constraint(
        BinConstraintT(TensorType([1, Dyn, 3]), TVar("x"), op_precision), 0
    )
    # One precision constraint per dimension, the equality on the right-hand
    # side, and a positivity constraint per dimension.
    assert len(transformed.conjucts) == 7


def test_matching_offers_a_dynamic_and_an_exact_branch():
    transformed, _ = transform_constraint(
        BinConstraintT(
            TVar("x"),
            TensorType([DVar("a"), DVar("b"), DVar("c"), DVar("d")]),
            op_matching,
        ),
        0,
    )
    assert len(transformed.disjuncts) == 2


def test_consistency_offers_one_branch_per_rank_plus_dynamic():
    transformed, counter = transform_constraint(
        BinConstraintT(TVar("x"), TensorType([DVar("a"), DVar("b")]), op_consistency), 0
    )
    assert len(transformed.disjuncts) == 5

    # Rewriting the result again must not open new branches.
    transformed, counter = transform_constraint(transformed, counter)
    assert len(transformed.disjuncts) == 5


def test_bmm_keeps_the_batch_and_output_columns():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn, 2, 3]), y: TensorType([1, 3, 2])):
            return tp.bmm(x, y)

    assert _shape_of(symbolic_trace(M()), "bmm") == [1, 2, 2]


def test_bmm_with_an_unknown_operand_is_still_satisfiable():
    class M(tp.nn.Module):
        def forward(self, x: Dyn, y: TensorType([1, 3, 2])):
            return tp.bmm(x, y)

    assert _solve(symbolic_trace(M())).check() == z3.sat


def test_bmm_with_mismatched_inner_dimensions_is_unsatisfiable():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 3, 3]), y: TensorType([1, 3, 2])):
            return tp.bmm(x, y)

    assert _solve(symbolic_trace(M())).check() == z3.unsat


def test_transpose_keeps_the_untouched_dimensions():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([1, 2, 3, 4])):
            return x.transpose(0, 1)

    assert _shape_of(symbolic_trace(M()), "transpose")[2:] == [3, 4]


def test_transpose_of_an_unknown_tensor_is_satisfiable():
    class M(tp.nn.Module):
        def forward(self, x: Dyn):
            return x.transpose(0, 1)

    assert _solve(symbolic_trace(M())).check() == z3.sat


def test_index_select_follows_the_selected_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2050, 1024]), y: Dyn):
            return x.index_select(0, y)

    assert _shape_of(symbolic_trace(M()), "index_select")[1] == 1024


def test_elementwise_comparison_of_two_unknown_tensors_is_satisfiable():
    class M(tp.nn.Module):
        def forward(self, x: Dyn, y: Dyn):
            return tp.ne(x, y)

    assert _solve(symbolic_trace(M())).check() == z3.sat


def test_cumsum_over_an_out_of_range_axis_is_unsatisfiable():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn, 4, 3])):
            return tp.cumsum(x, dim=3)

    assert _solve(symbolic_trace(M())).check() == z3.unsat


def test_cumsum_over_the_unknown_leading_axis_is_satisfiable():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn, 4, 3])):
            return tp.cumsum(x, dim=0)

    assert _shape_of(symbolic_trace(M()), "cumsum")[1:] == [4, 3]


@pytest.mark.parametrize("leading", [True, False])
def test_adding_one_to_a_queried_dimension(leading):
    class Right(tp.nn.Module):
        def forward(self, x: TensorType([2, 4])):
            return x.to().size()[-1] + 1

    class Left(tp.nn.Module):
        def forward(self, x: TensorType([2, 4])):
            return 1 + x.to().size()[-1]

    traced = symbolic_trace((Left if leading else Right)())
    solver = _solve(traced)
    assert solver.check() == z3.sat
    assert _dimension_of(traced, solver) == 5


def test_functional_embedding_appends_the_latent_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 4]), y: TensorType([Dyn, 1024])):
            return tp.nn.functional.embedding(x, y)

    assert _shape_of(symbolic_trace(M()), "embedding") == [2, 4, 1024]


def test_size_with_an_explicit_axis_reads_the_unknown_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn, 2, Dyn])):
            return x.size(-1)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat
    assert _dimension_of(traced, solver).as_long() != 0


def test_view_then_embedding_then_scaling_keeps_the_trailing_dimensions():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = tp.nn.Embedding(256008, 1024, padding_idx=1)

        def forward(self, x: TensorType([2, 4])):
            size = x.size()
            view = x.view(-1, size[-1])
            return self.embed_tokens(view) * 32.0

    traced = symbolic_trace(M())
    model = _model(traced)
    node = [n for n in traced.graph.nodes if "mul" in str(n.target)][0]
    output = _tensor_of(traced, node, model)
    assert output.arg(1).arg(1).as_long() == 4
    assert output.arg(2).arg(1).as_long() == 1024


class _Conv(tp.nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride, padding, groups, dilation):
        super().__init__()
        self.conv = tp.nn.Conv2d(
            in_channels,
            out_channels,
            kernel,
            stride,
            padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )


def _conv_block():
    class M(_Conv):
        def __init__(self):
            super().__init__(2, 2, 2, 3, 2, 2, 2)

        def forward(self, x: Dyn):
            return self.conv(tp.reshape(x, (1, 2, 10, 20)))

    return M


def test_reshaping_to_three_dimensions_before_conv2d_is_unsatisfiable():
    class M(_Conv):
        def __init__(self):
            super().__init__(2, 2, 2, 3, 2, 2, 2)

        def forward(self, x: Dyn):
            return self.conv(tp.reshape(x, (1, 2, 10)))

    assert _solve(symbolic_trace(M())).check() == z3.unsat


def test_conv2d_after_reshape_matches_eager_execution():
    module = _conv_block()()
    reference = module.conv(tp.reshape(tp.rand(1, 2, 10, 20), (1, 2, 10, 20)))

    assert _shape_of(symbolic_trace(_conv_block()()), "conv2d") == list(reference.shape)


def test_conv2d_after_reshape_of_a_known_tensor_is_satisfiable():
    class M(_Conv):
        def __init__(self):
            super().__init__(2, 2, 2, 3, 2, 2, 2)

        def forward(self, x: TensorType([20, 20])):
            return self.conv(tp.reshape(x, (1, -1, 10, 20)))

    assert _solve(symbolic_trace(M())).check() == z3.sat


def test_conv_result_can_be_broadcast_with_a_narrower_operand():
    class Block(_Conv):
        def __init__(self):
            super().__init__(2, 2, 2, 3, 2, 2, 2)

        def forward(self, x: Dyn, y: TensorType([4, 1])):
            return tp.add(self.conv(tp.reshape(x, (1, 2, 10, 20))), y)

    assert _solve(symbolic_trace(Block())).check() == z3.sat


def test_conv_result_added_to_its_input_shape_is_unsatisfiable():
    class M(_Conv):
        def __init__(self):
            super().__init__(2, 2, 2, 3, 2, 2, 2)

        def forward(self, x: Dyn, y: TensorType([1, 2, 10, 20])):
            return tp.add(self.conv(tp.reshape(x, (1, 2, 10, 20))), y)

    assert _solve(symbolic_trace(M())).check() == z3.unsat


def test_conv_result_added_to_an_incompatible_operand_is_unsatisfiable():
    class M(_Conv):
        def __init__(self):
            super().__init__(2, 2, 2, 3, 2, 2, 2)

        def forward(self, x: Dyn, y: TensorType([11, 1])):
            return tp.add(self.conv(tp.reshape(x, (1, 2, 10, 20))), y)

    assert _solve(symbolic_trace(M())).check() == z3.unsat


def test_two_convs_with_different_channel_counts_over_one_input():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = tp.nn.Conv2d(2, 2, 2, 2, 2, dilation=2, groups=2, bias=False)
            self.conv2 = tp.nn.Conv2d(4, 2, 2, 2, 2, dilation=2, groups=2, bias=False)
            self.relu = tp.nn.ReLU(inplace=True)

        def forward(self, x: Dyn):
            self.relu(self.conv1(x))
            return self.relu(self.conv2(x))

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    # The channel count of the source is unconstrained until it is pinned.
    solver.add(_typed(traced, "x") == tensor_type.tensor4(D(0, 1), D(2, 9), D(0, 2), D(0, 3)))
    assert solver.check() == z3.unsat


@pytest.mark.parametrize("config", [(2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 3, 2, 2, 2)])
def test_conv2d_of_a_static_tensor_reports_the_eager_spatial_shape(config):
    in_channels, out_channels, kernel, stride, padding, groups, dilation = config

    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = tp.nn.Conv2d(
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            )

        def forward(self, x: TensorType([1, 2, 10, 20])):
            return self.conv(x)

    reference = M().conv(tp.rand(1, 2, 10, 20))

    traced = symbolic_trace(M())
    assert _shape_of(traced, "conv2d") == [1, 2] + list(reference.shape)[2:]


def test_conv2d_of_an_unknown_tensor_keeps_the_batch_dimension():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = tp.nn.Conv2d(2, 2, 2, 2, 2, dilation=2, groups=2, bias=False)

        def forward(self, x: Dyn):
            return self.conv(x)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    batch, channels, height, width = z3.Ints("b c h w")
    solver.add(
        _typed(traced, "x") == tensor_type.tensor4(D(1, batch), D(1, channels), D(1, height), D(1, width))
    )
    assert solver.check() == z3.sat

    # A rank-three source cannot be consumed by a 2d convolution.
    other = z3.Solver()
    other.add(transform_all_constraints(traced, counter=0))
    other.add(_typed(traced, "x") == tensor_type.tensor3(D(1, batch), D(1, channels), D(1, height)))
    assert other.check() == z3.unsat


def test_addition_pads_a_vector_to_a_matrix():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn]), y: TensorType([Dyn, Dyn])):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    length = z3.Int("n")
    solver.add(_typed(traced, "x") == tensor_type.tensor1(D(1, length)))
    assert solver.check() == z3.sat


def test_addition_pads_the_leading_operand_with_a_trailing_vector():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn, Dyn]), y: TensorType([Dyn])):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    first, second, third = z3.Ints("a b c")
    solver.add(_typed(traced, "x") == tensor_type.tensor2(D(1, first), D(1, second)))
    solver.add(_typed(traced, "y") == tensor_type.tensor1(D(0, third)))
    assert solver.check() == z3.sat

    solver.add(second > 1)
    assert solver.check() == z3.sat

    output = _tensor_of(traced, _call_node(traced, "add"), solver.model())
    assert output.arg(1).arg(0).as_long() != 0


def test_addition_of_a_stretched_dimension_stays_unknown():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn, 1]), y: TensorType([Dyn])):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    first, second, third = z3.Ints("a b c")
    solver.add(second != 0)
    solver.add(_typed(traced, "x") == tensor_type.tensor2(D(0, first), D(second, 1)))
    solver.add(_typed(traced, "y") == tensor_type.tensor1(D(0, third)))
    assert solver.check() == z3.sat

    output = _tensor_of(traced, _call_node(traced, "add"), solver.model())
    assert output.arg(0).arg(0).as_long() == 0
    assert output.arg(1).arg(0).as_long() == 0


def test_addition_broadcasts_a_stretched_column():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 1]), y: TensorType([3])):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    model = _model(traced)
    output = _tensor_of(traced, _call_node(traced, "add"), model)
    assert [output.arg(index).arg(1).as_long() for index in range(2)] == [2, 3]


def test_addition_of_a_matrix_with_a_mismatched_vector_is_unsatisfiable():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 2]), y: TensorType([3])):
            return tp.add(x, y)

    assert _solve(symbolic_trace(M())).check() == z3.unsat


def test_addition_of_rank_three_operands_ties_the_trailing_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn, Dyn, Dyn]), y: TensorType([Dyn, Dyn, Dyn])):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    first, second, third, fourth, fifth = z3.Ints("a b c d e")
    solver.add(_typed(traced, "x") == tensor_type.tensor3(D(1, first), D(1, 1), D(1, second)))
    solver.add(_typed(traced, "y") == tensor_type.tensor3(D(1, third), D(1, fourth), D(1, fifth)))
    assert solver.check() == z3.sat

    solver.add(second == 5)
    assert solver.check() == z3.sat
    solver.add(fifth == 6)
    assert solver.check() == z3.unsat


def test_addition_of_a_vector_with_a_rank_three_tensor_pads_the_vector():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn]), y: TensorType([Dyn, Dyn, Dyn])):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    first, second, third, fourth = z3.Ints("a b c d")
    solver.add(_typed(traced, "x") == tensor_type.tensor1(D(1, first)))
    solver.add(_typed(traced, "y") == tensor_type.tensor3(D(1, second), D(1, third), D(1, fourth)))
    assert solver.check() == z3.sat

    solver.add(first == 4)
    solver.add(fourth == 5)
    assert solver.check() == z3.unsat


def test_padding_a_vector_up_to_rank_four_rejects_a_matrix_operand():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn]), y: TensorType([Dyn, Dyn, Dyn, Dyn])):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    first, second, third = z3.Ints("a b c")
    solver.add(_typed(traced, "x") == tensor_type.tensor2(D(first, second), D(second, third)))
    assert solver.check() == z3.unsat


def test_padding_a_vector_up_to_rank_four_accepts_matching_trailing_dims():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn]), y: TensorType([Dyn, Dyn, Dyn, Dyn])):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    length, a, b, c, d = z3.Ints("n a b c d")
    solver.add(_typed(traced, "x") == tensor_type.tensor1(D(length, 1)))
    solver.add(length >= 0)
    assert solver.check() == z3.sat

    solver.add(_typed(traced, "y") == tensor_type.tensor4(D(0, a), D(0, b), D(0, c), D(0, d)))
    assert solver.check() == z3.sat


def test_joining_an_unknown_tensor_with_rank_four_ties_the_trailing_dim():
    class M(tp.nn.Module):
        def forward(self, x: Dyn, y: TensorType([Dyn, Dyn, Dyn, Dyn])):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    one, two, three, four, five, six, seven = z3.Ints("a b c d e f g")
    solver.add(_typed(traced, "x") == tensor_type.tensor1(D(one, seven)))
    solver.add(one == 1)
    assert solver.check() == z3.sat

    solver.add(_typed(traced, "y") == tensor_type.tensor4(D(0, two), D(0, three), D(0, four), D(six, five)))
    assert solver.check() == z3.sat

    solver.add(six == 1)
    assert solver.check() == z3.sat

    solver.add(five != 1, seven != 1)
    assert solver.check() == z3.sat


def test_adding_two_unknown_vectors_requires_matching_lengths():
    class M(tp.nn.Module):
        def forward(self, x: Dyn, y: Dyn):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    first, second = z3.Ints("a b")
    solver.add(_typed(traced, "x") == tensor_type.tensor1(D(1, first)))
    solver.add(_typed(traced, "y") == tensor_type.tensor1(D(1, second)))
    assert solver.check() == z3.sat

    solver.add(first == 1, second == 2)
    assert solver.check() == z3.sat

    other = z3.Solver()
    other.add(transform_all_constraints(traced, counter=0))
    other.add(_typed(traced, "x") == tensor_type.tensor1(D(1, first)))
    other.add(_typed(traced, "y") == tensor_type.tensor1(D(1, second)))
    other.add(first == 4, second == 5)
    assert other.check() == z3.unsat


def test_reshape_with_an_inferred_dimension_requires_divisibility():
    class M(tp.nn.Module):
        def forward(self, x: Dyn):
            return tp.reshape(x, (2, -1))

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    length = z3.Int("n")
    solver.add(_typed(traced, "x") == tensor_type.tensor1(D(1, length)))
    assert solver.check() == z3.sat

    solver.add(z3.Or([length == 2, length == 4, length == 9]))
    assert solver.check() == z3.sat

    solver.add(length == 9)
    assert solver.check() == z3.unsat


def test_reshape_rejects_a_source_of_the_target_rank():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn])):
            return tp.reshape(x, (2, -1))

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    first, second = z3.Ints("a b")
    solver.add(_typed(traced, "x") == tensor_type.tensor2(D(1, first), D(1, second)))
    assert solver.check() == z3.unsat


@pytest.mark.parametrize("target", [(2, 3), (2, 3, 1, 1)])
def test_reshape_to_a_static_target_pins_the_element_count(target):
    class M(tp.nn.Module):
        def forward(self, x: Dyn):
            return tp.reshape(x, target)

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    length = z3.Int("n")
    solver.add(_typed(traced, "x") == tensor_type.tensor1(D(1, length)))
    assert solver.check() == z3.sat
    assert solver.model()[length].as_long() == 6

    solver.add(length != 6)
    assert solver.check() == z3.unsat


def test_condition_on_a_static_rank_has_a_single_answer():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([32, 4, 4])):
            return x.dim() == 3

    assert _conditional(M(), "eq") == (z3.sat, z3.unsat)


def test_condition_that_two_equal_shapes_differ_is_refuted():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([32, 4, 4]), y: TensorType([32, 4, 4])):
            size = x.size()
            return y != (size[0], size[1], size[2])

    assert _conditional(M(), "ne") == (z3.unsat, z3.sat)


def test_condition_on_an_unknown_tensor_keeps_both_branches_open():
    class M(tp.nn.Module):
        def forward(self, x: Dyn):
            return x.size()[-1] > 1

    assert _conditional(M(), "gt") == (z3.sat, z3.sat)


class _EmbeddingBlock(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = tp.nn.Embedding(256008, 1024, padding_idx=1)

    def forward(self, x: TensorType([Dyn, 4])):
        size = x.size()
        view = x.view(-1, size[-1])
        self.embed_tokens(view)
        return size[-1] > 1


class _EmbeddingBlockLt(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = tp.nn.Embedding(256008, 1024, padding_idx=1)

    def forward(self, x: TensorType([Dyn, 4])):
        size = x.size()
        view = x.view(-1, size[-1])
        self.embed_tokens(view)
        return size[-1] < 1


def test_condition_on_the_embedding_dimension_is_decided():
    module = _EmbeddingBlock()
    tracer = RewritingTracer()
    traced = tracer.trace(module)
    node = next(n for n in traced.graph.nodes if getattr(n.target, "__name__", "") == "gt")

    assert evaluate_conditional_with_constraints(tracer.root, traced.graph, node) == (
        z3.sat,
        z3.unsat,
    )

    # With a fully unknown input the branch decision cannot be made.
    for candidate in traced.graph.nodes:
        if candidate.op == "placeholder":
            candidate.type = Dyn
    assert evaluate_conditional_with_constraints(tracer.root, traced.graph, node) == (
        z3.sat,
        z3.sat,
    )

    # Neither can it once only the rank is known.
    for candidate in traced.graph.nodes:
        if candidate.op == "placeholder":
            candidate.type = TensorType([Dyn, Dyn])
    assert evaluate_conditional_with_constraints(tracer.root, traced.graph, node) == (
        z3.sat,
        z3.sat,
    )


def test_condition_that_a_known_dimension_is_below_one_is_refuted():
    assert _conditional(_EmbeddingBlockLt(), "lt") == (z3.unsat, z3.sat)


def test_masked_fill_after_a_broadcast_comparison_keeps_the_shape():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([2, 4])):
            size = x.size()
            arange = tp.arange(size[-1])
            view = x.view(-1, size[-1])
            return x.masked_fill_(arange > view, 0)

    traced = symbolic_trace(M())
    model = _model(traced)
    node = _call_node(traced, "masked_fill_")
    output = _tensor_of(traced, node, model)
    assert [output.arg(index).arg(1).as_long() for index in range(2)] == [2, 4]


def test_masked_fill_of_an_unknown_tensor_is_satisfiable():
    class M(tp.nn.Module):
        def forward(self, x: Dyn):
            size = x.size()
            arange = tp.arange(size[-1])
            view = x.view(-1, size[-1])
            return x.masked_fill_(arange > view, 0)

    assert _solve(symbolic_trace(M())).check() == z3.sat


def test_cast_chain_preserves_the_shape():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn, Dyn]), y: TensorType([Dyn, Dyn])):
            return tp.ne(x, y).int().type_as(y).long()

    traced = symbolic_trace(M())
    solver = _solve(traced)
    assert solver.check() == z3.sat

    first, second = z3.Ints("a b")
    solver.add(_typed(traced, "x") == tensor_type.tensor2(D(1, 2), D(1, 4)))
    solver.add(_typed(traced, "y") == tensor_type.tensor2(D(1, first), D(1, second)))
    assert solver.check() == z3.sat

    output = _tensor_of(traced, _call_node(traced, "long"), solver.model())
    assert [output.arg(index).arg(1).as_long() for index in range(2)] == [2, 4]


def test_functional_layer_norm_keeps_the_source_shape():
    class M(tp.nn.Module):
        def forward(self, x: TensorType([Dyn])):
            return tp.nn.functional.layer_norm(x, (1024,))

    traced = symbolic_trace(M())
    model = _model(traced)
    output = _tensor_of(traced, _call_node(traced, "layer_norm"), model)
    source = _tensor_of(
        traced, next(node for node in traced.graph.nodes if node.op == "placeholder"), model
    )
    assert output.num_args() == source.num_args() == 1
    assert output == source


def test_functional_layer_norm_of_an_unknown_tensor_is_satisfiable():
    class M(tp.nn.Module):
        def forward(self, x: Dyn):
            return tp.nn.functional.layer_norm(x, (1024,))

    traced = symbolic_trace(M())
    model = _model(traced)
    output = _tensor_of(traced, _call_node(traced, "layer_norm"), model)
    source = _tensor_of(
        traced, next(node for node in traced.graph.nodes if node.op == "placeholder"), model
    )
    assert output == source
