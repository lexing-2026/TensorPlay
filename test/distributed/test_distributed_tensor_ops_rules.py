"""Placement rules for indexing, factories, and layout-preserving operations.

Every entry point works on metadata tuples and returns placement candidates, so
the checks need only light-weight mesh and strategy doubles.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import OpSchema, OpSpec, OpStrategy, TupleStrategy
from tensorplay.distributed.tensor._ops import _tensor_ops as module
from tensorplay.distributed.tensor._ops._tensor_ops import (
    _broadcast_shape,
    _derive_follow_placements_from_tuple_strategy,
    _dtype_is_bool,
    _dtype_is_floating,
    _index_dim_strategy,
    _int_like,
    _known_bool,
    _meta,
    _partial_needs_reduce_for_dtype_cast,
    _pass_through_partials,
    _shard_inactive_dims,
    _to_copy_single_dim_strategy,
    bucketize_single_dim_strategy,
    cat_single_dim_strategy,
    create_like_single_dim_strategy,
    diagonal_scatter_single_dim_strategy,
    equal_single_dim_strategy,
    eye_out_single_dim_strategy,
    fft_single_dim_strategy,
    flip_single_dim_strategy,
    gather_single_dim_strategy,
    gen_unbind_strategy,
    index_fill_scalar_single_dim_strategy,
    index_fill_tensor_single_dim_strategy,
    index_put_single_dim_strategy,
    index_reduce_single_dim_strategy,
    index_select_single_dim_strategy,
    index_single_dim_strategy,
    local_scalar_dense_single_dim_strategy,
    new_factory_single_dim_strategy,
    propagate_single_input_single_dim_strategy,
    register_tensor_ops,
    roll_single_dim_strategy,
    scatter_add_single_dim_strategy,
    scatter_single_dim_strategy,
    select_backward_single_dim_strategy,
    select_int_single_dim_strategy,
    select_scatter_single_dim_strategy,
    slice_scatter_single_dim_strategy,
    slice_single_dim_strategy,
    split_single_dim_strategy,
    stack_strategy,
)
from tensorplay.distributed.tensor._ops.single_dim_strategy import (
    _ShardingPlaceholder,
)
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Replicate,
    Shard,
    _MaskPartial,
    _StridedShard,
)

# --- fixtures -------------------------------------------------------------


class Mesh:
    def __init__(self, sizes=(2,)):
        self._sizes = tuple(sizes)

    def ndim(self):
        return len(self._sizes)

    def size(self, dimension):
        return self._sizes[dimension]

    def get_coordinate(self):
        return None

    @property
    def shape(self):
        return self._sizes


class FlatMesh:
    """Mesh double whose rank is an attribute rather than a method."""

    def __init__(self, ndim=2):
        self.ndim = ndim


class BadBool:
    def __bool__(self):
        raise TypeError("truth value is unavailable")


def meta(shape, dtype=tp.float32):
    stride = []
    running = 1
    for size in reversed(tuple(shape)):
        stride.append(running)
        running *= int(size)
    return TensorMeta(tuple(shape), tuple(reversed(stride)), dtype)


def spec(shape, placements, mesh):
    return DTensorSpec(mesh, tuple(placements), meta(shape))


def strategy(*specs):
    return OpStrategy([OpSpec(output_specs=value) for value in specs])


# --- scalar helpers -------------------------------------------------------


def test_meta_requires_tensor_metadata():
    value = meta((2,))

    assert _meta(value) is value
    with pytest.raises(AssertionError, match="expected tensor metadata"):
        _meta((2,))


def test_int_like_rejects_booleans():
    assert _int_like(3) is True
    assert _int_like(-1) is True
    assert _int_like(True) is False
    assert _int_like(3.0) is False


def test_known_bool_defends_against_bad_comparisons():
    assert _known_bool(1) is True
    assert _known_bool(0) is False
    assert _known_bool(BadBool()) is False


def test_dtype_predicates():
    assert _dtype_is_bool(tp.bool) is True
    assert _dtype_is_bool("tp.bool") is True
    assert _dtype_is_bool(tp.float32) is False
    assert _dtype_is_floating(tp.float32) is True
    assert _dtype_is_floating("tp.float64") is True
    assert _dtype_is_floating("tp.bfloat16") is True
    assert _dtype_is_floating("tp.int32") is False


def test_broadcast_shape_aligns_trailing_dimensions():
    assert _broadcast_shape([]) == ()
    assert _broadcast_shape([(2, 3), (2, 3)]) == (2, 3)
    assert _broadcast_shape([(3,), (1,)]) == (3,)
    assert _broadcast_shape([(2, 1, 4), (3, 4)]) == (2, 3, 4)


def test_broadcast_shape_rejects_conflicts():
    with pytest.raises(ValueError, match="not broadcastable"):
        _broadcast_shape([(2,), (3,)])


# --- pass-through and copy strategies ------------------------------------


def test_pass_through_strategy_shards_every_dimension():
    strategies = propagate_single_input_single_dim_strategy("op", [meta((2, 3))], {})

    assert strategies[0] == [_ShardingPlaceholder(0), _ShardingPlaceholder(0)]
    assert strategies[1] == [_ShardingPlaceholder(1), _ShardingPlaceholder(1)]
    assert [row[0].reduce_op for row in strategies[2:]] == [
        "sum",
        "avg",
        "min",
        "max",
    ]
    assert len(strategies) == 6


def test_pass_through_strategy_requires_metadata():
    with pytest.raises(AssertionError, match="expected tensor metadata"):
        propagate_single_input_single_dim_strategy("op", [None], {})


def test_dtype_cast_reduction_rules():
    assert _partial_needs_reduce_for_dtype_cast("sum", tp.float32, None) is False
    assert _partial_needs_reduce_for_dtype_cast("sum", tp.float32, tp.float32) is False
    assert _partial_needs_reduce_for_dtype_cast("sum", tp.float32, tp.bool) is True
    assert _partial_needs_reduce_for_dtype_cast("max", tp.float32, tp.int32) is False
    assert _partial_needs_reduce_for_dtype_cast("min", tp.float32, tp.int32) is False
    assert _partial_needs_reduce_for_dtype_cast("sum", tp.float32, tp.int32) is True
    assert _partial_needs_reduce_for_dtype_cast("sum", tp.int32, tp.float32) is False


def test_to_copy_keeps_reductions_without_a_dtype_change():
    strategies = _to_copy_single_dim_strategy("op", [meta((2, 3))], {})

    assert len(strategies) == 6


def test_to_copy_drops_reductions_for_boolean_targets():
    strategies = _to_copy_single_dim_strategy(
        "op", [meta((2, 3))], {"dtype": tp.bool}
    )

    assert len(strategies) == 2
    assert all(isinstance(row[0], _ShardingPlaceholder) for row in strategies)


def test_to_copy_keeps_minmax_reductions_for_integer_targets():
    strategies = _to_copy_single_dim_strategy(
        "op", [meta((2, 3))], {"dtype": tp.int32}
    )

    assert [row[0].reduce_op for row in strategies[2:]] == ["min", "max"]


def test_equal_strategy_uses_the_smaller_rank():
    strategies = equal_single_dim_strategy(
        "op", [meta((2, 3, 4)), meta((2, 3))], {}
    )

    assert strategies == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(1), _ShardingPlaceholder(1)],
    ]


# --- factory strategies ---------------------------------------------------


def test_create_like_strategy_shards_the_input():
    out_meta = meta((2, 3))

    strategies = create_like_single_dim_strategy(
        "op", [meta((2, 3))], {"out": out_meta}
    )

    assert strategies[0] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
    ]
    assert strategies[1] == [
        _ShardingPlaceholder(1),
        _ShardingPlaceholder(1),
        _ShardingPlaceholder(1),
    ]


def test_create_like_strategy_follows_out_and_replicates_other_metadata():
    strategies = create_like_single_dim_strategy(
        "op",
        [meta((2, 3))],
        {"out": meta((2, 3)), "other": meta((2, 3)), "dtype": tp.float32},
    )

    assert strategies[0] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        Replicate(),
    ]
    assert strategies[1] == [
        _ShardingPlaceholder(1),
        _ShardingPlaceholder(1),
        _ShardingPlaceholder(1),
        Replicate(),
    ]


def test_create_like_strategy_adds_every_reduction():
    strategies = create_like_single_dim_strategy("op", [meta((2, 3))], {})

    assert [row[0] for row in strategies[2:]] == [Replicate()] * 5
    assert [row[1].reduce_op for row in strategies[2:]] == [
        "sum",
        "avg",
        "min",
        "max",
        "product",
    ]


def test_new_factory_strategy_keeps_matching_shapes():
    strategies = new_factory_single_dim_strategy(
        "new_zeros", [meta((2, 3)), (2, 3)], {}
    )

    assert strategies[0] == [_ShardingPlaceholder(0), _ShardingPlaceholder(0)]
    assert strategies[1] == [_ShardingPlaceholder(1), _ShardingPlaceholder(1)]


def test_new_factory_strategy_replicates_reshaped_outputs():
    strategies = new_factory_single_dim_strategy(
        "new_zeros", [meta((2, 3)), (6,)], {}
    )

    assert strategies[0] == [Replicate(), _ShardingPlaceholder(0)]
    assert strategies[1] == [Replicate(), _ShardingPlaceholder(1)]


def test_new_factory_strategy_only_keeps_partials_for_empty_factories():
    matching = new_factory_single_dim_strategy(
        "new_empty", [meta((2, 3)), (2, 3)], {}
    )
    ordinary = new_factory_single_dim_strategy(
        "new_zeros", [meta((2, 3)), (2, 3)], {}
    )

    assert matching[2] == [Partial("sum"), Partial("sum")]
    assert ordinary[2] == [Replicate(), Partial("sum")]


def test_new_factory_strategy_replicates_for_new_shapes():
    strategies = new_factory_single_dim_strategy(
        "new_empty", [meta((2, 3)), (6,)], {}
    )

    assert strategies[2] == [Replicate(), Partial("sum")]


# --- selection and slicing ------------------------------------------------


def test_bucketize_strategy():
    strategies = bucketize_single_dim_strategy("op", [meta((2, 3))], {})

    assert strategies[0] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        Replicate(),
    ]
    assert strategies[2] == [Partial("sum"), Replicate(), _ShardingPlaceholder(0)]
    assert [row[0].reduce_op for row in strategies[3:]] == ["max", "min"]


def test_select_strategy_shifts_output_dimensions():
    strategies = select_int_single_dim_strategy("op", [meta((2, 3, 4)), 1], {})

    assert strategies[0] == [_ShardingPlaceholder(0), _ShardingPlaceholder(0)]
    assert strategies[1] == [_ShardingPlaceholder(1), _ShardingPlaceholder(2)]
    assert [row[0].reduce_op for row in strategies[2:]] == [
        "sum",
        "avg",
        "min",
        "max",
    ]


def test_select_backward_strategy_inserts_the_selected_dimension():
    strategies = select_backward_single_dim_strategy(
        "op", [meta((2, 3)), (2, 3, 4), 1], {}
    )

    assert strategies[0] == [_ShardingPlaceholder(0), _ShardingPlaceholder(0)]
    assert strategies[1] == [_ShardingPlaceholder(2), _ShardingPlaceholder(1)]


def test_slice_strategy_keeps_full_slices():
    strategies = slice_single_dim_strategy(
        "op", [meta((2, 3, 4)), 1, 0, 3, 1], {}
    )

    assert strategies[0] == [_ShardingPlaceholder(0), _ShardingPlaceholder(0)]
    assert strategies[2] == [_ShardingPlaceholder(2), _ShardingPlaceholder(2)]
    assert len(strategies) == 7


def test_slice_strategy_drops_partial_dimension_slices():
    strategies = slice_single_dim_strategy(
        "op", [meta((2, 3, 4)), 1, 0, 2, 1], {}
    )

    assert strategies == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(2), _ShardingPlaceholder(2)],
    ] + [[Partial(op), Partial(op)] for op in ("sum", "avg", "min", "max")]


def test_slice_strategy_normalizes_bounds():
    strategies = slice_single_dim_strategy(
        "op", [meta((2, 3, 4)), 1, -2, -1, 1], {}
    )

    assert len(strategies) == 6


def test_slice_strategy_clamps_large_ends():
    strategies = slice_single_dim_strategy(
        "op", [meta((2, 3, 4)), 1, 0, 9, 1], {}
    )

    assert len(strategies) == 7


def test_slice_strategy_requires_integer_arguments():
    with pytest.raises(AssertionError, match="expected integer dimension"):
        slice_single_dim_strategy("op", [meta((2, 3)), None, 0, 2, 1], {})

    with pytest.raises(AssertionError, match="bounds must be integer-like"):
        slice_single_dim_strategy("op", [meta((2, 3)), 0, 0, "2", 1], {})

    with pytest.raises(AssertionError, match="step must be integer-like"):
        slice_single_dim_strategy("op", [meta((2, 3)), 0, 0, 2, None], {})


def test_slice_scatter_strategy_replicates_the_scatter_dimension():
    strategies = slice_scatter_single_dim_strategy(
        "op", [meta((2, 3)), meta((1, 3)), 0], {}
    )

    assert strategies == [
        [_ShardingPlaceholder(1)] * 3,
    ] + [[Partial(op)] * 3 for op in ("sum", "avg", "min", "max")]


def test_select_scatter_strategy_shifts_the_source_dimensions():
    result = select_scatter_single_dim_strategy(
        "op", [meta((2, 3, 4)), meta((2, 4)), 1], {}
    )

    assert result == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(2), _ShardingPlaceholder(2), _ShardingPlaceholder(1)],
    ]


def test_diagonal_scatter_strategy_removes_both_diagonal_dimensions():
    result = diagonal_scatter_single_dim_strategy(
        "op", [meta((2, 3, 4)), meta((2,)), 0, 0, 1], {}
    )

    assert result == [
        [_ShardingPlaceholder(2), _ShardingPlaceholder(2), _ShardingPlaceholder(0)]
    ]


def test_local_scalar_dense_has_no_strategies():
    assert local_scalar_dense_single_dim_strategy("op", [], {}) == []


# --- scatter and gather ---------------------------------------------------


def test_scatter_strategy_requires_matching_ranks():
    assert (
        scatter_single_dim_strategy("op", [meta((2, 3)), 1, meta((2,))], {}) == []
    )


def test_scatter_strategy_shards_other_matching_dimensions():
    result = scatter_single_dim_strategy(
        "op", [meta((2, 3)), 1, meta((2, 3))], {}
    )

    assert result == [[_ShardingPlaceholder(0)] * 3]


def test_scatter_strategy_adds_the_source_placement():
    result = scatter_single_dim_strategy(
        "op", [meta((2, 3)), 1, meta((2, 3)), meta((2, 3))], {}
    )

    assert result == [[_ShardingPlaceholder(0)] * 4]


def test_scatter_strategy_skips_mismatched_source_shapes():
    result = scatter_single_dim_strategy(
        "op", [meta((2, 3)), 1, meta((2, 3)), meta((3, 3))], {}
    )

    assert result == []


def test_scatter_add_strategy_shards_matching_dimensions():
    result = scatter_add_single_dim_strategy(
        "op", [meta((2, 3)), 1, meta((2, 3))], {}
    )

    assert result == [[_ShardingPlaceholder(0)] * 4]


def test_scatter_add_strategy_requires_matching_ranks():
    assert (
        scatter_add_single_dim_strategy("op", [meta((2, 3)), 1, meta((2,))], {})
        == []
    )


def test_gather_strategy_uses_a_mask_for_unit_index_dimensions():
    result = gather_single_dim_strategy(
        "op", [meta((2, 3)), 1, meta((2, 1))], {}
    )

    mask = result[0][0]
    assert isinstance(mask, _MaskPartial)
    assert mask.offset_shape == (2, 3)
    assert mask.offset_dim == 1
    assert result[0][1] == Shard(1)
    assert result[1] == [Shard(1), Replicate(), Shard(1)]
    assert result[2] == [_ShardingPlaceholder(0)] * 3


def test_gather_strategy_skips_the_mask_for_broadcast_indices():
    result = gather_single_dim_strategy(
        "op", [meta((2, 3)), 1, meta((2, 2))], {}
    )

    assert result[0] == [Shard(1), Replicate(), Shard(1)]
    assert len(result) == 2


def test_gather_strategy_with_smaller_index_rank():
    result = gather_single_dim_strategy(
        "op", [meta((3,)), 0, meta((2,))], {}
    )

    assert result == [[Shard(0), Replicate(), Shard(0)]]


# --- follow placements ----------------------------------------------------


def _flat_strategy(shape, placements, mesh):
    return strategy(DTensorSpec(mesh, tuple(placements), meta(shape)))


def test_follow_placements_merge_replication_and_shards():
    mesh = FlatMesh(2)
    tuple_strategy = TupleStrategy(
        [
            _flat_strategy((2, 3), (Replicate(), Replicate()), mesh),
            _flat_strategy((2, 3), (Shard(0), Replicate()), mesh),
        ]
    )

    result = _derive_follow_placements_from_tuple_strategy("op", tuple_strategy)

    assert tuple(result) == (Shard(0), Replicate())


def test_follow_placements_merge_conflicting_shards_as_replication():
    mesh = FlatMesh(2)
    tuple_strategy = TupleStrategy(
        [
            _flat_strategy((2, 3), (Shard(0), Replicate()), mesh),
            _flat_strategy((2, 3), (Shard(1), Replicate()), mesh),
        ]
    )

    result = _derive_follow_placements_from_tuple_strategy("op", tuple_strategy)

    assert tuple(result) == (Replicate(), Replicate())


def test_follow_placements_prefer_shards_over_reductions():
    mesh = FlatMesh(2)
    tuple_strategy = TupleStrategy(
        [
            _flat_strategy((2, 3), (Partial("sum"), Replicate()), mesh),
            _flat_strategy((2, 3), (Shard(0), Replicate()), mesh),
        ]
    )

    result = _derive_follow_placements_from_tuple_strategy("op", tuple_strategy)

    assert tuple(result) == (Shard(0), Replicate())


def test_follow_placements_merge_different_reductions_as_replication():
    mesh = FlatMesh(2)
    tuple_strategy = TupleStrategy(
        [
            _flat_strategy((2, 3), (Partial("sum"), Replicate()), mesh),
            _flat_strategy((2, 3), (Partial("avg"), Replicate()), mesh),
        ]
    )

    result = _derive_follow_placements_from_tuple_strategy("op", tuple_strategy)

    assert tuple(result) == (Replicate(), Replicate())


def test_follow_placements_keep_reductions_over_replication():
    mesh = FlatMesh(2)
    tuple_strategy = TupleStrategy(
        [
            _flat_strategy((2, 3), (Partial("sum"), Replicate()), mesh),
            _flat_strategy((2, 3), (Replicate(), Replicate()), mesh),
        ]
    )

    result = _derive_follow_placements_from_tuple_strategy("op", tuple_strategy)

    assert tuple(result) == (Partial("sum"), Replicate())


def test_follow_placements_require_matching_meshes():
    first_mesh = FlatMesh(2)
    second_mesh = FlatMesh(2)
    tuple_strategy = TupleStrategy(
        [
            _flat_strategy((2, 3), (Replicate(),), first_mesh),
            _flat_strategy((2, 3), (Replicate(),), second_mesh),
        ]
    )

    with pytest.raises(ValueError, match="different meshes"):
        _derive_follow_placements_from_tuple_strategy("op", tuple_strategy)


def test_follow_placements_require_operation_children():
    tuple_strategy = TupleStrategy([SimpleNamespace()])

    with pytest.raises(TypeError, match="not an operation strategy"):
        _derive_follow_placements_from_tuple_strategy("op", tuple_strategy)


# --- stacking and concatenation ------------------------------------------


def test_stack_strategy_inserts_the_new_dimension():
    mesh = FlatMesh(2)
    children = [
        _flat_strategy((2, 3), (Shard(0), Replicate()), mesh),
        _flat_strategy((2, 3), (Shard(0), Replicate()), mesh),
    ]

    result = stack_strategy(OpSchema("stack", [TupleStrategy(children), 0]))

    assert len(result.strategies) == 1
    entry = result.strategies[0]
    assert entry.output_spec.placements == (Shard(1), Replicate())
    assert len(entry.input_specs) == 2
    assert entry.input_specs[0].placements == (Shard(0), Replicate())
    assert entry.redistribute_cost == [[0.0], [0.0]]


def test_stack_strategy_inserts_at_the_first_dimension_by_default():
    mesh = FlatMesh(2)
    children = [
        _flat_strategy((2, 3), (Shard(0), Replicate()), mesh),
    ]

    result = stack_strategy(OpSchema("stack", [TupleStrategy(children)]))

    assert result.strategies[0].output_spec.placements == (Shard(1), Replicate())


def test_stack_strategy_requires_a_tuple():
    with pytest.raises(AssertionError, match="expected tuple strategy"):
        stack_strategy(OpSchema("stack", [None]))


def test_stack_strategy_requires_operation_children():
    with pytest.raises(AssertionError, match="expected operation strategy"):
        stack_strategy(OpSchema("stack", [TupleStrategy([SimpleNamespace()])]))


def test_cat_strategy_requires_a_non_empty_list():
    with pytest.raises(AssertionError, match="non-empty tensor list"):
        cat_single_dim_strategy("op", [[], 0], {})


def test_cat_strategy_shards_other_dimensions():
    strategies = cat_single_dim_strategy(
        "op", [[meta((2, 3)), meta((2, 3))], 0], {}
    )

    assert strategies[0] == [
        _ShardingPlaceholder(1),
        _ShardingPlaceholder(1),
        _ShardingPlaceholder(1),
    ]
    assert [row[0].reduce_op for row in strategies[1:]] == [
        "sum",
        "avg",
        "min",
        "max",
    ]


def test_cat_strategy_replicates_empty_inputs():
    strategies = cat_single_dim_strategy(
        "op", [[meta((2, 3)), meta((0,))], 0], {}
    )

    assert strategies[0] == [
        _ShardingPlaceholder(1),
        _ShardingPlaceholder(1),
        Replicate(),
    ]
    assert strategies[1] == [Partial("sum"), Partial("sum"), Replicate()]


def test_cat_strategy_requires_equal_non_empty_ranks():
    with pytest.raises(AssertionError, match="equal rank"):
        cat_single_dim_strategy("op", [[meta((2, 3)), meta((6,))], 0], {})


def test_cat_strategy_defaults_to_the_first_dimension():
    strategies = cat_single_dim_strategy("op", [[meta((2, 3)), meta((2, 3))]], {})

    assert strategies[0][0] == _ShardingPlaceholder(1)


# --- indexed selection ----------------------------------------------------


def test_index_select_strategy_shards_non_indexed_dimensions():
    strategies = index_select_single_dim_strategy(
        "op", [meta((2, 3, 4)), 1, meta((5,))], {}
    )

    assert strategies[0] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        Replicate(),
    ]
    assert strategies[1] == [
        _ShardingPlaceholder(2),
        _ShardingPlaceholder(2),
        Replicate(),
    ]
    assert strategies[2] == [
        _ShardingPlaceholder(1),
        Replicate(),
        _ShardingPlaceholder(0),
    ]


def test_index_strategy_shards_consecutive_indices():
    strategies = index_single_dim_strategy(
        "op",
        [meta((2, 3, 4)), [None, meta((2,)), meta((2,))]],
        {},
    )

    assert strategies == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0), Replicate(), Replicate()],
        [_ShardingPlaceholder(1), Replicate(), _ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [Partial("sum"), Partial("sum"), Replicate(), Replicate()],
        [Partial("avg"), Partial("avg"), Replicate(), Replicate()],
    ]


def test_index_strategy_keeps_non_indexed_dimensions():
    strategies = index_single_dim_strategy(
        "op",
        [meta((2, 3, 4)), [None, meta((2,)), None]],
        {},
    )

    assert strategies[0] == [_ShardingPlaceholder(0), _ShardingPlaceholder(0), Replicate()]
    assert strategies[1] == [_ShardingPlaceholder(2), _ShardingPlaceholder(2), Replicate()]
    assert strategies[2] == [
        _ShardingPlaceholder(1),
        Replicate(),
        _ShardingPlaceholder(0),
    ]


def test_index_strategy_handles_non_consecutive_indices():
    strategies = index_single_dim_strategy(
        "op",
        [meta((2, 3, 4)), [meta((2,)), None, meta((2,))]],
        {},
    )

    assert strategies[0] == [_ShardingPlaceholder(1), _ShardingPlaceholder(1), Replicate(), Replicate()]
    assert strategies[1] == [
        _ShardingPlaceholder(0),
        Replicate(),
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
    ]


def test_index_strategy_replicates_broadcast_unit_indices():
    strategies = index_single_dim_strategy(
        "op",
        [meta((2, 3, 4)), [None, meta((1,)), None]],
        {},
    )

    assert [row[0] for row in strategies] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(2),
        Partial("sum"),
        Partial("avg"),
    ]
    assert all(row[-1] == Replicate() for row in strategies)


def test_index_strategy_requires_a_sequence():
    with pytest.raises(AssertionError, match="must be a sequence"):
        index_single_dim_strategy("op", [meta((2, 3)), None], {})


def test_index_strategy_requires_tensor_metadata():
    with pytest.raises(AssertionError, match="must contain tensor metadata"):
        index_single_dim_strategy("op", [meta((2, 3)), [None, 5]], {})


def test_index_strategy_rejects_incompatible_index_shapes():
    with pytest.raises(ValueError, match="not broadcastable"):
        index_single_dim_strategy(
            "op", [meta((2, 3, 4)), [None, meta((2,)), meta((3,))]], {}
        )


# --- indexed writes -------------------------------------------------------


def test_index_put_strategy_aligns_values_with_output_dims():
    strategies = index_put_single_dim_strategy(
        "op",
        [meta((2, 3, 4)), [None, meta((2,)), None], meta((2, 4))],
        {},
    )

    assert strategies[0] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        Replicate(),
        Replicate(),
    ]
    assert strategies[1] == [
        _ShardingPlaceholder(2),
        _ShardingPlaceholder(2),
        Replicate(),
        _ShardingPlaceholder(1),
    ]
    assert strategies[-1] == [Partial("sum"), Partial("sum"), Replicate(), Partial("sum")]


def test_index_put_strategy_handles_non_consecutive_indices():
    strategies = index_put_single_dim_strategy(
        "op",
        [meta((2, 3, 4)), [meta((2,)), None, meta((2,))], meta((2, 4))],
        {},
    )

    assert strategies[0] == [
        _ShardingPlaceholder(1),
        _ShardingPlaceholder(1),
        Replicate(),
        Replicate(),
        _ShardingPlaceholder(1),
    ]


def test_index_put_strategy_requires_index_sequences():
    with pytest.raises(AssertionError, match="must be a sequence"):
        index_put_single_dim_strategy("op", [meta((2, 3)), None, meta((2, 3))], {})


def test_index_fill_scalar_strategy():
    strategies = index_fill_scalar_single_dim_strategy(
        "op", [meta((2, 3, 4)), 1], {}
    )

    assert strategies[0] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        Replicate(),
    ]
    assert strategies[1] == [
        _ShardingPlaceholder(2),
        _ShardingPlaceholder(2),
        Replicate(),
    ]
    assert [row[0].reduce_op for row in strategies[2:]] == ["avg", "max", "min"]


def test_index_fill_tensor_strategy():
    strategies = index_fill_tensor_single_dim_strategy(
        "op", [meta((2, 3, 4)), 1], {}
    )

    assert strategies[0] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        Replicate(),
        Replicate(),
    ]
    assert [row[0].reduce_op for row in strategies[2:]] == [
        "sum",
        "avg",
        "min",
        "max",
    ]


def test_index_reduce_strategy():
    strategies = index_reduce_single_dim_strategy("op", [meta((2, 3, 4)), 1], {})

    assert strategies[0] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        Replicate(),
        _ShardingPlaceholder(0),
    ]
    assert len(strategies) == 2


def test_index_dim_strategy_accepts_partial_rules():
    def shard_row(dim):
        return [_ShardingPlaceholder(dim), Replicate()]

    result = _index_dim_strategy(
        [meta((2, 3, 4)), 1],
        shard_row,
        [[Partial("sum"), Partial("sum")]],
    )

    assert result == [
        [_ShardingPlaceholder(0), Replicate()],
        [_ShardingPlaceholder(2), Replicate()],
        [Partial("sum"), Partial("sum")],
    ]


# --- splitting ------------------------------------------------------------


def test_split_strategy_generates_remainders():
    strategies = split_single_dim_strategy("op", [meta((5, 3)), 2, 0], {})

    assert strategies[0] == [_ShardingPlaceholder(1)] * 4
    assert [row[0].reduce_op for row in strategies[1:]] == [
        "sum",
        "avg",
        "min",
        "max",
    ]


def test_split_strategy_accepts_section_sizes():
    strategies = split_single_dim_strategy(
        "op", [meta((5, 3)), (2, 3), 0], {}
    )

    assert strategies[0] == [_ShardingPlaceholder(1)] * 3


def test_split_strategy_requires_positive_sizes():
    with pytest.raises(AssertionError, match="split size must be positive"):
        split_single_dim_strategy("op", [meta((5, 3)), 0, 0], {})


def test_split_strategy_requires_sized_sections():
    with pytest.raises(AssertionError, match="sections must be sized"):
        split_single_dim_strategy("op", [meta((5, 3)), 1.5, 0], {})


# --- unbinding ------------------------------------------------------------


def test_unbind_strategy_shifts_remaining_dimensions():
    mesh = FlatMesh(2)
    input_strategy = strategy(
        DTensorSpec(mesh, (Replicate(), Shard(1)), meta((2, 3)))
    )

    result = gen_unbind_strategy(OpSchema("unbind", [input_strategy, 0]))

    assert len(result.strategies) == 1
    entry = result.strategies[0]
    assert len(entry.output_specs) == 2
    assert entry.output_specs[0].placements == (Replicate(), Shard(0))
    assert entry.redistribute_cost == [[0.0]]


def test_unbind_strategy_rejects_sharded_removed_dimensions():
    mesh = FlatMesh(2)
    input_strategy = strategy(
        DTensorSpec(mesh, (Shard(0), Replicate()), meta((2, 3)))
    )

    with pytest.raises(RuntimeError, match="cannot remove a sharded dimension"):
        gen_unbind_strategy(OpSchema("unbind", [input_strategy, 0]))


def test_unbind_strategy_requires_an_operation_strategy():
    with pytest.raises(AssertionError, match="expected operation strategy"):
        gen_unbind_strategy(OpSchema("unbind", [None]))


# --- output-only factories ------------------------------------------------


def test_eye_out_accepts_output_metadata():
    assert eye_out_single_dim_strategy("op", [], {}) == []
    assert eye_out_single_dim_strategy("op", [], {"out": meta((3, 3))}) == []


def test_eye_out_rejects_non_metadata_outputs():
    with pytest.raises(AssertionError, match="expected tensor metadata"):
        eye_out_single_dim_strategy("op", [], {"out": (3, 3)})


# --- generic dimension helpers -------------------------------------------


def test_pass_through_partials_counts_inputs():
    assert _pass_through_partials() == [
        [Partial(op), Partial(op)] for op in ("sum", "avg", "min", "max")
    ]
    assert _pass_through_partials(2) == [
        [Partial(op), Partial(op), Partial(op)]
        for op in ("sum", "avg", "min", "max")
    ]


def test_shard_inactive_dims_skips_active_dimensions():
    assert _shard_inactive_dims(3, {1}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(2), _ShardingPlaceholder(2)],
    ]
    assert _shard_inactive_dims(3, {1}, 2) == [
        [_ShardingPlaceholder(0)] * 3,
        [_ShardingPlaceholder(2)] * 3,
    ]
    assert _shard_inactive_dims(2, {0, 1}, 2) == []


def test_roll_strategy_shards_dimensions_that_do_not_move():
    strategies = roll_single_dim_strategy("op", [meta((2, 3, 4)), 1, [1]], {})

    assert strategies[0] == [_ShardingPlaceholder(0), _ShardingPlaceholder(0)]
    assert strategies[1] == [_ShardingPlaceholder(2), _ShardingPlaceholder(2)]
    assert strategies[2] == [Partial("sum"), Partial("sum")]


def test_roll_strategy_without_dimensions_moves_every_dimension():
    strategies = roll_single_dim_strategy("op", [meta((2, 3, 4)), 1, []], {})

    assert strategies == [
        [Partial(op), Partial(op)] for op in ("sum", "avg", "min", "max")
    ]


def test_flip_strategy_shards_inactive_dimensions():
    strategies = flip_single_dim_strategy("op", [meta((2, 3, 4)), [0]], {})

    assert strategies[0] == [_ShardingPlaceholder(1), _ShardingPlaceholder(1)]
    assert strategies[1] == [_ShardingPlaceholder(2), _ShardingPlaceholder(2)]


def test_fft_strategy_shards_inactive_dimensions():
    strategies = fft_single_dim_strategy("op", [meta((2, 3, 4)), [-1]], {})

    assert strategies[0] == [_ShardingPlaceholder(0), _ShardingPlaceholder(0)]
    assert strategies[1] == [_ShardingPlaceholder(1), _ShardingPlaceholder(1)]


# --- registration ---------------------------------------------------------


def test_register_tensor_ops_installs_every_rule(monkeypatch):
    calls = []
    stack_calls = []
    original_ready = module._TENSOR_OPS_READY
    dispatcher = SimpleNamespace(
        sharding_propagator=SimpleNamespace(
            register_op_strategy=lambda name, function, info: stack_calls.append(
                (name, function, info)
            )
        )
    )

    def record(names, function, schema_info=None, **kwargs):
        calls.append((tuple(names), function, schema_info, kwargs))

    monkeypatch.setattr(module, "_register_single_dim", record)
    monkeypatch.setattr(module, "DTensor", SimpleNamespace(_op_dispatcher=dispatcher))
    module._TENSOR_OPS_READY = False
    try:
        register_tensor_ops()

        assert len(calls) == 31
        by_name = {entry[0][0]: entry for entry in calls}
        assert by_name["clone"][3] == {
            "allow_unbacked_sharding": True,
            "allow_uneven_sharding": True,
        }
        assert by_name["_to_copy"][0] == ("_to_copy", "to_copy")
        assert by_name["_to_copy"][2].static_kwargkey == ["dtype"]
        assert by_name["cat"][3]["allow_unbacked_sharding"] is False
        assert by_name["split"][3]["allow_unbacked_sharding"] is False
        assert by_name["index"][2].needs_pytree is True
        assert "stack" not in by_name
        assert "unbind" not in by_name
        assert [name for name, _, _ in stack_calls] == ["stack", "unbind"]
        assert stack_calls[0][2].needs_pytree is True
    finally:
        module._TENSOR_OPS_READY = original_ready


def test_register_tensor_ops_is_idempotent(monkeypatch):
    calls = []
    original_ready = module._TENSOR_OPS_READY
    dispatcher = SimpleNamespace(
        sharding_propagator=SimpleNamespace(register_op_strategy=lambda *args: None)
    )

    def record(names, function, schema_info=None, **kwargs):
        calls.append(names)

    monkeypatch.setattr(module, "_register_single_dim", record)
    monkeypatch.setattr(module, "DTensor", SimpleNamespace(_op_dispatcher=dispatcher))
    module._TENSOR_OPS_READY = False
    try:
        register_tensor_ops()
        count = len(calls)
        register_tensor_ops()
        assert len(calls) == count
    finally:
        module._TENSOR_OPS_READY = original_ready
