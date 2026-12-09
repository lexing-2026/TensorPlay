"""Placement rules for matrix products and attention kernels.

The value-based entry points are exercised with light-weight distributed
specifications and the single-dimension entry points with plain metadata, so
no real device mesh or collective is involved.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import OpSchema, OpStrategy
from tensorplay.distributed.tensor._ops._matrix_ops import (
    _bias_dim_map,
    _bias_output_dim,
    _broadcast_shapes,
    _matrix_output_dim,
    _matrix_output_shape,
    _matrix_output_spec,
    _merge_matrix_placement,
    _meta,
    _mm_output_spec,
    _placeholder_or_shard,
    _scaled_dot_product_cudnn_attention_backward_base_strategies,
    scaled_dot_product_cudnn_attention_backward_single_dim_strategy,
    _scaled_dot_product_cudnn_attention_base_strategies,
    scaled_dot_product_cudnn_attention_single_dim_strategy,
    _scaled_dot_product_efficient_attention_backward_base_strategies,
    scaled_dot_product_efficient_attention_backward_single_dim_strategy,
    _scaled_dot_product_efficient_attention_base_strategies,
    scaled_dot_product_efficient_attention_single_dim_strategy,
    _scaled_dot_product_flash_attention_backward_base_strategies,
    scaled_dot_product_flash_attention_backward_single_dim_strategy,
    _scaled_dot_product_flash_attention_base_strategies,
    scaled_dot_product_flash_attention_single_dim_strategy,
    _scaled_mm_scale_placement,
    _shape_dim,
    _spec,
    _transpose_strategy,
    _valid_grouped_mm_strides,
    addmm_single_dim_strategy,
    baddbmm_single_dim_strategy,
    bmm_single_dim_strategy,
    constant_pad_nd_single_dim_strategy,
    dot_single_dim_strategy,
    gen_single_dim_einsum_strategies,
    grouped_mm_single_dim_strategy,
    linear_single_dim_strategy,
    mm_single_dim_strategy,
    scaled_mm_single_dim_strategy,
    transpose_single_dim_strategy,
)
from tensorplay.distributed.tensor._ops.single_dim_strategy import (
    _ShardingPlaceholder,
)
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Replicate,
    Shard,
    _StridedShard,
)

# --- specifications and metadata ------------------------------------------


class Mesh:
    def __init__(self, sizes=(2,)):
        self._sizes = tuple(sizes)

    def ndim(self):
        return len(self._sizes)

    def size(self, dimension):
        return self._sizes[dimension]

    @property
    def shape(self):
        return self._sizes


def meta(shape):
    stride = []
    running = 1
    for size in reversed(tuple(shape)):
        stride.append(running)
        running *= int(size)
    return TensorMeta(tuple(shape), tuple(reversed(stride)), tp.float32)


_DEFAULT_MESH = Mesh()


def spec(shape, placements, mesh=None):
    if mesh is None:
        mesh = _DEFAULT_MESH
    return DTensorSpec(mesh, tuple(placements), None if shape is None else meta(shape))


# --- output shape arithmetic ----------------------------------------------


def test_empty_operands_are_rejected():
    with pytest.raises(ValueError, match="at least one dimension"):
        _matrix_output_shape((), (2, 3))


def test_vector_products_produce_scalars():
    assert _matrix_output_shape((3,), (3,)) == ()


def test_vector_products_need_matching_lengths():
    with pytest.raises(ValueError, match="same length"):
        _matrix_output_shape((3,), (4,))


def test_vector_matrix_products_use_the_matrix_layout():
    assert _matrix_output_shape((3,), (3, 4)) == (4,)
    assert _matrix_output_shape((2, 3, 4), (4,)) == (2, 3)


def test_vector_matrix_products_check_the_contraction():
    with pytest.raises(ValueError, match="incompatible contraction"):
        _matrix_output_shape((3,), (4, 5))
    with pytest.raises(ValueError, match="incompatible contraction"):
        _matrix_output_shape((2, 3), (5,))


def test_matrix_products_combine_batch_dimensions():
    assert _matrix_output_shape((2, 3), (3, 4)) == (2, 4)
    assert _matrix_output_shape((5, 2, 3), (3, 4)) == (5, 2, 4)
    assert _matrix_output_shape((2, 3), (5, 3, 4)) == (5, 2, 4)
    assert _matrix_output_shape((5, 1, 2, 3), (4, 3, 6)) == (5, 4, 2, 6)


def test_matrix_products_reject_bad_contractions():
    with pytest.raises(ValueError, match="incompatible contraction"):
        _matrix_output_shape((2, 3), (4, 5))


def test_batch_dimensions_are_right_aligned():
    assert _broadcast_shapes((2,), (3, 2)) == (3, 2)
    assert _broadcast_shapes((5, 1), (1, 4)) == (5, 4)
    assert _broadcast_shapes((), (2, 3)) == (2, 3)


def test_non_broadcastable_batches_are_rejected():
    with pytest.raises(ValueError, match="not broadcastable"):
        _broadcast_shapes((2, 3), (4, 3))
    with pytest.raises(ValueError, match="not broadcastable"):
        _broadcast_shapes((5,), (2, 3))


def test_left_operand_output_dimensions():
    assert _matrix_output_dim("left", 0, 2, 2) == 0
    assert _matrix_output_dim("left", 1, 2, 2) is None
    assert _matrix_output_dim("left", 1, 3, 3) == 1
    assert _matrix_output_dim("left", 2, 3, 3) is None
    assert _matrix_output_dim("left", 0, 3, 3) == 0
    assert _matrix_output_dim("left", 0, 1, 2) is None


def test_right_operand_output_dimensions():
    assert _matrix_output_dim("right", 0, 2, 2) is None
    assert _matrix_output_dim("right", 1, 2, 2) == 1
    assert _matrix_output_dim("right", 0, 1, 2) is None
    assert _matrix_output_dim("right", 1, 3, 3) is None
    assert _matrix_output_dim("right", 2, 3, 3) == 2
    assert _matrix_output_dim("right", 0, 3, 3) == 0


def test_bias_dimensions_are_right_aligned():
    assert _bias_dim_map(2, (3,)) == (None, 0)
    assert _bias_dim_map(2, (1, 3)) == (None, 1)
    assert _bias_dim_map(3, (2, 3)) == (None, 0, 1)
    assert _bias_dim_map(3, (2, 3, 4)) == (0, 1, 2)


def test_bias_output_dimensions_are_offset():
    assert _bias_output_dim(1, 0, 2) == 1
    assert _bias_output_dim(2, 1, 3) == 2


def test_shape_dimensions_are_read_defensively():
    value = spec((2, 3), (Replicate(),))

    assert _shape_dim(value, 0) == 2
    assert _shape_dim(value, 5) is None
    assert _shape_dim(object(), 0) is None


# --- helper placement conversions -----------------------------------------


def test_placements_survive_placeholder_conversion():
    assert _placeholder_or_shard(1, Shard(0)) == Shard(1)
    assert _placeholder_or_shard(2, Replicate()) == _ShardingPlaceholder(2)
    strided = _placeholder_or_shard(1, _StridedShard(0, split_factor=3))
    assert isinstance(strided, _StridedShard)
    assert (strided.dim, strided.split_factor) == (1, 3)


def test_placement_merging_prefers_the_stronger_constraint():
    assert _merge_matrix_placement(None, Replicate()) == Replicate()
    shard = Shard(0)
    assert _merge_matrix_placement(shard, Shard(0)) is shard
    assert _merge_matrix_placement(Partial("sum"), Partial("sum")) == Partial("sum")
    assert _merge_matrix_placement(Partial("sum"), Partial("avg")) == Replicate()
    assert _merge_matrix_placement(Shard(0), Partial("sum")) == Replicate()


def test_scale_placements_follow_the_scale_shape():
    assert _scaled_mm_scale_placement(Shard(0), (1, 1), 0) == Replicate()
    assert _scaled_mm_scale_placement(Shard(0), (2, 3), 0) == Shard(0)
    assert _scaled_mm_scale_placement(Shard(1), (4,), 1) is None
    assert _scaled_mm_scale_placement(Shard(0), (4,), 1) == Shard(0)
    assert _scaled_mm_scale_placement(Replicate(), (4,), 0) == Replicate()
    assert _scaled_mm_scale_placement(Partial("sum"), (4,), 0) == Replicate()


def test_scale_placements_convert_placeholders():
    assert (
        _scaled_mm_scale_placement(_ShardingPlaceholder(1), (4,), 1) is None
    )
    assert _scaled_mm_scale_placement(
        _ShardingPlaceholder(0), (4,), 1
    ) == _ShardingPlaceholder(0)


def test_metadata_helpers_accept_specifications_and_strategies():
    value = spec((2, 3), (Replicate(),))
    assert _spec(value) is value
    assert _spec(5) is None
    assert _meta(value) is value.tensor_meta
    assert _meta(value.tensor_meta) is value.tensor_meta
    assert _meta(5) is None

    strategy = SimpleNamespace(output_spec=value)
    assert _meta(SimpleNamespace(strategies=[strategy])) is value.tensor_meta


# --- transposition --------------------------------------------------------


def test_transpose_strategies_cover_ranked_inputs():
    strategies = _transpose_strategy([meta((2, 3, 4))])

    assert strategies[0] == [_ShardingPlaceholder(1), _ShardingPlaceholder(0)]
    assert strategies[1] == [_ShardingPlaceholder(0), _ShardingPlaceholder(1)]
    assert [entry[0].reduce_op for entry in strategies[2:]] == [
        "sum",
        "avg",
        "max",
        "min",
    ]


def test_transpose_strategies_for_flat_inputs_reuse_the_same_dimension():
    strategies = _transpose_strategy([meta((3,))])

    assert strategies[0] == [_ShardingPlaceholder(0), _ShardingPlaceholder(0)]
    assert len(strategies) == 5


def test_transpose_requires_metadata():
    with pytest.raises(AssertionError, match="requires tensor metadata"):
        _transpose_strategy([])
    with pytest.raises(AssertionError, match="requires tensor metadata"):
        transpose_single_dim_strategy("op", ())


def test_transpose_of_distributed_values_swaps_layout():
    value = spec((2, 3), (Shard(0), Replicate()), Mesh((2, 2)))

    result = transpose_single_dim_strategy(value, 0, 1)

    assert isinstance(result, DTensorSpec)
    assert result.placements == (Shard(1), Replicate())
    assert result.shape == (3, 2)
    assert result.stride == (1, 3)


def test_transpose_keeps_reductions_in_place():
    value = spec((2, 3), (Partial("sum"), Replicate()))

    result = transpose_single_dim_strategy(value, 0, 1)

    assert result.placements == (Partial("sum"), Replicate())


def test_transpose_of_operation_schemas_builds_strategies():
    result = transpose_single_dim_strategy("op", [meta((2, 3))])

    assert len(result) == 6


# --- matrix output specifications ----------------------------------------


def test_matrix_output_specs_derive_contiguous_strides():
    result = _matrix_output_spec(
        spec((2, 3), (Replicate(),)),
        spec((3, 4), (Replicate(),)),
        [Replicate()],
    )

    assert result.shape == (2, 4)
    assert result.stride == (4, 1)


def test_matrix_output_specs_tolerate_missing_metadata():
    value = DTensorSpec(Mesh(), (Replicate(),), None)

    result = _matrix_output_spec(value, value, [Replicate()])

    assert result.tensor_meta is None


def test_matrix_output_specs_require_distributed_values():
    with pytest.raises(TypeError, match="distributed tensor values"):
        _matrix_output_spec(1, 2, [Replicate()])


def test_contracting_shards_become_reductions():
    left = spec((2, 3), (Shard(1),))
    right = spec((3, 4), (Replicate(),))

    result = _mm_output_spec(left, right)

    assert result.placements == (Partial("sum"),)
    assert result.shape == (2, 4)


def test_right_contracting_shards_become_reductions():
    left = spec((2, 3), (Replicate(),))
    right = spec((3, 4), (Shard(0),))

    assert _mm_output_spec(left, right).placements == (Partial("sum"),)


def test_output_shards_follow_their_operand_dimension():
    left = spec((2, 3), (Shard(0),))
    right = spec((3, 4), (Replicate(),))
    assert _mm_output_spec(left, right).placements == (Shard(0),)

    left = spec((2, 3), (Replicate(),))
    right = spec((3, 4), (Shard(1),))
    assert _mm_output_spec(left, right).placements == (Shard(1),)


def test_conflicting_output_shards_fall_back_to_replication():
    left = spec((2, 3), (Shard(0),))
    right = spec((3, 4), (Shard(0),))

    assert _mm_output_spec(left, right).placements == (Replicate(),)


def test_invalid_shard_dimensions_fall_back_to_replication():
    left = spec((2, 3), (Shard(7),))
    right = spec((3, 4), (Replicate(),))

    assert _mm_output_spec(left, right).placements == (Replicate(),)


def test_operands_must_share_a_mesh():
    left = spec((2, 3), (Replicate(),))
    right = spec((3, 4), (Replicate(),), Mesh())

    with pytest.raises(ValueError, match="same mesh"):
        _mm_output_spec(left, right)


def test_operands_must_share_a_mesh_rank():
    mesh = Mesh((2, 2))
    left = DTensorSpec(mesh, (Replicate(),), meta((2, 3)))
    right = DTensorSpec(mesh, (Replicate(), Replicate()), meta((3, 4)))

    with pytest.raises(ValueError, match="same mesh rank"):
        _mm_output_spec(left, right)


def test_unit_batch_dimensions_do_not_force_sharding():
    mesh = Mesh()
    left = spec((1, 2, 3), (Shard(0),), mesh)
    right = spec((1, 3, 4), (Replicate(),), mesh)

    assert _mm_output_spec(left, right).placements == (Replicate(),)


def test_batched_operands_map_batch_shards():
    left = spec((5, 2, 3), (Shard(0),))
    right = spec((5, 3, 4), (Replicate(),))

    assert _mm_output_spec(left, right).placements == (Shard(0),)


def test_vector_operands_map_their_contraction():
    left = spec((3,), (Shard(0),))
    right = spec((3, 4), (Replicate(),))

    result = _mm_output_spec(left, right)

    assert result.placements == (Partial("sum"),)
    assert result.shape == (4,)


def test_bias_shards_map_onto_output_dimensions():
    left = spec((2, 3), (Replicate(),))
    right = spec((3, 4), (Replicate(),))
    bias = spec((4,), (Shard(0),), left.mesh)

    assert _mm_output_spec(left, right, bias).placements == (Shard(1),)


def test_unit_bias_dimensions_do_not_force_sharding():
    left = spec((2, 3), (Replicate(),))
    right = spec((3, 4), (Replicate(),))
    bias = spec((1,), (Shard(0),), left.mesh)

    assert _mm_output_spec(left, right, bias).placements == (Replicate(),)


def test_bias_reductions_are_kept():
    left = spec((2, 3), (Replicate(),))
    right = spec((3, 4), (Replicate(),))
    bias = spec((4,), (Partial("sum"),), left.mesh)

    assert _mm_output_spec(left, right, bias).placements == (Partial("sum"),)


def test_bias_must_share_the_mesh():
    left = spec((2, 3), (Replicate(),))
    right = spec((3, 4), (Replicate(),))
    bias = spec((4,), (Replicate(),), Mesh())

    with pytest.raises(ValueError, match="bias must use the same mesh"):
        _mm_output_spec(left, right, bias)


def test_bias_rank_cannot_exceed_the_output_rank():
    left = spec((2, 3), (Replicate(),))
    right = spec((3, 4), (Replicate(),))
    bias = spec((2, 1, 4), (Replicate(),), left.mesh)

    with pytest.raises(ValueError, match="rank exceeds"):
        _mm_output_spec(left, right, bias)


def test_bias_invalid_dimensions_fall_back_to_replication():
    left = spec((2, 3), (Replicate(),))
    right = spec((3, 4), (Replicate(),))
    bias = spec((2, 4), (Shard(9),), left.mesh)

    assert _mm_output_spec(left, right, bias).placements == (Replicate(),)


# --- strategy generators --------------------------------------------------


def test_plain_einsum_strategies_distribute_contractions():
    strategies = gen_single_dim_einsum_strategies("mk,kn->mn")

    assert strategies[0] == [
        Partial("sum"),
        _ShardingPlaceholder(1),
        _ShardingPlaceholder(0),
    ]
    assert len(strategies) == 7


def test_batched_einsum_strategies_include_batch_and_output_dims():
    strategies = gen_single_dim_einsum_strategies("bmk,bkn->bmn")

    assert strategies[0] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
    ]
    assert strategies[1] == [
        Partial("sum"),
        _ShardingPlaceholder(2),
        _ShardingPlaceholder(1),
    ]
    assert strategies[2] == [
        _ShardingPlaceholder(1),
        _ShardingPlaceholder(1),
        Replicate(),
    ]
    assert strategies[3] == [
        _ShardingPlaceholder(2),
        Replicate(),
        _ShardingPlaceholder(2),
    ]
    assert len(strategies) == 8


def test_einsum_bias_entries_follow_the_output_map():
    strategies = gen_single_dim_einsum_strategies("mk,kn->mn", bias_shape=(1, 4))

    batch_entry = strategies[0]
    assert batch_entry[0] == Partial("sum")
    assert batch_entry[1] == Partial("sum")
    assert batch_entry[2] == _ShardingPlaceholder(1)


def test_einsum_bias_with_padding_replicates_broadcast_dims():
    strategies = gen_single_dim_einsum_strategies("bmk,bkn->bmn", bias_shape=(4,))

    assert strategies[0][1] == Replicate()


def test_dot_strategies_use_plain_contraction():
    strategies = dot_single_dim_strategy(None, [], {})

    assert strategies[0] == [
        Partial("sum"),
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
    ]


def test_mm_strategy_dispatches_on_tensor_values():
    left = spec((2, 3), (Shard(1),))
    right = spec((3, 4), (Replicate(),), left.mesh)

    assert mm_single_dim_strategy(left, right).placements == (Partial("sum"),)
    assert len(mm_single_dim_strategy("left", "right")) == 7


def test_linear_transposes_the_weight():
    value = spec((2, 3), (Shard(0),))
    weight = spec((4, 3), (Replicate(),), value.mesh)

    result = linear_single_dim_strategy(value, weight)

    assert result.shape == (2, 4)
    assert result.placements == (Shard(0),)


def test_addmm_with_values_uses_the_first_argument_as_bias():
    bias = spec((4,), (Replicate(),))
    left = spec((2, 3), (Replicate(),), bias.mesh)
    right = spec((3, 4), (Replicate(),), bias.mesh)

    result = addmm_single_dim_strategy(bias, left, right)

    assert result.placements == (Replicate(),)


def test_addmm_with_schemas_builds_einsum_strategies():
    assert len(addmm_single_dim_strategy("op", [meta((2, 3)), meta((3, 4))])) == 7


def test_bmm_dispatches_on_tensor_values():
    left = spec((2, 5, 3), (Shard(0),))
    right = spec((2, 3, 4), (Replicate(),), left.mesh)

    assert bmm_single_dim_strategy(left, right).placements == (Shard(0),)
    assert len(bmm_single_dim_strategy("left", "right")) == 8


def test_baddbmm_uses_the_bias_shape_from_schemas():
    strategies = baddbmm_single_dim_strategy("op", [meta((2, 3, 4))])

    assert len(strategies[0]) == 4


def test_baddbmm_dispatches_on_tensor_values():
    bias = spec((2, 3, 4), (Replicate(),))
    left = spec((2, 5, 3), (Replicate(),), bias.mesh)
    right = spec((2, 3, 4), (Replicate(),), bias.mesh)

    assert baddbmm_single_dim_strategy(bias, left, right).shape == (2, 5, 4)


def test_scaled_mm_adds_scale_placements():
    scales = [meta((1,)), meta((1,))]

    strategies = scaled_mm_single_dim_strategy(
        "op", [None, None, scales[0], scales[1]], {}
    )

    assert len(strategies) == 7
    assert strategies[0][-2:] == [Replicate(), Replicate()]


def test_scaled_mm_skips_strategies_without_scale_placements():
    strategies = scaled_mm_single_dim_strategy(
        "op",
        [None, None, meta((2,)), meta((2,))],
        {},
    )

    assert len(strategies) == 6
    assert all(len(entry) == 5 for entry in strategies)


def test_scaled_mm_requires_scale_metadata():
    with pytest.raises(AssertionError, match="scale metadata"):
        scaled_mm_single_dim_strategy("op", [], {})


# --- padding and grouped products ----------------------------------------


def test_padding_keeps_unpadded_dimensions():
    strategies = constant_pad_nd_single_dim_strategy(
        "op", [meta((2, 3)), (0, 1)], {}
    )

    assert strategies[:1] == [[_ShardingPlaceholder(0), _ShardingPlaceholder(0)]]
    assert [entry[0].reduce_op for entry in strategies[1:]] == [
        "sum",
        "avg",
        "max",
        "min",
    ]


def test_zero_padding_keeps_all_dimensions():
    strategies = constant_pad_nd_single_dim_strategy("op", [meta((2, 3)), (0, 0)], {})

    assert len(strategies) == 6
    assert strategies[1] == [_ShardingPlaceholder(1), _ShardingPlaceholder(1)]


def test_non_zero_padding_drops_the_sum_reduction():
    strategies = constant_pad_nd_single_dim_strategy(
        "op", [meta((2, 3)), (0, 1), 5], {}
    )

    assert [entry[0].reduce_op for entry in strategies[1:]] == ["avg", "max", "min"]


def test_padding_requires_metadata():
    with pytest.raises(AssertionError, match="padding requires tensor metadata"):
        constant_pad_nd_single_dim_strategy("op", [None], {})


def test_zero_operands_default_to_the_whole_padding():
    strategies = constant_pad_nd_single_dim_strategy("op", [meta((2, 3))], {})

    assert len(strategies) == 6


def test_grouped_mm_strides_require_row_or_column_layouts():
    assert _valid_grouped_mm_strides(None, None, [spec((2, 3), (Replicate(),))], None)
    assert _valid_grouped_mm_strides(None, None, [spec((2, 3), (Replicate(),))], None) is True
    transposed = DTensorSpec(Mesh(), (Replicate(),), TensorMeta((2, 3), (1, 2), tp.float32))
    assert _valid_grouped_mm_strides(None, None, [transposed], None) is True


def test_grouped_mm_strides_reject_bad_layouts():
    bad = DTensorSpec(Mesh(), (Replicate(),), TensorMeta((2, 3), (5, 2), tp.float32))
    assert _valid_grouped_mm_strides(None, None, [bad], None) is False
    assert _valid_grouped_mm_strides(None, None, [spec((3,), (Replicate(),))], None) is False
    assert _valid_grouped_mm_strides(None, None, [DTensorSpec(Mesh(), (Replicate(),), None)], None) is False


def test_grouped_mm_strides_only_inspect_the_first_two_operands():
    good = spec((2, 3), (Replicate(),))
    bad = DTensorSpec(Mesh(), (Replicate(),), TensorMeta((2, 3), (5, 2), tp.float32))

    assert _valid_grouped_mm_strides(None, None, [good, good, bad], None) is True
    assert _valid_grouped_mm_strides(None, None, [good, bad], None) is False


def test_grouped_mm_exposes_reductions_for_each_operand():
    strategies = grouped_mm_single_dim_strategy("op", [meta((2, 3)), meta((3, 4))], {})

    assert strategies[0] == [Partial("sum"), Partial("sum"), Replicate()]
    assert strategies[1] == [Partial("sum"), Replicate(), Partial("sum")]


def test_grouped_mm_adapts_to_batched_operands():
    pairs = {
        ((2, 3), (4, 3, 5)): 4,
        ((4, 2, 3), (3, 5)): 4,
        ((2, 3), (3, 4)): 4,
        ((4, 2, 3), (4, 3, 5)): 6,
    }
    for (left_shape, right_shape), count in pairs.items():
        strategies = grouped_mm_single_dim_strategy(
            "op", [meta(left_shape), meta(right_shape)], {}
        )
        assert len(strategies) == count


def test_grouped_mm_appends_a_tail_placement_when_asked():
    strategies = grouped_mm_single_dim_strategy(
        "op", [meta((2, 3)), meta((3, 5)), "scale"], {}
    )

    assert strategies[0][-1] == Replicate()
    assert all(len(entry) == 4 for entry in strategies)


def test_grouped_mm_requires_metadata():
    with pytest.raises(AssertionError, match="grouped matrix multiplication"):
        grouped_mm_single_dim_strategy("op", [None, None], {})


# --- attention helpers ----------------------------------------------------


def _schema(args):
    return OpSchema("op", list(args))


def _strategy():
    return OpStrategy([])


def test_flash_attention_base_strategies_replicate_by_default():
    schema = _schema([_strategy(), None, None, None, None, False])

    strategies = _scaled_dot_product_flash_attention_base_strategies(schema)

    assert len(strategies) == 3
    assert all(len(entry) == 12 for entry in strategies)
    assert strategies[0][0] == Replicate()
    assert strategies[1][0] == Shard(1)
    assert strategies[2][0] == Shard(0)
    assert strategies[0][8] == Replicate()


def test_flash_attention_base_strategies_shard_debug_masks():
    schema = _schema([_strategy(), None, None, None, None, True])

    strategies = _scaled_dot_product_flash_attention_base_strategies(schema)

    assert strategies[0][8] == Replicate()
    assert strategies[1][8] == Shard(1)
    assert strategies[2][8] == Shard(0)


def test_flash_attention_base_strategies_require_a_strategy():
    with pytest.raises(AssertionError, match="expected OpStrategy"):
        _scaled_dot_product_flash_attention_base_strategies(_schema([None]))


def test_flash_attention_strategies_expand_placeholders():
    args = [meta((2, 3, 4, 5)), None, None, None, None, False]

    strategies = scaled_dot_product_flash_attention_single_dim_strategy("op", args, {})

    assert len(strategies) == 2
    assert strategies[0][0] == _ShardingPlaceholder(1)
    assert strategies[1][0] == _ShardingPlaceholder(0)
    assert strategies[0][8] == Replicate()


def test_flash_attention_strategies_require_metadata():
    with pytest.raises(AssertionError, match="expected TensorMeta"):
        scaled_dot_product_flash_attention_single_dim_strategy("op", [None], {})


def test_flash_attention_debug_masks_follow_the_head_dimension():
    args = [meta((2, 3, 4, 5)), None, None, None, None, True]

    strategies = scaled_dot_product_flash_attention_single_dim_strategy("op", args, {})

    assert strategies[0][8] == _ShardingPlaceholder(1)
    assert strategies[1][8] == _ShardingPlaceholder(0)


def test_flash_attention_backward_base_strategies_count_inputs():
    schema = _schema(
        [
            None,
            _strategy(),
            _strategy(),
            _strategy(),
            _strategy(),
            _strategy(),
            _strategy(),
        ]
    )

    strategies = _scaled_dot_product_flash_attention_backward_base_strategies(schema)

    assert len(strategies) == 3
    assert all(entry == Replicate() for entry in strategies[0])
    assert all(entry == Shard(1) for entry in strategies[1])
    assert all(entry == Shard(0) for entry in strategies[2])


def test_flash_attention_backward_base_strategies_need_six_inputs():
    schema = _schema([None, _strategy(), None])

    with pytest.raises(AssertionError, match="at least 6 tensor inputs"):
        _scaled_dot_product_flash_attention_backward_base_strategies(schema)


def test_flash_attention_backward_base_strategies_require_a_strategy():
    with pytest.raises(AssertionError, match="expected OpStrategy"):
        _scaled_dot_product_flash_attention_backward_base_strategies(
            _schema([None, None, None])
        )


def test_flash_attention_backward_strategies_expand_all_inputs():
    args = [meta((4,)) for _ in range(6)]

    strategies = scaled_dot_product_flash_attention_backward_single_dim_strategy(
        "op", args, {}
    )

    assert len(strategies) == 2
    assert all(entry == _ShardingPlaceholder(1) for entry in strategies[0][:9])
    assert all(entry == Replicate() for entry in strategies[0][9:])
    assert all(entry == _ShardingPlaceholder(0) for entry in strategies[1][:9])


def test_flash_attention_backward_strategies_need_six_metas():
    with pytest.raises(AssertionError, match="at least 6 tensor inputs"):
        scaled_dot_product_flash_attention_backward_single_dim_strategy(
            "op", [meta((4,))], {}
        )


def test_efficient_attention_base_strategies_follow_logsumexp_and_bias():
    schema = _schema([_strategy(), None, None, None, False])

    strategies = _scaled_dot_product_efficient_attention_base_strategies(schema)

    assert len(strategies) == 3
    assert len(strategies[0]) == 7
    assert strategies[1][1] == Replicate()
    assert strategies[2][1] == Replicate()


def test_efficient_attention_base_strategies_add_bias_and_logsumexp():
    schema = _schema([_strategy(), None, None, "bias", True])

    strategies = _scaled_dot_product_efficient_attention_base_strategies(schema)

    assert len(strategies[0]) == 8
    assert strategies[0][-1] == Replicate()
    assert strategies[1][-1] == Shard(1)
    assert strategies[1][1] == Shard(1)


def test_efficient_attention_base_strategies_require_a_strategy():
    with pytest.raises(AssertionError, match="expected OpStrategy"):
        _scaled_dot_product_efficient_attention_base_strategies(
            _schema([None, None, None, None, False])
        )


def test_efficient_attention_strategies_expand_the_same_shape():
    args = [meta((2, 3, 4, 5)), None, None, None, False]

    strategies = scaled_dot_product_efficient_attention_single_dim_strategy(
        "op", args, {}
    )

    assert len(strategies) == 2
    assert len(strategies[0]) == 7
    assert strategies[0][1] == Replicate()
    assert strategies[1][0] == _ShardingPlaceholder(0)


def test_efficient_attention_strategies_add_bias_entries():
    args = [meta((2, 3, 4, 5)), None, None, meta((2, 3, 4, 5)), True]

    strategies = scaled_dot_product_efficient_attention_single_dim_strategy(
        "op", args, {}
    )

    assert len(strategies[0]) == 8
    assert strategies[0][-1] == _ShardingPlaceholder(1)
    assert strategies[1][-1] == _ShardingPlaceholder(0)
    assert strategies[0][1] == _ShardingPlaceholder(1)


def test_efficient_attention_strategies_require_metadata():
    with pytest.raises(AssertionError, match="expected TensorMeta"):
        scaled_dot_product_efficient_attention_single_dim_strategy("op", [None], {})


def test_efficient_attention_backward_base_strategies_without_bias():
    schema = _schema([None, _strategy(), None, None, None])

    strategies = _scaled_dot_product_efficient_attention_backward_base_strategies(schema)

    assert len(strategies[0]) == 12
    assert strategies[0][3] is None
    assert strategies[1][-2:] == [Replicate(), Replicate()]


def test_efficient_attention_backward_base_strategies_with_bias():
    schema = _schema([None, _strategy(), None, None, "bias"])

    strategies = _scaled_dot_product_efficient_attention_backward_base_strategies(schema)

    assert len(strategies[0]) == 13
    assert strategies[0][3] == Replicate()
    assert strategies[1][3] == Shard(1)
    assert strategies[1][8] == Shard(1)


def test_efficient_attention_backward_base_strategies_require_a_strategy():
    with pytest.raises(AssertionError, match="expected OpStrategy"):
        _scaled_dot_product_efficient_attention_backward_base_strategies(
            _schema([None, None])
        )


def test_efficient_attention_backward_strategies_without_bias():
    args = [meta((4,)), meta((4,)), meta((4,)), meta((4,)), None]

    strategies = scaled_dot_product_efficient_attention_backward_single_dim_strategy(
        "op", args, {}
    )

    assert strategies[0][3] is None
    assert len(strategies[0]) == 12
    assert strategies[0][-2:] == [Replicate(), Replicate()]


def test_efficient_attention_backward_strategies_with_bias():
    args = [meta((4,)), meta((4,)), meta((4,)), meta((4,)), meta((4,))]

    strategies = scaled_dot_product_efficient_attention_backward_single_dim_strategy(
        "op", args, {}
    )

    assert strategies[0][3] == _ShardingPlaceholder(1)
    assert len(strategies[0]) == 13
    assert strategies[1][3] == _ShardingPlaceholder(0)


def test_cudnn_attention_base_strategies_replicate_by_default():
    schema = _schema([_strategy(), None, None, None, False, None, None, False])

    strategies = _scaled_dot_product_cudnn_attention_base_strategies(schema)

    assert len(strategies[0]) == 12
    assert strategies[0][8] is None
    assert strategies[1][1] == Replicate()
    assert strategies[2][1] == Replicate()


def test_cudnn_attention_base_strategies_add_optional_entries():
    schema = _schema([_strategy(), None, None, "bias", True, None, None, True])

    strategies = _scaled_dot_product_cudnn_attention_base_strategies(schema)

    assert len(strategies[0]) == 13
    assert strategies[0][8] == Replicate()
    assert strategies[0][-1] == Replicate()
    assert strategies[1][1] == Shard(1)
    assert strategies[2][1] == Shard(0)


def test_cudnn_attention_base_strategies_require_a_strategy():
    with pytest.raises(AssertionError, match="expected OpStrategy"):
        _scaled_dot_product_cudnn_attention_base_strategies(
            _schema([None, None, None, None, False])
        )


def test_cudnn_attention_strategies_expand_placeholders():
    args = [meta((2, 3, 4, 5)), None, None, None, False, None, None, False]

    strategies = scaled_dot_product_cudnn_attention_single_dim_strategy("op", args, {})

    assert len(strategies[0]) == 12
    assert strategies[0][8] is None
    assert strategies[0][0] == _ShardingPlaceholder(1)
    assert strategies[0][1] == Replicate()
    assert strategies[1][0] == _ShardingPlaceholder(0)


def test_cudnn_attention_strategies_add_debug_and_bias_entries():
    args = [
        meta((2, 3, 4, 5)),
        None,
        None,
        meta((2, 3, 4, 5)),
        True,
        None,
        None,
        True,
    ]

    strategies = scaled_dot_product_cudnn_attention_single_dim_strategy("op", args, {})

    assert len(strategies[0]) == 13
    assert strategies[0][8] == _ShardingPlaceholder(1)
    assert strategies[1][8] == _ShardingPlaceholder(0)
    assert strategies[0][-1] == _ShardingPlaceholder(1)


def test_cudnn_attention_strategies_require_metadata():
    with pytest.raises(AssertionError, match="expected TensorMeta"):
        scaled_dot_product_cudnn_attention_single_dim_strategy("op", [None], {})


def test_cudnn_attention_backward_base_strategies_without_bias():
    args = [None, _strategy()] + [None] * 13
    strategies = _scaled_dot_product_cudnn_attention_backward_base_strategies(
        _schema(args)
    )

    assert len(strategies[0]) == 18
    assert strategies[0][11] is None
    assert strategies[1][11] is None
    assert strategies[0][12:] == [None] * 6


def test_cudnn_attention_backward_base_strategies_with_bias():
    args = [None, _strategy(), None, None, None, None, None, None, "bias"]
    args += [None] * 6
    strategies = _scaled_dot_product_cudnn_attention_backward_base_strategies(
        _schema(args)
    )

    assert strategies[0][11] == Replicate()
    assert strategies[1][11] == Shard(1)
    assert strategies[2][11] == Shard(0)


def test_cudnn_attention_backward_base_strategies_need_many_arguments():
    with pytest.raises(AssertionError, match="at least 15 args_schema"):
        _scaled_dot_product_cudnn_attention_backward_base_strategies(
            _schema([None, _strategy()])
        )


def test_cudnn_attention_backward_base_strategies_require_a_strategy():
    with pytest.raises(AssertionError, match="expected OpStrategy"):
        _scaled_dot_product_cudnn_attention_backward_base_strategies(
            _schema([None, None] + [None] * 13)
        )


def _cudnn_backward_args(bias=None, philox=meta((2,)), cum_seq=meta((2,))):
    return [
        meta((2, 3, 4, 5)),
        meta((2, 3, 4, 5)),
        meta((2, 3, 4, 5)),
        meta((2, 3, 4, 5)),
        meta((2, 3, 4, 5)),
        meta((2, 3, 4, 5)),
        philox,
        philox,
        bias,
        cum_seq,
        cum_seq,
        None,
        None,
        None,
        None,
    ]


def test_cudnn_attention_backward_strategies_cover_all_arguments():
    strategies = scaled_dot_product_cudnn_attention_backward_single_dim_strategy(
        "op", _cudnn_backward_args(), {}
    )

    assert len(strategies[0]) == 13
    assert strategies[0][:9] == [_ShardingPlaceholder(1)] * 9
    assert strategies[1][:9] == [_ShardingPlaceholder(0)] * 9
    assert strategies[0][9:11] == [Replicate(), Replicate()]
    assert strategies[0][11:] == [None, None]


def test_cudnn_attention_backward_strategies_add_bias():
    strategies = scaled_dot_product_cudnn_attention_backward_single_dim_strategy(
        "op", _cudnn_backward_args(bias=meta((2, 3))), {}
    )

    assert len(strategies[0]) == 14
    assert strategies[0][9:11] == [Replicate(), Replicate()]
    assert strategies[0][11] == _ShardingPlaceholder(1)
    assert strategies[1][11] == _ShardingPlaceholder(0)


def test_cudnn_attention_backward_strategies_need_many_arguments():
    with pytest.raises(AssertionError, match="at least 15 args"):
        scaled_dot_product_cudnn_attention_backward_single_dim_strategy("op", [], {})


def test_cudnn_attention_backward_strategies_require_leading_metadata():
    args = _cudnn_backward_args()
    args[0] = None

    with pytest.raises(AssertionError, match="expected TensorMeta"):
        scaled_dot_product_cudnn_attention_backward_single_dim_strategy("op", args, {})


def test_cudnn_attention_backward_strategies_reject_unknown_philox_values():
    args = _cudnn_backward_args()
    args[6] = 5

    with pytest.raises(AssertionError, match="TensorMeta or Tensor"):
        scaled_dot_product_cudnn_attention_backward_single_dim_strategy("op", args, {})


def test_cudnn_attention_backward_strategies_reject_unknown_bias_values():
    args = _cudnn_backward_args(bias=5)

    with pytest.raises(AssertionError, match="TensorMeta or Tensor"):
        scaled_dot_product_cudnn_attention_backward_single_dim_strategy("op", args, {})


def test_cudnn_attention_backward_strategies_reject_unknown_cumulative_values():
    args = _cudnn_backward_args()
    args[9] = 5

    with pytest.raises(AssertionError, match="TensorMeta or Tensor"):
        scaled_dot_product_cudnn_attention_backward_single_dim_strategy("op", args, {})
