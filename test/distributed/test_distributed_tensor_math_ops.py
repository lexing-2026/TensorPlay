"""Placement rules for reductions, normalization, and spatial math ops.

The rules are metadata-only functions, so the checks run with light-weight
mesh doubles and never need a real process group.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import (
    OpSchema,
    OpSpec,
    OpStrategy,
    RuntimeSchemaInfo,
)
from tensorplay.distributed.tensor._ops import _math_ops as module
from tensorplay.distributed.tensor._ops import single_dim_strategy
from tensorplay.distributed.tensor._ops._math_ops import (
    NormReduction,
    Reduction,
    _NormPartial,
    _adjust_group_norm_scalars,
    _argmax_argmin_full_mesh_strategy_filter,
    _argument_meta,
    _common_reduction_strategy_from_op_strategy,
    _first_meta,
    _infer_reduce_dims_map,
    _infer_reduction_dims,
    _is_evenly_sharded_on_dim,
    _is_spec_evenly_sharded_on_dim,
    _mean_full_mesh_strategy_filter,
    _output_tensor_meta,
    _replicate_dims_start_at,
    _reduction_single_dim_strategy,
    _reduction_value,
    _schema_dim,
    _schema_keepdim,
    _skip_dim,
    _spec_from_value,
    _find_spec,
    argmax_argmin_single_dim_strategy,
    batch_norm_backward_strategy,
    batch_norm_strategy,
    bool_reduction_single_dim_strategy,
    common_reduction_strategy,
    cummax_cummin_single_dim_strategy,
    dim_reduction_with_indices_strategy,
    get_placement_from_reduction_op,
    global_median_single_dim_strategy,
    grid_sampler_backward_strategy,
    grid_sampler_strategy,
    group_norm_strategy,
    histc_single_dim_strategy,
    interp_pool_1out_2in_strategy,
    interp_upsample_1out_1in_strategy,
    kthvalue_strategy,
    layer_norm_bwd_single_dim_strategy,
    layer_norm_single_dim_strategy,
    linalg_batch_dim_strategy,
    linalg_cross_strategy,
    linalg_pinv_strategy,
    linalg_replicate_single_dim_strategy,
    linear_reduction_single_dim_strategy,
    logsumexp_single_dim_strategy,
    map_placements_after_reduction,
    max_min_dim_single_dim_strategy,
    mean_single_dim_strategy,
    nll_loss_backward_single_dim_strategy,
    nll_loss_forward_single_dim_strategy,
    pooling_single_dim_strategy,
    pool_backward_strategy,
    powsum_single_dim_strategy,
    register_math_ops,
    replicate_reduction_dims,
    rms_norm_bwd_single_dim_strategy,
    rms_norm_single_dim_strategy,
    scan_single_dim_strategy,
    softmax_backward_single_dim_strategy,
    softmax_single_dim_strategy,
    sort_default_single_dim_strategy,
    sort_stable_single_dim_strategy,
    std_var_single_dim_strategy,
    topk_single_dim_strategy,
    vector_norm_single_dim_strategy,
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


class CoordMesh(Mesh):
    def get_coordinate(self):
        return (0,) * len(self._sizes)


def meta(shape, dtype=tp.float32):
    stride = []
    running = 1
    for size in reversed(tuple(shape)):
        stride.append(running)
        running *= int(size)
    return TensorMeta(tuple(shape), tuple(reversed(stride)), dtype)


def spec(shape, placements, mesh=None):
    return DTensorSpec(mesh or Mesh(), tuple(placements), meta(shape))


def strategy(*specs):
    return OpStrategy([OpSpec(output_specs=value) for value in specs])


# --- reduction descriptors -------------------------------------------------


def test_reduction_enum_values():
    assert [(member.name, member.value) for member in Reduction] == [
        ("NONE", "none"),
        ("SUM", "sum"),
        ("PROD", "product"),
        ("MIN", "min"),
        ("MAX", "max"),
        ("MEAN", "mean"),
    ]


def test_reduction_values_normalize_aliases():
    assert _reduction_value(Reduction.MEAN) == "avg"
    assert _reduction_value(Reduction.PROD) == "product"
    assert _reduction_value("amin") == "min"
    assert _reduction_value("amax") == "max"
    assert _reduction_value("all") == "product"
    assert _reduction_value("any") == "sum"


def test_reduction_values_pass_through_other_forms():
    assert _reduction_value(None) is None
    assert _reduction_value("sum") == "sum"
    assert _reduction_value(NormReduction(3)) == NormReduction(3)
    assert _reduction_value(_NormPartial(2)) == "_NormP(2)"


def test_norm_partial_identity_and_text():
    value = _NormPartial(3)

    assert value.reduce_op == "sum"
    assert value.norm_type == 3
    assert repr(value) == "_NormPartial(3)"
    assert str(value) == "_NormP(3)"
    assert value == _NormPartial(3)
    assert value != _NormPartial(2)
    assert hash(value) == hash(_NormPartial(3))


def test_norm_partial_defaults_to_the_euclidean_norm():
    assert _NormPartial().norm_type == 2


def test_norm_partial_power_transforms():
    value = _NormPartial(2)

    assert value._pre_reduce_transform(3) == 9
    assert value._post_reduce_transform(9) == 3.0
    assert value._partition_value(4, Mesh(), 0) == pytest.approx(4 / 2**0.5)


def test_norm_partial_requires_sharded_reductions():
    with pytest.raises(AssertionError, match="expected Shard"):
        _NormPartial(2)._reduce_shard_value(3, Mesh(), 0, Replicate())


# --- reduction placement selection ----------------------------------------


def test_reduction_placement_for_finite_and_infinite_norms():
    assert get_placement_from_reduction_op(NormReduction(0)) == Partial("sum")
    assert get_placement_from_reduction_op(NormReduction(2)) == _NormPartial(2)


def test_reduction_placement_for_missing_operations():
    assert get_placement_from_reduction_op(None) == Replicate()
    assert get_placement_from_reduction_op("none") == Replicate()


def test_reduction_placement_for_regular_operations():
    assert get_placement_from_reduction_op(Reduction.SUM) == Partial("sum")
    assert get_placement_from_reduction_op("avg") == Partial("avg")
    assert get_placement_from_reduction_op("product") == Partial("product")


def test_reduction_placement_rejects_unknown_operations():
    with pytest.raises(ValueError, match="unsupported reduction operation"):
        get_placement_from_reduction_op("bogus")


# --- dimension inference ---------------------------------------------------


def test_reduction_dims_infer_missing_arguments():
    assert _infer_reduction_dims(None, 3) is None


def test_reduction_dims_collapse_scalar_arguments():
    assert _infer_reduction_dims(0, 0) is None
    assert _infer_reduction_dims([], 0) is None
    assert _infer_reduction_dims(-1, 0) is None


def test_reduction_dims_normalize_sequences():
    assert _infer_reduction_dims(1, 3) == [1]
    assert _infer_reduction_dims((0, 2), 3) == [0, 2]
    assert _infer_reduction_dims(-1, 3) == [2]


def test_reduce_dims_map_drops_reduced_dimensions():
    assert _infer_reduce_dims_map([1], 4, False) == [0, -1, 1, 2]
    assert _infer_reduce_dims_map([0, 2], 3, False) == [-1, 0, -1]


def test_reduce_dims_map_keeps_reduced_dimensions():
    assert _infer_reduce_dims_map([1], 4, True) == [0, 1, 2, 3]


def test_replicate_dims_after_a_start_offset():
    placements = (
        Replicate(),
        Shard(1),
        Partial("sum"),
        _StridedShard(2, split_factor=2),
    )

    assert _replicate_dims_start_at(placements, 0) == (
        Replicate(),
        Replicate(),
        Replicate(),
        Replicate(),
    )
    assert _replicate_dims_start_at(placements, 2) == (
        Replicate(),
        Shard(1),
        Replicate(),
        Replicate(),
    )


def test_skip_dim_rewrites_following_shards():
    placements = (
        Replicate(),
        Shard(1),
        Partial("sum"),
        _StridedShard(2, split_factor=2),
    )

    assert _skip_dim(placements, 1) == (
        Replicate(),
        Shard(0),
        Partial("sum"),
        _StridedShard(1, split_factor=2),
    )
    assert _skip_dim(placements, 2) == (
        Replicate(),
        Shard(1),
        Partial("sum"),
        _StridedShard(1, split_factor=2),
    )


def test_replication_of_reduced_dimensions():
    placements = (
        Replicate(),
        Shard(1),
        Partial("sum"),
        _StridedShard(2, split_factor=2),
    )

    assert replicate_reduction_dims(placements, [1]) == (
        Replicate(),
        Replicate(),
        Replicate(),
        _StridedShard(2, split_factor=2),
    )
    assert replicate_reduction_dims(placements, [2]) == (
        Replicate(),
        Shard(1),
        Replicate(),
        Replicate(),
    )


# --- metadata --------------------------------------------------------------


def test_output_metadata_drops_reduced_dimensions():
    result = _output_tensor_meta(spec((2, 3, 4), (Shard(0),)), [1], False)

    assert result.shape == (2, 4)
    assert result.stride == (4, 1)


def test_output_metadata_keeps_reduced_dimensions_as_units():
    result = _output_tensor_meta(spec((2, 3, 4), (Shard(0),)), [1], True)

    assert result.shape == (2, 1, 4)
    assert result.stride == (4, 4, 1)


def test_output_metadata_is_absent_without_input_metadata():
    value = DTensorSpec(Mesh(), (Replicate(),), None)

    assert _output_tensor_meta(value, [0], False) is None


def test_even_sharding_checks_mesh_and_split_factors():
    assert _is_evenly_sharded_on_dim(spec((4, 3), (Shard(0), Replicate())), 0) is True
    assert _is_evenly_sharded_on_dim(spec((5, 3), (Shard(0),)), 0) is False
    assert (
        _is_evenly_sharded_on_dim(
            spec((8, 3), (_StridedShard(0, split_factor=2),)), 0
        )
        is True
    )


def test_even_sharding_without_metadata_is_permitted():
    value = DTensorSpec(Mesh(), (Shard(0),), None)

    assert _is_evenly_sharded_on_dim(value, 0) is True
    assert _is_spec_evenly_sharded_on_dim(spec((4, 3), (Shard(0),)), 0) is True


# --- placement mapping -----------------------------------------------------


def test_placement_mapping_drops_reduced_shards():
    assert map_placements_after_reduction(
        (Shard(0), Shard(1), Replicate()), [1]
    ) == (Shard(0), Partial("sum"), Replicate())


def test_placement_mapping_keeps_reduced_shards_with_keepdim():
    assert map_placements_after_reduction((Shard(0), Shard(1)), [1], True) == (
        Shard(0),
        Partial("sum"),
    )
    assert map_placements_after_reduction(
        (Shard(0), Shard(1)), [1], keepdim=True
    ) == (Shard(0), Partial("sum"))


def test_placement_mapping_accepts_an_explicit_dimension_map():
    assert map_placements_after_reduction(
        (Shard(0), Shard(1)), [0], [0, -1]
    ) == (Partial("sum"), Partial("sum"))


def test_placement_mapping_uses_the_requested_reduction():
    assert map_placements_after_reduction((Shard(1),), [1], reduction_op="sum") == (
        Partial("sum"),
    )
    assert map_placements_after_reduction((Shard(1),), [1], reduction_op="avg") == (
        Partial("avg"),
    )
    assert map_placements_after_reduction(
        (Shard(1),), [1], reduction_op="product"
    ) == (Partial("product"),)


def test_placement_mapping_supports_named_norms():
    result = map_placements_after_reduction(
        (Shard(1),), [1], reduction_op=NormReduction(2)
    )

    assert isinstance(result[0], _NormPartial)
    assert result[0].norm_type == 2


def test_placement_mapping_requires_a_map_without_metadata():
    with pytest.raises(ValueError, match="dimension map is required"):
        map_placements_after_reduction((Shard(0),), None)


def test_placement_mapping_validates_shard_dimensions():
    with pytest.raises(ValueError, match="outside the input rank"):
        map_placements_after_reduction((Shard(5),), [0], [0])


def test_placement_mapping_updates_specification_metadata():
    result = map_placements_after_reduction(spec((4, 6, 8), (Shard(0), Shard(1))), 1)

    assert result.placements == (Shard(0), Partial("sum"))
    assert result.shape == (4, 8)
    assert result.stride == (8, 1)


def test_placement_mapping_keeps_specification_dimensions():
    result = map_placements_after_reduction(
        spec((4, 6, 8), (Shard(0), Shard(1))), 1, keepdim=True
    )

    assert result.placements == (Shard(0), Partial("sum"))
    assert result.shape == (4, 1, 8)


def test_placement_mapping_reduces_every_dimension():
    result = map_placements_after_reduction(spec((4, 6, 8), (Shard(0), Shard(1))), None)

    assert result.placements == (Partial("sum"), Partial("sum"))
    assert result.shape == ()


def test_placement_mapping_replicates_uneven_averages():
    result = map_placements_after_reduction(
        spec((4, 5, 8), (Shard(1),)), [1], reduction_op="avg"
    )

    assert result.placements == (Replicate(),)


def test_placement_mapping_keeps_even_averages():
    result = map_placements_after_reduction(
        spec((4, 6, 8), (Shard(1),)), [1], reduction_op="avg"
    )

    assert result.placements == (Partial("avg"),)


def test_placement_mapping_preserves_strided_shards():
    result = map_placements_after_reduction(
        spec((8, 3), (_StridedShard(0, split_factor=2),)), [1]
    )

    value = result.placements[0]
    assert isinstance(value, _StridedShard)
    assert value.dim == 0
    assert value.split_factor == 2


def test_placement_mapping_infers_keepdim_from_the_dimension_map():
    value = spec((4, 6), (Shard(1),))

    assert map_placements_after_reduction(value, [], [0, 1]).placements == (Shard(1),)
    assert map_placements_after_reduction(value, [1], [0, -1]).placements == (
        Partial("sum"),
    )


def test_placement_mapping_rejects_unknown_placements():
    class Unknown:
        def is_partial(self):
            return False

    with pytest.raises(TypeError, match="unsupported placement"):
        map_placements_after_reduction((Unknown(),), [0])


# --- specification discovery ----------------------------------------------


def test_spec_discovery_from_specification_and_strategy():
    value = spec((2, 3), (Shard(0),))

    assert _spec_from_value(value) is value
    assert _spec_from_value(strategy(value)) is value
    assert _spec_from_value(OpStrategy([])) is None
    assert _spec_from_value((1, 2)) is None


def test_spec_discovery_from_distributed_tensors(monkeypatch):
    class FakeDTensor:
        device_mesh = Mesh()
        placements = (Shard(0),)
        shape = (2, 3)
        dtype = tp.float32

        def stride(self):
            return (3, 1)

    monkeypatch.setattr(module, "DTensor", FakeDTensor)
    result = _spec_from_value(FakeDTensor())

    assert result.shape == (2, 3)
    assert result.placements == (Shard(0),)
    assert result.stride == (3, 1)


def test_spec_search_walks_nested_containers():
    value = spec((2, 3), (Shard(0),))

    assert _find_spec({"a": (1, {"b": value})}) is value
    assert _find_spec({"a": 1}) is None


def test_argument_metadata_resolution():
    value = spec((2,), (Replicate(),))

    assert _argument_meta(meta((2,))).shape == (2,)
    assert _argument_meta(value).shape == (2,)
    assert _argument_meta(None) is None


def test_first_metadata_validation():
    assert _first_meta([meta((2, 3))]).shape == (2, 3)
    with pytest.raises(AssertionError, match="must carry tensor metadata"):
        _first_meta([])
    with pytest.raises(AssertionError, match="must carry tensor metadata"):
        _first_meta([None])


def test_schema_argument_helpers():
    assert _schema_dim([meta((2, 3)), 1], {}, 1) == 1
    assert _schema_dim([meta((2, 3))], {"dim": 2}, 1) == 2
    assert _schema_dim([meta((2, 3))], {}, 5, "default") == "default"
    assert _schema_keepdim([meta((2, 3)), 1, True], {}) is True
    assert _schema_keepdim([meta((2, 3)), 1], {}) is False
    assert _schema_keepdim([meta((2, 3)), 1], {"keepdim": True}) is True


# --- strategy construction -------------------------------------------------


def test_common_reduction_keeps_linear_shards():
    input_strategy = strategy(spec((4, 6), (Shard(0),)))

    result = _common_reduction_strategy_from_op_strategy(
        input_strategy, 1, False, True, "sum"
    )

    entry = result.strategies[0]
    assert entry.output_specs.placements == (Shard(0),)
    assert entry.input_specs[0].placements == (Shard(0),)
    assert entry.redistribute_cost == [[0.0]]


def test_common_reduction_replicates_non_linear_reductions():
    input_strategy = strategy(spec((4, 6), (Shard(0),)))

    result = _common_reduction_strategy_from_op_strategy(
        input_strategy, 1, True, False, "sum"
    )

    entry = result.strategies[0]
    assert entry.output_specs.placements == (Shard(0),)
    assert entry.output_specs.shape == (4, 1)


def test_common_reduction_replicates_conflicting_partials():
    input_strategy = strategy(spec((4, 6), (Partial("max"),)))

    result = _common_reduction_strategy_from_op_strategy(
        input_strategy, 1, False, True, "sum"
    )

    entry = result.strategies[0]
    assert entry.input_specs[0].placements == (Replicate(),)
    assert entry.output_specs.placements == (Replicate(),)


def test_common_reduction_handles_empty_strategies():
    result = _common_reduction_strategy_from_op_strategy(
        OpStrategy([]), 1, False, True, "sum"
    )

    assert result.strategies == []


def test_common_reduction_strategy_from_a_schema():
    schema = OpSchema("mean", [spec((4, 6), (Shard(0),)), 1, False])

    assert common_reduction_strategy(schema).placements == (Partial("sum"),)


def test_common_reduction_strategy_reads_schema_keywords():
    schema = OpSchema(
        "mean", [spec((4, 6), (Shard(0),))], {"dim": 1, "keepdim": True}
    )

    assert common_reduction_strategy(schema).placements == (Shard(0),)


def test_common_reduction_strategy_without_a_specification():
    assert common_reduction_strategy(SimpleNamespace(args=[1, 2])) is None


def test_common_reduction_strategy_from_an_operation_strategy():
    result = common_reduction_strategy(strategy(spec((4, 6), (Shard(0),))), 1)

    assert result.strategies[0].output_specs.placements == (Shard(0),)


# --- linear and mean reductions -------------------------------------------


def test_linear_reduction_maps_reduced_and_kept_dimensions():
    assert linear_reduction_single_dim_strategy(
        "sum", [meta((2, 3, 4)), 1], {}
    ) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [Partial("sum"), _ShardingPlaceholder(1)],
        [_ShardingPlaceholder(1), _ShardingPlaceholder(2)],
        [Partial("sum"), Partial("sum")],
    ]


def test_linear_reduction_with_keepdim():
    assert linear_reduction_single_dim_strategy(
        "sum", [meta((2, 3, 4)), 1, True], {}
    ) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [Partial("sum"), _ShardingPlaceholder(1)],
        [_ShardingPlaceholder(2), _ShardingPlaceholder(2)],
        [Partial("sum"), Partial("sum")],
    ]


def test_linear_reduction_of_every_dimension():
    assert linear_reduction_single_dim_strategy("sum", [meta((2, 3, 4))], {}) == [
        [Partial("sum"), _ShardingPlaceholder(0)],
        [Partial("sum"), _ShardingPlaceholder(1)],
        [Partial("sum"), _ShardingPlaceholder(2)],
        [Partial("sum"), Partial("sum")],
    ]


def test_linear_reduction_uses_the_operation_reduction():
    result = linear_reduction_single_dim_strategy("max", [meta((2, 3, 4)), 1], {})

    assert result[1] == [Partial("max"), _ShardingPlaceholder(1)]
    assert result[-1] == [Partial("max"), Partial("max")]


def test_linear_reduction_maps_logical_operations():
    assert linear_reduction_single_dim_strategy("all", [meta((2, 3))], {}) == [
        [Partial("product"), _ShardingPlaceholder(0)],
        [Partial("product"), _ShardingPlaceholder(1)],
        [Partial("product"), Partial("product")],
    ]


def test_linear_reduction_rejects_unknown_names():
    with pytest.raises(KeyError, match="unsupported linear reduction"):
        linear_reduction_single_dim_strategy("bogus", [meta((2,))], {})


def test_mean_reduction_maps_shards():
    assert mean_single_dim_strategy("mean", [meta((2, 3, 4)), 1], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [Partial("avg"), _ShardingPlaceholder(1)],
        [_ShardingPlaceholder(1), _ShardingPlaceholder(2)],
        [Partial("avg"), Partial("avg")],
    ]


def test_mean_reduction_with_keepdim():
    result = mean_single_dim_strategy("mean", [meta((2, 3, 4)), 1, True], {})

    assert result[2] == [_ShardingPlaceholder(2), _ShardingPlaceholder(2)]


def test_mean_reduction_of_every_dimension():
    assert mean_single_dim_strategy("mean", [meta((2, 3))], {}) == [
        [Partial("avg"), _ShardingPlaceholder(0)],
        [Partial("avg"), _ShardingPlaceholder(1)],
        [Partial("avg"), Partial("avg")],
    ]


def test_mean_reduction_reads_keywords():
    result = mean_single_dim_strategy("mean", [meta((2, 3))], {"dim": 1, "keepdim": True})

    assert result[:2] == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [Partial("avg"), _ShardingPlaceholder(1)],
    ]


def test_bool_reduction_skips_reduced_dimensions():
    assert bool_reduction_single_dim_strategy("any", [meta((2, 3, 4)), 1], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(1), _ShardingPlaceholder(2)],
    ]


def test_bool_reduction_of_every_dimension_has_no_layout_rule():
    assert bool_reduction_single_dim_strategy("any", [meta((2, 3, 4))], {}) == []


# --- indexed reductions ----------------------------------------------------


def test_max_min_reduction_shards_value_and_index_outputs():
    assert max_min_dim_single_dim_strategy("max", [meta((2, 3, 4)), 1], {}) == [
        [
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
        ],
        [
            _ShardingPlaceholder(1),
            _ShardingPlaceholder(1),
            _ShardingPlaceholder(2),
        ],
    ]


def test_max_min_reduction_with_keepdim():
    result = max_min_dim_single_dim_strategy("max", [meta((2, 3, 4)), 1, True], {})

    assert result[1] == [
        _ShardingPlaceholder(2),
        _ShardingPlaceholder(2),
        _ShardingPlaceholder(2),
    ]


def test_argmax_reduction_shards_kept_dimensions():
    assert argmax_argmin_single_dim_strategy("argmax", [meta((2, 3, 4)), 1], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(1), _ShardingPlaceholder(2)],
    ]


def test_argmax_reduction_of_every_dimension_has_no_layout_rule():
    assert argmax_argmin_single_dim_strategy("argmax", [meta((2, 3, 4))], {}) == []


def test_argmax_reduction_with_keepdim():
    result = argmax_argmin_single_dim_strategy("argmax", [meta((2, 3, 4)), 1, True], {})

    assert result[1] == [_ShardingPlaceholder(2), _ShardingPlaceholder(2)]


def test_indexed_reduction_matches_max_min_layout():
    assert dim_reduction_with_indices_strategy(
        "median", [meta((2, 3, 4)), 1], {}
    ) == max_min_dim_single_dim_strategy("max", [meta((2, 3, 4)), 1], {})


def test_kthvalue_reads_its_own_argument_positions():
    expected = [
        [
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
        ],
        [
            _ShardingPlaceholder(1),
            _ShardingPlaceholder(1),
            _ShardingPlaceholder(2),
        ],
    ]

    assert kthvalue_strategy("kthvalue", [meta((2, 3, 4)), 2, 1], {}) == expected
    assert kthvalue_strategy(
        "kthvalue", [meta((2, 3, 4)), 2], {"dim": 1, "keepdim": True}
    ) == [
        [
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
        ],
        [
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(2),
        ],
    ]


def test_cummax_shards_inactive_dimensions():
    assert cummax_cummin_single_dim_strategy("cummax", [meta((2, 3, 4)), 1], {}) == [
        [
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
        ],
        [
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(2),
        ],
    ]


def test_std_reduction_skips_reduced_dimensions():
    assert std_var_single_dim_strategy("std", [meta((2, 3, 4)), 1], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(1), _ShardingPlaceholder(2)],
    ]


def test_std_reduction_of_every_dimension_has_no_layout_rule():
    assert std_var_single_dim_strategy("std", [meta((2, 3, 4))], {}) == []


# --- norms and scans -------------------------------------------------------


def test_vector_norm_infinite_orders_use_min_and_max():
    assert vector_norm_single_dim_strategy(
        "vector_norm", [meta((2, 3)), float("inf"), 1], {}
    ) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [Partial("max"), _ShardingPlaceholder(1)],
        [Partial("max"), Partial("max")],
    ]
    assert vector_norm_single_dim_strategy(
        "vector_norm", [meta((2, 3)), float("-inf"), 1], {}
    )[-1] == [Partial("min"), Partial("min")]


def test_vector_norm_finite_orders_use_a_transformed_partial():
    result = vector_norm_single_dim_strategy(
        "vector_norm", [meta((2, 3)), 2, 1], {}
    )

    assert isinstance(result[1][0], _NormPartial)
    assert result[1][0].norm_type == 2
    assert len(result) == 2


def test_vector_norm_rejects_non_numeric_orders():
    with pytest.raises(TypeError, match="norm order"):
        vector_norm_single_dim_strategy("vector_norm", [meta((2, 3)), "x", 1], {})


def test_powsum_uses_sum_layouts():
    assert powsum_single_dim_strategy("powsum", [meta((2, 3, 4)), 2, 1], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [Partial("sum"), _ShardingPlaceholder(1)],
        [_ShardingPlaceholder(1), _ShardingPlaceholder(2)],
        [Partial("sum"), Partial("sum")],
    ]


def test_powsum_reads_keywords():
    result = powsum_single_dim_strategy(
        "powsum", [meta((2, 3, 4)), 2], {"dim": 1, "keepdim": True}
    )

    assert result[2] == [_ShardingPlaceholder(2), _ShardingPlaceholder(2)]


def test_scan_shards_inactive_dimensions():
    assert scan_single_dim_strategy("cumprod", [meta((2, 3, 4)), 1], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(2), _ShardingPlaceholder(2)],
    ]


def test_cumsum_scan_adds_reduction_layouts():
    assert scan_single_dim_strategy("cumsum", [meta((2, 3, 4)), 1], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(2), _ShardingPlaceholder(2)],
        [Partial("sum"), Partial("sum")],
        [Partial("avg"), Partial("avg")],
    ]


# --- pooling and softmax ---------------------------------------------------


def test_pooling_keeps_channel_shards():
    assert pooling_single_dim_strategy("max_pool2d", [meta((2, 3, 8, 8))], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(1), _ShardingPlaceholder(1)],
    ]


def test_average_pooling_adds_reduction_layouts():
    assert pooling_single_dim_strategy("avg_pool2d", [meta((2, 3, 8, 8))], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [Partial("sum"), Partial("sum")],
        [Partial("avg"), Partial("avg")],
        [_ShardingPlaceholder(1), _ShardingPlaceholder(1)],
    ]


def test_adaptive_average_pooling_is_detected_by_prefix():
    result = pooling_single_dim_strategy("adaptive_avg_pool2d", [meta((2, 3, 8, 8))], {})

    assert [row[0] for row in result] == [
        _ShardingPlaceholder(0),
        Partial("sum"),
        Partial("avg"),
        _ShardingPlaceholder(1),
    ]


def test_pooling_without_spatial_dimension_skips_channel_shards():
    assert pooling_single_dim_strategy("max_pool1d", [meta((2, 3, 8))], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
    ]


def test_softmax_shards_dimensions_that_are_not_reduced():
    assert softmax_single_dim_strategy("softmax", [meta((2, 3, 4)), 1], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(2), _ShardingPlaceholder(2)],
    ]


def test_softmax_backward_uses_the_dimension_argument_position():
    assert softmax_backward_single_dim_strategy(
        "softmax_backward", [meta((2, 3, 4)), meta((2, 3, 4)), 1], {}
    ) == [
        [
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
        ],
        [
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(2),
        ],
    ]


def test_topk_shards_inactive_dimensions():
    assert topk_single_dim_strategy("topk", [meta((2, 3, 4)), 2, 1], {}) == [
        [
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
        ],
        [
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(2),
        ],
    ]


def test_sort_is_shared_with_stable_variants():
    expected = [
        [
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
        ],
        [
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(2),
        ],
    ]

    assert sort_default_single_dim_strategy("sort", [meta((2, 3, 4)), 1], {}) == expected
    assert sort_stable_single_dim_strategy("sort", [meta((2, 3, 4)), 1], {}) == expected


def test_histc_reduces_every_dimension():
    assert histc_single_dim_strategy("histc", [meta((2, 3)), 0, 1, 3], {}) == [
        [Partial("sum"), _ShardingPlaceholder(0)],
        [Partial("sum"), _ShardingPlaceholder(1)],
    ]


def test_histc_requires_the_full_argument_list():
    assert histc_single_dim_strategy("histc", [meta((2, 3)), 0, 1], {}) == []


def test_logsumexp_skips_reduced_dimensions():
    assert logsumexp_single_dim_strategy("logsumexp", [meta((2, 3, 4)), 1], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(1), _ShardingPlaceholder(2)],
    ]


# --- linear algebra --------------------------------------------------------


def test_linalg_batch_strategy_shards_leading_dimensions():
    result = linalg_batch_dim_strategy(
        "linalg", [meta((2, 3, 4, 5)), meta((2, 3, 4, 4))], {}
    )

    assert result == [
        [
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
        ],
        [
            _ShardingPlaceholder(1),
            _ShardingPlaceholder(1),
            _ShardingPlaceholder(1),
        ],
    ]


def test_linalg_batch_strategy_has_no_rules_for_matrices():
    assert linalg_batch_dim_strategy("linalg", [meta((3, 4))], {}) == []


def test_linalg_pinv_shards_batch_dimensions():
    assert linalg_pinv_strategy("pinv", [meta((2, 3, 4, 5))], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(1), _ShardingPlaceholder(1)],
    ]


def test_linalg_pinv_replicates_tolerance_tensors():
    result = linalg_pinv_strategy(
        "pinv",
        [meta((2, 3, 4, 5))],
        {"atol": meta(()), "rtol": meta(())},
    )

    assert result[0] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        Replicate(),
        Replicate(),
    ]


def test_linalg_cross_skips_the_crossed_dimension():
    assert linalg_cross_strategy("cross", [meta((2, 3, 4))], {"dim": 1}) == [
        [
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
        ],
        [
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(2),
        ],
    ]


def test_linalg_cross_defaults_to_the_last_dimension():
    result = linalg_cross_strategy("cross", [meta((2, 3, 4))], {})

    assert [row[0] for row in result] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(1),
    ]


# --- interpolation and convolution-like ops --------------------------------


def test_upsample_strategy_offers_spatial_and_reduction_layouts():
    assert interp_upsample_1out_1in_strategy("upsample", [], {}) == [
        [_ShardingPlaceholder(0), _ShardingPlaceholder(0)],
        [_ShardingPlaceholder(1), _ShardingPlaceholder(1)],
        [Partial("sum"), Partial("sum")],
        [Partial("avg"), Partial("avg")],
    ]


def test_interp_pool_strategy_shards_leading_dimensions():
    assert interp_pool_1out_2in_strategy("interp", [], {}) == [
        [
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
        ],
        [
            _ShardingPlaceholder(1),
            _ShardingPlaceholder(1),
            _ShardingPlaceholder(1),
        ],
    ]


def test_pool_backward_strategy_for_spatial_inputs():
    assert pool_backward_strategy("pool_backward", [meta((2, 3, 8, 8))], {}) == [
        [*[_ShardingPlaceholder(0)] * 4],
        [*[_ShardingPlaceholder(1)] * 4],
        [Partial("sum"), Partial("sum"), Replicate(), Replicate()],
        [Partial("avg"), Partial("avg"), Replicate(), Replicate()],
    ]


def test_pool_backward_strategy_without_spatial_dimension():
    assert pool_backward_strategy("pool_backward", [meta((2, 3, 8))], {}) == [
        [*[_ShardingPlaceholder(0)] * 4],
        [Partial("sum"), Partial("sum"), Replicate(), Replicate()],
        [Partial("avg"), Partial("avg"), Replicate(), Replicate()],
    ]


def test_grid_sampler_strategy():
    assert grid_sampler_strategy("grid_sampler", [], {}) == [
        [*[_ShardingPlaceholder(0)] * 3],
        [Partial("sum"), Partial("sum"), Replicate()],
        [Partial("avg"), Partial("avg"), Replicate()],
    ]


def test_grid_sampler_backward_strategy():
    assert grid_sampler_backward_strategy("grid_sampler_backward", [], {}) == [
        [*[_ShardingPlaceholder(0)] * 5],
    ]


# --- normalization strategies ---------------------------------------------


def test_batch_norm_strategy_swaps_batch_and_channel_shards():
    result = batch_norm_strategy(
        "native_batch_norm",
        [meta((2, 3, 8, 8)), meta((3,)), meta((3,)), meta((3,)), meta((3,))],
        {},
    )

    assert result == [
        [
            _ShardingPlaceholder(1),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(1),
            *[_ShardingPlaceholder(0)] * 4,
        ]
    ]


def test_batch_norm_strategy_counts_tensor_arguments():
    result = batch_norm_strategy("native_batch_norm", [meta((2, 3, 8, 8)), meta((3,))], {})

    assert result[0][-1] == _ShardingPlaceholder(0)
    assert len(result[0]) == 5


def test_batch_norm_backward_strategy():
    result = batch_norm_backward_strategy(
        "native_batch_norm_backward",
        [meta((2, 3, 8, 8)), meta((3,)), meta((3,)), meta((3,))],
        {},
    )

    assert result == [
        [
            _ShardingPlaceholder(1),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(1),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
        ]
    ]


def test_group_norm_strategy_replicates_parameter_tensors():
    assert group_norm_strategy("native_group_norm", [meta((2, 4, 3, 3)), 2], {}) == [
        [*[_ShardingPlaceholder(0)] * 4]
    ]
    assert group_norm_strategy(
        "native_group_norm", [meta((2, 4, 3, 3)), 2, meta((4,))], {}
    ) == [[*[_ShardingPlaceholder(0)] * 4, Replicate()]]


def test_group_norm_scalar_adjustment_uses_local_extents():
    mesh = CoordMesh((2,))
    value = DTensorSpec(mesh, (Shard(0),), meta((4, 8, 3, 3)))
    schema = OpSchema("native_group_norm", [value, 2, None, None])

    result = _adjust_group_norm_scalars([value], schema)

    assert result.args_schema == (value, 2, None, 2, 8, 9)


def test_group_norm_scalar_adjustment_handles_extra_arguments():
    mesh = CoordMesh((2,))
    value = DTensorSpec(mesh, (Shard(1),), meta((4, 8, 3, 3)))
    schema = OpSchema("native_group_norm", [value, 2, None, None, None])

    result = _adjust_group_norm_scalars([value], schema)

    assert result.args_schema == (value, 2, None, None, 4, 4, 9)


def test_group_norm_scalar_adjustment_requires_metadata():
    schema = OpSchema("native_group_norm", [None])

    with pytest.raises(AssertionError, match="no tensor metadata"):
        _adjust_group_norm_scalars([DTensorSpec(Mesh(), (Replicate(),), None)], schema)


# --- full-mesh filters -----------------------------------------------------


def test_mean_filter_accepts_even_partitioning():
    value = spec((4, 6), (Shard(0),))

    assert (
        _mean_full_mesh_strategy_filter(Mesh(), OpSchema("mean", [value, 1]), [value], None)
        is True
    )


def test_mean_filter_rejects_uneven_partitioning():
    value = spec((4, 5), (Shard(1),))

    assert (
        _mean_full_mesh_strategy_filter(Mesh(), OpSchema("mean", [value, 1]), [value], None)
        is False
    )


def test_mean_filter_checks_every_reduced_dimension():
    value = spec((4, 6), (Shard(1),))

    assert (
        _mean_full_mesh_strategy_filter(Mesh(), OpSchema("mean", [value]), [value], None)
        is True
    )


def test_argmax_filter_requires_replication_of_reduced_shards():
    input_strategy = strategy(spec((4, 6), (Shard(1),)))
    schema = OpSchema("argmax", [input_strategy, 1])

    assert (
        _argmax_argmin_full_mesh_strategy_filter(
            Mesh(), schema, [spec((4, 6), (Replicate(),))], None
        )
        is True
    )
    assert (
        _argmax_argmin_full_mesh_strategy_filter(
            Mesh(), schema, [spec((4, 6), (Shard(1),))], None
        )
        is False
    )


def test_argmax_filter_requires_an_operation_strategy():
    schema = OpSchema("argmax", [spec((4, 6), (Replicate(),)), 1])

    with pytest.raises(AssertionError, match="expected operation strategy"):
        _argmax_argmin_full_mesh_strategy_filter(
            Mesh(), schema, [spec((4, 6), (Replicate(),))], None
        )


def test_argmax_filter_requires_input_metadata():
    input_strategy = OpStrategy(
        [OpSpec(output_specs=DTensorSpec(Mesh(), (Replicate(),), None))]
    )
    schema = OpSchema("argmax", [input_strategy, 1])

    with pytest.raises(ValueError, match="tensor metadata"):
        _argmax_argmin_full_mesh_strategy_filter(
            Mesh(), schema, [spec((4, 6), (Replicate(),))], None
        )


# --- replicating special operations ---------------------------------------


def test_global_median_and_linalg_views_are_replicated():
    assert global_median_single_dim_strategy("median", [], {}) == []
    assert linalg_replicate_single_dim_strategy("linalg", [], {}) == []


# --- negative log likelihood ----------------------------------------------


def test_nll_forward_without_reduction_shards_targets():
    assert nll_loss_forward_single_dim_strategy(
        "nll_loss_forward",
        [meta((2, 3, 4)), meta((2, 4)), meta((3,)), "none", True],
        {},
    ) == [
        [
            _ShardingPlaceholder(0),
            Replicate(),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            Replicate(),
        ],
        [
            _ShardingPlaceholder(1),
            Replicate(),
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(1),
            Replicate(),
        ],
    ]


def test_nll_forward_sum_reduces_the_channel_dimension():
    assert nll_loss_forward_single_dim_strategy(
        "nll_loss_forward",
        [meta((2, 3, 4)), meta((2, 4)), meta((3,)), "sum", True],
        {},
    ) == [
        [
            Partial("sum"),
            Partial("sum"),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            Replicate(),
        ],
        [
            Partial("sum"),
            Partial("sum"),
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(1),
            Replicate(),
        ],
    ]


def test_nll_forward_mean_has_no_layout_rule():
    assert (
        nll_loss_forward_single_dim_strategy(
            "nll_loss_forward",
            [meta((2, 3, 4)), meta((2, 4)), meta((3,)), "mean", True],
            {},
        )
        == []
    )


def test_nll_forward_without_a_weight():
    result = nll_loss_forward_single_dim_strategy(
        "nll_loss_forward",
        [meta((2, 3, 4)), meta((2, 4)), None, "none", True],
        {},
    )

    assert [len(row) for row in result] == [4, 4]


def test_nll_forward_argument_validation():
    with pytest.raises(AssertionError, match="expected 5 args"):
        nll_loss_forward_single_dim_strategy("nll_loss_forward", [meta((2, 3))], {})

    with pytest.raises(AssertionError, match="target metadata"):
        nll_loss_forward_single_dim_strategy(
            "nll_loss_forward",
            [meta((2, 3, 4)), None, None, "none", True],
            {},
        )


def _nll_backward_args(reduction="none", weight=True):
    return [
        meta((2, 4)),
        meta((2, 3, 4)),
        meta((2, 4)),
        meta((3,)) if weight else None,
        reduction,
        0,
        meta(()),
    ]


def test_nll_backward_without_reduction():
    assert nll_loss_backward_single_dim_strategy(
        "nll_loss_backward", _nll_backward_args(), {}
    ) == [
        [
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            Replicate(),
            Replicate(),
        ],
        [
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(1),
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(1),
            Replicate(),
            Replicate(),
        ],
        [
            _ShardingPlaceholder(0),
            Replicate(),
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),
            Replicate(),
            Partial("sum"),
        ],
        [
            _ShardingPlaceholder(2),
            Replicate(),
            _ShardingPlaceholder(2),
            _ShardingPlaceholder(1),
            Replicate(),
            Partial("sum"),
        ],
    ]


def test_nll_backward_sum_offers_weight_reductions():
    result = nll_loss_backward_single_dim_strategy(
        "nll_loss_backward", _nll_backward_args(reduction="sum"), {}
    )

    assert len(result) == 6
    assert [row[-1] for row in result] == [
        Replicate(),
        Partial("sum"),
        Replicate(),
        Partial("sum"),
        Partial("sum"),
        Partial("sum"),
    ]


def test_nll_backward_mean_keeps_total_weight_replicated():
    result = nll_loss_backward_single_dim_strategy(
        "nll_loss_backward", _nll_backward_args(reduction="mean"), {}
    )

    assert len(result) == 2
    assert all(row[-1] == Replicate() for row in result)


def test_nll_backward_without_a_weight_tensor():
    result = nll_loss_backward_single_dim_strategy(
        "nll_loss_backward", _nll_backward_args(reduction="sum", weight=False), {}
    )

    assert all(len(row) == 5 for row in result)


def test_nll_backward_argument_validation():
    with pytest.raises(AssertionError, match="expected 7 args"):
        nll_loss_backward_single_dim_strategy("nll_loss_backward", [meta((2,))], {})

    args = _nll_backward_args()
    args[0] = None
    with pytest.raises(AssertionError, match="metadata is incomplete"):
        nll_loss_backward_single_dim_strategy("nll_loss_backward", args, {})


# --- layer and rms normalization ------------------------------------------


def test_layer_norm_shards_batch_dimensions():
    assert layer_norm_single_dim_strategy(
        "native_layer_norm",
        [meta((2, 3, 4)), (4,), meta((4,)), meta((4,))],
        {},
    ) == [
        [*[_ShardingPlaceholder(0)] * 4, Replicate(), Replicate()],
        [*[_ShardingPlaceholder(1)] * 4, Replicate(), Replicate()],
    ]


def test_layer_norm_without_affine_parameters():
    result = layer_norm_single_dim_strategy(
        "native_layer_norm", [meta((2, 3, 4)), (4,), None, None], {}
    )

    assert [len(row) for row in result] == [4, 4]


def test_layer_norm_uses_the_normalized_shape_to_find_the_axis():
    result = layer_norm_single_dim_strategy(
        "native_layer_norm",
        [meta((2, 3, 4)), (3, 4), meta((3, 4)), None],
        {},
    )

    assert result == [
        [
            *[_ShardingPlaceholder(0)] * 4,
            Replicate(),
        ]
    ]


def test_rms_norm_shards_batch_dimensions():
    assert rms_norm_single_dim_strategy(
        "fused_rms_norm", [meta((2, 3, 4)), (4,), meta((4,))], {}
    ) == [
        [*[_ShardingPlaceholder(0)] * 3, Replicate()],
        [*[_ShardingPlaceholder(1)] * 3, Replicate()],
    ]


def test_rms_norm_without_a_weight():
    result = rms_norm_single_dim_strategy(
        "fused_rms_norm", [meta((2, 3, 4)), (4,), None], {}
    )

    assert [len(row) for row in result] == [3, 3]


def test_layer_norm_backward_uses_the_output_mask():
    assert layer_norm_bwd_single_dim_strategy(
        "native_layer_norm_backward",
        [None, meta((2, 3, 4)), (4,), None, None, meta((4,)), meta((4,)), (True,) * 3],
        {},
    ) == [
        [
            _ShardingPlaceholder(0),
            Partial("sum"),
            Partial("sum"),
            *[_ShardingPlaceholder(0)] * 4,
            Replicate(),
            Replicate(),
        ],
        [
            _ShardingPlaceholder(1),
            Partial("sum"),
            Partial("sum"),
            *[_ShardingPlaceholder(1)] * 4,
            Replicate(),
            Replicate(),
        ],
    ]


def test_layer_norm_backward_honours_disabled_outputs():
    result = layer_norm_bwd_single_dim_strategy(
        "native_layer_norm_backward",
        [None, meta((2, 3, 4)), (4,), None, None, None, None, (False,) * 3],
        {},
    )

    assert result[0][:3] == [None, None, None]
    assert result[0][3:] == [_ShardingPlaceholder(0)] * 4


def test_layer_norm_backward_requires_input_metadata():
    with pytest.raises(AssertionError, match="layer norm input metadata"):
        layer_norm_bwd_single_dim_strategy(
            "native_layer_norm_backward",
            [None, None, (4,), None, None, None, None, (True,) * 3],
            {},
        )


def test_rms_norm_backward_uses_the_output_mask():
    assert rms_norm_bwd_single_dim_strategy(
        "fused_rms_norm_backward",
        [None, meta((2, 3, 4)), (4,), None, meta((4,)), (True, True)],
        {},
    ) == [
        [
            _ShardingPlaceholder(0),
            Partial("sum"),
            *[_ShardingPlaceholder(0)] * 3,
            Replicate(),
        ],
        [
            _ShardingPlaceholder(1),
            Partial("sum"),
            *[_ShardingPlaceholder(1)] * 3,
            Replicate(),
        ],
    ]


def test_rms_norm_backward_honours_disabled_outputs():
    result = rms_norm_bwd_single_dim_strategy(
        "fused_rms_norm_backward",
        [None, meta((2, 3, 4)), (4,), None, None, (False, False)],
        {},
    )

    assert result[0][:2] == [None, None]
    assert result[0][2:] == [_ShardingPlaceholder(0)] * 3


def test_rms_norm_backward_requires_input_metadata():
    with pytest.raises(AssertionError, match="rms norm input metadata"):
        rms_norm_bwd_single_dim_strategy(
            "fused_rms_norm_backward",
            [None, None, (4,), None, None, (True, True)],
            {},
        )


# --- registration ----------------------------------------------------------


def test_register_math_ops_installs_every_rule(monkeypatch):
    calls = []
    adjusters = {}
    original_ready = module._MATH_OPS_READY

    def fake_register(names, schema_info=None, allow_unbacked_sharding=None,
                      allow_uneven_sharding=False):
        calls.append(
            (tuple(names), schema_info, allow_unbacked_sharding, allow_uneven_sharding)
        )
        return lambda function: function

    monkeypatch.setattr(
        single_dim_strategy, "register_single_dim_strategy", fake_register
    )
    monkeypatch.setattr(
        module,
        "DTensor",
        SimpleNamespace(
            _op_dispatcher=SimpleNamespace(
                sharding_propagator=SimpleNamespace(
                    op_to_scalar_shape_adjuster=adjusters
                )
            )
        ),
    )
    module._MATH_OPS_READY = False
    try:
        register_math_ops()

        assert len(calls) == 12
        by_name = {entry[0][0]: entry for entry in calls}
        assert by_name["cumsum"][1].static_argnum == 1
        assert by_name["cumsum"][3] is True
        assert by_name["nll_loss_forward"][1].static_argnum == 3
        assert by_name["nll_loss_backward"][1].static_argnum == 4
        assert by_name["native_layer_norm"][3] is True
        assert by_name["fused_rms_norm"][0] == ("fused_rms_norm", "_fused_rms_norm")
        assert by_name["native_group_norm"][3] is False
        assert adjusters["native_group_norm"] is _adjust_group_norm_scalars
    finally:
        module._MATH_OPS_READY = original_ready


def test_register_math_ops_is_idempotent(monkeypatch):
    calls = []
    original_ready = module._MATH_OPS_READY

    def fake_register(names, schema_info=None, allow_unbacked_sharding=None,
                      allow_uneven_sharding=False):
        calls.append(tuple(names))
        return lambda function: function

    monkeypatch.setattr(
        single_dim_strategy, "register_single_dim_strategy", fake_register
    )
    monkeypatch.setattr(
        module,
        "DTensor",
        SimpleNamespace(
            _op_dispatcher=SimpleNamespace(
                sharding_propagator=SimpleNamespace(op_to_scalar_shape_adjuster={})
            )
        ),
    )
    module._MATH_OPS_READY = False
    try:
        register_math_ops()
        count = len(calls)
        register_math_ops()
        assert len(calls) == count
    finally:
        module._MATH_OPS_READY = original_ready
