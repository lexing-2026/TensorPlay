"""Chunk arithmetic, metadata validation and sharding specification types.

The planning helpers are pure, so the layouts they produce can be checked
without any collective communication.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed._shard.metadata import ShardMetadata
from tensorplay.distributed._shard.sharding_spec import (
    ChunkShardingSpec,
    EnumerableShardingSpec,
)
from tensorplay.distributed._shard.sharding_spec._internals import (
    _find_1d_overlapping_shards,
    _find_nd_overlapping_shards,
    check_tensor,
    get_chunk_sharding_params,
    get_chunked_dim_size,
    get_split_size,
    validate_non_overlapping_shards_metadata,
)
from tensorplay.distributed._shard.sharding_spec.api import (
    _dispatch_custom_op,
    _has_custom_op,
    _infer_sharding_spec_from_shards_metadata,
    custom_sharding_spec_op,
)


def shard(offset, size, rank=0):
    return ShardMetadata(list(offset), list(size), f"rank:{rank}/cpu")


# --- chunk arithmetic ------------------------------------------------------


def test_the_split_size_rounds_up():
    assert get_split_size(5, 2) == 3
    assert get_split_size(6, 2) == 3
    assert get_split_size(0, 2) == 0


def test_the_chunk_count_must_be_positive():
    with pytest.raises(ValueError, match="chunks must be positive"):
        get_split_size(5, 0)


def test_the_last_chunk_absorbs_the_remainder():
    assert [get_chunked_dim_size(5, 3, index) for index in range(3)] == [3, 2, 0]


def test_chunk_parameters_describe_every_chunk():
    assert get_chunk_sharding_params((5, 3), 0, ["a", "b"]) == (0, 3, [3, 2])


def test_a_negative_dimension_is_normalized():
    assert get_chunk_sharding_params((5, 3), -1, ["a", "b"]) == (1, 2, [2, 1])


def test_chunk_parameters_reject_an_absent_dimension():
    with pytest.raises(ValueError, match="outside tensor rank"):
        get_chunk_sharding_params((5,), 2, ["a"])


def test_chunk_parameters_reject_empty_placements():
    with pytest.raises(ValueError, match="placements must not be empty"):
        get_chunk_sharding_params((5,), 0, [])


# --- metadata validation ---------------------------------------------------


def test_non_overlapping_shards_validate():
    assert validate_non_overlapping_shards_metadata([shard((0, 0), (2, 2)), shard((2, 0), (2, 2), 1)]) is None


def test_overlapping_shards_are_rejected():
    with pytest.raises(ValueError, match="overlapping"):
        validate_non_overlapping_shards_metadata([shard((0,), (3,)), shard((2,), (3,), 1)])


def test_complete_shards_cover_the_tensor():
    shards = [shard((0, 0), (2, 3)), shard((2, 0), (3, 3), 1)]

    assert check_tensor(shards, (5, 3)) is None


def test_negative_tensor_dimensions_are_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        check_tensor([], (-1,))


def test_the_shard_rank_must_match_the_tensor_rank():
    with pytest.raises(ValueError, match="rank does not match"):
        check_tensor([shard((0,), (2,))], (2, 3))


def test_shards_must_stay_inside_the_tensor():
    with pytest.raises(ValueError, match="outside tensor bounds"):
        check_tensor([shard((1,), (2,))], (2,))


def test_incomplete_coverage_is_rejected():
    with pytest.raises(ValueError, match="complete tensor"):
        check_tensor([shard((0,), (1,))], (2,))


def test_one_dimensional_overlaps_are_located():
    shards = [shard((0,), (2,)), shard((1,), (2,), 1)]

    assert _find_1d_overlapping_shards(shards, 0) == (0, 1)
    assert _find_1d_overlapping_shards([shard((0,), (2,)), shard((2,), (2,), 1)], 0) is None


def test_multi_dimensional_overlaps_are_located():
    shards = [shard((0, 0), (2, 2)), shard((1, 1), (2, 2), 1)]

    assert _find_nd_overlapping_shards(shards, [0, 1]) == (0, 1)
    assert (
        _find_nd_overlapping_shards(
            [shard((0, 0), (2, 2)), shard((2, 2), (2, 2), 1)], [0, 1]
        )
        is None
    )


# --- chunk sharding spec ---------------------------------------------------


def test_placements_are_normalized():
    spec = ChunkShardingSpec(0, ["rank:0/cpu", "rank:1/cpu"])

    assert [str(placement) for placement in spec.placements] == [
        "rank:0/cpu",
        "rank:1/cpu",
    ]


def test_chunk_metadata_covers_an_uneven_split():
    spec = ChunkShardingSpec(0, ["rank:0/cpu", "rank:1/cpu"])

    metadata = spec.build_metadata((5, 3), None)

    assert [(item.shard_offsets, item.shard_sizes) for item in metadata.shards_metadata] == [
        ([0, 0], [3, 3]),
        ([3, 0], [2, 3]),
    ]
    assert metadata.size == (5, 3)


def test_a_negative_dimension_is_normalized_in_the_metadata():
    spec = ChunkShardingSpec(-1, ["rank:0/cpu", "rank:1/cpu"])

    metadata = spec.build_metadata((5, 3), None)

    assert [(item.shard_offsets, item.shard_sizes) for item in metadata.shards_metadata] == [
        ([0, 0], [5, 2]),
        ([0, 2], [5, 1]),
    ]


def test_the_specification_requires_an_integer_dimension():
    with pytest.raises(TypeError, match="must be an integer"):
        ChunkShardingSpec("0", ["rank:0/cpu"])


def test_the_specification_requires_placements():
    with pytest.raises(ValueError, match="must not be empty"):
        ChunkShardingSpec(0, [])


def test_an_out_of_range_dimension_is_rejected_during_planning():
    spec = ChunkShardingSpec(2, ["rank:0/cpu"])

    with pytest.raises(ValueError, match="outside tensor rank"):
        spec.build_metadata((5, 3), None)


# --- enumerable sharding spec ----------------------------------------------


def test_enumerable_shards_are_kept():
    spec = EnumerableShardingSpec([shard((0, 0), (2, 3)), shard((2, 0), (3, 3), 1)])

    assert [(item.shard_offsets, item.shard_sizes) for item in spec.shards] == [
        ([0, 0], [2, 3]),
        ([2, 0], [3, 3]),
    ]


def test_enumerable_shards_must_not_be_empty():
    with pytest.raises(ValueError, match="must not be empty"):
        EnumerableShardingSpec([])


def test_enumerable_shards_must_not_overlap():
    with pytest.raises(ValueError, match="overlapping"):
        EnumerableShardingSpec([shard((0,), (3,)), shard((2,), (3,), 1)])


def test_enumerable_metadata_is_validated_against_the_tensor():
    spec = EnumerableShardingSpec([shard((0, 0), (2, 3)), shard((2, 0), (3, 3), 1)])

    with pytest.raises(ValueError, match="outside tensor bounds"):
        spec.build_metadata((4, 3), None)

    metadata = spec.build_metadata((5, 3), None)

    assert [(item.shard_offsets, item.shard_sizes) for item in metadata.shards_metadata] == [
        ([0, 0], [2, 3]),
        ([2, 0], [3, 3]),
    ]


# --- inference and dispatch ------------------------------------------------


def test_a_single_sharded_dimension_infers_a_chunk_spec():
    spec = _infer_sharding_spec_from_shards_metadata(
        [shard((0, 0), (2, 3)), shard((2, 0), (3, 3), 1)]
    )

    assert isinstance(spec, ChunkShardingSpec)
    assert spec.dim == 0


def test_multiple_sharded_dimensions_infer_an_enumerable_spec():
    spec = _infer_sharding_spec_from_shards_metadata(
        [shard((0, 0), (2, 2)), shard((2, 2), (2, 2), 1)]
    )

    assert isinstance(spec, EnumerableShardingSpec)


def test_inference_requires_shards():
    with pytest.raises(ValueError, match="must not be empty"):
        _infer_sharding_spec_from_shards_metadata([])


class _Spec:
    pass


def test_a_custom_operation_can_be_registered_and_dispatched():
    @custom_sharding_spec_op(_Spec, "double")
    def implementation(types, args, kwargs, process_group):
        return args[0] * 2

    assert _has_custom_op(_Spec(), "double") is True
    assert _has_custom_op(_Spec(), "missing") is False
    assert _dispatch_custom_op(_Spec(), "double", None, (3,), {}, None) == 6


def test_dispatching_an_unregistered_operation_fails():
    with pytest.raises(RuntimeError, match="not registered"):
        _dispatch_custom_op(_Spec(), "missing", None, (), {}, None)
