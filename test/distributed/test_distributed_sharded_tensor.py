"""Explicit sharded tensors built from local shards and sharding specs.

Without a process group every value is placed on rank zero, which keeps the
shard metadata, the local values and the gathered result observable.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed._shard.metadata import ShardMetadata
from tensorplay.distributed._shard.sharded_tensor import (
    Shard,
    ShardedTensor,
    ShardedTensorBase,
    ShardedTensorMetadata,
    TensorProperties,
    _CUSTOM_SHARDED_OPS,
    custom_sharded_op_impl,
    empty,
    full,
    init_from_local_shards,
    ones,
    pre_load_state_dict_hook,
    rand,
    randn,
    state_dict_hook,
    zeros,
)
from tensorplay.distributed._shard.sharding_spec import (
    ChunkShardingSpec,
    DevicePlacementSpec,
    EnumerableShardingSpec,
    PlacementSpec,
    ShardingSpec,
)
from tensorplay.distributed._shard.sharding_spec.api import (
    _infer_sharding_spec_from_shards_metadata,
)


def chunk_spec(dim=0, placements=("rank:0/cpu",)):
    return ChunkShardingSpec(dim, list(placements))


def shard_metadata(offsets, sizes, placement="rank:0/cpu"):
    return ShardMetadata(list(offsets), list(sizes), placement)


# --- chunk sharding --------------------------------------------------------


def test_chunk_sharding_splits_the_selected_dimension():
    metadata = chunk_spec().build_metadata((4, 3), TensorProperties(dtype=tp.float32))

    assert metadata.size == (4, 3)
    assert metadata.shards_metadata[0].shard_offsets == [0, 0]
    assert metadata.shards_metadata[0].shard_sizes == [4, 3]
    assert str(metadata.shards_metadata[0].placement) == "rank:0/cpu"


def test_chunk_sharding_splits_across_placements():
    spec = chunk_spec(placements=("rank:0/cpu", "rank:1/cpu"))

    metadata = spec.build_metadata((4, 3), TensorProperties())

    assert [list(item.shard_offsets) for item in metadata.shards_metadata] == [
        [0, 0],
        [2, 0],
    ]
    assert [list(item.shard_sizes) for item in metadata.shards_metadata] == [
        [2, 3],
        [2, 3],
    ]


def test_a_negative_chunk_dimension_is_normalized():
    metadata = chunk_spec(dim=-1).build_metadata((4, 3), TensorProperties())

    assert metadata.shards_metadata[0].shard_sizes == [4, 3]


def test_an_out_of_range_chunk_dimension_is_rejected():
    with pytest.raises(ValueError, match="outside tensor rank"):
        chunk_spec(dim=2).build_metadata((4, 3), TensorProperties())


def test_empty_placements_are_rejected():
    with pytest.raises(ValueError, match="placements must not be empty"):
        ChunkShardingSpec(0, [])


def test_a_non_integer_chunk_dimension_is_rejected():
    with pytest.raises(TypeError, match="must be an integer"):
        ChunkShardingSpec("0", ["rank:0/cpu"])


# --- enumerated sharding ---------------------------------------------------


def test_an_enumerated_spec_accepts_non_overlapping_shards():
    shards = [
        shard_metadata((0, 0), (2, 2)),
        shard_metadata((2, 0), (2, 2), "rank:1/cpu"),
    ]

    metadata = EnumerableShardingSpec(shards).build_metadata(
        (4, 2), TensorProperties()
    )

    assert metadata.size == (4, 2)
    assert len(metadata.shards_metadata) == 2


def test_an_enumerated_spec_requires_shards():
    with pytest.raises(ValueError, match="must not be empty"):
        EnumerableShardingSpec([])


def test_overlapping_enumerated_shards_are_rejected():
    with pytest.raises(ValueError, match="overlapping"):
        EnumerableShardingSpec(
            [shard_metadata((0, 0), (2, 2)), shard_metadata((1, 0), (2, 2))]
        )


def test_enumerated_shards_must_cover_the_whole_tensor():
    spec = EnumerableShardingSpec(
        [shard_metadata((0, 0), (2, 2)), shard_metadata((2, 0), (2, 2))]
    )

    with pytest.raises(ValueError, match="complete tensor"):
        spec.build_metadata((4, 3), TensorProperties())


def test_a_spec_can_be_inferred_from_the_shard_metadata():
    chunked = [
        shard_metadata((0, 0), (2, 2)),
        shard_metadata((2, 0), (2, 2), "rank:1/cpu"),
    ]
    spread = [
        shard_metadata((0, 0), (2, 2)),
        shard_metadata((2, 2), (2, 2), "rank:1/cpu"),
    ]

    assert isinstance(_infer_sharding_spec_from_shards_metadata(chunked), ChunkShardingSpec)
    assert isinstance(
        _infer_sharding_spec_from_shards_metadata(spread), EnumerableShardingSpec
    )
    with pytest.raises(ValueError, match="must not be empty"):
        _infer_sharding_spec_from_shards_metadata([])


def test_the_abstract_spec_cannot_be_created():
    with pytest.raises(TypeError, match="abstract"):
        ShardingSpec()


def test_a_device_placement_carries_its_device():
    assert DevicePlacementSpec("cpu").device == "cpu"
    assert isinstance(PlacementSpec(), PlacementSpec)


# --- local shards ----------------------------------------------------------


def test_a_shard_checks_its_shape_against_the_metadata():
    shard = Shard(tp.ones(2, 3), shard_metadata((0, 0), (2, 3)))

    assert tuple(shard.tensor.shape) == (2, 3)

    with pytest.raises(ValueError, match="does not match"):
        Shard(tp.ones(2, 2), shard_metadata((0, 0), (2, 3)))


def test_sharded_tensor_metadata_defaults_to_empty():
    metadata = ShardedTensorMetadata()

    assert metadata.shards_metadata == []
    assert metadata.size == ()
    assert metadata.tensor_properties.dtype is None


# --- factories -------------------------------------------------------------


def test_ones_builds_a_local_shard():
    value = ones(chunk_spec(), 4, 3, dtype=tp.float32)

    assert value.shape == (4, 3)
    assert value.ndim == 2
    assert value.dim() == 2
    assert value.numel() == 12
    assert value.dtype == tp.float32
    assert value.device == tp.device("cpu")
    assert value.size() == (4, 3)
    assert value.size(0) == 4
    assert [shard.metadata.shard_offsets for shard in value.local_shards()] == [
        [0, 0]
    ]
    assert repr(value) == "ShardedTensor(shape=(4, 3), local_shards=1)"


def test_the_other_factories_fill_the_expected_values():
    assert zeros(chunk_spec(), 2, 2).to_local().tolist() == [[0.0, 0.0], [0.0, 0.0]]
    assert full(chunk_spec(), (2, 2), 3.0).to_local().tolist() == [
        [3.0, 3.0],
        [3.0, 3.0],
    ]
    assert empty(chunk_spec(), 2, 2).shape == (2, 2)
    assert rand(chunk_spec(), 2, 2).shape == (2, 2)
    assert randn(chunk_spec(), 2, 2).shape == (2, 2)


def test_a_bare_sharded_tensor_base_allocates_an_empty_shard():
    value = ShardedTensorBase(chunk_spec(), 4, 3, dtype=tp.float32)

    assert value.shape == (4, 3)
    assert len(value.local_shards()) == 1
    assert tuple(value.to_local().shape) == (4, 3)


# --- gathering -------------------------------------------------------------


def test_gathering_rebuilds_the_global_tensor():
    value = ones(chunk_spec(), 4, 3, dtype=tp.float32)

    gathered = value.gather()

    assert gathered.tolist() == [[1.0] * 3 for _ in range(4)]


def test_gathering_can_write_into_an_output_tensor():
    value = ones(chunk_spec(), 2, 2)
    output = tp.zeros(2, 2)

    result = value.gather(out=output)

    assert result is output
    assert output.tolist() == [[1.0, 1.0], [1.0, 1.0]]


def test_gathering_rejects_a_mismatched_output():
    with pytest.raises(ValueError, match="does not match"):
        ones(chunk_spec(), 2, 2).gather(out=tp.zeros(1, 1))


def test_gathering_rejects_a_negative_destination():
    with pytest.raises(ValueError, match="non-negative"):
        ones(chunk_spec(), 2, 2).gather(dst=-1)


def test_several_local_shards_are_gathered_together():
    metadata = ShardedTensorMetadata(
        [shard_metadata((0, 0), (2, 2)), shard_metadata((2, 0), (2, 2))],
        (4, 2),
        TensorProperties(dtype=tp.float32),
    )
    value = init_from_local_shards(
        [
            Shard(tp.ones(2, 2), metadata.shards_metadata[0]),
            Shard(tp.zeros(2, 2), metadata.shards_metadata[1]),
        ],
        metadata,
    )

    assert len(value.local_shards()) == 2
    assert value.gather().tolist() == [
        [1.0, 1.0],
        [1.0, 1.0],
        [0.0, 0.0],
        [0.0, 0.0],
    ]
    with pytest.raises(RuntimeError, match="one unique local shard"):
        value.to_local()


# --- value helpers ---------------------------------------------------------


def test_cloning_keeps_the_values_and_detaching_drops_the_gradient():
    value = ones(chunk_spec(), 2, 2, requires_grad=True)

    clone = value.clone()
    detached = value.detach()

    assert clone.to_local().tolist() == value.to_local().tolist()
    assert clone is not value
    # Detaching clears the shard's gradient flag; the printed properties come
    # from the shared metadata copy and keep the original value.
    assert detached.to_local().requires_grad is False
    assert detached.metadata().tensor_properties.requires_grad is True


def test_requires_grad_is_applied_to_the_local_shard():
    value = ones(chunk_spec(), 2, 2)

    value.requires_grad_(True)

    assert value.metadata().tensor_properties.requires_grad is True
    assert value.to_local().requires_grad is True


def test_unknown_attributes_are_forwarded_to_the_local_shard():
    value = ones(chunk_spec(), 2, 2)

    assert tuple(value.stride()) == (2, 1)
    with pytest.raises(AttributeError):
        value.not_a_real_attribute


def test_resharding_to_the_same_spec_keeps_the_shard():
    value = ones(chunk_spec(), 2, 2)

    resharded = value.reshard(chunk_spec())

    assert resharded.shape == (2, 2)
    assert resharded.to_local().tolist() == [[1.0, 1.0], [1.0, 1.0]]


def test_resharding_requires_a_compatible_spec():
    value = ones(chunk_spec(), 2, 2)

    with pytest.raises(TypeError, match="compatible sharding specification"):
        value.reshard(
            EnumerableShardingSpec([shard_metadata((0, 0), (2, 2))])
        )


def test_local_shards_can_initialise_a_value():
    metadata = ShardedTensorMetadata(
        [shard_metadata((0, 0), (2, 2))], (2, 2), TensorProperties(tp.float32)
    )

    value = init_from_local_shards(
        [Shard(tp.ones(2, 2), metadata.shards_metadata[0])], metadata
    )

    assert value.shape == (2, 2)
    assert value.gather().tolist() == [[1.0, 1.0], [1.0, 1.0]]


# --- module hooks ----------------------------------------------------------


def test_the_state_dict_hook_copies_sharded_values():
    module = tp.nn.Module()
    value = ones(chunk_spec(), 2, 2)
    module.__dict__["weight"] = value
    destination = {}

    state_dict_hook(module, destination, "prefix.", {})

    assert destination == {"prefix.weight": value}


def test_the_pre_load_hook_is_a_no_op():
    assert (
        pre_load_state_dict_hook(None, {}, "", {}, True, [], [], []) is None
    )


def test_custom_sharded_operations_are_registered():
    def implementation(types, args, kwargs):
        return args[0]

    try:
        custom_sharded_op_impl(tp.add)(implementation)

        assert _CUSTOM_SHARDED_OPS[tp.add] is implementation
    finally:
        _CUSTOM_SHARDED_OPS.pop(tp.add, None)
