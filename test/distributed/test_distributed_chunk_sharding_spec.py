"""Chunk-based sharding specifications."""

import pytest

from tensorplay.distributed._shard.sharding_spec.chunk_sharding_spec import (
    ChunkShardingSpec,
)
from tensorplay.distributed.remote_device import _remote_device


def ranks(count):
    return [f"rank:{index}/cpu" for index in range(count)]


# --- construction ----------------------------------------------------------

def test_the_dimension_must_be_an_integer():
    with pytest.raises(TypeError, match="dimension must be an integer"):
        ChunkShardingSpec(dim="0", placements=ranks(2))


def test_placements_must_not_be_empty():
    with pytest.raises(ValueError, match="must not be empty"):
        ChunkShardingSpec(dim=0, placements=[])


def test_string_placements_become_remote_devices():
    spec = ChunkShardingSpec(dim=0, placements=["rank:0/cpu", "rank:1/cpu"])

    assert [type(placement) for placement in spec.placements] == [
        _remote_device,
        _remote_device,
    ]
    assert [placement.rank() for placement in spec.placements] == [0, 1]


def test_existing_remote_devices_are_kept():
    device = _remote_device("rank:3/cpu")

    spec = ChunkShardingSpec(dim=0, placements=[device])

    assert spec.placements[0] is device


def test_worker_names_are_parsed_too():
    spec = ChunkShardingSpec(dim=0, placements=["worker1/cpu"])

    assert spec.placements[0].worker_name() == "worker1"
    assert str(spec.placements[0]) == "worker1/cpu"


# --- metadata --------------------------------------------------------------

def test_an_even_split_is_exact():
    spec = ChunkShardingSpec(dim=0, placements=ranks(2))

    metadata = spec.build_metadata((4, 6), "properties")

    assert metadata.size == (4, 6)
    assert metadata.tensor_properties == "properties"
    assert [(shard.shard_offsets, shard.shard_sizes) for shard in metadata.shards_metadata] == [
        ([0, 0], [2, 6]),
        ([2, 0], [2, 6]),
    ]


def test_an_uneven_split_gives_the_last_shard_the_remainder():
    spec = ChunkShardingSpec(dim=0, placements=ranks(3))

    metadata = spec.build_metadata([5], None)

    assert [shard.shard_sizes for shard in metadata.shards_metadata] == [[2], [2], [1]]
    assert [shard.shard_offsets for shard in metadata.shards_metadata] == [[0], [2], [4]]


def test_a_negative_dimension_counts_from_the_end():
    spec = ChunkShardingSpec(dim=-1, placements=ranks(2))

    metadata = spec.build_metadata((2, 5), None)

    assert [(shard.shard_offsets, shard.shard_sizes) for shard in metadata.shards_metadata] == [
        ([0, 0], [2, 3]),
        ([0, 3], [2, 2]),
    ]


def test_more_placements_than_elements_give_empty_shards():
    spec = ChunkShardingSpec(dim=0, placements=ranks(4))

    metadata = spec.build_metadata((2,), None)

    assert [shard.shard_sizes for shard in metadata.shards_metadata] == [
        [1],
        [1],
        [0],
        [0],
    ]


def test_the_dimension_must_fit_the_tensor_rank():
    spec = ChunkShardingSpec(dim=2, placements=ranks(2))

    with pytest.raises(ValueError, match="outside tensor rank"):
        spec.build_metadata((2, 3), None)


def test_a_negative_dimension_must_fit_the_tensor_rank():
    spec = ChunkShardingSpec(dim=-3, placements=ranks(2))

    with pytest.raises(ValueError, match="outside tensor rank"):
        spec.build_metadata((2, 3), None)


def test_each_shard_carries_its_placement():
    spec = ChunkShardingSpec(dim=0, placements=ranks(2))

    metadata = spec.build_metadata((2,), None)

    assert [shard.placement for shard in metadata.shards_metadata] == spec.placements


def test_the_shards_cover_the_whole_tensor_without_overlap():
    from tensorplay.distributed._shard.sharding_spec._internals import check_tensor

    spec = ChunkShardingSpec(dim=1, placements=ranks(3))

    metadata = spec.build_metadata((7, 8), None)

    check_tensor(metadata.shards_metadata, metadata.size)


# --- scattering ------------------------------------------------------------

def test_sharding_delegates_to_the_scatter_helper(monkeypatch):
    from tensorplay.distributed._shard.sharded_tensor import api

    captured = {}

    class FakeShardedTensor:
        @staticmethod
        def _scatter_from_global_tensor(spec, tensor, process_group, src_rank):
            captured.update(
                spec=spec, tensor=tensor, process_group=process_group, src_rank=src_rank
            )
            return "sharded"

    monkeypatch.setattr(api, "ShardedTensor", FakeShardedTensor)
    spec = ChunkShardingSpec(dim=0, placements=ranks(2))

    result = spec.shard("tensor", src_rank=1, process_group="group")

    assert result == "sharded"
    assert captured == {
        "spec": spec,
        "tensor": "tensor",
        "process_group": "group",
        "src_rank": 1,
    }
