"""Metadata planning and local resharding for explicit sharded tensors.

Resharding gathers the full value from the source layout and cuts a new local
shard for the target layout.  Metadata planning is pure and is checked
directly, while local resharding is exercised without a process group because
a single rank owns the whole tensor.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed._shard.metadata import ShardMetadata
from tensorplay.distributed._shard.sharded_tensor.reshard import (
    build_reshard_metadata,
    get_idx_from_placements,
    reshard_local_shard,
    reshuffle_local_shard,
)
from tensorplay.distributed._shard.sharding_spec import ChunkShardingSpec


class _StringPlacement:
    """A placement that only exposes its rank through its text form."""

    def __init__(self, rank):
        self._rank = rank

    def __repr__(self):
        return f"rank:{self._rank}/cpu"


def chunk_spec(dim, count):
    return ChunkShardingSpec(dim, [f"rank:{rank}/cpu" for rank in range(count)])


# --- placement lookup ------------------------------------------------------


def test_the_index_of_a_rank_is_its_slot():
    placements = chunk_spec(0, 3).placements

    assert get_idx_from_placements(placements, 0) == 0
    assert get_idx_from_placements(placements, 2) == 2


def test_an_absent_rank_is_an_error():
    with pytest.raises(RuntimeError, match="not present"):
        get_idx_from_placements(chunk_spec(0, 2).placements, 5)


def test_a_textual_placement_can_be_resolved():
    placements = [_StringPlacement(1), _StringPlacement(4)]

    assert get_idx_from_placements(placements, 4) == 1


# --- metadata planning -----------------------------------------------------


def test_chunks_are_split_evenly_with_a_remainder():
    metadata, ranks = build_reshard_metadata((5, 3), chunk_spec(0, 2), 2)

    assert ranks == [0, 1]
    assert [(item.shard_offsets, item.shard_sizes) for item in metadata] == [
        ([0, 0], [3, 3]),
        ([3, 0], [2, 3]),
    ]


def test_a_single_dimension_is_split_over_three_ranks():
    metadata, ranks = build_reshard_metadata((7,), chunk_spec(0, 3), 3)

    assert ranks == [0, 1, 2]
    assert [(item.shard_offsets[0], item.shard_sizes[0]) for item in metadata] == [
        (0, 3),
        (3, 3),
        (6, 1),
    ]


def test_a_negative_dimension_counts_from_the_end():
    metadata, _ = build_reshard_metadata((5, 3), chunk_spec(-1, 2), 2)

    assert [(item.shard_offsets, item.shard_sizes) for item in metadata] == [
        ([0, 0], [5, 2]),
        ([0, 2], [5, 1]),
    ]


def test_metadata_follows_the_rank_not_the_placement_order():
    placements = [_StringPlacement(1), _StringPlacement(0)]
    spec = type("Spec", (), {"placements": placements, "dim": 0})()

    metadata, ranks = build_reshard_metadata((4,), spec, 2)

    # ``ranks`` keeps the placement order while ``metadata`` is rank-sorted.
    assert ranks == [1, 0]
    assert [repr(item.placement) for item in metadata] == [
        "rank:0/cpu",
        "rank:1/cpu",
    ]
    assert metadata[0].placement is placements[1]
    assert metadata[1].placement is placements[0]
    assert metadata[0].shard_offsets == [2]
    assert metadata[1].shard_offsets == [0]


@pytest.mark.parametrize("world_size", [0, -1])
def test_the_world_size_must_be_positive(world_size):
    with pytest.raises(ValueError, match="world_size must be positive"):
        build_reshard_metadata((5,), chunk_spec(0, 2), world_size)


def test_the_placements_must_match_the_world_size():
    with pytest.raises(ValueError, match="placement count"):
        build_reshard_metadata((5,), chunk_spec(0, 2), 3)


def test_the_dimension_must_exist():
    with pytest.raises(ValueError, match="outside the tensor rank"):
        build_reshard_metadata((5,), chunk_spec(2, 2), 2)


def test_a_duplicated_rank_is_rejected():
    spec = type(
        "Spec", (), {"placements": [_StringPlacement(0), _StringPlacement(0)], "dim": 0}
    )

    with pytest.raises(ValueError, match="unique ranks"):
        build_reshard_metadata((4,), spec, 2)


def test_out_of_range_ranks_are_rejected():
    spec = type(
        "Spec", (), {"placements": [_StringPlacement(0), _StringPlacement(4)], "dim": 0}
    )

    with pytest.raises(ValueError, match="outside world_size"):
        build_reshard_metadata((4,), spec, 2)


# --- local resharding ------------------------------------------------------


def local_matrix():
    return tp.arange(6, dtype=tp.float32).reshape(3, 2)


def test_reshuffling_keeps_the_local_value_for_a_single_rank():
    source = chunk_spec(0, 1)
    target = chunk_spec(0, 1)

    shards, metadata = reshuffle_local_shard(
        local_matrix(), (3, 2), source, target, None
    )

    assert len(shards) == 1
    assert shards[0].tensor.tolist() == local_matrix().tolist()
    assert shards[0].metadata.shard_offsets == [0, 0]
    assert shards[0].metadata.shard_sizes == [3, 2]
    assert metadata[0].shard_sizes == [3, 2]


def test_resharding_can_change_the_sharded_dimension():
    source = chunk_spec(0, 1)
    target = chunk_spec(1, 1)

    shards, metadata = reshard_local_shard(
        local_matrix(), (3, 2), source, target, None
    )

    assert shards[0].tensor.tolist() == local_matrix().tolist()
    assert metadata[0].shard_sizes == [3, 2]


def test_resharding_does_not_preserve_the_gradient_flag():
    value = local_matrix()
    value.requires_grad_(True)

    shards, _ = reshard_local_shard(value, (3, 2), chunk_spec(0, 1), chunk_spec(0, 1), None)

    # The gather allocates a fresh tensor, so the source flag is not carried over
    # even though the target shard is rebuilt with ``requires_grad_``.
    assert shards[0].tensor.requires_grad is False


def test_the_resulting_shard_detaches_its_value():
    value = local_matrix()
    value.requires_grad_(True)

    shards, _ = reshard_local_shard(value, (3, 2), chunk_spec(0, 1), chunk_spec(0, 1), None)

    # The local copy is detached before the flag is restored.
    assert shards[0].tensor.is_leaf is True
    assert shards[0].tensor.data_ptr() != value.data_ptr()


def test_both_entry_points_agree():
    source = chunk_spec(0, 1)
    target = chunk_spec(0, 1)

    first = reshuffle_local_shard(local_matrix(), (3, 2), source, target, None)
    second = reshard_local_shard(local_matrix(), (3, 2), source, target, None)

    assert first[0][0].tensor.tolist() == second[0][0].tensor.tolist()
    assert [
        (item.shard_offsets, item.shard_sizes) for item in first[1]
    ] == [(item.shard_offsets, item.shard_sizes) for item in second[1]]
