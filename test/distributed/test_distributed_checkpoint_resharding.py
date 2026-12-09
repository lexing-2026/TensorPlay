"""Shard geometry helpers used when a checkpoint is reloaded into a new layout.

The two helpers are pure functions over chunk metadata, so they are exercised
with hand-written boxes.
"""

from tensorplay.distributed.checkpoint.metadata import ChunkStorageMetadata
from tensorplay.distributed.checkpoint.resharding import (
    _check_shard_metadata_pair_overlap,
    _shards_get_overlap_region_wrt_saved_tensor,
)


def box(offsets, sizes):
    return ChunkStorageMetadata(tuple(offsets), tuple(sizes))


# --- pairwise overlap ------------------------------------------------------


def test_identical_shards_overlap():
    assert _check_shard_metadata_pair_overlap(box((0,), (4,)), box((0,), (4,))) is True


def test_partially_intersecting_shards_overlap():
    assert _check_shard_metadata_pair_overlap(box((0,), (4,)), box((2,), (4,))) is True


def test_contained_shards_overlap():
    assert _check_shard_metadata_pair_overlap(box((0,), (8,)), box((2,), (2,))) is True


def test_touching_shards_do_not_overlap():
    assert _check_shard_metadata_pair_overlap(box((0,), (2,)), box((2,), (2,))) is False


def test_reversed_touching_shards_do_not_overlap():
    assert _check_shard_metadata_pair_overlap(box((2,), (2,)), box((0,), (2,))) is False


def test_disjoint_shards_do_not_overlap():
    assert _check_shard_metadata_pair_overlap(box((0,), (2,)), box((5,), (1,))) is False


def test_overlap_requires_every_dimension_to_intersect():
    assert (
        _check_shard_metadata_pair_overlap(box((0, 0), (2, 2)), box((1, 1), (2, 2)))
        is True
    )
    assert (
        _check_shard_metadata_pair_overlap(box((0, 0), (2, 2)), box((1, 2), (2, 2)))
        is False
    )


def test_empty_boxes_overlap_vacuously():
    assert _check_shard_metadata_pair_overlap(box((), ()), box((), ())) is True


def test_dimension_count_comes_from_the_first_shard():
    # Only the first box decides how many dimensions are compared.
    assert _check_shard_metadata_pair_overlap(box((0,), (2,)), box((1, 1), (2, 2))) is True


# --- overlap regions -------------------------------------------------------


def test_identical_shards_map_one_to_one():
    assert _shards_get_overlap_region_wrt_saved_tensor(box((0,), (4,)), box((0,), (4,))) == [
        (0, 0, 0, 4)
    ]


def test_a_later_current_shard_is_offset_within_the_saved_shard():
    assert _shards_get_overlap_region_wrt_saved_tensor(box((0,), (10,)), box((3,), (4,))) == [
        (0, 3, 0, 4)
    ]


def test_an_earlier_current_shard_is_offset_within_the_current_shard():
    assert _shards_get_overlap_region_wrt_saved_tensor(box((3,), (4,)), box((0,), (10,))) == [
        (0, 0, 3, 4)
    ]


def test_the_region_stops_at_the_shorter_shard():
    assert _shards_get_overlap_region_wrt_saved_tensor(box((0,), (5,)), box((3,), (5,))) == [
        (0, 3, 0, 2)
    ]


def test_regions_are_reported_per_dimension():
    assert _shards_get_overlap_region_wrt_saved_tensor(
        box((0, 0), (4, 4)), box((1, 2), (2, 2))
    ) == [(0, 1, 0, 2), (1, 2, 0, 2)]


def test_adjacent_shards_yield_a_zero_length_region():
    assert _shards_get_overlap_region_wrt_saved_tensor(box((0,), (2,)), box((2,), (2,))) == [
        (0, 2, 0, 0)
    ]


def test_disjoint_shards_yield_a_negative_length():
    # The helper assumes overlapping inputs; it reports the signed gap so the
    # caller can detect misuse rather than silently truncating.
    assert _shards_get_overlap_region_wrt_saved_tensor(box((0,), (2,)), box((5,), (2,))) == [
        (0, 5, 0, -3)
    ]


def test_region_lists_are_empty_for_scalar_shards():
    assert _shards_get_overlap_region_wrt_saved_tensor(box((), ()), box((), ())) == []


def test_region_count_follows_the_shortest_rank():
    assert _shards_get_overlap_region_wrt_saved_tensor(
        box((0, 0), (2, 2)), box((0,), (2,))
    ) == [(0, 0, 0, 2)]
