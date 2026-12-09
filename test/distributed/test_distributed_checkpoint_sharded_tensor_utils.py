"""Flattening of nested sharded tensors into a single shard layer."""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed._shard.metadata import ShardMetadata
from tensorplay.distributed.checkpoint import _sharded_tensor_utils as shard_utils


class _FakeShardedTensor:
    def __init__(self, local_shards, metadata):
        self._local_shards = list(local_shards)
        self._metadata = metadata

    def local_shards(self):
        return self._local_shards

    def metadata(self):
        return self._metadata

    @classmethod
    def _init_from_local_shards_and_global_metadata(
        cls, local_shards, sharded_tensor_metadata
    ):
        return cls(local_shards, sharded_tensor_metadata)


def _metadata(shards):
    return SimpleNamespace(shards_metadata=list(shards))


def _shard_meta(offsets, sizes, placement="rank:0/cpu"):
    return ShardMetadata(list(offsets), list(sizes), placement)


def _outer_shard(offset, inner, sizes):
    return SimpleNamespace(
        tensor=inner,
        metadata=_shard_meta(offset, sizes),
    )


def _inner_shard(offset, tensor, sizes):
    return SimpleNamespace(
        tensor=tensor,
        metadata=_shard_meta(offset, sizes),
    )


def _install(monkeypatch, rank=0):
    monkeypatch.setattr(shard_utils, "ShardedTensor", _FakeShardedTensor)
    monkeypatch.setattr(shard_utils.dist, "get_rank", lambda: rank)


def test_plain_values_are_kept():
    result = shard_utils._flatten_sharded_tensors({"a": 1, "b": "x"})

    assert result == {"a": 1, "b": "x"}


def test_nested_plain_values_keep_their_paths():
    state = {"block": {"weight": 1}, "items": [2, 3]}

    result = shard_utils._flatten_sharded_tensors(state)

    assert result == state


def test_the_result_is_a_new_dictionary():
    state = {"a": 1}

    result = shard_utils._flatten_sharded_tensors(state)

    assert result is not state


def test_shards_without_local_tensors_are_dropped(monkeypatch):
    _install(monkeypatch)
    value = _FakeShardedTensor([], _metadata([]))

    assert shard_utils._flatten_sharded_tensors({"a": value}) == {}


def test_outer_shards_with_plain_inner_tensors_are_kept(monkeypatch):
    _install(monkeypatch)
    inner_tensor = tp.arange(2)
    outer = _outer_shard([0], inner_tensor, [2])
    value = _FakeShardedTensor([outer], _metadata([outer.metadata]))

    result = shard_utils._flatten_sharded_tensors({"a": value})

    assert result["a"] is value


def test_multiple_outer_shards_are_kept(monkeypatch):
    _install(monkeypatch)
    first = _outer_shard([0], tp.arange(2), [2])
    second = _outer_shard([2], tp.arange(2), [2])
    value = _FakeShardedTensor([first, second], _metadata([first.metadata, second.metadata]))

    result = shard_utils._flatten_sharded_tensors({"a": value})

    assert result["a"] is value


def test_multiple_inner_shards_are_rejected(monkeypatch):
    _install(monkeypatch)
    inner = _FakeShardedTensor(
        [
            _inner_shard([0], tp.arange(2), [2]),
            _inner_shard([2], tp.arange(2), [2]),
        ],
        _metadata([_shard_meta([0], [2]), _shard_meta([2], [2])]),
    )
    outer = _outer_shard([0], inner, [2])
    value = _FakeShardedTensor([outer], _metadata([outer.metadata]))

    with pytest.raises(ValueError, match="inner tensor with multiple shards"):
        shard_utils._flatten_sharded_tensors({"a": value})


def test_nested_shards_are_merged_into_one_layer(monkeypatch):
    _install(monkeypatch, rank=0)
    inner_tensor = tp.arange(2)
    local_inner = _inner_shard([2], inner_tensor, [2])
    other_inner = _inner_shard([5], tp.arange(2), [2])
    inner = _FakeShardedTensor(
        [local_inner],
        _metadata([local_inner.metadata, other_inner.metadata]),
    )
    outer = _outer_shard([10], inner, [2])
    value = _FakeShardedTensor(
        [outer],
        _metadata([_shard_meta([10], [2]), _shard_meta([20], [2], "rank:0/cpu")]),
    )

    result = shard_utils._flatten_sharded_tensors({"a": value})["a"]

    assert isinstance(result, _FakeShardedTensor)
    local = result.local_shards()[0]
    assert local.tensor is inner_tensor
    assert local.metadata.shard_offsets == [12]
    assert local.metadata.shard_sizes == [2]
    assert local.metadata.placement._rank == 0
    offsets = [meta.shard_offsets for meta in result.metadata().shards_metadata]
    assert [10] not in offsets
    assert [12] in offsets
    assert [15] in offsets
    assert [20] in offsets


def test_remote_shards_are_moved_to_another_rank(monkeypatch):
    _install(monkeypatch, rank=0)
    inner = _FakeShardedTensor(
        [_inner_shard([0], tp.arange(2), [2])],
        _metadata([_shard_meta([0], [2]), _shard_meta([4], [2])]),
    )
    outer = _outer_shard([0], inner, [2])
    value = _FakeShardedTensor(
        [outer],
        _metadata([_shard_meta([0], [2]), _shard_meta([8], [2], "rank:0/cpu")]),
    )

    result = shard_utils._flatten_sharded_tensors({"a": value})["a"]

    placements = {
        tuple(meta.shard_offsets): meta.placement._rank
        for meta in result.metadata().shards_metadata
    }
    assert placements == {(0,): 0, (8,): 1, (4,): 1}


def test_the_other_rank_wraps_to_zero_after_the_first_rank(monkeypatch):
    _install(monkeypatch, rank=3)
    inner = _FakeShardedTensor(
        [_inner_shard([0], tp.arange(2), [2])],
        _metadata([_shard_meta([0], [2])]),
    )
    outer = _outer_shard([0], inner, [2])
    value = _FakeShardedTensor([outer], _metadata([_shard_meta([0], [2])]))

    result = shard_utils._flatten_sharded_tensors({"a": value})["a"]

    local = result.local_shards()[0]
    assert local.metadata.placement._rank == 3
    assert all(
        meta.placement._rank in (0, 3) for meta in result.metadata().shards_metadata
    )


def test_offsets_of_nested_shards_are_added(monkeypatch):
    _install(monkeypatch)
    inner = _FakeShardedTensor(
        [_inner_shard([3], tp.arange(2), [2])],
        _metadata([_shard_meta([3], [2]), _shard_meta([7], [2])]),
    )
    outer = _outer_shard([11], inner, [2])
    value = _FakeShardedTensor([outer], _metadata([_shard_meta([11], [2])]))

    result = shard_utils._flatten_sharded_tensors({"a": value})["a"]

    offsets = sorted(meta.shard_offsets for meta in result.metadata().shards_metadata)
    assert offsets == [[14], [18]]
