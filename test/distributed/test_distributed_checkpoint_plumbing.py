"""Plumbing shared by checkpoint save and load.

The collective wrapper is driven in its single-process mode, where every
gather and broadcast returns the local value, and the shard lookup helpers are
checked against an explicit sharded tensor.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed._shard.sharded_tensor import (
    ShardedTensorMetadata,
    TensorProperties,
    init_from_local_shards,
    ones,
)
from tensorplay.distributed._shard.sharding_spec import ChunkShardingSpec
from tensorplay.distributed.checkpoint._sharded_tensor_utils import (
    _flatten_sharded_tensors,
)
from tensorplay.distributed.checkpoint.api import CheckpointException
from tensorplay.distributed.checkpoint.metadata import MetadataIndex
from tensorplay.distributed.checkpoint.utils import (
    _DistWrapper,
    _element_wise_add,
    _element_wise_sub,
    _normalize_device_info,
    find_state_dict_object,
    find_tensor_shard,
)


def local_wrapper():
    return _DistWrapper(None, False, 0)


def chunked_tensor():
    return ones(ChunkShardingSpec(0, ["rank:0/cpu"]), 4, 3)


# --- single-process wrapper ------------------------------------------------


def test_a_local_wrapper_behaves_as_a_single_rank():
    wrapper = local_wrapper()

    assert wrapper.use_dist is False
    assert wrapper.get_rank() == 0
    assert wrapper.get_world_size() == 1
    assert wrapper.is_coordinator is True
    assert wrapper.global_coordinator_rank == 0


def test_local_gathers_and_broadcasts_return_the_local_value():
    wrapper = local_wrapper()

    assert wrapper.broadcast_object(5) == 5
    assert wrapper.gather_object([1, 2]) == [[1, 2]]
    assert wrapper.all_gather_object("x") == ["x"]
    assert wrapper.scatter_object(["a", "b"]) == "a"
    assert wrapper.barrier() is None


def test_scattering_requires_a_value():
    wrapper = local_wrapper()

    with pytest.raises(AssertionError, match="must contain an item"):
        wrapper.scatter_object([])
    with pytest.raises(AssertionError, match="must contain an item"):
        wrapper.scatter_object(None)


def test_the_reductions_apply_the_map_and_reduce_functions():
    wrapper = local_wrapper()

    assert wrapper.reduce_scatter("step", lambda: 3, lambda values: [sum(values)]) == 3
    assert wrapper.all_reduce("step", lambda: 3, lambda values: sum(values)) == 3
    assert wrapper.all_gather("step", lambda: 7) == [7]
    assert wrapper.broadcast("step", lambda: 9) == 9


@pytest.mark.parametrize(
    "operation",
    [
        lambda wrapper: wrapper.reduce_scatter(
            "step", lambda: 1 / 0, lambda values: values
        ),
        lambda wrapper: wrapper.all_reduce(
            "step", lambda: 1 / 0, lambda values: values
        ),
        lambda wrapper: wrapper.all_gather("step", lambda: 1 / 0),
        lambda wrapper: wrapper.broadcast("step", lambda: 1 / 0),
    ],
)
def test_a_failing_map_is_reported_per_rank(operation):
    with pytest.raises(CheckpointException) as info:
        operation(local_wrapper())

    failures = info.value.failures
    assert list(failures) == [0]
    assert isinstance(failures[0][0], ZeroDivisionError)


def test_a_failing_reduce_is_reported_per_rank():
    wrapper = local_wrapper()

    with pytest.raises(CheckpointException) as info:
        wrapper.reduce_scatter("step", lambda: 1, lambda values: 1 / 0)

    assert isinstance(info.value.failures[0][0], ZeroDivisionError)


# --- arithmetic and device names -------------------------------------------


def test_element_wise_arithmetic_truncates_to_the_shorter_sequence():
    assert _element_wise_add([1, 2], [3, 4]) == [4, 6]
    assert _element_wise_sub([5, 6], [1, 2]) == [4, 4]
    assert _element_wise_add([1], [2, 3]) == [3]


def test_device_names_include_the_index_when_available():
    assert _normalize_device_info("cpu", 0) == "cpu"
    assert _normalize_device_info("cuda", 1) == "cuda:1"
    assert _normalize_device_info("cuda", None) == "cuda:None"


# --- shard lookup ----------------------------------------------------------


def test_a_shard_is_found_by_its_offset():
    shard = find_tensor_shard(chunked_tensor(), MetadataIndex("w", offset=(0, 0)))

    assert tuple(shard.shape) == (4, 3)


def test_a_sharded_value_requires_an_offset():
    with pytest.raises(ValueError, match="without an offset"):
        find_tensor_shard(chunked_tensor(), MetadataIndex("w"))


def test_an_unknown_shard_offset_is_reported():
    with pytest.raises(ValueError, match="Could not find shard"):
        find_tensor_shard(chunked_tensor(), MetadataIndex("w", offset=(2, 0)))


def test_a_plain_tensor_is_only_indexable_at_the_origin():
    value = tp.ones(2, 3)

    assert find_tensor_shard(value, MetadataIndex("w", offset=(0, 0))) is value
    assert find_tensor_shard(value, MetadataIndex("w")) is value
    with pytest.raises(ValueError, match="is not sharded"):
        find_tensor_shard(value, MetadataIndex("w", offset=(1, 0)))


def test_a_state_dict_lookup_validates_the_key():
    assert find_state_dict_object({"a": 5}, MetadataIndex("a")) == 5

    with pytest.raises(ValueError, match="Could not find state-dict key"):
        find_state_dict_object({"a": 5}, MetadataIndex("b"))
    with pytest.raises(ValueError, match="is not sharded"):
        find_state_dict_object({"a": 5}, MetadataIndex("a", offset=(0,)))


# --- flattening nested sharded tensors -------------------------------------


def test_plain_values_pass_through_the_flattening():
    result = _flatten_sharded_tensors({"weight": 5, "names": ["a"]})

    assert result == {"weight": 5, "names": ["a"]}


def test_a_single_shard_value_is_kept_as_is():
    value = chunked_tensor()

    result = _flatten_sharded_tensors({"weight": value})

    assert result["weight"] is value


def test_a_value_without_local_shards_is_dropped():
    empty_metadata = ShardedTensorMetadata([], (0,), TensorProperties(tp.float32))
    empty = init_from_local_shards([], empty_metadata)

    result = _flatten_sharded_tensors({"weight": empty, "step": 1})

    assert result == {"step": 1}
