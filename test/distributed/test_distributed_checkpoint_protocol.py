"""Checkpointable tensor protocol helpers."""

import math

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint import protocol
from tensorplay.distributed.checkpoint.metadata import MetadataIndex


def _make(shape, global_offsets, local_offsets, local_sizes):
    if shape:
        tensor = tp.arange(math.prod(shape)).reshape(shape)
    else:
        tensor = tp.tensor(7.0)
    tensor.global_shape = shape
    tensor.global_offsets = global_offsets
    tensor.local_offsets = local_offsets
    tensor.local_sizes = local_sizes
    return tensor


def _fully_described(shape=(4,)):
    return _make(shape, (tuple(0 for _ in shape),), (tuple(0 for _ in shape),), (shape,))


# --- classification --------------------------------------------------------

def test_plain_tensors_are_not_checkpointable():
    assert protocol._is_checkpointable_tensor(tp.arange(2)) is False


def test_partially_described_tensors_are_not_checkpointable():
    tensor = tp.arange(2)
    tensor.global_shape = (2,)
    tensor.global_offsets = ((0,),)

    assert protocol._is_checkpointable_tensor(tensor) is False


def test_fully_described_tensors_are_checkpointable():
    assert protocol._is_checkpointable_tensor(_fully_described()) is True


def test_non_tensors_are_not_checkpointable():
    class Impostor:
        global_shape = (2,)
        global_offsets = ((0,),)
        local_offsets = ((0,),)
        local_sizes = ((2,),)

    assert protocol._is_checkpointable_tensor(Impostor()) is False


def test_empty_description_is_still_checkpointable():
    tensor = _make((2,), (), (), ())

    assert protocol._is_checkpointable_tensor(tensor) is True


# --- metadata copying ------------------------------------------------------

def test_copying_metadata_transfers_every_field():
    source = _make((4,), ((2,),), ((1,),), ((2,),))
    target = tp.zeros(2)

    protocol._copy_checkpointable_tensor_metadata(source, target)

    assert target.global_shape == (4,)
    assert target.global_offsets == ((2,),)
    assert target.local_offsets == ((1,),)
    assert target.local_sizes == ((2,),)


# --- chunk descriptions ----------------------------------------------------

def test_chunks_pair_global_offsets_with_local_sizes():
    tensor = _make((4,), ((0,), (2,)), ((0,), (1,)), ((2,), (1,)))

    chunks = protocol._get_checkpointable_tensor_chunks(tensor)

    assert [chunk.offsets for chunk in chunks] == [(0,), (2,)]
    assert [chunk.sizes for chunk in chunks] == [(2,), (1,)]


def test_chunks_validate_the_description_first():
    tensor = _make((4,), ((0,), (2,)), ((0,),), ((2,), (1,)))

    with pytest.raises(ValueError, match="inconsistent shard counts"):
        protocol._get_checkpointable_tensor_chunks(tensor)


# --- shard selection -------------------------------------------------------

def test_single_shard_needs_no_offset():
    tensor = _fully_described()

    shard = protocol._get_checkpointable_tensor_shard(tensor, MetadataIndex("a"))

    assert shard.tolist() == [0, 1, 2, 3]


def test_multiple_shards_require_an_offset():
    tensor = _make((4,), ((0,), (2,)), ((0,), (1,)), ((2,), (1,)))

    with pytest.raises(ValueError, match="multiple checkpointable shards"):
        protocol._get_checkpointable_tensor_shard(tensor, MetadataIndex("a"))


def test_index_hint_selects_the_matching_shard():
    tensor = _make((4,), ((0,), (2,)), ((0,), (1,)), ((2,), (1,)))

    shard = protocol._get_checkpointable_tensor_shard(
        tensor, MetadataIndex("a", (2,), 1)
    )

    assert shard.tolist() == [1]


def test_stale_index_hint_falls_back_to_the_offset():
    tensor = _make((4,), ((0,), (2,)), ((0,), (1,)), ((2,), (1,)))

    shard = protocol._get_checkpointable_tensor_shard(
        tensor, MetadataIndex("a", (2,), 0)
    )

    assert shard.tolist() == [1]


def test_offsets_select_a_shard_without_a_hint():
    tensor = _make((4,), ((0,), (2,)), ((0,), (1,)), ((2,), (1,)))

    shard = protocol._get_checkpointable_tensor_shard(tensor, MetadataIndex("a", (2,)))

    assert shard.tolist() == [1]


def test_unknown_offsets_are_reported():
    tensor = _make((4,), ((0,), (2,)), ((0,), (1,)), ((2,), (1,)))

    with pytest.raises(ValueError, match="Could not find checkpointable shard"):
        protocol._get_checkpointable_tensor_shard(tensor, MetadataIndex("a", (3,)))


def test_a_scalar_shard_is_returned_as_is():
    tensor = _make((), ((),), ((),), ((),))

    shard = protocol._get_checkpointable_tensor_shard(tensor, MetadataIndex("a"))

    assert shard is tensor


def test_local_offsets_slice_the_shard():
    tensor = _make((6,), ((2,),), ((1,),), ((2,),))

    shard = protocol._get_checkpointable_tensor_shard(tensor, MetadataIndex("a", (2,)))

    assert shard.tolist() == [1, 2]


def test_local_offsets_slice_every_dimension():
    tensor = _make((4, 4), ((0, 0),), ((1, 1),), ((2, 2),))

    shard = protocol._get_checkpointable_tensor_shard(
        tensor, MetadataIndex("a", (0, 0))
    )

    assert shard.tolist() == [[5, 6], [9, 10]]


# --- description validation ------------------------------------------------

def test_validation_rejects_inconsistent_shard_counts():
    tensor = _make((4,), ((0,), (2,)), ((0,),), ((2,), (1,)))

    with pytest.raises(ValueError, match="inconsistent shard counts"):
        protocol._validate_checkpointable_tensor_metadata(tensor)


def test_validation_rejects_ranks_that_do_not_match_the_global_shape():
    tensor = _make((4,), ((0, 0),), ((0,),), ((4,),))

    with pytest.raises(ValueError, match=r"global_offsets\[0\] has an invalid rank"):
        protocol._validate_checkpointable_tensor_metadata(tensor)


def test_validation_rejects_ranks_that_do_not_match_the_tensor_shape():
    tensor = _make((4,), ((0,),), ((0, 0),), ((4,),))

    with pytest.raises(ValueError, match=r"local_offsets\[0\] has an invalid rank"):
        protocol._validate_checkpointable_tensor_metadata(tensor)


def test_validation_rejects_size_ranks_that_do_not_match():
    tensor = _make((4,), ((0,),), ((0,),), ((4, 0),))

    with pytest.raises(ValueError, match=r"local_sizes\[0\] has an invalid rank"):
        protocol._validate_checkpointable_tensor_metadata(tensor)


def test_validation_rejects_negative_global_offsets():
    tensor = _make((4,), ((-1,),), ((0,),), ((2,),))

    with pytest.raises(ValueError, match="outside global_shape"):
        protocol._validate_checkpointable_tensor_metadata(tensor)


def test_validation_rejects_global_shards_past_the_end():
    tensor = _make((4,), ((3,),), ((0,),), ((2,),))

    with pytest.raises(ValueError, match="outside global_shape"):
        protocol._validate_checkpointable_tensor_metadata(tensor)


def test_validation_rejects_local_shards_past_the_end():
    tensor = _make((4,), ((0,),), ((3,),), ((2,),))

    with pytest.raises(ValueError, match="outside tensor shape"):
        protocol._validate_checkpointable_tensor_metadata(tensor)


def test_validation_rejects_negative_sizes():
    tensor = _make((4,), ((0,),), ((0,),), ((-1,),))

    with pytest.raises(ValueError, match="outside global_shape"):
        protocol._validate_checkpointable_tensor_metadata(tensor)
