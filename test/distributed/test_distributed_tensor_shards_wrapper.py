"""A local view over the shards of a distributed tensor.

``LocalShardsWrapper`` groups several local shards with their global offsets so
that metadata, views and checkpoint write items can be produced without
materialising the full tensor.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint.metadata import MetadataIndex
from tensorplay.distributed.tensor._shards_wrapper import LocalShardsWrapper


def wrapped_two_dimensional():
    return LocalShardsWrapper(
        [tp.ones(2, 2), tp.zeros(2, 3)], [(0, 0), (0, 2)]
    )


def wrapped_one_dimensional():
    return LocalShardsWrapper([tp.ones(2), tp.ones(3)], [(0,), (2,)])


# --- construction and metadata ---------------------------------------------


def test_a_two_dimensional_group_reports_the_joined_shape():
    wrapper = wrapped_two_dimensional()

    assert wrapper.shape == (2, 5)
    assert wrapper.ndim == 2
    assert wrapper.dim() == 2
    assert wrapper.numel() == 10
    assert wrapper.dtype == tp.float32
    assert wrapper.layout == tp.strided
    assert wrapper.requires_grad is False
    assert wrapper.device == tp.device("cpu")
    assert wrapper.is_meta is False
    assert wrapper.is_pinned() is False
    assert wrapper.is_empty_shard() is False


def test_a_one_dimensional_group_joins_along_its_only_dimension():
    assert wrapped_one_dimensional().shape == (5,)


def test_the_local_shards_and_offsets_are_exposed():
    wrapper = wrapped_two_dimensional()

    assert [tuple(shard.shape) for shard in wrapper.local_shards()] == [
        (2, 2),
        (2, 3),
    ]
    assert wrapper.local_sizes() == [(2, 2), (2, 3)]
    assert wrapper.local_offsets() == [(0, 0), (0, 2)]
    assert [chunk.offsets for chunk in wrapper.local_chunks] == [(0, 0), (0, 2)]


def test_the_storage_metadata_matches_the_group():
    metadata = wrapped_two_dimensional().storage_metadata()

    assert metadata.size == (2, 5)
    assert [chunk.sizes for chunk in metadata.chunks] == [(2, 2), (2, 3)]
    assert metadata.properties.dtype == tp.float32


def test_mismatched_shard_and_offset_counts_are_rejected():
    with pytest.raises(ValueError, match="counts must match"):
        LocalShardsWrapper([tp.ones(2)], [])


def test_shards_on_different_devices_are_rejected():
    with pytest.raises(AssertionError):
        LocalShardsWrapper(
            [tp.ones(2), tp.ones(2, device="meta")], [(0,), (2,)]
        )


def test_an_empty_group_is_an_empty_meta_shard():
    wrapper = LocalShardsWrapper([], [])

    assert wrapper.shape == (0, 0)
    assert wrapper.numel() == 0
    assert wrapper.device == tp.device("meta")
    assert wrapper.is_meta is True
    assert wrapper.is_empty_shard() is True
    assert wrapper.local_shards() == []


def test_the_size_helper_accepts_an_optional_dimension():
    wrapper = wrapped_two_dimensional()

    assert wrapper.size() == (2, 5)
    assert wrapper.size(0) == 2
    assert wrapper.size(1) == 5
    with pytest.raises(IndexError):
        wrapper.size(2)


def test_the_repr_describes_the_shards():
    assert repr(wrapped_two_dimensional()).startswith("LocalShardsWrapper:")


# --- gradient and copy helpers ---------------------------------------------


def test_requires_grad_is_applied_to_every_shard():
    shard = tp.ones(2)
    wrapper = LocalShardsWrapper([shard], [(0,)])

    wrapper.requires_grad_(True)

    assert wrapper.requires_grad is True
    assert shard.requires_grad is True


def test_a_wrapper_can_be_viewed_when_it_has_one_shard():
    wrapper = LocalShardsWrapper([tp.ones(2)], [(0,)])

    viewed = wrapper.view(2, 1)

    assert viewed.shape == (2, 1)


def test_viewing_several_shards_requires_the_existing_shape():
    wrapper = wrapped_two_dimensional()

    assert wrapper.view(2, 5).shape == (2, 5)
    with pytest.raises(AssertionError):
        wrapper.view(10)


def test_a_wrapper_can_be_cloned_and_compared():
    wrapper = wrapped_two_dimensional()
    clone = wrapper.clone()

    assert clone is not wrapper
    assert clone.equal(wrapper)
    assert wrapper == clone
    assert wrapper.equal("other") is False


def test_cloning_rejects_an_explicit_memory_format():
    with pytest.raises(NotImplementedError, match="not supported"):
        wrapped_two_dimensional().clone(memory_format=tp.contiguous_format)


def test_new_empty_keeps_the_shard_shapes():
    assert wrapped_two_dimensional().new_empty().shape == (2, 5)


def test_conversion_changes_dtype_without_changing_the_layout():
    converted = wrapped_two_dimensional().to(tp.float64)

    assert converted.dtype == tp.float64
    assert converted.shape == (2, 5)


def test_detaching_clears_requires_grad():
    shard = tp.ones(2, requires_grad=True)
    wrapper = LocalShardsWrapper([shard], [(0,)])

    detached = wrapper.detach()

    assert detached is wrapper
    assert wrapper.requires_grad is False
    assert wrapper.local_shards()[0].requires_grad is False


# --- checkpoint write items ------------------------------------------------


def test_write_items_describe_every_local_shard():
    wrapper = wrapped_two_dimensional()

    items = wrapper.__create_write_items__("model.weight", wrapper)

    assert [item.index.fqn for item in items] == ["model.weight", "model.weight"]
    assert [item.index.offset for item in items] == [(0, 0), (0, 2)]
    assert [item.tensor_data.chunk.sizes for item in items] == [(2, 2), (2, 3)]
    assert [item.tensor_data.size for item in items] == [(2, 5), (2, 5)]
    # Each item describes the full tensor, so both report the whole byte size.
    assert [item.tensor_storage_size() for item in items] == [40, 40]


def test_the_chunk_list_matches_the_local_chunks():
    wrapper = wrapped_two_dimensional()

    assert wrapper.__create_chunk_list__() == wrapper.local_chunks


# --- shard lookup ----------------------------------------------------------


def test_a_shard_can_be_found_by_index_and_offset():
    wrapper = wrapped_two_dimensional()

    by_index = wrapper.__get_tensor_shard__(MetadataIndex("w", (0, 2), index=1))
    by_offset = wrapper.__get_tensor_shard__(MetadataIndex("w", offset=(0, 2)))

    assert by_index.tolist() == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert by_offset.tolist() == by_index.tolist()


def test_an_unknown_shard_is_reported():
    wrapper = wrapped_two_dimensional()

    with pytest.raises(ValueError, match="could not find shard"):
        wrapper.__get_tensor_shard__(MetadataIndex("w", offset=(9, 9)))


def test_an_empty_group_returns_an_empty_shard():
    wrapper = LocalShardsWrapper([], [])

    empty = wrapper.__get_tensor_shard__(MetadataIndex("w"))

    assert tuple(empty.shape) == (0,)


def test_the_byte_count_sums_the_local_shards():
    assert wrapped_two_dimensional()._get_tensor_size_bytes() == 40
    assert LocalShardsWrapper([], [])._get_tensor_size_bytes() == 0


def test_the_wrapper_uses_identity_hashing():
    wrapper = wrapped_two_dimensional()

    assert hash(wrapper) == id(wrapper)


# --- all-gather handler ----------------------------------------------------


def test_gathering_a_grouped_wrapper_flattens_and_restores_the_width(
    single_rank_group,
):
    wrapper = wrapped_two_dimensional()

    gathered = LocalShardsWrapper.handle_all_gather_into_tensor((wrapper,), {})

    # The shards are flattened and reshaped to the first local width.
    assert tuple(gathered.shape) == (5, 2)


def test_gathering_an_empty_group_returns_an_empty_tensor(single_rank_group):
    wrapper = LocalShardsWrapper([], [])

    gathered = LocalShardsWrapper.handle_all_gather_into_tensor((wrapper,), {})

    assert tuple(gathered.shape) == (0,)
