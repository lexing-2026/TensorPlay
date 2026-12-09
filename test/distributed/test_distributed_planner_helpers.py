"""Default plan construction from plain, sharded and duck-typed values."""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint import planner_helpers as helpers
from tensorplay.distributed.checkpoint.metadata import (
    BytesStorageMetadata,
    ChunkStorageMetadata,
    Metadata,
    MetadataIndex,
    TensorProperties,
    TensorStorageMetadata,
)
from tensorplay.distributed.checkpoint.planner import (
    LoadItemType,
    SavePlan,
    TensorWriteData,
    WriteItem,
    WriteItemType,
)


def tensor_item(fqn, offset, size, index=None):
    return WriteItem(
        MetadataIndex(fqn, offset, index),
        WriteItemType.SHARD,
        tensor_data=TensorWriteData(
            ChunkStorageMetadata(offset, size), TensorProperties(dtype=tp.float32), size
        ),
    )


def full_tensor_item(fqn):
    return WriteItem(
        MetadataIndex(fqn, (0,)),
        WriteItemType.TENSOR,
        tensor_data=TensorWriteData(
            ChunkStorageMetadata((0,), (2,)), TensorProperties(dtype=tp.float32), (2,)
        ),
    )


# --- value classification --------------------------------------------------

class Shard:
    def __init__(self, offsets, sizes):
        self.metadata = SimpleNamespace(shard_offsets=offsets, shard_sizes=sizes)


class ShardedValue:
    def __init__(self, shards, size=(4, 4)):
        self._shards = shards
        self._size = size

    def local_shards(self):
        return self._shards

    def metadata(self):
        return SimpleNamespace(
            tensor_properties=TensorProperties(dtype=tp.float32), size=self._size
        )


class DtensorValue:
    def __create_write_items__(self, fqn, obj):
        return []

    def __init__(self, coordinate=(0,)):
        self.device_mesh = SimpleNamespace(get_coordinate=lambda: coordinate)
        self.placements = []


def test_a_value_with_the_dtensor_shape_is_detected():
    assert helpers._is_dtensor(DtensorValue()) is True


def test_a_plain_tensor_is_not_a_dtensor():
    assert helpers._is_dtensor(tp.zeros(2)) is False


def test_sharded_values_need_both_shards_and_metadata():
    assert helpers._is_sharded_tensor(ShardedValue([Shard((0, 0), (2, 2))])) is True

    class OnlyShards:
        def local_shards(self):
            return []

    assert helpers._is_sharded_tensor(OnlyShards()) is False


# --- plan comparison -------------------------------------------------------

def test_identical_plans_compare_equal():
    assert helpers._compare_save_plans(SavePlan([full_tensor_item("w")]), SavePlan([full_tensor_item("w")]))


def test_different_offsets_compare_unequal():
    first = SavePlan([tensor_item("w", (0, 0), (2, 2))])
    second = SavePlan([tensor_item("w", (1, 0), (2, 2))])

    assert helpers._compare_save_plans(first, second) is False


def test_a_usability_change_compares_unequal():
    plan = SavePlan([full_tensor_item("w")])

    assert helpers._compare_save_plans(plan, SavePlan(plan.items, usable=False)) is False


def test_different_item_counts_compare_unequal():
    one = SavePlan([full_tensor_item("w")])
    two = SavePlan([full_tensor_item("w"), full_tensor_item("v")])

    assert helpers._compare_save_plans(one, two) is False


def test_a_missing_tensor_payload_compares_unequal():
    with_data = SavePlan([full_tensor_item("w")])
    without_data = SavePlan([WriteItem(MetadataIndex("w", (0,)), WriteItemType.TENSOR)])

    assert helpers._compare_save_plans(with_data, without_data) is False


def test_one_usable_plan_is_enough():
    assert helpers._contains_usable_plan([SavePlan([]), SavePlan([], usable=True)]) is True


def test_no_usable_plan_is_reported():
    assert helpers._contains_usable_plan([]) is False
    assert helpers._contains_usable_plan([SavePlan([], usable=False)]) is False


def test_a_usable_delta_replaces_the_cached_plan():
    cached = [SavePlan(["old"], usable=True), SavePlan(["keep"], usable=True)]
    delta = [SavePlan(["new"], usable=True), SavePlan([], usable=False)]

    merged = helpers._merge_delta_local_plans(cached, delta)

    assert [plan.items for plan in merged] == [["new"], ["keep"]]


# --- chunks and write items ------------------------------------------------

def test_a_tensor_chunk_starts_at_the_origin():
    chunk = helpers._create_chunk_from_tensor(tp.arange(6).reshape(2, 3))

    assert chunk == ChunkStorageMetadata((0, 0), (2, 3))


def test_a_shard_chunk_copies_its_offsets():
    chunk = helpers._chunk_for_shard(Shard((2, 1), (3, 4)).metadata)

    assert chunk == ChunkStorageMetadata((2, 1), (3, 4))


def test_a_sharded_write_item_records_the_global_size():
    value = ShardedValue([], size=(8, 6))
    shard = Shard((2, 1), (3, 4)).metadata

    item = helpers._create_write_item_for_shard("w", value, shard)

    assert item.index == MetadataIndex("w", (2, 1))
    assert item.type is WriteItemType.SHARD
    assert item.tensor_data.size == (8, 6)
    assert item.tensor_data.chunk == ChunkStorageMetadata((2, 1), (3, 4))


def test_a_tensor_write_item_uses_the_full_shape():
    item = helpers._create_write_item_for_tensor("w", tp.zeros((2, 3)))

    assert item.type is WriteItemType.TENSOR
    assert item.index == MetadataIndex("w", (0, 0))
    assert item.tensor_data.size == (2, 3)


def test_a_byte_item_has_no_offsets():
    item = helpers._create_write_item_for_bytesio("b", b"bytes")

    assert item.type is WriteItemType.BYTE_IO
    assert item.index == MetadataIndex("b")
    assert item.tensor_data is None


def test_a_custom_create_method_takes_priority():
    marker = WriteItem(MetadataIndex("c"), WriteItemType.BYTE_IO)

    class Custom:
        def __create_write_items__(self, fqn, obj):
            return [marker]

    assert helpers._create_write_items("c", Custom()) == [marker]


def test_each_local_shard_becomes_a_write_item():
    value = ShardedValue([Shard((0, 0), (2, 2)), Shard((2, 0), (2, 2))])

    items = helpers._create_write_items("w", value)

    assert [item.index.offset for item in items] == [(0, 0), (2, 0)]
    assert all(item.type is WriteItemType.SHARD for item in items)


def test_a_plain_value_becomes_a_byte_item():
    items = helpers._create_write_items("b", {"not": "a tensor"})

    assert len(items) == 1
    assert items[0].type is WriteItemType.BYTE_IO


def test_chunk_lists_come_from_the_custom_method():
    class Custom:
        def __create_chunk_list__(self):
            return [ChunkStorageMetadata((0,), (2,))]

    assert helpers._create_chunk_list(Custom()) == [ChunkStorageMetadata((0,), (2,))]


def test_chunk_lists_come_from_local_shards():
    value = ShardedValue([Shard((1, 2), (3, 4))])

    assert helpers._create_chunk_list(value) == [ChunkStorageMetadata((1, 2), (3, 4))]


def test_an_unsupported_value_has_no_chunk_list():
    with pytest.raises(ValueError, match="unsupported tensor value"):
        helpers._create_chunk_list("text")


def test_a_checkpointable_tensor_reports_every_shard():
    tensor = tp.zeros(4)
    tensor.global_shape = (8,)
    tensor.global_offsets = ((0,), (4,))
    tensor.local_offsets = ((0,), (0,))
    tensor.local_sizes = ((4,), (4,))

    items = helpers._create_write_items("w", tensor)

    assert [item.index.offset for item in items] == [(0,), (4,)]
    assert all(item.type is WriteItemType.SHARD for item in items)


def test_a_checkpointable_entry_must_be_a_tensor():
    class Checkpointable:
        global_shape = (2,)
        global_offsets = ((0,),)
        local_offsets = ((0,),)
        local_sizes = ((2,),)

    with pytest.raises(TypeError, match="must also be a tensor"):
        helpers._get_checkpointable_tensor_write_items("w", Checkpointable())


# --- state-dictionary plans ------------------------------------------------

def test_nested_state_dicts_produce_dotted_names():
    items = helpers._create_write_items_from_state_dict(
        {"a": tp.zeros(2), "b": [tp.zeros(3)], "c": {"d": tp.ones(4)}}
    )

    assert [item.index.fqn for item in items] == ["a", "b.0", "c.d"]


def test_the_local_save_plan_is_usable():
    plan = helpers.create_default_local_save_plan({"w": tp.zeros(2)})

    assert plan.usable is True
    assert len(plan.items) == 1


def test_the_metadata_only_plan_has_the_same_items():
    state = {"w": tp.zeros(2), "b": b"data"}

    assert helpers._create_default_metadata_only_plan(state) == helpers.create_default_local_save_plan(state)


def test_global_plans_number_the_shards():
    first = SavePlan([tensor_item("w", (0, 0), (2, 2))])
    second = SavePlan([tensor_item("w", (2, 0), (2, 2))])

    plans, metadata = helpers.create_default_global_save_plan([first, second])

    assert [plans[0].items[0].index.index, plans[1].items[0].index.index] == [0, 1]
    assert len(metadata.state_dict_metadata["w"].chunks) == 2


def test_global_plans_can_keep_their_indices():
    plan = SavePlan([tensor_item("w", (0, 0), (2, 2), index=7)])

    plans, _ = helpers.create_default_global_save_plan([plan], rewrite_index_hints=False)

    assert plans[0].items[0].index.index == 7


def test_byte_values_become_byte_metadata():
    plan = SavePlan([WriteItem(MetadataIndex("b"), WriteItemType.BYTE_IO)])

    _, metadata = helpers.create_default_global_save_plan([plan])

    assert isinstance(metadata.state_dict_metadata["b"], BytesStorageMetadata)


def test_two_full_tensors_with_one_name_conflict():
    plan = SavePlan([full_tensor_item("w")])

    with pytest.raises(AssertionError, match="not in metadata"):
        helpers.create_default_global_save_plan([plan, plan])


def test_metadata_is_built_from_the_state_dict():
    metadata = helpers._create_default_local_metadata({"w": tp.zeros((2, 3))})

    assert metadata.state_dict_metadata["w"].size == (2, 3)


# --- read items ------------------------------------------------------------

def test_the_byte_read_item_covers_the_whole_value():
    item = helpers._create_read_item_for_bytesio("b")

    assert item.type is LoadItemType.BYTE_IO
    assert item.dest_offsets == (0,)
    assert item.lengths == (0,)


def test_a_byte_region_carries_both_offsets():
    item = helpers._create_read_item_for_byteio(
        MetadataIndex("b", (1,)), 2, MetadataIndex("b", (3,)), 4, 5
    )

    assert item.dest_offsets == (2,)
    assert item.storage_offsets == (4,)
    assert item.lengths == (5,)


def test_a_tensor_region_is_normalised_to_tuples():
    item = helpers._create_read_item_for_tensor(
        MetadataIndex("w", (0, 0)), [0, 1], MetadataIndex("w", (1, 2)), [3, 4], [1, 1]
    )

    assert item.dest_offsets == (0, 1)
    assert item.storage_offsets == (3, 4)
    assert item.lengths == (1, 1)


def saved_metadata(size, chunks):
    return TensorStorageMetadata(TensorProperties(dtype=tp.float32), size, chunks)


def test_a_fully_covered_chunk_reads_the_whole_saved_region():
    metadata = saved_metadata((4, 4), [ChunkStorageMetadata((0, 0), (4, 4))])

    items = helpers.create_read_items_for_chunk_list(
        "w", metadata, [ChunkStorageMetadata((2, 1), (2, 2))]
    )

    assert len(items) == 1
    assert items[0].dest_index.offset == (2, 1)
    assert items[0].storage_offsets == (2, 1)
    assert items[0].lengths == (2, 2)


def test_a_chunk_split_across_saved_chunks_yields_two_reads():
    metadata = saved_metadata(
        (4, 4),
        [ChunkStorageMetadata((0, 0), (2, 4)), ChunkStorageMetadata((2, 0), (2, 4))],
    )

    items = helpers.create_read_items_for_chunk_list(
        "w", metadata, [ChunkStorageMetadata((1, 0), (2, 4))]
    )

    assert [(item.storage_index.offset, item.lengths) for item in items] == [
        ((0, 0), (1, 4)),
        ((2, 0), (1, 4)),
    ]


def test_no_local_chunks_produce_no_reads():
    metadata = saved_metadata((4, 4), [ChunkStorageMetadata((0, 0), (4, 4))])

    assert helpers.create_read_items_for_chunk_list("w", metadata, []) == []


def test_a_scalar_chunk_still_produces_one_read():
    metadata = saved_metadata((), [ChunkStorageMetadata((), ())])

    items = helpers.create_read_items_for_chunk_list(
        "w", metadata, [ChunkStorageMetadata((), ())]
    )

    assert len(items) == 1
    assert items[0].dest_offsets == ()


def test_byte_metadata_reads_through_the_byte_item():
    items = helpers._create_read_items("b", BytesStorageMetadata(), {"anything": 1})

    assert [item.type for item in items] == [LoadItemType.BYTE_IO]


def test_an_incompatible_value_is_reported_with_its_name():
    with pytest.raises(ValueError, match="invalid checkpoint metadata for w"):
        helpers._create_read_items("w", saved_metadata((2,), []), object())


# --- load plans ------------------------------------------------------------

def sample_metadata():
    return Metadata(
        {
            "w": saved_metadata((4, 4), [ChunkStorageMetadata((0, 0), (4, 4))]),
            "b": BytesStorageMetadata(),
        }
    )


def test_a_local_load_plan_contains_every_entry():
    plan = helpers.create_default_local_load_plan(
        {"w": tp.ones((4, 4)), "b": b"bytes"}, sample_metadata()
    )

    assert [item.dest_index.fqn for item in plan.items] == ["w", "b"]


def test_a_missing_key_is_an_error_in_strict_mode():
    with pytest.raises(RuntimeError, match="missing key in checkpoint state dictionary"):
        helpers.create_default_local_load_plan({"other": tp.ones(2)}, sample_metadata())


def test_a_missing_key_is_skipped_when_not_strict():
    plan = helpers.create_default_local_load_plan(
        {"other": tp.ones(2)}, sample_metadata(), strict=False
    )

    assert plan.items == []


def test_a_shape_mismatch_is_an_error():
    with pytest.raises(ValueError, match="size mismatch for w"):
        helpers.create_default_local_load_plan({"w": tp.ones((2, 2))}, sample_metadata())


def test_a_dtensor_without_a_coordinate_is_skipped():
    plan = helpers.create_default_local_load_plan({"w": DtensorValue(coordinate=None)}, sample_metadata())

    assert plan.items == []


def test_the_global_load_plan_is_returned_unchanged():
    plans = [object(), object()]

    assert helpers.create_default_global_load_plan(plans) is plans


# --- state dictionary traversal -------------------------------------------

def test_traversal_dispatches_each_value_kind():
    seen = []
    state = {
        "t": tp.zeros(2),
        "l": [tp.zeros(3)],
        "n": 5,
    }

    result = helpers._iterate_state_dict(
        state,
        lambda value: seen.append("dtensor"),
        lambda value: seen.append("sharded"),
        lambda value: seen.append(("tensor", tuple(value.shape))),
    )

    assert seen == [("tensor", (2,)), ("tensor", (3,))]
    assert isinstance(result["l"], list)
    assert result["n"] == 5


def test_traversal_preserves_tuples():
    result = helpers._iterate_state_dict(
        (tp.zeros(1),),
        lambda value: value,
        lambda value: value,
        lambda value: "seen",
    )

    assert result == ("seen",)


def test_a_dtensor_is_dispatched_before_a_tensor():
    value = DtensorValue()
    seen = []

    helpers._iterate_state_dict(
        value,
        lambda item: seen.append("dtensor"),
        lambda item: seen.append("sharded"),
        lambda item: seen.append("tensor"),
    )

    assert seen == ["dtensor"]


def test_non_meta_values_are_left_alone():
    tensor = tp.ones(2)

    result = helpers._init_state_dict({"a": tensor, "n": 1})

    assert result["a"] is tensor
    assert result["n"] == 1


def test_meta_tensors_are_materialised_in_place_of_the_placeholder():
    placeholder = tp.empty(2, device="meta")

    result = helpers._init_state_dict({"a": placeholder})

    assert result["a"] is not placeholder
    assert tuple(result["a"].shape) == (2,)


def test_a_meta_dtensor_is_rebuilt_from_its_local_value():
    class MetaDtensor:
        is_meta = True
        shape = (4,)
        device_mesh = "mesh"
        placements = ["placement"]

        def __create_write_items__(self, fqn, obj):
            return []

        def __init__(self, local, mesh, placements, shape=None, stride=None):
            self.local = local
            self.mesh = mesh
            self.placements = placements
            self.shape = shape
            self.stride_value = stride

        def to_local(self):
            return tp.zeros(2)

        def stride(self):
            return (1,)

    rebuilt = helpers._init_state_dict({"a": MetaDtensor.__new__(MetaDtensor)})["a"]

    assert tuple(rebuilt.local.shape) == (2,)
    assert rebuilt.mesh == "mesh"
    assert rebuilt.placements == ["placement"]
    assert rebuilt.shape == (4,)
    assert rebuilt.stride_value == (1,)
