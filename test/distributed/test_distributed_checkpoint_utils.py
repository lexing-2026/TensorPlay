"""Pure-Python helpers behind checkpoint planning and metadata.

Flattening, traversal, deduplication and the storage records are independent of
any process group, so these checks build plans by hand and inspect the results.
"""

import pickle

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint._dedup_save_plans import dedup_save_plans
from tensorplay.distributed.checkpoint._dedup_tensors import dedup_tensors
from tensorplay.distributed.checkpoint._nested_dict import (
    flatten_state_dict,
    unflatten_state_dict,
)
from tensorplay.distributed.checkpoint._traverse import (
    get_element,
    print_tensor,
    set_element,
    traverse_state_dict,
)
from tensorplay.distributed.checkpoint.metadata import (
    BytesStorageMetadata,
    ChunkStorageMetadata,
    Metadata,
    MetadataIndex,
    StorageMeta,
    TensorProperties,
    TensorStorageMetadata,
)
from tensorplay.distributed.checkpoint.planner import (
    BytesIOWriteData,
    LoadItemType,
    LoadPlan,
    ReadItem,
    SavePlan,
    TensorWriteData,
    WriteItem,
    WriteItemType,
)


def write_item(name, shape=(2, 2), dtype=tp.float32):
    properties = TensorProperties(dtype=dtype)
    return WriteItem(
        MetadataIndex(name),
        WriteItemType.TENSOR,
        None,
        TensorWriteData(
            ChunkStorageMetadata((0, 0), tuple(shape)), properties, tuple(shape)
        ),
    )


def plan_names(plans):
    return [[item.index.fqn for item in plan.items] for plan in plans]


# --- flattening ------------------------------------------------------------


def test_flattening_records_the_path_of_every_leaf():
    flat, mapping = flatten_state_dict(
        {"a": {"b": tp.ones(2), "c": [1, {"d": 2}], "e": (3, 4)}, "f": 5}
    )

    assert sorted(flat) == ["a.b", "a.c.0", "a.c.1.d", "a.e", "f"]
    assert mapping["a.c.1.d"] == ("a", "c", 1, "d")
    assert mapping["f"] == ("f",)


def test_flattening_keeps_tuples_as_leaves():
    flat, _ = flatten_state_dict({"pair": (1, 2)})

    assert flat == {"pair": (1, 2)}


def test_flattening_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="duplicated flattened key"):
        flatten_state_dict({"a.b": 1, "a": {"b": 2}})


def test_a_flattened_state_round_trips_with_its_mapping():
    state = {
        "model": {"weight": tp.ones(2), "layers": [tp.zeros(1), {"step": 3}]},
        "epoch": 4,
    }
    flat, mapping = flatten_state_dict(state)

    restored = unflatten_state_dict(flat, mapping)

    assert sorted(restored) == ["epoch", "model"]
    assert sorted(restored["model"]) == ["layers", "weight"]
    assert restored["model"]["layers"][1] == {"step": 3}
    assert flatten_state_dict(restored)[0].keys() == flat.keys()


def test_unflattening_without_a_mapping_uses_dotted_keys():
    restored = unflatten_state_dict({"a.b": 1, "a.c": 2})

    assert restored == {"a": {"b": 1, "c": 2}}


def test_integer_path_components_create_lists():
    restored = unflatten_state_dict({"a.0": 1, "a.2": 3}, {"a.0": ("a", 0), "a.2": ("a", 2)})

    assert restored == {"a": [1, None, 3]}


def test_an_empty_path_is_rejected():
    with pytest.raises(ValueError, match="object path cannot be empty"):
        unflatten_state_dict({"value": 1}, {"value": ()})


# --- traversal -------------------------------------------------------------


def test_traversal_visits_tensors_and_terminal_lists():
    visited = []
    state = {
        "a": tp.ones(2),
        "b": [1, 2],
        "c": {"d": tp.zeros(1)},
        "e": "text",
        "f": (tp.ones(1), 3),
    }

    traverse_state_dict(state, lambda path, value: visited.append(path))

    assert visited == [
        ("a",),
        ("b",),
        ("c", "d"),
        ("e",),
        ("f",),
    ]


def test_traversal_can_split_lists_of_containers():
    visited = []

    traverse_state_dict(
        {"a": [1, {"b": 2}]},
        lambda path, value: visited.append((path, value)),
        keep_traversing=lambda value: isinstance(value, dict),
    )

    assert visited == [(("a", 0), 1), (("a", 1, "b"), 2)]


def test_elements_can_be_written_and_read_by_path():
    root = {}
    set_element(root, ("a", "b", 0), 1)
    set_element(root, ("a", "b", 2), 3)

    assert root == {"a": {"b": [1, None, 3]}}
    assert get_element(root, ("a", "b", 0)) == 1
    assert get_element(root, ("a", "b", 2)) == 3
    assert get_element(root, ("a", "b", 5)) is None
    assert get_element(root, ("missing",), "fallback") == "fallback"


def test_a_list_can_be_the_root_of_a_path_write():
    root = []

    set_element(root, (0,), 5)

    assert root == [5]


def test_tensor_printing_reports_the_shape():
    lines = []

    print_tensor(("weight",), tp.ones(2, 3), print_fun=lines.append)

    assert lines == ["('weight',) Tensor size: (2, 3)"]


def test_printing_a_non_tensor_reports_its_type():
    lines = []

    print_tensor(("value",), "text", print_fun=lines.append)

    assert lines == ["('value',) Type: <class 'str'>"]


# --- metadata records ------------------------------------------------------


def test_a_metadata_index_normalizes_and_ignores_the_position():
    index = MetadataIndex("w", [0, 0], index=2)

    assert index.offset == (0, 0)
    assert index == MetadataIndex("w", (0, 0), index=9)
    assert hash(index) == hash(MetadataIndex("w", (0, 0), index=1))
    assert MetadataIndex("w").offset is None


def test_tensor_properties_capture_the_tensor_attributes():
    properties = TensorProperties.create_from_tensor(
        tp.ones(2, 3, dtype=tp.float64)
    )

    assert properties.dtype == tp.float64
    assert properties.requires_grad is False
    assert properties.memory_format == tp.contiguous_format


@pytest.mark.parametrize(
    ("memory_format", "encoding"),
    [
        (tp.contiguous_format, tp.contiguous_format),
        (tp.channels_last, tp.channels_last),
        (tp.preserve_format, tp.preserve_format),
    ],
)
def test_tensor_properties_round_trip_through_pickling(memory_format, encoding):
    properties = TensorProperties(memory_format=memory_format)

    restored = pickle.loads(pickle.dumps(properties))

    assert restored.memory_format == encoding
    assert restored.dtype == properties.dtype
    assert restored.layout == properties.layout


def test_an_invalid_memory_format_is_rejected():
    properties = TensorProperties(memory_format="invalid")

    with pytest.raises(RuntimeError, match="invalid memory format"):
        properties.__getstate__()


def test_a_bytes_and_a_tensor_entry_describe_storage():
    tensor_entry = TensorStorageMetadata(
        TensorProperties(dtype=tp.float32),
        (2, 3),
        [ChunkStorageMetadata((0, 0), (2, 3))],
    )

    assert tensor_entry.size == (2, 3)
    assert tensor_entry.chunks[0].sizes == (2, 3)
    assert isinstance(BytesStorageMetadata(), BytesStorageMetadata)


def test_metadata_records_default_to_empty_values():
    metadata = Metadata(state_dict_metadata={})

    assert metadata.planner_data is None
    assert metadata.storage_data is None
    assert metadata.storage_meta is None
    assert metadata.version is None
    assert StorageMeta().modules == []


# --- write items and plans -------------------------------------------------


def test_a_tensor_item_reports_its_storage_size():
    item = write_item("w", shape=(2, 3), dtype=tp.float64)

    assert item.tensor_storage_size() == 48


def test_a_byte_item_has_no_tensor_storage_size():
    item = WriteItem(
        MetadataIndex("payload"), WriteItemType.BYTE_IO, BytesIOWriteData(5)
    )

    assert item.tensor_storage_size() is None
    assert item.bytes_io_data.nbytes == 5


def test_write_items_are_immutable():
    item = write_item("w")

    with pytest.raises(Exception):
        item.type = WriteItemType.SHARD


def test_plans_default_to_usable_and_empty_storage():
    assert SavePlan([]).usable is True
    assert SavePlan([]).storage_data is None
    assert LoadPlan([]).items == []
    assert LoadPlan([], storage_data="x").storage_data == "x"


def test_read_items_keep_both_indexes_and_offsets():
    item = ReadItem(
        LoadItemType.TENSOR,
        MetadataIndex("w", (0, 0)),
        (0, 0),
        MetadataIndex("w", (0, 0)),
        (0, 0),
        (2, 3),
    )

    assert item.dest_index == item.storage_index
    assert item.lengths == (2, 3)


# --- deduplication ---------------------------------------------------------


def test_duplicate_save_items_are_placed_on_one_plan():
    plans = [
        SavePlan([write_item("a"), write_item("b")]),
        SavePlan([write_item("a")]),
        SavePlan([write_item("b")]),
    ]

    result = dedup_save_plans(plans)

    assert plan_names(result) == [["a"], [], ["b"]]


def test_deduplication_can_always_pick_the_lowest_rank():
    plans = [
        SavePlan([write_item("a"), write_item("b")]),
        SavePlan([write_item("a")]),
        SavePlan([write_item("b")]),
    ]

    result = dedup_save_plans(plans, save_to_lowest_rank=True)

    assert plan_names(result) == [["a", "b"], [], []]


def test_deduplicating_an_empty_plan_list_returns_empty():
    assert dedup_save_plans([]) == []


def test_tensor_deduplication_keeps_the_first_occurrence():
    plans = [
        SavePlan([write_item("a"), write_item("b")]),
        SavePlan([write_item("a")]),
        SavePlan([write_item("a")]),
    ]

    result = dedup_tensors(plans)

    assert plan_names(result) == [["a", "b"], [], []]
