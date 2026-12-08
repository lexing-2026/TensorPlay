"""Checkpoint planning: metadata records, save/load plans and deduplication.

Planning is pure bookkeeping over a state dict, so it can be exercised in a
single process without any storage backend or process group.
"""

import importlib
import pickle

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint import planner_helpers
from tensorplay.distributed.checkpoint._dedup_save_plans import dedup_save_plans
from tensorplay.distributed.checkpoint._dedup_tensors import dedup_tensors
from tensorplay.distributed.checkpoint._traverse import get_element, set_element
from tensorplay.distributed.checkpoint._traverse import traverse_state_dict
from tensorplay.distributed.checkpoint.default_planner import (
    DefaultLoadPlanner,
    DefaultSavePlanner,
    create_default_global_load_plan,
    create_default_global_save_plan,
    create_default_local_load_plan,
    create_default_local_save_plan,
)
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
    WriteItemType,
)

default_planner = importlib.import_module(
    "tensorplay.distributed.checkpoint.default_planner"
)


def metadata_with_chunks(size, chunks):
    return Metadata({"a": TensorStorageMetadata(TensorProperties(), size, chunks)})


def test_metadata_index_stores_offsets_as_a_tuple():
    index = MetadataIndex("weight", [0, 1], index=3)

    assert index.fqn == "weight"
    assert index.offset == (0, 1)
    assert index.index == 3


def test_metadata_index_equality_ignores_the_hint():
    first = MetadataIndex("weight", (0,), index=0)
    second = MetadataIndex("weight", (0,), index=1)

    assert first == second
    assert hash(first) == hash(second)
    assert first != MetadataIndex("bias", (0,))


def test_chunk_metadata_is_a_value_type():
    assert ChunkStorageMetadata((0, 0), (2, 2)) == ChunkStorageMetadata(
        (0, 0), (2, 2)
    )
    assert ChunkStorageMetadata((0,), (2,)) != ChunkStorageMetadata((1,), (2,))


def test_metadata_defaults():
    metadata = Metadata({})

    assert metadata.state_dict_metadata == {}
    assert metadata.planner_data is None
    assert metadata.storage_data is None
    assert metadata.storage_meta is None
    assert metadata.version is None


def test_bytes_storage_metadata_is_an_empty_marker():
    assert BytesStorageMetadata() == BytesStorageMetadata()
    assert BytesStorageMetadata() != TensorStorageMetadata(
        TensorProperties(), (1,), []
    )


def test_tensor_properties_from_a_tensor():
    properties = TensorProperties.create_from_tensor(
        tp.ones(2, dtype=tp.float64, requires_grad=True)
    )

    assert properties.dtype == tp.float64
    assert properties.requires_grad is True
    assert properties.memory_format == tp.contiguous_format
    assert properties.layout == tp.strided
    assert properties.pin_memory is False


@pytest.mark.parametrize(
    "memory_format",
    [tp.contiguous_format, tp.channels_last, tp.preserve_format],
)
def test_tensor_properties_survive_pickling(memory_format):
    properties = TensorProperties(memory_format=memory_format)

    restored = pickle.loads(pickle.dumps(properties))

    assert restored == properties
    assert restored.memory_format == memory_format


def test_tensor_properties_reject_an_unknown_memory_format():
    properties = TensorProperties()
    properties.memory_format = "sideways"

    with pytest.raises(RuntimeError, match="invalid memory format"):
        pickle.dumps(properties)


def test_local_save_plan_classifies_values():
    plan = create_default_local_save_plan(
        {"weight": tp.ones(2), "blob": b"payload", "name": "text"}
    )

    types = {item.index.fqn: item.type for item in plan.items}

    assert types == {
        "weight": WriteItemType.TENSOR,
        "blob": WriteItemType.BYTE_IO,
        "name": WriteItemType.BYTE_IO,
    }


def test_local_save_plan_flattens_nested_keys():
    plan = create_default_local_save_plan(
        {"block": {"weight": tp.ones(2), "meta": {"epoch": 1}}}
    )

    assert [item.index.fqn for item in plan.items] == [
        "block.weight",
        "block.meta.epoch",
    ]


def test_tensor_chunk_spans_the_whole_value():
    plan = create_default_local_save_plan({"weight": tp.zeros(3, 4)})

    item = plan.items[0]
    chunk = item.tensor_data.chunk

    assert chunk.offsets == (0, 0)
    assert chunk.sizes == (3, 4)
    assert item.tensor_data.size == (3, 4)


def test_the_coordinator_flag_does_not_filter_the_local_plan():
    state = {"weight": tp.ones(2), "blob": b"payload"}

    coordinator = create_default_local_save_plan(state, is_coordinator=True)
    worker = create_default_local_save_plan(state, is_coordinator=False)

    assert coordinator == worker


def test_global_save_plan_numbers_the_chunks():
    plan = create_default_local_save_plan({"weight": tp.ones(4)})

    global_plans, _ = create_default_global_save_plan([plan])

    assert [item.index.index for item in global_plans[0].items] == [0]


def test_global_save_plan_collects_metadata():
    plan = create_default_local_save_plan(
        {"weight": tp.ones(2), "blob": b"payload"}
    )

    _, metadata = create_default_global_save_plan([plan])

    weight = metadata.state_dict_metadata["weight"]
    assert isinstance(weight, TensorStorageMetadata)
    assert weight.size == (2,)
    assert weight.chunks == [ChunkStorageMetadata((0,), (2,))]
    assert isinstance(metadata.state_dict_metadata["blob"], BytesStorageMetadata)


def test_global_save_plan_rejects_duplicate_tensor_keys():
    first = create_default_local_save_plan({"weight": tp.ones(2)})
    second = create_default_local_save_plan({"weight": tp.ones(2)})

    with pytest.raises(AssertionError):
        create_default_global_save_plan([first, second])


def test_a_planner_makes_replicated_keys_unambiguous():
    planners = [DefaultSavePlanner(), DefaultSavePlanner()]
    for planner in planners:
        planner.set_up_planner({"weight": tp.ones(2)})

    local_plans = [planner.create_local_plan() for planner in planners]
    global_plans, metadata = planners[0].create_global_plan(local_plans)

    written = [
        item for plan in global_plans for item in plan.items
    ]
    assert [item.index.fqn for item in written] == ["weight"]
    assert len(metadata.state_dict_metadata["weight"].chunks) == 1


def test_global_save_plan_rejects_a_key_with_two_storage_kinds():
    tensor = create_default_local_save_plan({"key": tp.ones(2)})
    blob = create_default_local_save_plan({"key": b"payload"})

    with pytest.raises(AssertionError):
        create_default_global_save_plan([SavePlan(blob.items + tensor.items)])


def test_write_item_storage_size_counts_elements_and_itemsize():
    item = create_default_local_save_plan(
        {"weight": tp.zeros(3, 4, dtype=tp.float32)}
    ).items[0]

    assert item.tensor_storage_size() == 12 * 4


def test_write_item_storage_size_is_absent_for_bytes():
    item = create_default_local_save_plan({"blob": b"payload"}).items[0]

    assert item.tensor_storage_size() is None


def test_save_plan_defaults_to_usable():
    plan = SavePlan([])

    assert plan.usable is True
    assert plan.storage_data is None
    assert plan.planner_data is None


def test_validation_accepts_complete_chunks():
    metadata = metadata_with_chunks((4,), [ChunkStorageMetadata((0,), (4,))])

    assert default_planner._validate_global_plan([], metadata) == []


def test_validation_reports_out_of_bounds_chunks():
    metadata = metadata_with_chunks((4,), [ChunkStorageMetadata((2,), (4,))])

    errors = default_planner._validate_global_plan([], metadata)

    assert len(errors) == 1
    assert "out of bounds" in errors[0]


def test_validation_reports_overlapping_chunks():
    metadata = metadata_with_chunks(
        (4,), [ChunkStorageMetadata((0,), (2,)), ChunkStorageMetadata((1,), (2,))]
    )

    errors = default_planner._validate_global_plan([], metadata)

    assert len(errors) == 1
    assert "overlapping" in errors[0]


def test_validation_allows_gaps_in_the_coverage():
    metadata = metadata_with_chunks(
        (4,), [ChunkStorageMetadata((0,), (2,)), ChunkStorageMetadata((3,), (1,))]
    )

    assert default_planner._validate_global_plan([], metadata) == []


def test_validation_ignores_bytes_and_scalars():
    metadata = Metadata(
        {
            "blob": BytesStorageMetadata(),
            "scalar": TensorStorageMetadata(TensorProperties(), (), []),
        }
    )

    assert default_planner._validate_global_plan([], metadata) == []


def test_narrow_returns_a_view_of_the_value():
    value = tp.arange(4, dtype=tp.float32).reshape(2, 2)

    window = default_planner._narrow(value, (0, 0), (1, 1))

    assert window.tolist() == [[0.0]]

    window += 1

    assert value.tolist() == [[1.0, 1.0], [2.0, 3.0]]


def test_local_load_plan_maps_destinations_to_storage():
    metadata = create_default_global_save_plan(
        [create_default_local_save_plan({"weight": tp.ones(4)})]
    )[1]

    plan = create_default_local_load_plan({"weight": tp.zeros(4)}, metadata)

    item = plan.items[0]
    assert item.type is LoadItemType.TENSOR
    assert item.dest_index.fqn == "weight"
    assert item.dest_offsets == (0,)
    assert item.storage_offsets == (0,)
    assert item.lengths == (4,)


def test_local_load_plan_rejects_missing_keys():
    metadata = create_default_global_save_plan(
        [create_default_local_save_plan({"weight": tp.ones(4)})]
    )[1]

    with pytest.raises(RuntimeError, match="missing key"):
        create_default_local_load_plan({"other": tp.zeros(4)}, metadata)


def test_local_load_plan_can_skip_missing_keys():
    metadata = create_default_global_save_plan(
        [create_default_local_save_plan({"weight": tp.ones(4)})]
    )[1]

    plan = create_default_local_load_plan(
        {"other": tp.zeros(4)}, metadata, strict=False
    )

    assert plan.items == []


def test_local_load_plan_ignores_bytes_entries():
    metadata = Metadata({"blob": BytesStorageMetadata()})

    plan = create_default_local_load_plan(
        {"weight": tp.zeros(4)}, metadata, strict=False
    )

    assert plan.items == []


def test_global_load_plan_passes_through():
    metadata = create_default_global_save_plan(
        [create_default_local_save_plan({"weight": tp.ones(4)})]
    )[1]
    plan = create_default_local_load_plan({"weight": tp.zeros(4)}, metadata)

    assert create_default_global_load_plan([plan]) == [plan]


def test_read_items_for_a_chunk_window():
    value = tp.zeros(4, 4)
    metadata = create_default_global_save_plan(
        [create_default_local_save_plan({"weight": value})]
    )[1]

    items = planner_helpers.create_read_items_for_chunk_list(
        "weight",
        metadata.state_dict_metadata["weight"],
        [ChunkStorageMetadata((1, 1), (2, 2))],
    )

    assert len(items) == 1
    assert items[0].storage_offsets == (1, 1)
    assert items[0].dest_offsets == (0, 0)
    assert items[0].lengths == (2, 2)


def test_chunk_from_a_tensor_records_the_full_range():
    chunk = planner_helpers._create_chunk_from_tensor(tp.zeros(2, 3))

    assert chunk.offsets == (0, 0)
    assert chunk.sizes == (2, 3)


def test_chunk_from_a_scalar_covers_no_dimensions():
    chunk = planner_helpers._create_chunk_from_tensor(tp.tensor(1.0))

    assert chunk.offsets == ()
    assert chunk.sizes == ()


def test_dedup_save_plans_gives_each_key_one_owner():
    first = create_default_local_save_plan({"a": tp.ones(2)})
    second = create_default_local_save_plan({"a": tp.ones(2), "b": tp.ones(3)})

    plans = dedup_save_plans([first, second])

    assert [item.index.fqn for item in plans[0].items] == ["a"]
    assert [item.index.fqn for item in plans[1].items] == ["b"]


def test_dedup_tensors_keeps_the_first_occurrence():
    first = create_default_local_save_plan({"a": tp.ones(2)})
    second = create_default_local_save_plan({"a": tp.ones(2), "b": tp.ones(3)})

    plans = dedup_tensors([first, second])

    assert [item.index.fqn for item in plans[0].items] == ["a"]
    assert [item.index.fqn for item in plans[1].items] == ["b"]


def test_default_save_planner_flattens_and_records_mappings():
    planner = DefaultSavePlanner()
    planner.set_up_planner({"block": {"weight": tp.ones(2)}})

    plan = planner.create_local_plan()

    assert [item.index.fqn for item in plan.items] == ["block.weight"]
    assert plan.planner_data == {"block.weight": ("block", "weight")}


def test_default_save_planner_can_keep_the_original_layout():
    planner = DefaultSavePlanner(flatten_state_dict=False)
    planner.set_up_planner({"block": {"weight": tp.ones(2)}})

    plan = planner.create_local_plan()

    assert [item.index.fqn for item in plan.items] == ["block.weight"]
    assert plan.planner_data is None


def test_default_save_planner_builds_global_metadata():
    planner = DefaultSavePlanner()
    planner.set_up_planner({"weight": tp.ones(2), "blob": b"payload"})

    _, metadata = planner.create_global_plan([planner.create_local_plan()])

    assert set(metadata.state_dict_metadata) == {"weight", "blob"}
    assert metadata.planner_data == {"weight": ("weight",), "blob": ("blob",)}


def test_default_load_planner_resolves_destination_tensors():
    metadata = create_default_global_save_plan(
        [create_default_local_save_plan({"weight": tp.ones(4)})]
    )[1]
    state = {"weight": tp.zeros(4)}
    planner = DefaultLoadPlanner()
    planner.set_up_planner(state, metadata)

    plan = planner.create_local_plan()

    assert [item.dest_index.fqn for item in plan.items] == ["weight"]
    resolved = planner.resolve_tensor(plan.items[0])
    assert resolved.shape == (4,)
    assert resolved.tolist() == [0.0, 0.0, 0.0, 0.0]


def test_default_load_planner_rejects_missing_keys():
    metadata = create_default_global_save_plan(
        [create_default_local_save_plan({"weight": tp.ones(4)})]
    )[1]
    planner = DefaultLoadPlanner()
    planner.set_up_planner({"other": tp.zeros(4)}, metadata)

    with pytest.raises(RuntimeError, match="missing key"):
        planner.create_local_plan()


def test_default_load_planner_has_no_byte_resolver():
    planner = DefaultLoadPlanner()

    with pytest.raises(NotImplementedError):
        planner.resolve_bytes(None)


def test_traverse_state_dict_reports_leaf_paths():
    state = {
        "weight": tp.ones(2),
        "block": {"bias": tp.ones(1)},
        "meta": {"epoch": 3},
        "layers": [tp.ones(1), {"gate": tp.ones(1)}],
    }
    seen = []

    traverse_state_dict(state, lambda path, value: seen.append(path))

    assert seen == [
        ("weight",),
        ("block", "bias"),
        ("meta", "epoch"),
        ("layers", 0),
        ("layers", 1, "gate"),
    ]


def test_traverse_state_dict_closes_over_the_root_keys():
    seen = []

    traverse_state_dict({"a": {"b": 1}}, lambda path, value: seen.append(path))

    assert seen == [("a", "b")]


def test_set_element_builds_nested_containers():
    root = {}

    set_element(root, ("block", "layer", "weight"), 5)

    assert root == {"block": {"layer": {"weight": 5}}}


def test_set_element_extends_lists_with_placeholders():
    root = {}

    set_element(root, ("layers", 2, "gate"), 7)

    assert root == {"layers": [None, None, {"gate": 7}]}


def test_get_element_reads_a_nested_path():
    root = {"block": {"layer": {"weight": 5}}}

    assert get_element(root, ("block", "layer", "weight")) == 5
