"""Default save and load planners for distributed checkpoints."""

import io
import pickle
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint import default_planner as planner_module
from tensorplay.distributed.checkpoint.default_planner import (
    DefaultLoadPlanner,
    DefaultSavePlanner,
    _EmptyStateDictLoadPlanner,
    _check_box_bounds,
    _check_box_overlap,
    _create_default_local_metadata,
    _narrow,
    _validate_global_plan,
    create_default_global_save_plan,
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
    LoadPlan,
    ReadItem,
    SavePlan,
    SavePlanner,
    WriteItem,
    WriteItemType,
)


@pytest.fixture(autouse=True)
def clear_plan_caches():
    caches = [
        SavePlanner._cached_save_plan,
        SavePlanner._cached_final_save_plan,
        SavePlanner._cached_all_plans,
        SavePlanner._cached_global_plan,
        SavePlanner._cached_metadata,
    ]
    for cache in caches:
        cache.clear()
    yield
    for cache in caches:
        cache.clear()


# --- slicing helpers -------------------------------------------------------

def test_narrowing_keeps_requested_windows():
    value = tp.arange(12).reshape(3, 4)

    windowed = _narrow(value, (1, 1), (2, 2))

    assert windowed.tolist() == [[5, 6], [9, 10]]


def test_zero_lengths_leave_the_dimension_untouched():
    value = tp.arange(12).reshape(3, 4)

    windowed = _narrow(value, (0, 0), (0, 4))

    assert windowed.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]


# --- geometry checks -------------------------------------------------------

def _box(offsets, sizes):
    return SimpleNamespace(offsets=offsets, sizes=sizes)


def test_overlap_is_detected_for_intersecting_boxes():
    assert _check_box_overlap(_box((0, 0), (2, 2)), _box((1, 1), (2, 2))) is True


def test_edge_adjacent_boxes_do_not_overlap():
    assert _check_box_overlap(_box((0, 0), (2, 2)), _box((2, 0), (2, 2))) is False


def test_disjoint_boxes_do_not_overlap():
    assert _check_box_overlap(_box((0, 0), (2, 2)), _box((5, 5), (1, 1))) is False


def test_bounds_accept_boxes_inside_the_tensor():
    assert _check_box_bounds((4, 4), _box((0, 0), (2, 2))) is True
    assert _check_box_bounds((4, 4), _box((1, 1), (2, 2))) is True


def test_bounds_reject_negative_offsets_or_sizes():
    assert _check_box_bounds((4, 4), _box((-1, 0), (1, 1))) is False
    assert _check_box_bounds((4, 4), _box((0, 0), (-1, 1))) is False


def test_bounds_reject_boxes_past_the_edge():
    assert _check_box_bounds((4, 4), _box((3, 3), (2, 2))) is False


# --- global plan validation ------------------------------------------------

def _tensor_metadata(size, chunks):
    return TensorStorageMetadata(TensorProperties(dtype=tp.float32), size, chunks)


def test_validation_accepts_a_complete_single_plan():
    metadata = Metadata({"a": _tensor_metadata((4,), [ChunkStorageMetadata((0,), (4,))])})

    assert _validate_global_plan([SavePlan([])], metadata) == []


def test_validation_accepts_complete_coverage_across_plans():
    metadata = Metadata({"a": _tensor_metadata((4,), [ChunkStorageMetadata((0,), (4,))])})

    assert _validate_global_plan([SavePlan([]), SavePlan([])], metadata) == []


def test_validation_reports_incomplete_coverage():
    metadata = Metadata({"a": _tensor_metadata((4,), [ChunkStorageMetadata((0,), (3,))])})

    errors = _validate_global_plan([SavePlan([]), SavePlan([])], metadata)

    assert len(errors) == 1
    assert "invalid fill tensor-volume" in errors[0]


def test_validation_reports_out_of_bounds_chunks():
    metadata = Metadata({"a": _tensor_metadata((4,), [ChunkStorageMetadata((2,), (4,))])})

    errors = _validate_global_plan([SavePlan([]), SavePlan([])], metadata)

    assert any("out of bounds chunk" in error for error in errors)


def test_validation_reports_overlapping_chunks():
    metadata = Metadata(
        {
            "a": _tensor_metadata(
                (4,),
                [ChunkStorageMetadata((0,), (2,)), ChunkStorageMetadata((1,), (2,))],
            )
        }
    )

    errors = _validate_global_plan([SavePlan([])], metadata)

    assert any("overlapping chunks" in error for error in errors)


def test_validation_ignores_byte_values():
    metadata = Metadata({"a": BytesStorageMetadata()})

    assert _validate_global_plan([SavePlan([]), SavePlan([])], metadata) == []


def test_validation_skips_scalar_values():
    metadata = Metadata({"a": _tensor_metadata((), [ChunkStorageMetadata((), ())])})

    assert _validate_global_plan([SavePlan([]), SavePlan([])], metadata) == []


def test_validation_accumulates_every_error():
    metadata = Metadata(
        {
            f"k{index}": _tensor_metadata(
                (4,), [ChunkStorageMetadata((2,), (4,))]
            )
            for index in range(3)
        }
    )

    errors = _validate_global_plan([SavePlan([]), SavePlan([])], metadata)

    assert len(errors) == 3


def test_validation_failure_truncates_the_summary(monkeypatch):
    planner = DefaultSavePlanner()
    planner.set_up_planner({"a": tp.ones(2)})
    plan = planner.create_local_plan()
    long_error = "x" * 600
    monkeypatch.setattr(
        planner_module, "_validate_global_plan", lambda global_plan, metadata: [long_error]
    )

    with pytest.raises(ValueError) as info:
        planner.create_global_plan([plan])

    message = str(info.value)
    assert message.endswith("... (truncated)")
    assert len(message) < 560


def test_default_save_planner_reports_validation_errors(monkeypatch):
    planner = DefaultSavePlanner()
    planner.set_up_planner({"a": tp.ones(2)})
    plan = planner.create_local_plan()

    monkeypatch.setattr(
        planner_module, "_validate_global_plan", lambda global_plan, metadata: ["broken"]
    )

    with pytest.raises(ValueError, match="Failed to validate global plan: broken"):
        planner.create_global_plan([plan])


# --- save planner behavior -------------------------------------------------

class Local:
    def to_local(self):
        return "local-value"


def test_save_planner_transform_serializes_byte_items():
    planner = DefaultSavePlanner()
    item = WriteItem(MetadataIndex("blob"), WriteItemType.BYTE_IO)

    stream = planner.transform_object(item, {"weight": 1})

    assert isinstance(stream, io.BytesIO)
    stream.seek(0)
    assert pickle.load(stream) == {"weight": 1}


def test_save_planner_transform_extracts_local_tensors():
    planner = DefaultSavePlanner()

    result = planner.transform_object(
        WriteItem(MetadataIndex("a"), WriteItemType.SHARD), Local()
    )

    assert result == "local-value"


def test_save_planner_transform_leaves_plain_values_untouched():
    planner = DefaultSavePlanner()
    marker = object()

    result = planner.transform_object(
        WriteItem(MetadataIndex("a"), WriteItemType.TENSOR), marker
    )

    assert result is marker


def test_save_planner_resolves_data_through_the_state_dict():
    planner = DefaultSavePlanner()
    planner.state_dict = {"a": tp.arange(3)}

    result = planner.resolve_data(
        WriteItem(MetadataIndex("a"), WriteItemType.TENSOR)
    )

    assert result.tolist() == [0, 1, 2]


def test_save_planner_lookup_object_uses_flattened_keys():
    planner = DefaultSavePlanner()
    planner.set_up_planner({"block": {"weight": tp.arange(2)}})

    found = planner.lookup_object(MetadataIndex("block.weight"))

    assert found.tolist() == [0, 1]


def test_save_planner_dedups_through_the_configured_flag(monkeypatch):
    recorded = []
    planner = DefaultSavePlanner(dedup_save_to_lowest_rank=True)
    monkeypatch.setattr(
        planner_module,
        "dedup_save_plans",
        lambda plans, lowest_rank: recorded.append((plans, lowest_rank)) or plans,
    )

    planner._dedup_save_plans(["plan"])

    assert recorded == [(["plan"], True)]


# --- save plan caching -----------------------------------------------------

def test_caching_returns_the_cached_final_plan_for_repeated_inputs():
    first = DefaultSavePlanner(enable_plan_caching=True)
    first.set_up_planner({"a": tp.ones(2)})
    first_plan = first.create_local_plan()
    first_global, first_metadata = first.create_global_plan([first_plan])
    final_plan = first.finish_plan(first_global[0])

    second = DefaultSavePlanner(enable_plan_caching=True)
    second.set_up_planner({"a": tp.ones(2)})
    second_plan = second.create_local_plan()
    second_global, second_metadata = second.create_global_plan([second_plan])
    second_final = second.finish_plan(second_global[0])

    assert second_plan.usable is False
    assert second_plan.items == []
    assert second_global[0].usable is False
    assert second_metadata is first_metadata
    assert second_final is final_plan


def test_caching_rebuilds_the_plan_when_values_change():
    first = DefaultSavePlanner(enable_plan_caching=True)
    first.set_up_planner({"a": tp.ones(2)})
    first.create_global_plan([first.create_local_plan()])

    second = DefaultSavePlanner(enable_plan_caching=True)
    second.set_up_planner({"a": tp.ones(4)})
    second_plan = second.create_local_plan()
    second_global, second_metadata = second.create_global_plan([second_plan])

    assert second_plan.usable is True
    assert second_global[0].usable is True
    assert second_metadata.state_dict_metadata["a"].size == (4,)


def test_caching_adds_new_keys_to_the_cached_plan():
    first = DefaultSavePlanner(enable_plan_caching=True)
    first.set_up_planner({"a": tp.ones(2)})
    first.create_global_plan([first.create_local_plan()])

    second = DefaultSavePlanner(enable_plan_caching=True)
    second.set_up_planner({"a": tp.ones(2), "b": tp.ones(2)})
    second_plan = second.create_local_plan()
    second_global, metadata = second.create_global_plan([second_plan])

    assert second_plan.usable is True
    assert second_global[0].usable is True
    assert set(metadata.state_dict_metadata) == {"a", "b"}


def test_caching_starts_reusing_plans_after_a_save_finishes():
    first = DefaultSavePlanner(enable_plan_caching=True)
    first.set_up_planner({"a": tp.ones(2)})
    first.create_local_plan()
    first.create_global_plan([])
    first.finish_plan(SavePlan([]))

    second = DefaultSavePlanner(enable_plan_caching=True)
    second.set_up_planner({"a": tp.ones(2)})
    second_plan = second.create_local_plan()

    assert second_plan.usable is False
    assert second_plan.items == []


# --- load planner behavior -------------------------------------------------

def _metadata_for(state_dict):
    planner = DefaultSavePlanner()
    planner.set_up_planner(state_dict)
    return planner.create_global_plan([planner.create_local_plan()])[1]


def test_load_planner_requires_metadata_before_planning():
    planner = DefaultLoadPlanner()
    planner.set_up_planner({"a": tp.zeros(2)}, None)

    with pytest.raises(ValueError, match="metadata is required"):
        planner.create_local_plan()


def test_load_planner_resolves_tensor_windows():
    metadata = _metadata_for({"a": tp.ones(4)})
    planner = DefaultLoadPlanner()
    planner.set_up_planner({"a": tp.zeros(4)}, metadata)
    item = planner.create_local_plan().items[0]

    resolved = planner.resolve_tensor(item)

    assert resolved.tolist() == [0.0, 0.0, 0.0, 0.0]


def test_load_planner_loads_pickled_byte_values():
    planner = DefaultLoadPlanner()
    planner.set_up_planner({}, None)
    item = ReadItem(
        LoadItemType.BYTE_IO,
        MetadataIndex("blob"),
        (),
        MetadataIndex("blob"),
        (),
        (),
    )

    planner.load_bytes(item, io.BytesIO(pickle.dumps({"value": 3})))

    assert planner.state_dict == {"blob": {"value": 3}}


def test_load_planner_writes_flattened_bytes_back_to_the_original_layout():
    state_dict = {"block": {"value": 1}}
    planner = DefaultLoadPlanner()
    planner.set_up_planner(state_dict, None)
    item = ReadItem(
        LoadItemType.BYTE_IO,
        MetadataIndex("block.value"),
        (),
        MetadataIndex("block.value"),
        (),
        (),
    )

    planner.load_bytes(item, io.BytesIO(pickle.dumps(9)))

    assert state_dict == {"block": {"value": 9}}


def test_load_planner_keeps_flat_keys_when_flattening_is_disabled():
    state_dict = {"block.value": 1}
    planner = DefaultLoadPlanner(
        flatten_state_dict=False, flatten_sharded_tensors=False
    )
    planner.set_up_planner(state_dict, None)
    item = ReadItem(
        LoadItemType.BYTE_IO,
        MetadataIndex("block.value"),
        (),
        MetadataIndex("block.value"),
        (),
        (),
    )

    planner.load_bytes(item, io.BytesIO(pickle.dumps(9)))

    assert state_dict == {"block.value": 9}


def test_load_planner_rejects_non_tensor_values():
    metadata = _metadata_for({"a": tp.ones(2)})
    planner = DefaultLoadPlanner()
    planner.set_up_planner({"a": 5}, metadata)

    with pytest.raises(TypeError, match="is not a tensor"):
        planner.lookup_tensor(MetadataIndex("a"))


def test_load_planner_accepts_local_tensor_wrappers():
    metadata = _metadata_for({"a": tp.ones(2)})

    class Wrapped:
        def to_local(self):
            return tp.full((2,), 3.0)

    planner = DefaultLoadPlanner()
    planner.set_up_planner({"a": Wrapped()}, metadata)

    assert planner.lookup_tensor(MetadataIndex("a")).tolist() == [3.0, 3.0]


def test_load_planner_prefers_the_indexed_shard_accessor():
    metadata = _metadata_for({"a": tp.ones(2)})
    seen = []

    class Sharded:
        def __get_tensor_shard__(self, index):
            seen.append(index)
            return tp.full((2,), 4.0)

    planner = DefaultLoadPlanner()
    planner.set_up_planner({"a": Sharded()}, metadata)
    item = ReadItem(
        LoadItemType.TENSOR,
        MetadataIndex("a", (0,)),
        (0,),
        MetadataIndex("a", (0,)),
        (0,),
        (2,),
    )

    result = planner.resolve_tensor(item)

    assert seen == [MetadataIndex("a", (0,))]
    assert result.tolist() == [4.0, 4.0]


def test_load_planner_allows_missing_keys_with_partial_loads():
    metadata = _metadata_for({"a": tp.ones(2), "b": tp.ones(2)})
    planner = DefaultLoadPlanner(allow_partial_load=True)
    planner.set_up_planner({"a": tp.zeros(2)}, metadata)

    assert [item.dest_index.fqn for item in planner.create_local_plan().items] == ["a"]


def test_load_planner_global_plan_passes_through():
    planner = DefaultLoadPlanner()
    plan = LoadPlan([])

    assert planner.create_global_plan([plan]) == [plan]


def test_load_planner_finish_plan_is_identity():
    planner = DefaultLoadPlanner()
    plan = LoadPlan([])

    assert planner.finish_plan(plan) is plan


# --- empty state dict planner ---------------------------------------------

def test_empty_planner_requires_an_empty_state_dict():
    planner = _EmptyStateDictLoadPlanner()

    with pytest.raises(ValueError, match="requires an empty state dictionary"):
        planner.set_up_planner({"a": 1}, Metadata({}))


def test_empty_planner_requires_metadata():
    planner = _EmptyStateDictLoadPlanner()

    with pytest.raises(ValueError, match="metadata is required"):
        planner.set_up_planner({}, None)


def test_empty_planner_materializes_selected_tensors():
    metadata = _metadata_for({"a": tp.ones(2), "b": tp.ones(3), "blob": b"payload"})
    planner = _EmptyStateDictLoadPlanner(keys={"a"})

    planner.set_up_planner({}, metadata)

    assert set(planner.state_dict) == {"a"}
    assert planner.state_dict["a"].shape == (2,)


def test_empty_planner_materializes_bytes_as_none():
    metadata = _metadata_for({"blob": b"payload"})
    planner = _EmptyStateDictLoadPlanner()

    planner.set_up_planner({}, metadata)

    assert planner.state_dict == {"blob": None}


def test_empty_planner_selects_keys_by_nested_prefix():
    metadata = _metadata_for({"block": {"weight": tp.ones(2)}})
    planner = _EmptyStateDictLoadPlanner(keys={"block"})

    planner.set_up_planner({}, metadata)

    assert set(planner.state_dict) == {"block.weight"}


def test_empty_planner_selects_full_nested_keys():
    metadata = _metadata_for({"block": {"weight": tp.ones(2)}})
    planner = _EmptyStateDictLoadPlanner(keys={"block.weight"})

    planner.set_up_planner({}, metadata)

    assert set(planner.state_dict) == {"block.weight"}


def test_empty_planner_skips_unrelated_keys():
    metadata = _metadata_for({"block": {"weight": tp.ones(2)}})
    planner = _EmptyStateDictLoadPlanner(keys={"other"})

    planner.set_up_planner({}, metadata)

    assert planner.state_dict == {}


def test_empty_planner_without_keys_keeps_everything():
    metadata = _metadata_for({"a": tp.ones(2), "b": tp.ones(3)})
    planner = _EmptyStateDictLoadPlanner()

    planner.set_up_planner({}, metadata)

    assert set(planner.state_dict) == {"a", "b"}


# --- convenience wrappers --------------------------------------------------

def test_metadata_helper_matches_the_local_plan():
    metadata = _create_default_local_metadata({"a": tp.ones(2)})

    assert set(metadata.state_dict_metadata) == {"a"}
    assert metadata.state_dict_metadata["a"].size == (2,)


def test_load_planner_flat_keys_only_write_back_through_its_own_mapping():
    state_dict = {"block.value": 1}
    # Sharded-tensor flattening builds a fresh dictionary even when the nested
    # layout is kept, so only the planner copy observes the loaded value.
    planner = DefaultLoadPlanner(flatten_state_dict=False)
    planner.set_up_planner(state_dict, None)
    item = ReadItem(
        LoadItemType.BYTE_IO,
        MetadataIndex("block.value"),
        (),
        MetadataIndex("block.value"),
        (),
        (),
    )

    planner.load_bytes(item, io.BytesIO(pickle.dumps(9)))

    assert planner.state_dict["block.value"] == 9
    assert state_dict == {"block.value": 1}
