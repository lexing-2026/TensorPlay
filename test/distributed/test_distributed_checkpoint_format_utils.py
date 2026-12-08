"""Conversion between a single-file archive and a sharded checkpoint directory.

The reader loads the archive on the coordinator, so on a local run the tests
drive the read path directly with hand-built load plans.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint.default_planner import DefaultLoadPlanner
from tensorplay.distributed.checkpoint.format_utils import (
    BroadcastingTorchSaveReader,
    DynamicMetaLoadPlanner,
    FormatMode,
    dcp_to_torch_save,
    torch_save_to_dcp,
)
from tensorplay.distributed.checkpoint.metadata import Metadata, MetadataIndex
from tensorplay.distributed.checkpoint.planner import LoadItemType, LoadPlan, ReadItem


def sample_state():
    return {
        "weight": tp.arange(6, dtype=tp.float32).reshape(2, 3),
        "bias": tp.tensor([1.0, 2.0]),
        "nested": {"scale": tp.ones(2)},
    }


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "model.pt"
    tp.save(sample_state(), path)
    return path


def plan_for(key, dest_offsets, storage_offsets, lengths):
    return LoadPlan(
        [
            ReadItem(
                LoadItemType.TENSOR,
                MetadataIndex(key),
                tuple(dest_offsets),
                MetadataIndex(key),
                tuple(storage_offsets),
                tuple(lengths),
            )
        ]
    )


# --- format modes ----------------------------------------------------------


def test_the_two_conversion_directions_are_named():
    assert [mode.value for mode in FormatMode] == ["torch_to_dcp", "dcp_to_torch"]


# --- reader identity -------------------------------------------------------


def test_a_regular_file_is_a_valid_source_archive(archive, tmp_path):
    assert BroadcastingTorchSaveReader.validate_checkpoint_id(archive) is True
    assert BroadcastingTorchSaveReader.validate_checkpoint_id(tmp_path) is False
    assert (
        BroadcastingTorchSaveReader.validate_checkpoint_id(tmp_path / "missing") is False
    )


def test_the_reader_defaults_to_the_coordinator(archive):
    reader = BroadcastingTorchSaveReader(archive)

    assert reader.checkpoint_id == archive
    assert reader.coordinator_rank == 0
    assert reader.is_coordinator is True


def test_resetting_the_reader_replaces_the_source(archive, tmp_path):
    reader = BroadcastingTorchSaveReader(archive)

    assert reader.reset(tmp_path / "other") is None
    assert reader.checkpoint_id == tmp_path / "other"


def test_the_reader_reports_empty_metadata(archive):
    metadata = BroadcastingTorchSaveReader(archive).read_metadata()

    assert isinstance(metadata, Metadata)
    assert metadata.state_dict_metadata == {}


# --- reading data ----------------------------------------------------------


def test_reading_requires_a_source(archive):
    reader = BroadcastingTorchSaveReader()

    with pytest.raises(AssertionError, match="checkpoint_id must be set"):
        reader.read_data(LoadPlan([]), DefaultLoadPlanner())


def test_an_empty_plan_completes(archive):
    reader = BroadcastingTorchSaveReader(archive)

    assert reader.read_data(LoadPlan([]), DefaultLoadPlanner()).result() is None


def test_a_storage_slice_is_written_into_the_matching_destination_slice(archive):
    reader = BroadcastingTorchSaveReader(archive)
    target = {"weight": tp.zeros(2, 3)}
    planner = DefaultLoadPlanner(flatten_state_dict=False)
    planner.set_up_planner(target, Metadata({}))

    future = reader.read_data(
        plan_for("weight", (0, 0), (0, 1), (2, 2)), planner
    )

    assert future.result() is None
    assert target["weight"].tolist() == [
        [1.0, 2.0, 0.0],
        [4.0, 5.0, 0.0],
    ]


def test_a_byte_request_is_rejected(archive):
    reader = BroadcastingTorchSaveReader(archive)
    planner = DefaultLoadPlanner(flatten_state_dict=False)
    planner.set_up_planner({"weight": tp.zeros(2, 3)}, Metadata({}))
    plan = LoadPlan(
        [
            ReadItem(
                LoadItemType.BYTE_IO,
                MetadataIndex("weight"),
                (0, 0),
                MetadataIndex("weight"),
                (0, 0),
                (2, 3),
            )
        ]
    )

    with pytest.raises(RuntimeError, match="non-tensor value"):
        reader.read_data(plan, planner)


def test_the_narrow_helper_selects_by_offset_and_length():
    value = tp.arange(6).reshape(2, 3)

    narrowed = BroadcastingTorchSaveReader._narrow(value, (0, 1), (1, 2))

    assert narrowed.tolist() == [[1, 2]]


# --- dynamic planner -------------------------------------------------------


def test_the_dynamic_planner_derives_metadata_from_tensor_shapes():
    planner = DynamicMetaLoadPlanner(flatten_state_dict=False)

    planner.set_up_planner(
        {"weight": tp.ones(2, 3), "bias": tp.zeros(4)}, Metadata({}), True
    )

    metadata = planner.metadata.state_dict_metadata
    assert sorted(metadata) == ["bias", "weight"]
    assert metadata["weight"].size == (2, 3)
    assert metadata["weight"].chunks[0].offsets == (0, 0)
    assert metadata["weight"].chunks[0].sizes == (2, 3)
    assert metadata["weight"].properties.dtype == tp.float32


def test_the_dynamic_planner_rejects_non_tensor_values():
    planner = DynamicMetaLoadPlanner(flatten_state_dict=False)

    with pytest.raises(RuntimeError, match="non-tensor value"):
        planner.set_up_planner({"value": 3}, Metadata({}), True)


# --- round trip ------------------------------------------------------------


def test_an_archive_converts_to_a_checkpoint_and_back(tmp_path, archive):
    directory = tmp_path / "checkpoint"
    restored = tmp_path / "restored.pt"

    torch_save_to_dcp(archive, directory)
    dcp_to_torch_save(directory, restored)

    loaded = tp.load(restored)
    assert sorted(loaded) == ["bias", "nested", "weight"]
    assert loaded["weight"].tolist() == sample_state()["weight"].tolist()
    assert loaded["bias"].tolist() == [1.0, 2.0]
    assert loaded["nested"]["scale"].tolist() == [1.0, 1.0]
