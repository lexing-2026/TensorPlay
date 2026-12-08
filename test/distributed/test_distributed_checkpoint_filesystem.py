"""Filesystem primitives used by checkpoint readers and writers.

Path handling, item sizing and chunking are independent of a process group, so
they are exercised against a temporary directory with hand-built plans.
"""

import os
from pathlib import Path

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint.filesystem import (
    FileSystem,
    FileSystemReader,
    FileSystemWriter,
    _item_size,
    _narrow_tensor,
    _split_by_size_and_type,
)
from tensorplay.distributed.checkpoint.metadata import (
    ChunkStorageMetadata,
    Metadata,
    MetadataIndex,
    TensorProperties,
)
from tensorplay.distributed.checkpoint.planner import (
    BytesIOWriteData,
    LoadPlan,
    SavePlan,
    TensorWriteData,
    WriteItem,
    WriteItemType,
)


def tensor_item(name, shape=(2, 3), dtype=tp.float64):
    return WriteItem(
        MetadataIndex(name),
        WriteItemType.TENSOR,
        None,
        TensorWriteData(
            ChunkStorageMetadata((0, 0), tuple(shape)), TensorProperties(dtype=dtype), tuple(shape)
        ),
    )


def byte_item(name):
    return WriteItem(MetadataIndex(name), WriteItemType.BYTE_IO, BytesIOWriteData(5))


# --- path handling ---------------------------------------------------------


def test_a_local_path_is_a_valid_checkpoint_id(tmp_path):
    filesystem = FileSystem()

    assert filesystem.validate_checkpoint_id(str(tmp_path)) is True
    assert filesystem.validate_checkpoint_id(Path(tmp_path)) is True
    assert filesystem.validate_checkpoint_id("") is False
    assert filesystem.validate_checkpoint_id("s3://bucket/key") is False


def test_paths_are_created_and_joined(tmp_path):
    filesystem = FileSystem()
    nested = tmp_path / "a" / "b"

    assert filesystem.init_path(nested) == nested
    assert filesystem.concat_path(tmp_path, "child") == tmp_path / "child"

    filesystem.mkdir(nested)
    assert filesystem.exists(nested) is True
    assert [os.path.basename(name) for name in filesystem.ls(tmp_path)] == ["a"]


def test_streams_rename_and_remove_files(tmp_path):
    filesystem = FileSystem()
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"

    with filesystem.create_stream(first, "w") as stream:
        stream.write("payload")
    with filesystem.create_stream(first, "r") as stream:
        assert stream.read() == "payload"

    filesystem.rename(first, second)
    assert filesystem.exists(first) is False
    assert filesystem.exists(second) is True

    filesystem.rm_file(second)
    assert filesystem.exists(second) is False


# --- write item sizing -----------------------------------------------------


def test_a_tensor_item_is_sized_by_its_element_count():
    assert _item_size(tensor_item("w")) == 48
    assert _item_size(tensor_item("w", shape=(1,), dtype=tp.float32)) == 4


def test_a_byte_item_counts_as_one_unit():
    assert _item_size(byte_item("blob")) == 1


def test_a_single_bin_keeps_every_item():
    items = [tensor_item("a"), tensor_item("b")]

    assert _split_by_size_and_type(1, items) == [items]


def test_tensor_items_are_balanced_across_bins():
    buckets = _split_by_size_and_type(
        2, [tensor_item("a"), tensor_item("b"), tensor_item("c")]
    )

    assert [[item.index.fqn for item in bucket] for bucket in buckets] == [
        ["a", "c"],
        ["b"],
    ]


def test_byte_items_are_distributed_round_robin():
    buckets = _split_by_size_and_type(2, [byte_item("x"), byte_item("y")])

    assert [[item.index.fqn for item in bucket] for bucket in buckets] == [
        ["x"],
        ["y"],
    ]


def test_narrowing_applies_each_offset_and_length():
    value = tp.arange(12, dtype=tp.float32).reshape(3, 4)

    assert _narrow_tensor(value, (1, 1), (2, 2)).tolist() == [[5.0, 6.0], [9.0, 10.0]]


def test_a_zero_length_skips_the_dimension():
    value = tp.arange(12, dtype=tp.float32).reshape(3, 4)

    assert _narrow_tensor(value, (0, 0), (0, 2)).tolist() == [
        [0.0, 1.0],
        [4.0, 5.0],
        [8.0, 9.0],
    ]


# --- writer ----------------------------------------------------------------


def test_the_writer_reports_its_checkpoint_and_metadata(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")

    assert writer.checkpoint_id == tmp_path / "checkpoint"
    assert writer._metadata_exists() is False
    assert writer.storage_meta().checkpoint_id == tmp_path / "checkpoint"
    assert writer.storage_meta().save_id is not None

    writer.set_up_storage_writer(True)
    assert writer.storage_meta().checkpoint_id == tmp_path / "checkpoint"


def test_preparing_a_local_plan_creates_the_directory(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")

    plan = writer.prepare_local_plan(SavePlan([]))

    assert isinstance(plan, SavePlan)
    assert os.path.isdir(tmp_path / "checkpoint")

    with pytest.raises(TypeError, match="must be a SavePlan"):
        writer.prepare_local_plan("not a plan")


def test_the_writer_validates_global_plans(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")
    plans = [SavePlan([])]

    result = writer.prepare_global_plan(plans)

    # The writer assigns a per-rank storage prefix to every plan.
    assert result[0].storage_data.prefix == "__0_"
    with pytest.raises(TypeError, match="list of SavePlan"):
        writer.prepare_global_plan([LoadPlan([])])


def test_per_rank_metadata_paths_use_the_rank_prefix(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")

    assert str(writer._get_metadata_path()) == str(tmp_path / "checkpoint" / ".metadata")
    assert str(writer._get_metadata_path(1)) == str(
        tmp_path / "checkpoint" / "__1.metadata"
    )


def test_aborting_removes_the_written_files(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")
    writer.prepare_local_plan(SavePlan([]))
    stray = tmp_path / "checkpoint" / "stray.bin"
    stray.write_text("x")
    writer._written_files.add("stray.bin")

    writer.abort()

    assert stray.exists() is False


def test_a_committed_checkpoint_is_not_aborted(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")
    writer.prepare_local_plan(SavePlan([]))
    stray = tmp_path / "checkpoint" / "stray.bin"
    stray.write_text("x")
    writer._written_files.add("stray.bin")

    writer.mark_committed()
    writer.abort()

    assert stray.exists() is True


# --- reader ----------------------------------------------------------------


def test_reading_metadata_from_a_missing_checkpoint_fails(tmp_path):
    reader = FileSystemReader(tmp_path / "checkpoint")

    with pytest.raises(FileNotFoundError, match="metadata not found"):
        reader.read_metadata()


def test_the_reader_resets_to_another_checkpoint(tmp_path):
    reader = FileSystemReader(tmp_path / "first")

    reader.reset(tmp_path / "second")

    assert reader.path == tmp_path / "second"
    assert str(reader._get_metadata_path()) == str(tmp_path / "second" / ".metadata")


def test_the_reader_requires_sparse_storage_data(tmp_path):
    reader = FileSystemReader(tmp_path / "checkpoint")
    metadata = Metadata(state_dict_metadata={})

    with pytest.raises(AssertionError, match="must be a dictionary"):
        reader.set_up_storage_reader(metadata, True, storage_data="invalid")


def test_the_reader_validates_plan_types(tmp_path):
    reader = FileSystemReader(tmp_path / "checkpoint")

    assert isinstance(reader.prepare_local_plan(LoadPlan([])), LoadPlan)
    assert reader.prepare_global_plan([LoadPlan([])]) == [LoadPlan([])]

    with pytest.raises(TypeError, match="must be a LoadPlan"):
        reader.prepare_local_plan(SavePlan([]))
    with pytest.raises(TypeError, match="list of LoadPlan"):
        reader.prepare_global_plan([SavePlan([])])
