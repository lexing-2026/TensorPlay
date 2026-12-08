"""Checkpoint files written and read through the filesystem storage layer.

The save and load entry points combine a planner, a storage writer/reader and
the metadata commit, so these checks drive the whole path against a temporary
directory and verify both the on-disk transaction and the restored state.
"""

import pytest

import tensorplay as tp
import tensorplay.distributed.checkpoint as dcp
from tensorplay.distributed.checkpoint import (
    CheckpointException,
    FileSystem,
    FileSystemReader,
    FileSystemWriter,
    SerializationFormat,
)
from tensorplay.distributed.checkpoint.state_dict_loader import (
    _load_state_dict_from_keys,
)


def save_values(path, values, **kwargs):
    return dcp.save(
        values, checkpoint_id=path, storage_writer=FileSystemWriter(path, **kwargs)
    )


def load_values(path, values):
    return dcp.load(
        values, checkpoint_id=path, storage_reader=FileSystemReader(path)
    )


class _Stateful:
    def __init__(self, value=None):
        self.value = value

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state):
        self.value = state["value"].clone()


def test_saving_writes_a_metadata_file_and_a_shard(tmp_path):
    checkpoint = tmp_path / "checkpoint"

    save_values(checkpoint, {"w": tp.ones(3)})

    assert sorted(path.name for path in checkpoint.iterdir()) == [
        ".metadata",
        "__0_0.distcp",
    ]


def test_saving_reports_the_stored_tensor_layout(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    values = {"w": tp.arange(6, dtype=tp.float32).reshape(2, 3)}

    metadata = save_values(checkpoint, values)

    entry = metadata.state_dict_metadata["w"]
    assert entry.size == (2, 3)
    assert entry.properties.dtype == tp.float32
    assert [(chunk.offsets, chunk.sizes) for chunk in entry.chunks] == [
        ((0, 0), (2, 3))
    ]


def test_loading_restores_the_tensor_values(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    values = {"w": tp.arange(6, dtype=tp.float32).reshape(2, 3)}
    save_values(checkpoint, values)
    target = {"w": tp.zeros(2, 3)}

    load_values(checkpoint, target)

    assert target["w"].tolist() == values["w"].tolist()


def test_loading_writes_into_the_existing_tensor(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    save_values(checkpoint, {"w": tp.ones(3)})
    target = {"w": tp.zeros(3)}
    original = target["w"]

    load_values(checkpoint, target)

    assert target["w"] is original
    assert target["w"].tolist() == [1.0, 1.0, 1.0]


def test_nested_dictionaries_are_stored_as_dotted_entries(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    values = {"meta": {"step": 3, "name": "run"}}

    metadata = save_values(checkpoint, values)

    assert "meta.step" in metadata.state_dict_metadata
    assert "meta.name" in metadata.state_dict_metadata
    target = {"meta": {"step": 0, "name": ""}}
    load_values(checkpoint, target)
    assert target["meta"] == {"step": 3, "name": "run"}


def test_bytes_entries_round_trip(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    save_values(checkpoint, {"payload": b"hello"})
    target = {"payload": b""}

    load_values(checkpoint, target)

    assert target["payload"] == b"hello"


def test_a_stateful_object_is_expanded_and_reloaded(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    source = _Stateful(tp.tensor([1.0, 2.0, 3.0]))
    save_values(checkpoint, {"model": source})
    target = _Stateful(tp.zeros(3))

    load_values(checkpoint, {"model": target})

    assert target.value.tolist() == [1.0, 2.0, 3.0]


def test_saving_again_overwrites_the_checkpoint(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    save_values(checkpoint, {"w": tp.ones(3)})

    save_values(checkpoint, {"w": tp.full((3,), 5.0)})

    target = {"w": tp.zeros(3)}
    load_values(checkpoint, target)
    assert target["w"].tolist() == [5.0, 5.0, 5.0]


def test_overwriting_can_be_disabled(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    save_values(checkpoint, {"w": tp.ones(3)})

    with pytest.raises(CheckpointException) as error:
        save_values(checkpoint, {"w": tp.ones(3)}, overwrite=False)

    failure, _ = error.value.failures[0]
    assert isinstance(failure, FileExistsError)
    assert "already exists" in str(failure)


def test_a_partial_state_dict_loads_only_its_keys(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    save_values(checkpoint, {"w": tp.ones(3), "b": tp.full((2,), 4.0)})
    target = {"w": tp.zeros(3)}

    load_values(checkpoint, target)

    assert sorted(target) == ["w"]
    assert target["w"].tolist() == [1.0, 1.0, 1.0]


def test_a_key_missing_from_the_checkpoint_is_reported(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    save_values(checkpoint, {"w": tp.ones(3)})

    with pytest.raises(CheckpointException) as error:
        load_values(checkpoint, {"unknown": tp.zeros(1)})

    failure, _ = error.value.failures[0]
    assert isinstance(failure, RuntimeError)
    assert "missing key in checkpoint state dictionary" in str(failure)


def test_a_missing_checkpoint_is_reported(tmp_path):
    missing = tmp_path / "missing"

    with pytest.raises(CheckpointException) as error:
        load_values(missing, {"w": tp.zeros(1)})

    failure, _ = error.value.failures[0]
    assert isinstance(failure, FileNotFoundError)
    assert ".metadata" in str(failure)


def test_the_reader_reports_the_stored_metadata(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    save_values(checkpoint, {"w": tp.ones(3), "b": tp.zeros(2)})

    metadata = FileSystemReader(checkpoint).read_metadata()

    assert sorted(metadata.state_dict_metadata) == ["b", "w"]


def test_the_reader_and_writer_can_reset(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    save_values(checkpoint, {"w": tp.ones(3)})
    reader = FileSystemReader(checkpoint)
    reader.read_metadata()

    assert reader.reset() is None
    assert reader.read_metadata() is not None
    assert FileSystemWriter(checkpoint).reset() is None


def test_the_storage_entry_points_accept_positional_arguments(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    source = {"w": tp.ones(3)}

    metadata = dcp.save_state_dict(source, FileSystemWriter(checkpoint))
    target = {"w": tp.zeros(3)}
    dcp.load_state_dict(target, FileSystemReader(checkpoint))

    assert "w" in metadata.state_dict_metadata
    assert target["w"].tolist() == [1.0, 1.0, 1.0]


def test_async_save_writes_through_the_future(tmp_path):
    checkpoint = tmp_path / "checkpoint"

    future = dcp.async_save(
        {"w": tp.ones(3)},
        checkpoint_id=checkpoint,
        storage_writer=FileSystemWriter(checkpoint),
    )
    metadata = future.result()

    assert "w" in metadata.state_dict_metadata
    target = {"w": tp.zeros(3)}
    load_values(checkpoint, target)
    assert target["w"].tolist() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("entry_point", [dcp.save, dcp.load])
def test_a_storage_object_is_required_without_a_checkpoint(entry_point, tmp_path):
    state = {"w": tp.ones(3)} if entry_point is dcp.save else {"w": tp.zeros(3)}

    with pytest.raises(RuntimeError, match="checkpoint_id must be specified"):
        entry_point(state, checkpoint_id=None)


def test_the_writer_exposes_its_configuration(tmp_path):
    writer = FileSystemWriter(
        tmp_path / "checkpoint",
        single_file_per_rank=False,
        sync_files=False,
        thread_count=2,
        overwrite=False,
    )

    assert writer.path == tmp_path / "checkpoint"
    assert writer.single_file_per_rank is False
    assert writer.sync_files is False
    assert writer.thread_count == 2
    assert writer.overwrite is False


def test_the_serialization_formats_are_enumerated():
    assert SerializationFormat.TORCH_SAVE.value == "torch_save"
    assert SerializationFormat.SAFETENSORS.value == "safetensors"
    assert set(SerializationFormat) == {
        SerializationFormat.TORCH_SAVE,
        SerializationFormat.SAFETENSORS,
    }


def test_the_filesystem_helpers_manage_paths_and_streams(tmp_path):
    filesystem = FileSystem()
    path = tmp_path / "stream.txt"

    assert filesystem.init_path(tmp_path) == tmp_path
    assert filesystem.concat_path(tmp_path, "child") == tmp_path / "child"
    with filesystem.create_stream(path, "w") as stream:
        stream.write("payload")
    assert path.read_text() == "payload"
    filesystem.rename(path, tmp_path / "renamed.txt")
    assert (tmp_path / "renamed.txt").read_text() == "payload"


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ({"w"}, ["w"]),
        ("b", ["b"]),
        (None, ["b", "w"]),
    ],
)
def test_only_the_requested_keys_can_be_read(tmp_path, keys, expected):
    checkpoint = tmp_path / "checkpoint"
    save_values(checkpoint, {"w": tp.ones(3), "b": tp.zeros(2)})

    result = _load_state_dict_from_keys(
        keys, checkpoint_id=checkpoint, storage_reader=FileSystemReader(checkpoint)
    )

    assert sorted(result) == expected
