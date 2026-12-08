"""Checkpoint storage in the MEGA shard layout."""

import io
import json
import os
import pickle

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint import (
    MegaStorageReader,
    MegaStorageWriter,
    load,
    save,
)
from tensorplay.distributed.checkpoint import mega_storage
from tensorplay.distributed.checkpoint.api import CheckpointException
from tensorplay.distributed.checkpoint.metadata import MetadataIndex
from tensorplay.distributed.checkpoint.planner import (
    LoadItemType,
    LoadPlan,
    ReadItem,
)


@pytest.fixture(autouse=True)
def _group(single_rank_group):
    return single_rank_group


def state_dict():
    return {
        "weight": tp.arange(6.0, dtype=tp.float32).reshape(2, 3),
        "bias": tp.arange(2.0),
    }


def save_checkpoint(directory, state=None, writer=None):
    save(state or state_dict(), storage_writer=writer or MegaStorageWriter(directory))


def load_checkpoint(directory, state, reader=None):
    load(state, storage_reader=reader or MegaStorageReader(directory))


# --- naming ----------------------------------------------------------------


def test_a_mega_uri_is_recognized():
    assert mega_storage._is_mega_uri("mega://repo/path") is True
    assert mega_storage._is_mega_uri("/local/path") is False


def test_a_single_shard_has_no_numbering():
    assert mega_storage._gen_file_name(1, 1) == "model.mega"


def test_multiple_shards_are_numbered():
    assert mega_storage._gen_file_name(1, 2) == "model-00001-of-00002.mega"


def test_the_highest_index_is_not_a_file_count():
    # With one-based indices the highest index equals the shard count, but a
    # zero-based mapping of ``{0, 1}`` still reports one. Both names then
    # collapse onto the unnumbered single-shard name.
    assert mega_storage._gen_file_name(0, 1) == "model.mega"
    assert mega_storage._gen_file_name(1, 1) == "model.mega"


# --- local path resolver ---------------------------------------------------


def resolver(directory):
    return mega_storage._PathResolver(directory)


def test_paths_are_joined_below_the_root(tmp_path):
    instance = resolver(str(tmp_path))

    assert instance.join("model.mega") == f"{tmp_path}/model.mega"
    assert instance.remote is False


def test_bytes_round_trip_through_the_resolver(tmp_path):
    instance = resolver(str(tmp_path))

    assert instance.exists("value.bin") is False
    instance.put_bytes("value.bin", b"payload")

    assert instance.exists("value.bin") is True
    assert instance.get_bytes("value.bin") == b"payload"


def test_a_shard_can_be_written_and_staged(tmp_path):
    instance = resolver(str(tmp_path))

    size = instance.write_shard("model.mega", {"value": tp.arange(3.0)})

    assert size == os.path.getsize(tmp_path / "model.mega")
    loaded = instance.stage_and_load("model.mega")
    assert loaded["value"].tolist() == [0.0, 1.0, 2.0]


# --- remote path resolver --------------------------------------------------


class _FakeFileSystem:
    def __init__(self):
        self.files = {}

    def open(self, path, mode):
        store = self.files

        class _Handle:
            def __enter__(self):
                self.buffer = (
                    io.BytesIO(store.get(path, b""))
                    if "r" in mode
                    else io.BytesIO()
                )
                return self

            def __exit__(self, *exc):
                if "w" in mode:
                    store[path] = self.buffer.getvalue()

            def write(self, data):
                return self.buffer.write(data)

            def read(self):
                return self.buffer.read()

        return _Handle()

    def exists(self, path):
        return path in self.files

    def get_file(self, path, destination):
        with open(destination, "wb") as stream:
            stream.write(self.files[path])

    def put_file(self, source, path):
        with open(source, "rb") as stream:
            self.files[path] = stream.read()

    def rm(self, path):
        self.files.pop(path, None)


@pytest.fixture
def fake_remote(monkeypatch):
    filesystem = _FakeFileSystem()
    monkeypatch.setattr(
        mega_storage, "_get_mega_fs", lambda path: filesystem
    )
    return filesystem


def test_a_remote_root_uses_the_remote_filesystem(fake_remote):
    instance = mega_storage._PathResolver("mega://repo/path")

    assert instance.remote is True
    instance.put_bytes("value.bin", b"payload")

    assert fake_remote.files["mega://repo/path/value.bin"] == b"payload"
    assert instance.get_bytes("value.bin") == b"payload"


def test_a_remote_shard_can_be_written_and_staged(fake_remote):
    instance = mega_storage._PathResolver("mega://repo/path")

    size = instance.write_shard("model.mega", {"value": tp.arange(3.0)})

    assert size > 0
    assert "mega://repo/path/model.mega" in fake_remote.files
    assert instance.stage_and_load("model.mega")["value"].tolist() == [
        0.0,
        1.0,
        2.0,
    ]


def test_a_missing_remote_dependency_is_reported(monkeypatch):
    def unavailable(path):
        raise RuntimeError(f"path '{path}' uses the mega:// protocol")

    monkeypatch.setattr(mega_storage, "_get_mega_fs", unavailable)

    with pytest.raises(RuntimeError, match="mega:// protocol"):
        mega_storage._PathResolver("mega://repo/path")


# --- writer and reader -----------------------------------------------------


def test_a_saved_checkpoint_has_metadata_index_and_shard(tmp_path):
    save_checkpoint(tmp_path)

    files = sorted(name for name in os.listdir(tmp_path) if name != "store")
    assert files == [".metadata", "model.mega", "model.mega.index.json"]
    index = json.loads((tmp_path / "model.mega.index.json").read_text())
    assert sorted(index["weight_map"]) == ["bias", "weight"]


def test_tensors_can_be_loaded_back(tmp_path):
    save_checkpoint(tmp_path)
    restored = {"weight": tp.zeros(2, 3), "bias": tp.zeros(2)}

    load_checkpoint(tmp_path, restored)

    assert restored["weight"].tolist() == [
        [0.0, 1.0, 2.0],
        [3.0, 4.0, 5.0],
    ]
    assert restored["bias"].tolist() == [0.0, 1.0]


def test_metadata_is_committed_with_the_checkpoint(tmp_path):
    save_checkpoint(tmp_path)

    metadata = MegaStorageReader(str(tmp_path)).read_metadata()

    assert sorted(metadata.state_dict_metadata) == ["bias", "weight"]
    assert metadata.version == "1.0.0"
    assert metadata.storage_meta.checkpoint_id == str(tmp_path)
    assert metadata.storage_meta.load_id is not None
    info = metadata.storage_data[MetadataIndex("weight", (0, 0))]
    assert info.relative_path == "model.mega"


def test_resetting_changes_the_checkpoint_root(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    save_checkpoint(first)
    save_checkpoint(second)
    reader = MegaStorageReader(str(first))

    reader.reset(str(second))

    assert reader.path == str(second)
    assert MegaStorageReader(str(second)).read_metadata() is not None


def test_a_checkpoint_without_metadata_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match=".metadata"):
        MegaStorageReader(str(tmp_path)).read_metadata()


def test_metadata_must_hold_a_metadata_object(tmp_path):
    save_checkpoint(tmp_path)
    (tmp_path / ".metadata").write_bytes(pickle.dumps({"not": "metadata"}))

    with pytest.raises(TypeError, match="must be a Metadata object"):
        MegaStorageReader(str(tmp_path)).read_metadata()


# --- abort -----------------------------------------------------------------


def test_abort_removes_uncommitted_shards(tmp_path):
    writer = MegaStorageWriter(str(tmp_path))
    writer.set_up_storage_writer(True)
    writer.resolver.write_shard("model.mega", {"value": tp.ones(2)})
    writer._written_names.add("model.mega")

    writer.abort()

    assert not (tmp_path / "model.mega").exists()
    writer.abort()


def test_abort_after_commit_keeps_the_checkpoint(tmp_path):
    writer = MegaStorageWriter(str(tmp_path))
    writer.set_up_storage_writer(True)
    (tmp_path / "model.mega").write_bytes(b"data")
    writer._written_names.add("model.mega")
    writer._committed = True

    writer.abort()

    assert (tmp_path / "model.mega").exists()


# --- read requests ---------------------------------------------------------


class _Planner:
    def __init__(self):
        self.loaded = []
        self.commits = []

    def resolve_tensor(self, request):
        return tp.zeros(request.lengths, dtype=tp.float32)

    def commit_tensor(self, request, tensor):
        self.commits.append((request.storage_index.fqn, tensor))

    def load_bytes(self, request, stream):
        self.loaded.append((request.storage_index.fqn, stream.read()))


def read_request(fqn="weight", offsets=(0, 0), lengths=(2, 3)):
    return ReadItem(
        type=LoadItemType.TENSOR,
        dest_index=MetadataIndex(fqn),
        dest_offsets=tuple(0 for _ in offsets),
        storage_index=MetadataIndex(fqn, offsets),
        storage_offsets=tuple(offsets),
        lengths=tuple(lengths),
    )


def test_read_data_requires_a_plan(tmp_path):
    with pytest.raises(TypeError, match="plan must be a LoadPlan"):
        MegaStorageReader(str(tmp_path)).read_data(object(), _Planner())


def test_read_data_validates_the_storage_entry(tmp_path):
    save_checkpoint(tmp_path)
    reader = MegaStorageReader(str(tmp_path))
    reader.read_metadata()
    reader.storage_data[MetadataIndex("weight", (0, 0))] = object()

    with pytest.raises(TypeError, match="invalid type"):
        reader.read_data(LoadPlan(items=[read_request()]), _Planner())


def test_a_missing_name_is_reported(tmp_path, monkeypatch):
    save_checkpoint(tmp_path)
    reader = MegaStorageReader(str(tmp_path))
    reader.read_metadata()
    reader.storage_data[MetadataIndex("missing", (0,))] = (
        mega_storage._MegaStorageInfo("model.mega")
    )
    monkeypatch.setattr(
        mega_storage._PathResolver, "stage_and_load", lambda self, name: {}
    )
    request = ReadItem(
        type=LoadItemType.TENSOR,
        dest_index=MetadataIndex("missing"),
        dest_offsets=(0,),
        storage_index=MetadataIndex("missing", (0,)),
        storage_offsets=(0,),
        lengths=(2,),
    )

    with pytest.raises(KeyError, match="checkpoint is missing"):
        reader.read_data(LoadPlan(items=[request]), _Planner())


def test_a_tensor_request_against_other_data_is_reported(tmp_path, monkeypatch):
    save_checkpoint(tmp_path)
    reader = MegaStorageReader(str(tmp_path))
    reader.read_metadata()
    monkeypatch.setattr(
        mega_storage._PathResolver,
        "stage_and_load",
        lambda self, name: {"weight": b"bytes"},
    )

    with pytest.raises(TypeError, match="is not a tensor"):
        reader.read_data(LoadPlan(items=[read_request()]), _Planner())


def test_a_shape_mismatch_is_reported(tmp_path, monkeypatch):
    save_checkpoint(tmp_path)
    reader = MegaStorageReader(str(tmp_path))
    reader.read_metadata()
    monkeypatch.setattr(
        mega_storage._PathResolver,
        "stage_and_load",
        lambda self, name: {"weight": tp.zeros(2, 3)},
    )
    planner = _Planner()
    planner.resolve_tensor = lambda request: tp.zeros(5)

    with pytest.raises(AssertionError, match="has shape"):
        reader.read_data(LoadPlan(items=[read_request()]), planner)


def test_a_byte_request_receives_a_stream(tmp_path, monkeypatch):
    save_checkpoint(tmp_path)
    reader = MegaStorageReader(str(tmp_path))
    reader.read_metadata()
    reader.storage_data[MetadataIndex("blob", (0,))] = (
        mega_storage._MegaStorageInfo("model.mega")
    )
    monkeypatch.setattr(
        mega_storage._PathResolver,
        "stage_and_load",
        lambda self, name: {"blob": b"raw"},
    )
    request = ReadItem(
        type=LoadItemType.BYTE_IO,
        dest_index=MetadataIndex("blob"),
        dest_offsets=(0,),
        storage_index=MetadataIndex("blob", (0,)),
        storage_offsets=(0,),
        lengths=(3,),
    )
    planner = _Planner()

    reader.read_data(LoadPlan(items=[request]), planner)

    assert planner.loaded == [("blob", b"raw")]


# --- zero-based index mapping ----------------------------------------------


def test_two_mapped_buckets_collapse_onto_one_shard(tmp_path):
    writer = MegaStorageWriter(
        str(tmp_path), fqn_to_index_mapping={"weight": 0, "bias": 1}
    )

    save_checkpoint(tmp_path, writer=writer)

    # Only one file name is produced for both buckets, so the second write
    # replaces the first and the weight index names the same file twice.
    assert sorted(name for name in os.listdir(tmp_path) if name != "store") == [
        ".metadata",
        "model.mega",
        "model.mega.index.json",
    ]
    index = json.loads((tmp_path / "model.mega.index.json").read_text())
    assert index["weight_map"] == {"weight": "model.mega", "bias": "model.mega"}

    restored = {"weight": tp.zeros(2, 3), "bias": tp.zeros(2)}
    with pytest.raises(CheckpointException):
        load_checkpoint(tmp_path, restored)
