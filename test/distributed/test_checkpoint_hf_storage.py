"""Checkpoint storage in the safetensors layout with a weight index."""

import json

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint import (
    HuggingFaceStorageReader,
    HuggingFaceStorageWriter,
    load,
    save,
)
from tensorplay.distributed.checkpoint import _hf_utils
from tensorplay.distributed.checkpoint import hf_storage
from tensorplay.distributed.checkpoint.metadata import MetadataIndex
from tensorplay.distributed.checkpoint.planner import (
    LoadItemType,
    LoadPlan,
    ReadItem,
    SavePlan,
    WriteItem,
    WriteItemType,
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
    save(state or state_dict(), storage_writer=writer or HuggingFaceStorageWriter(directory))


def load_checkpoint(directory, state, reader=None):
    load(state, storage_reader=reader or HuggingFaceStorageReader(directory))


# --- small helpers ---------------------------------------------------------


def test_tensor_sizes_are_reported_in_bytes():
    assert hf_storage._tensor_num_bytes(tp.ones(3)) == 12
    assert hf_storage._tensor_num_bytes(5) == 0


def test_native_files_must_hold_a_dictionary(tmp_path):
    path = tmp_path / "value.pt"
    tp.save([1, 2, 3], str(path))

    with pytest.raises(TypeError, match="must be a dictionary"):
        hf_storage._load_native(str(path))


# --- writer configuration --------------------------------------------------


def test_writer_defaults(tmp_path):
    writer = HuggingFaceStorageWriter(str(tmp_path))

    assert writer.thread_count == 1
    assert writer.save_distributed is False
    assert writer.enable_consolidation is False
    assert writer.consolidated_output_path is None
    assert writer.weight_map == {}
    assert writer.total_size == 0
    assert writer.metadata_path == _hf_utils._metadata_fn


def test_writer_needs_positive_thread_counts(tmp_path):
    with pytest.raises(ValueError, match="thread_count must be positive"):
        HuggingFaceStorageWriter(str(tmp_path), thread_count=0)
    with pytest.raises(ValueError, match="thread counts must be positive"):
        HuggingFaceStorageWriter(str(tmp_path), thread_count_consolidation=0)


def test_consolidation_moves_the_write_root_below_sharded(tmp_path):
    writer = HuggingFaceStorageWriter(
        str(tmp_path), enable_consolidation=True
    )

    assert writer.consolidated_output_path is not None
    assert str(writer.path).endswith("sharded")


def test_global_plan_carries_the_index_mapping(tmp_path):
    writer = HuggingFaceStorageWriter(
        str(tmp_path), fqn_to_index_mapping={"weight": 1}
    )

    prepared = writer.prepare_global_plan([SavePlan(items=[])])

    assert prepared[0].storage_data == {"fqn_to_index_mapping": {"weight": 1}}


def test_global_plan_numbers_the_shards_when_saving_distributed(tmp_path):
    writer = HuggingFaceStorageWriter(str(tmp_path), save_distributed=True)

    prepared = writer.prepare_global_plan([SavePlan(items=[]), SavePlan(items=[])])

    assert [plan.storage_data["shard_index"] for plan in prepared] == [1, 2]


def test_items_without_a_mapping_share_the_first_bucket(tmp_path):
    writer = HuggingFaceStorageWriter(str(tmp_path))
    items = [
        WriteItem(MetadataIndex("a"), WriteItemType.TENSOR),
        WriteItem(MetadataIndex("b"), WriteItemType.TENSOR),
    ]

    assert writer._split_by_storage_plan(None, items) == {1: items}


def test_items_are_bucketed_by_their_configured_index(tmp_path):
    writer = HuggingFaceStorageWriter(str(tmp_path))
    first = WriteItem(MetadataIndex("a"), WriteItemType.TENSOR)
    second = WriteItem(MetadataIndex("b"), WriteItemType.TENSOR)

    buckets = writer._split_by_storage_plan({"a": 2, "b": 3}, [first, second])

    assert buckets == {2: [first], 3: [second]}


# --- round trips -----------------------------------------------------------


def test_a_saved_checkpoint_has_an_index_and_shard(tmp_path):
    save_checkpoint(tmp_path)

    index = json.loads(
        (tmp_path / _hf_utils._metadata_fn).read_text(encoding="utf-8")
    )
    assert index["metadata"]["total_size"] == 32
    assert sorted(index["weight_map"]) == ["bias", "weight"]
    assert (tmp_path / "model-00001-of-00001.safetensors").exists()


def test_tensors_can_be_loaded_back(tmp_path):
    save_checkpoint(tmp_path)
    restored = {"weight": tp.zeros(2, 3), "bias": tp.zeros(2)}

    load_checkpoint(tmp_path, restored)

    assert restored["weight"].tolist() == [
        [0.0, 1.0, 2.0],
        [3.0, 4.0, 5.0],
    ]
    assert restored["bias"].tolist() == [0.0, 1.0]


def test_a_threaded_reader_produces_the_same_values(tmp_path):
    save_checkpoint(tmp_path)
    restored = {"weight": tp.zeros(2, 3), "bias": tp.zeros(2)}

    load_checkpoint(
        tmp_path, restored, HuggingFaceStorageReader(str(tmp_path), thread_count=2)
    )

    assert restored["weight"].sum().item() == 15.0
    assert restored["bias"].tolist() == [0.0, 1.0]


def test_distributed_files_are_found_without_an_index(tmp_path):
    writer = HuggingFaceStorageWriter(str(tmp_path), save_distributed=True)
    save_checkpoint(tmp_path, writer=writer)
    restored = {"weight": tp.zeros(2, 3), "bias": tp.zeros(2)}

    assert not (tmp_path / _hf_utils._metadata_fn).exists()
    load_checkpoint(tmp_path, restored)

    assert restored["weight"].tolist()[1] == [3.0, 4.0, 5.0]


def test_consolidation_writes_shards_then_whole_tensors(tmp_path):
    writer = HuggingFaceStorageWriter(
        str(tmp_path), save_distributed=True, enable_consolidation=True
    )
    save_checkpoint(tmp_path, writer=writer)
    restored = {"weight": tp.zeros(2, 3), "bias": tp.zeros(2)}

    sharded = tmp_path / "sharded"
    assert sharded.is_dir()
    assert (tmp_path / "model-00001-of-00001.safetensors").exists()
    load_checkpoint(tmp_path, restored)
    assert restored["weight"].tolist()[0] == [0.0, 1.0, 2.0]


# --- metadata --------------------------------------------------------------


def test_metadata_describes_every_tensor(tmp_path):
    save_checkpoint(tmp_path)

    metadata = HuggingFaceStorageReader(str(tmp_path)).read_metadata()

    assert sorted(metadata.state_dict_metadata) == ["bias", "weight"]
    weight = metadata.state_dict_metadata["weight"]
    assert weight.size == (2, 3)
    assert len(weight.chunks) == 1
    assert weight.chunks[0].offsets == (0, 0)
    assert weight.chunks[0].sizes == (2, 3)
    assert metadata.version == "1.0.0"
    assert str(metadata.storage_meta.checkpoint_id).endswith(str(tmp_path.name))


def test_storage_entries_point_at_their_file(tmp_path):
    save_checkpoint(tmp_path)

    metadata = HuggingFaceStorageReader(str(tmp_path)).read_metadata()

    info = metadata.storage_data[MetadataIndex("weight", (0, 0))]
    assert str(info.relative_path).endswith("model-00001-of-00001.safetensors")
    assert info.shape == (2, 3)
    assert info.dtype == tp.float32


def test_an_empty_directory_reads_as_empty(tmp_path):
    reader = HuggingFaceStorageReader(str(tmp_path))

    metadata = reader.read_metadata()

    assert metadata.state_dict_metadata == {}
    assert metadata.storage_data == {}
    assert metadata.version == "1.0.0"


def test_a_non_mapping_index_is_ignored(tmp_path):
    (tmp_path / _hf_utils._metadata_fn).write_text("[]", encoding="utf-8")

    assert HuggingFaceStorageReader(str(tmp_path))._read_index() == {}


def test_top_level_shards_are_preferred_over_a_nested_directory(tmp_path):
    (tmp_path / "flat.safetensors").write_bytes(b"")
    sharded = tmp_path / "sharded"
    sharded.mkdir()
    (sharded / "nested.safetensors").write_bytes(b"")
    reader = HuggingFaceStorageReader(str(tmp_path))

    assert reader._list_safetensors() == [str(tmp_path / "flat.safetensors")]


# --- read requests ---------------------------------------------------------


class _Planner:
    def __init__(self):
        self.bytes_requests = []
        self.commits = []

    def resolve_tensor(self, request):
        return tp.zeros(request.lengths, dtype=tp.float32)

    def commit_tensor(self, request, tensor):
        self.commits.append((request.storage_index.fqn, tensor))

    def load_bytes(self, request, stream):
        self.bytes_requests.append((request.storage_index.fqn, stream.read()))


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
        HuggingFaceStorageReader(str(tmp_path)).read_data(object(), _Planner())


def test_read_data_validates_the_storage_entry(tmp_path):
    reader = HuggingFaceStorageReader(str(tmp_path))
    reader.storage_data[MetadataIndex("weight", (0, 0))] = object()
    plan = LoadPlan(items=[read_request()])

    with pytest.raises(TypeError, match="invalid type"):
        reader.read_data(plan, _Planner())


def test_a_missing_name_is_reported(tmp_path):
    save_checkpoint(tmp_path)
    reader = HuggingFaceStorageReader(str(tmp_path))
    shard = str(tmp_path / "model-00001-of-00001.safetensors")
    reader.storage_data[MetadataIndex("missing", (0,))] = hf_storage._HFStorageInfo(
        relative_path=shard, shape=(2,), dtype=tp.float32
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


def test_a_shape_mismatch_is_reported(tmp_path, monkeypatch):
    reader = HuggingFaceStorageReader(str(tmp_path))
    reader.storage_data[MetadataIndex("weight", (0, 0))] = hf_storage._HFStorageInfo(
        relative_path="shard", shape=(2, 3), dtype=tp.float32
    )
    monkeypatch.setattr(
        hf_storage, "_load_native", lambda path: {"weight": tp.zeros(2, 3)}
    )
    planner = _Planner()
    planner.resolve_tensor = lambda request: tp.zeros(5)

    with pytest.raises(AssertionError, match="mismatch sizes"):
        reader.read_data(LoadPlan(items=[read_request()]), planner)


def test_a_tensor_request_against_other_data_is_reported(tmp_path, monkeypatch):
    reader = HuggingFaceStorageReader(str(tmp_path))
    reader.storage_data[MetadataIndex("weight", (0, 0))] = hf_storage._HFStorageInfo(
        relative_path="shard", shape=(2, 3), dtype=tp.float32
    )
    monkeypatch.setattr(
        hf_storage, "_load_native", lambda path: {"weight": b"bytes"}
    )

    with pytest.raises(TypeError, match="is not a tensor"):
        reader.read_data(LoadPlan(items=[read_request()]), _Planner())


def test_a_byte_request_receives_a_stream(tmp_path, monkeypatch):
    reader = HuggingFaceStorageReader(str(tmp_path))
    reader.storage_data[MetadataIndex("blob", (0,))] = hf_storage._HFStorageInfo(
        relative_path="shard", shape=(3,), dtype=tp.uint8
    )
    monkeypatch.setattr(
        hf_storage, "_load_native", lambda path: {"blob": b"raw"}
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

    assert planner.bytes_requests == [("blob", b"raw")]
