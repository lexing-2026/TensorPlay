"""Filesystem checkpoint storage: loaders, transforms and streaming reads.

The writer/reader round trip is exercised end to end, while the finer pieces
(document serialization, byte slicing and the in-flight tensor loaders) are
driven directly with hand-built plans.
"""

import io
import pickle
import queue
import threading
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint.default_planner import (
    DefaultLoadPlanner,
    DefaultSavePlanner,
)
from tensorplay.distributed.checkpoint.filesystem import (
    FileSystem,
    FileSystemReader,
    FileSystemWriter,
    SerializationFormat,
    _StorageInfo,
    _StoragePrefix,
    _StorageReaderTransforms,
    _StorageWriterTransforms,
    _OverlappingCpuLoader,
    _SerialCpuLoader,
    _item_size,
    _narrow_tensor,
    _split_by_size_and_type,
    _write_files_from_queue,
    _write_item,
)
from tensorplay.distributed.checkpoint.metadata import (
    ChunkStorageMetadata,
    Metadata,
    MetadataIndex,
    StorageMeta,
    TensorProperties,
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
from tensorplay.distributed.checkpoint.storage import WriteResult


def tensor_item(name, shape=(2, 3), dtype=tp.float64, index=0):
    return WriteItem(
        MetadataIndex(name, (0, 0), index),
        WriteItemType.TENSOR,
        None,
        TensorWriteData(
            ChunkStorageMetadata((0, 0), tuple(shape)),
            TensorProperties(dtype=dtype),
            tuple(shape),
        ),
    )


def byte_item(name, size=5):
    return WriteItem(MetadataIndex(name), WriteItemType.BYTE_IO, BytesIOWriteData(size))


# --- storage documents -----------------------------------------------------


def test_storage_info_drops_missing_transform_lists_when_pickled():
    info = _StorageInfo("__0_0.distcp", 4, 8, None)

    assert info.__getstate__() == {
        "relative_path": "__0_0.distcp",
        "offset": 4,
        "length": 8,
    }


def test_storage_info_keeps_transform_descriptors_when_present():
    info = _StorageInfo("f", 0, 1, ["gzip"])

    assert info.__getstate__()["transform_descriptors"] == ["gzip"]


def test_storage_prefix_carries_the_rank_prefix():
    assert _StoragePrefix("__3_").prefix == "__3_"


# --- serial tensor loading -------------------------------------------------


def test_serial_loader_resolves_items_in_order():
    loader = _SerialCpuLoader(lambda item: item)
    first = tp.arange(3, dtype=tp.float32)
    second = tp.arange(2, dtype=tp.float32)
    loader.add(12, first)
    loader.add(8, second)

    loaded = list(loader.values())

    assert [value.tolist() for value, _ in loaded] == [[0.0, 1.0, 2.0], [0.0, 1.0]]
    assert [item for _, item in loaded] == [first, second]


def test_serial_loader_moves_values_to_the_cpu():
    loader = _SerialCpuLoader(lambda item: item)
    loader.add(1, tp.arange(2))

    value, _ = next(loader.values())

    assert value.device.type == "cpu"


def test_serial_loader_clones_values_with_a_foreign_storage():
    class Fake:
        dtype = SimpleNamespace(itemsize=4)

        def detach(self):
            return self

        def to(self, device):
            return self

        def numel(self):
            return 2

        def untyped_storage(self):
            return SimpleNamespace(size=lambda: 0)

        def clone(self):
            return "cloned"

    loader = _SerialCpuLoader(lambda item: item)
    loader.add(8, Fake())

    assert next(loader.values())[0] == "cloned"


def test_serial_loader_keeps_values_with_matching_storage():
    class Fake:
        dtype = SimpleNamespace(itemsize=4)

        def detach(self):
            return self

        def to(self, device):
            return self

        def numel(self):
            return 2

        def untyped_storage(self):
            return SimpleNamespace(size=lambda: 8)

        def clone(self):
            return "cloned"

    loader = _SerialCpuLoader(lambda item: item)
    fake = Fake()
    loader.add(8, fake)

    assert next(loader.values())[0] is fake


def test_serial_loading_is_immediate():
    loader = _SerialCpuLoader(lambda item: item)

    assert loader.start_loading() is None


# --- overlapping tensor loading --------------------------------------------


def _sized(value, size):
    return size, value


def test_overlapping_loader_reports_completion():
    loader = _OverlappingCpuLoader(lambda item: item, inflight_threshhold=1)

    assert loader._done is True
    loader.add(4, tp.arange(1, dtype=tp.float32))

    assert loader._done is False


def test_overlapping_loader_rejects_items_added_after_starting():
    loader = _OverlappingCpuLoader(lambda item: item)
    loader.add(4, tp.arange(1, dtype=tp.float32))
    loader.start_loading()

    with pytest.raises(RuntimeError, match="cannot add items after loading started"):
        loader.add(4, tp.arange(1, dtype=tp.float32))


def test_overlapping_loader_sorts_items_by_size():
    loader = _OverlappingCpuLoader(lambda item: item)
    loader.add(8, tp.full((2,), 2.0))
    loader.add(1, tp.full((1,), 1.0))

    values = [value.tolist() for value, _ in loader.values()]

    assert values == [[1.0], [2.0, 2.0]]


def test_overlapping_loader_drains_when_the_threshold_is_reached():
    loader = _OverlappingCpuLoader(lambda item: item, inflight_threshhold=8)
    for index in range(3):
        loader.add(4, tp.full((1,), float(index)))

    loaded = list(loader.values())

    assert len(loaded) == 3
    assert loader._in_flight_data == 0
    assert loader._current_items == loader._current_items.__class__()


def test_overlapping_loader_with_a_zero_threshold_streams_everything():
    loader = _OverlappingCpuLoader(lambda item: item, inflight_threshhold=0)
    loader.add(4, tp.full((1,), 1.0))
    loader.add(4, tp.full((1,), 2.0))

    loaded = list(loader.values())

    assert [value.tolist() for value, _ in loaded] == [[1.0], [2.0]]


def test_overlapping_loading_can_only_start_once():
    loader = _OverlappingCpuLoader(lambda item: item, inflight_threshhold=10)
    loader.add(4, tp.full((1,), 1.0))
    loader.start_loading()
    loader.start_loading()

    assert loader._started is True


def test_overlapping_loader_cannot_finish_early():
    loader = _OverlappingCpuLoader(lambda item: item)
    loader.add(4, tp.full((1,), 1.0))

    with pytest.raises(AssertionError, match="must be loaded before finishing"):
        loader._finish()


# --- stream transforms -----------------------------------------------------


class _RecordingExtension:
    def __init__(self, name, log):
        self.name = name
        self.log = log

    def transform_to(self, stream):
        self.log.append(("to", self.name))
        return _Wrapper(stream, self.name)

    def transform_from(self, stream):
        self.log.append(("from", self.name))
        return _Wrapper(stream, self.name)

    def get_descriptor(self):
        return self.name


class _Wrapper(io.IOBase):
    def __init__(self, raw, name):
        self.raw = raw
        self.name = name

    def write(self, data):
        return self.raw.write(data)

    def read(self, size=-1):
        return self.raw.read(size)

    def flush(self):
        self.raw.flush()


def test_writer_transforms_wrap_the_stream_and_reverse_descriptors():
    log = []
    writer = _StorageWriterTransforms(
        [_RecordingExtension("one", log), _RecordingExtension("two", log)]
    )
    raw = io.BytesIO()

    stream, descriptors = writer.transform_save_stream(None, raw)
    stream.write(b"payload")
    stream.flush()

    assert descriptors == ["two", "one"]
    assert log == [("to", "one"), ("to", "two")]
    assert isinstance(stream, _Wrapper)
    assert raw.getvalue() == b"payload"


def test_writer_transforms_without_extensions_keep_the_stream_open():
    writer = _StorageWriterTransforms()
    raw = io.BytesIO()

    stream, descriptors = writer.transform_save_stream(None, raw)
    stream.write(b"payload")
    stream.close()

    assert descriptors == []
    assert raw.closed is False
    assert raw.getvalue() == b"payload"


def test_writer_transform_wrapper_reports_writability():
    stream, _ = _StorageWriterTransforms().transform_save_stream(None, io.BytesIO())

    assert stream.writable() is True
    assert stream.writeable() is True


def test_reader_transforms_apply_descriptors_in_order():
    log = []

    class Registry:
        def from_descriptor_list(self, descriptors):
            return [_RecordingExtension(name, log) for name in descriptors]

    transforms = _StorageReaderTransforms(Registry())

    stream = transforms.transform_load_stream(None, ["one", "two"], io.BytesIO(b"x"))

    assert log == [("from", "one"), ("from", "two")]
    assert isinstance(stream, _Wrapper)
    assert stream.name == "two"


# --- item writing ----------------------------------------------------------


def test_writing_byte_items_requires_a_byte_buffer(tmp_path):
    path = tmp_path / "data.bin"

    with FileSystem().create_stream(path, "wb") as stream:
        with pytest.raises(TypeError, match="require a byte stream"):
            _write_item(
                _StorageWriterTransforms(), stream, b"bytes", byte_item("blob"), "key"
            )


def test_writing_byte_items_records_offsets_and_lengths(tmp_path):
    path = tmp_path / "data.bin"
    first = byte_item("first")
    second = byte_item("second")

    with FileSystem().create_stream(path, "wb") as stream:
        one = _write_item(
            _StorageWriterTransforms(), stream, io.BytesIO(b"abc"), first, "key"
        )
        two = _write_item(
            _StorageWriterTransforms(), stream, io.BytesIO(b"de"), second, "key"
        )

    assert one.size_in_bytes == 3
    assert one.storage_data.offset == 0
    assert two.storage_data.offset == 3
    assert two.storage_data.length == 2
    assert one.storage_data.relative_path == "key"


def test_writing_tensor_items_persists_a_loadable_tensor(tmp_path):
    path = tmp_path / "data.bin"
    value = tp.arange(4, dtype=tp.float32)
    item = WriteItem(
        MetadataIndex("w", (0,), 0),
        WriteItemType.SHARD,
        None,
        TensorWriteData(
            ChunkStorageMetadata((0,), (4,)),
            TensorProperties(dtype=tp.float32),
            (4,),
        ),
    )

    with FileSystem().create_stream(path, "wb") as stream:
        result = _write_item(
            _StorageWriterTransforms(), stream, value, item, "key"
        )

    assert result.size_in_bytes > 0
    with FileSystem().create_stream(path, "rb") as stream:
        stream.seek(result.storage_data.offset)
        loaded = tp.load(io.BytesIO(stream.read(result.storage_data.length)))
    assert loaded.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_writing_with_transforms_records_the_descriptors():
    log = []
    transforms = _StorageWriterTransforms([_RecordingExtension("zip", log)])

    result = _write_item(
        transforms, io.BytesIO(), io.BytesIO(b"x"), byte_item("blob"), "key"
    )

    assert result.storage_data.transform_descriptors == ["zip"]


# --- queue driven writing --------------------------------------------------


def test_writing_from_a_queue_emits_results(tmp_path):
    filesystem = FileSystem()
    file_queue = queue.Queue()
    result_queue = queue.Queue()
    path = tmp_path / "data.bin"
    file_queue.put((path, "key", [byte_item("blob", 4)]))

    class Planner:
        def resolve_data(self, item):
            return io.BytesIO(b"data")

    _write_files_from_queue(
        filesystem.create_stream,
        file_queue,
        result_queue,
        Planner(),
        _StorageWriterTransforms(),
        0,
        False,
        1,
    )

    results = result_queue.get_nowait()
    assert len(results) == 1
    assert results[0].storage_data.relative_path == "key"
    assert results[0].size_in_bytes == 4
    assert path.read_bytes() == b"data"


def test_writing_from_an_empty_queue_returns_immediately(tmp_path):
    file_queue = queue.Queue()
    result_queue = queue.Queue()

    _write_files_from_queue(
        FileSystem().create_stream,
        file_queue,
        result_queue,
        SimpleNamespace(resolve_data=lambda item: item),
        _StorageWriterTransforms(),
        0,
        False,
        1,
    )

    assert result_queue.empty()


# --- writer configuration and plans ----------------------------------------


def test_thread_count_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="thread_count must be positive"):
        FileSystemWriter(tmp_path / "checkpoint", thread_count=0)


def test_local_plans_for_non_collective_writes_get_a_rank_prefix(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")
    writer.set_up_storage_writer(True, use_collectives=False)

    plan = writer.prepare_local_plan(SavePlan([byte_item("blob")]))

    assert plan.storage_data == _StoragePrefix("__0_")


def test_local_plans_for_collective_writes_keep_storage_data(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")
    writer.set_up_storage_writer(True)

    plan = writer.prepare_local_plan(SavePlan([byte_item("blob")]))

    assert plan.storage_data is None


def test_local_plans_reject_non_save_plans(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")

    with pytest.raises(TypeError, match="plan must be a SavePlan"):
        writer.prepare_local_plan(object())


def test_global_plans_gain_indexed_prefixes(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")
    plans = [SavePlan([]), SavePlan([], storage_data=_StoragePrefix("__keep_"))]

    global_plans = writer.prepare_global_plan(plans)

    assert global_plans[0].storage_data == _StoragePrefix("__0_")
    assert global_plans[1].storage_data == _StoragePrefix("__keep_")


def test_global_plans_reject_other_types(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")

    with pytest.raises(TypeError, match="list of SavePlan"):
        writer.prepare_global_plan([object()])
    with pytest.raises(TypeError, match="list of SavePlan"):
        writer.prepare_global_plan("plans")


def test_existing_checkpoints_are_preserved_without_overwrite(tmp_path):
    path = tmp_path / "checkpoint"
    first = FileSystemWriter(path)
    first.set_up_storage_writer(True)
    first.finish(Metadata({}), [])

    second = FileSystemWriter(path, overwrite=False)
    with pytest.raises(FileExistsError, match="checkpoint already exists"):
        second.set_up_storage_writer(True)


def test_aborting_removes_tracked_files(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")
    writer.set_up_storage_writer(True)
    data_path = tmp_path / "checkpoint" / "__0_0.distcp"
    data_path.write_bytes(b"data")
    writer._written_files.add("__0_0.distcp")

    writer.abort()

    assert data_path.exists() is False
    assert writer._written_files == set()


def test_aborting_a_committed_writer_keeps_files(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")
    writer.set_up_storage_writer(True)
    data_path = tmp_path / "checkpoint" / "__0_0.distcp"
    data_path.write_bytes(b"data")
    writer._written_files.add("__0_0.distcp")
    writer.mark_committed()

    writer.abort()

    assert data_path.exists() is True


def test_finishing_records_storage_metadata(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")
    writer.set_up_storage_writer(True)
    metadata = Metadata({"blob": None})
    result = WriteResult(
        MetadataIndex("blob"),
        4,
        _StorageInfo("__0_0.distcp", 0, 4),
    )

    writer.finish(metadata, [[result]])

    assert metadata.version == "1.0.0"
    assert metadata.storage_data[MetadataIndex("blob")].length == 4
    assert metadata.storage_meta.checkpoint_id == writer.checkpoint_id
    assert writer._committed is True
    assert (tmp_path / "checkpoint" / ".metadata").exists()


def test_resetting_a_writer_clears_transient_state(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")
    writer.set_up_storage_writer(True)
    writer._data_name = "stale"
    previous = writer.save_id
    writer._written_files.add("stale")
    writer._committed = True

    writer.reset()

    assert writer._data_name is None
    assert writer._written_files == set()
    assert writer._committed is False
    assert writer.save_id != previous


def test_staging_disables_copy_ahead(tmp_path):
    writer = FileSystemWriter(tmp_path / "checkpoint")
    writer.per_thread_copy_ahead = 10

    staged = writer.stage({"a": tp.arange(3, dtype=tp.float32)})

    assert writer.per_thread_copy_ahead == 0
    assert staged["a"].tolist() == [0.0, 1.0, 2.0]


# --- reader configuration ---------------------------------------------------


def test_reader_metadata_paths_use_rank_prefixes(tmp_path):
    reader = FileSystemReader(tmp_path / "checkpoint")

    assert reader._get_metadata_path() == tmp_path / "checkpoint" / ".metadata"
    assert reader._get_metadata_path(2) == tmp_path / "checkpoint" / "__2.metadata"


def test_reader_configuration_records_rank_and_storage(tmp_path):
    reader = FileSystemReader(tmp_path / "checkpoint")
    metadata = Metadata({}, storage_data={"a": "b"})

    reader.set_up_storage_reader(metadata, True, rank=3, use_collectives=False)

    assert reader._rank == 3
    assert reader._use_collectives is False
    assert reader.storage_data == {"a": "b"}


def test_reader_configuration_rejects_non_dictionary_storage(tmp_path):
    reader = FileSystemReader(tmp_path / "checkpoint")

    with pytest.raises(AssertionError, match="must be a dictionary"):
        reader.set_up_storage_reader(Metadata({}, storage_data=[]), True)


def test_reader_local_plans_must_be_load_plans(tmp_path):
    reader = FileSystemReader(tmp_path / "checkpoint")

    assert isinstance(reader.prepare_local_plan(LoadPlan([])), LoadPlan)
    with pytest.raises(TypeError, match="plan must be a LoadPlan"):
        reader.prepare_local_plan(object())


def test_reader_global_plans_must_be_load_plan_lists(tmp_path):
    reader = FileSystemReader(tmp_path / "checkpoint")
    plans = [LoadPlan([])]

    assert reader.prepare_global_plan(plans) is plans
    with pytest.raises(TypeError, match="list of LoadPlan"):
        reader.prepare_global_plan([object()])
    with pytest.raises(TypeError, match="list of LoadPlan"):
        reader.prepare_global_plan("plans")


def test_reader_data_requires_a_load_plan(tmp_path):
    reader = FileSystemReader(tmp_path / "checkpoint")

    with pytest.raises(TypeError, match="plan must be a LoadPlan"):
        reader.read_data(object(), DefaultLoadPlanner())


def test_reader_rejects_unknown_storage_entry_types(tmp_path):
    reader = FileSystemReader(tmp_path / "checkpoint")
    item = ReadItem(
        LoadItemType.BYTE_IO,
        MetadataIndex("blob"),
        (),
        MetadataIndex("blob"),
        (),
        (),
    )

    with pytest.raises(TypeError, match="invalid type"):
        reader._read_planned_data(
            LoadPlan([item]), DefaultLoadPlanner(), {MetadataIndex("blob"): "stale"}
        )


def test_reader_metadata_missing_file_is_reported(tmp_path):
    reader = FileSystemReader(tmp_path / "missing")

    with pytest.raises(FileNotFoundError, match="metadata not found"):
        reader.read_metadata()


def test_reader_adds_a_load_id_when_metadata_has_none(tmp_path):
    path = tmp_path / "checkpoint"
    path.mkdir()
    metadata = Metadata({"blob": None}, storage_meta=None)
    with FileSystem().create_stream(path / ".metadata", "wb") as stream:
        pickle.dump(metadata, stream)
    reader = FileSystemReader(path)

    loaded = reader.read_metadata()

    assert loaded.storage_meta.load_id == reader.load_id


def test_reader_replaces_the_load_id_of_existing_metadata(tmp_path):
    path = tmp_path / "checkpoint"
    path.mkdir()
    metadata = Metadata({"blob": None}, storage_meta=StorageMeta(load_id="old"))
    with FileSystem().create_stream(path / ".metadata", "wb") as stream:
        pickle.dump(metadata, stream)
    reader = FileSystemReader(path)

    loaded = reader.read_metadata()

    assert loaded.storage_meta.load_id == reader.load_id
    assert loaded.storage_meta.load_id != "old"


def test_resetting_a_reader_clears_loaded_state(tmp_path):
    reader = FileSystemReader(tmp_path / "checkpoint")
    reader._metadata = Metadata({})
    reader.storage_data = {"a": "b"}
    reader._rank = 4
    reader._use_collectives = False
    previous = reader.load_id

    reader.reset()

    assert reader._metadata is None
    assert reader.storage_data == {}
    assert reader._rank == 0
    assert reader._use_collectives is True
    assert reader.load_id != previous


# --- end-to-end round trips ------------------------------------------------


def _write_checkpoint(path, state):
    writer = FileSystemWriter(path)
    writer.set_up_storage_writer(True)
    planner = DefaultSavePlanner()
    planner.set_up_planner(state)
    local = writer.prepare_local_plan(planner.create_local_plan())
    plans, metadata = planner.create_global_plan([local])
    plan = writer.prepare_global_plan(plans)[0]
    results = writer.write_data(plan, planner).result()
    writer.finish(metadata, [results])
    return metadata


def test_tensor_and_byte_values_survive_a_round_trip(tmp_path):
    path = tmp_path / "checkpoint"
    state = {
        "block": {"weight": tp.arange(6, dtype=tp.float32).reshape(2, 3)},
        "meta": {"epoch": 7},
    }
    _write_checkpoint(path, state)

    reader = FileSystemReader(path)
    metadata = reader.read_metadata()
    reader.set_up_storage_reader(metadata, True)
    target = {
        "block": {"weight": tp.zeros(2, 3)},
        "meta": {"epoch": 0},
    }
    planner = DefaultLoadPlanner()
    planner.set_up_planner(target, metadata)

    reader.read_data(planner.create_local_plan(), planner).result()

    assert target["block"]["weight"].tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert target["meta"] == {"epoch": 7}


def test_reading_a_shard_only_copies_the_requested_window(tmp_path):
    path = tmp_path / "checkpoint"
    state = {"a": tp.arange(6, dtype=tp.float32)}
    _write_checkpoint(path, state)

    reader = FileSystemReader(path)
    metadata = reader.read_metadata()
    reader.set_up_storage_reader(metadata, True)
    target = {"a": tp.zeros(6)}

    class WindowPlanner(DefaultLoadPlanner):
        def resolve_tensor(self, item):
            return target["a"][2:4]

    planner = WindowPlanner()
    planner.set_up_planner(target, metadata)
    full_plan = planner.create_local_plan()
    storage_index = full_plan.items[0].storage_index
    window = ReadItem(
        LoadItemType.TENSOR,
        MetadataIndex("a", (2,), 0),
        (2,),
        storage_index,
        (2,),
        (2,),
    )
    reader.read_data(LoadPlan([window]), planner).result()

    assert target["a"].tolist() == [0.0, 0.0, 2.0, 3.0, 0.0, 0.0]


def test_reader_reports_shape_mismatches(tmp_path):
    path = tmp_path / "checkpoint"
    _write_checkpoint(path, {"a": tp.arange(4, dtype=tp.float32)})

    reader = FileSystemReader(path)
    metadata = reader.read_metadata()
    reader.set_up_storage_reader(metadata, True)
    planner = DefaultLoadPlanner()
    planner.set_up_planner({"a": tp.zeros(4)}, metadata)
    plan = planner.create_local_plan()

    class WrongShapePlanner:
        def resolve_tensor(self, item):
            return tp.zeros(2)

        def load_bytes(self, item, value):
            raise AssertionError("no byte items expected")

    with pytest.raises(AssertionError, match="has shape"):
        reader.read_data(plan, WrongShapePlanner())


def test_round_trip_through_separate_files_per_item(tmp_path):
    path = tmp_path / "checkpoint"
    writer = FileSystemWriter(path, single_file_per_rank=False)
    writer.set_up_storage_writer(True)
    state = {"a": tp.arange(4, dtype=tp.float32), "b": tp.arange(2, dtype=tp.float32)}
    planner = DefaultSavePlanner()
    planner.set_up_planner(state)
    local = writer.prepare_local_plan(planner.create_local_plan())
    plans, metadata = planner.create_global_plan([local])
    plan = writer.prepare_global_plan(plans)[0]
    results = writer.write_data(plan, planner).result()
    writer.finish(metadata, [results])

    reader = FileSystemReader(path)
    metadata = reader.read_metadata()
    reader.set_up_storage_reader(metadata, True)
    target = {"a": tp.zeros(4), "b": tp.zeros(2)}
    load_planner = DefaultLoadPlanner()
    load_planner.set_up_planner(target, metadata)
    reader.read_data(load_planner.create_local_plan(), load_planner).result()

    assert target["a"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert target["b"].tolist() == [0.0, 1.0]
