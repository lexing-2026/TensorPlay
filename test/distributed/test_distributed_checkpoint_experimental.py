"""Experimental synchronous checkpoint barriers, reader and writer."""

from concurrent.futures import Future

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint._experimental import barriers
from tensorplay.distributed.checkpoint._experimental.checkpoint_reader import (
    CheckpointReader,
)
from tensorplay.distributed.checkpoint._experimental.checkpoint_writer import (
    CheckpointWriter,
    CheckpointWriterConfig,
    WriterHook,
)
from tensorplay.distributed.checkpoint._experimental.checkpointer import (
    AsyncCheckpointer,
    Checkpointer,
    SyncCheckpointer,
)
from tensorplay.distributed.checkpoint._experimental.types import RankInfo


def rank_info(rank=0, world=1):
    return RankInfo(rank, world)


# --- barrier registry ------------------------------------------------------

def test_known_barriers_are_registered():
    assert barriers.BARRIER_REGISTRY["dist_barrier"] is barriers.DistBarrier
    assert barriers.BARRIER_REGISTRY["tcp_store"] is barriers.TCPStoreBarrier


def test_no_barrier_type_yields_none():
    assert barriers.create_barrier_from_config(barriers.BarrierConfig()) is None


def test_an_unknown_barrier_type_is_rejected():
    with pytest.raises(ValueError, match="unknown barrier type"):
        barriers.create_barrier_from_config(
            barriers.BarrierConfig(barrier_type="missing")
        )


def test_a_barrier_without_a_process_group_is_rejected():
    with pytest.raises(AssertionError, match="process group"):
        barriers.DistBarrier()


def test_the_barrier_base_class_is_abstract():
    with pytest.raises(TypeError):
        barriers.Barrier()


def test_a_custom_barrier_can_be_registered():
    @barriers.register_barrier
    class Custom(barriers.Barrier):
        barrier_type = "custom"

        def __init__(self, label=""):
            self.label = label

        def execute_barrier(self):
            pass

    try:
        created = barriers.create_barrier_from_config(
            barriers.BarrierConfig(barrier_type="custom", barrier_args={"label": "x"})
        )
        assert isinstance(created, Custom)
        assert created.label == "x"
    finally:
        barriers.BARRIER_REGISTRY.pop("custom", None)


def test_barrier_config_gets_an_independent_argument_dict():
    first = barriers.BarrierConfig()
    second = barriers.BarrierConfig()

    first.barrier_args["a"] = 1

    assert second.barrier_args == {}


# --- checkpoint writer -----------------------------------------------------

def test_a_non_positive_timeout_is_rejected():
    with pytest.raises(ValueError, match="must be positive"):
        CheckpointWriter(CheckpointWriterConfig(0), rank_info())


def test_invalid_rank_information_is_rejected():
    with pytest.raises(ValueError, match="rank information"):
        CheckpointWriter(CheckpointWriterConfig(), rank_info(rank=-1))
    with pytest.raises(ValueError, match="rank information"):
        CheckpointWriter(CheckpointWriterConfig(), rank_info(rank=2, world=2))


def test_the_path_must_be_path_like(tmp_path):
    writer = CheckpointWriter(CheckpointWriterConfig(), rank_info())

    with pytest.raises(TypeError, match="path-like"):
        writer.write(3, {})


def test_the_state_dict_must_be_a_dictionary(tmp_path):
    writer = CheckpointWriter(CheckpointWriterConfig(), rank_info())

    with pytest.raises(TypeError, match="must be a dictionary"):
        writer.write(tmp_path, [1, 2])


def test_writing_produces_one_rank_file(tmp_path):
    writer = CheckpointWriter(CheckpointWriterConfig(), rank_info(rank=1, world=2))

    writer.write(tmp_path, {"w": tp.ones(2)})

    assert [path.name for path in tmp_path.iterdir()] == ["checkpoint_1.pt"]


def test_a_written_file_can_be_loaded_back(tmp_path):
    writer = CheckpointWriter(CheckpointWriterConfig(), rank_info())

    writer.write(tmp_path, {"w": tp.ones(2)})

    assert tp.load(tmp_path / "checkpoint_0.pt")["w"].tolist() == [1.0, 1.0]


def test_a_failing_save_leaves_no_temporary_file(tmp_path, monkeypatch):
    def boom(state_dict, path):
        raise RuntimeError("boom")

    monkeypatch.setattr(tp, "save", boom)
    writer = CheckpointWriter(CheckpointWriterConfig(), rank_info())

    with pytest.raises(RuntimeError, match="boom"):
        writer.write(tmp_path, {"w": tp.ones(2)})

    assert list(tmp_path.iterdir()) == []


def test_hooks_run_around_the_barrier(tmp_path):
    events = []

    class Hook(WriterHook):
        def pre_commit(self, path, **kwargs):
            events.append(("pre", path, kwargs))

        def post_commit(self, path, **kwargs):
            events.append(("post", path, kwargs))

    class Barrier(barriers.Barrier):
        def __init__(self):
            pass

        def execute_barrier(self):
            events.append(("barrier",))

    writer = CheckpointWriter(
        CheckpointWriterConfig(), rank_info(), Barrier(), Hook()
    )

    writer.write(tmp_path, {}, tag="value")

    assert [event[0] for event in events] == ["pre", "barrier", "post"]
    assert events[0][2] == {"tag": "value"}


def test_a_closed_writer_rejects_new_writes(tmp_path):
    writer = CheckpointWriter(CheckpointWriterConfig(), rank_info())
    writer.close()

    with pytest.raises(RuntimeError, match="closed"):
        writer.write(tmp_path, {})


def test_closing_twice_is_harmless():
    writer = CheckpointWriter(CheckpointWriterConfig(), rank_info())

    writer.close()
    writer.close()


def test_the_base_writer_hook_is_abstract():
    with pytest.raises(TypeError):
        WriterHook()


# --- checkpoint reader -----------------------------------------------------

def test_a_missing_rank_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        CheckpointReader(rank_info()).read(str(tmp_path))


def test_non_dictionary_contents_are_rejected(tmp_path):
    tp.save([1, 2], tmp_path / "checkpoint_0.pt")

    with pytest.raises(TypeError, match="must be a dictionary"):
        CheckpointReader(rank_info()).read(str(tmp_path))


def test_reading_without_a_target_returns_the_contents(tmp_path):
    tp.save({"w": tp.ones(2)}, tmp_path / "checkpoint_0.pt")

    loaded, missing = CheckpointReader(rank_info()).read(str(tmp_path))

    assert loaded["w"].tolist() == [1.0, 1.0]
    assert missing == []


def test_reading_copies_into_the_target(tmp_path):
    tp.save({"w": tp.ones(2)}, tmp_path / "checkpoint_0.pt")
    target = {"w": tp.zeros(2)}

    loaded, missing = CheckpointReader(rank_info()).read(str(tmp_path), target)

    assert loaded is target
    assert target["w"].tolist() == [1.0, 1.0]
    assert missing == []


def test_absent_target_keys_are_reported(tmp_path):
    tp.save({"w": tp.ones(2)}, tmp_path / "checkpoint_0.pt")
    target = {"w": tp.zeros(2), "extra": tp.zeros(1)}

    _, missing = CheckpointReader(rank_info()).read(str(tmp_path), target)

    assert missing == ["extra"]


def test_a_shape_mismatch_is_rejected(tmp_path):
    tp.save({"w": tp.ones(2)}, tmp_path / "checkpoint_0.pt")

    with pytest.raises(ValueError, match="shape/dtype"):
        CheckpointReader(rank_info()).read(str(tmp_path), {"w": tp.zeros(3)})


def test_an_incompatible_target_type_is_rejected(tmp_path):
    tp.save({"w": tp.ones(2)}, tmp_path / "checkpoint_0.pt")

    with pytest.raises(TypeError, match="incompatible type"):
        CheckpointReader(rank_info()).read(str(tmp_path), {"w": 3})


def test_nested_dictionaries_are_copied_recursively(tmp_path):
    tp.save({"a": {"b": tp.ones(2)}}, tmp_path / "checkpoint_0.pt")
    target = {"a": {"b": tp.zeros(2)}}

    CheckpointReader(rank_info()).read(str(tmp_path), target)

    assert target["a"]["b"].tolist() == [1.0, 1.0]


def test_sequences_are_copied_elementwise(tmp_path):
    tp.save(
        {"values": [tp.ones(1), tp.full((1,), 2.0)]},
        tmp_path / "checkpoint_0.pt",
    )
    target = {"values": [tp.zeros(1), tp.zeros(1)]}

    CheckpointReader(rank_info()).read(str(tmp_path), target)

    assert [item.tolist() for item in target["values"]] == [[1.0], [2.0]]


def test_a_short_sequence_reports_missing_entries(tmp_path):
    tp.save({"values": [tp.ones(1)]}, tmp_path / "checkpoint_0.pt")
    target = {"values": [tp.zeros(1), tp.zeros(1)]}

    _, missing = CheckpointReader(rank_info()).read(str(tmp_path), target)

    assert missing == ["values[1]"]


def test_scalars_are_compared_for_equality(tmp_path):
    tp.save({"value": 3}, tmp_path / "checkpoint_0.pt")

    loaded, missing = CheckpointReader(rank_info()).read(
        str(tmp_path), {"value": 3}
    )

    assert loaded == {"value": 3}
    assert missing == []


# --- synchronous checkpointer ---------------------------------------------

class _Writer:
    def __init__(self):
        self.writes = []
        self.closed = False

    def write(self, path, state_dict, **kwargs):
        self.writes.append((path, state_dict, kwargs))

    def close(self):
        self.closed = True


class _Reader:
    def __init__(self, loaded, missing=()):
        self.loaded = loaded
        self.missing = list(missing)
        self.reads = []

    def read(self, path, state_dict=None, **kwargs):
        self.reads.append((path, state_dict, kwargs))
        return self.loaded, self.missing


def test_the_sync_checkpointer_delegates_saving(tmp_path):
    writer = _Writer()
    checkpointer = SyncCheckpointer(writer, _Reader({}))

    checkpointer.save(str(tmp_path), {"w": 1}, tag="x")

    assert writer.writes == [(str(tmp_path), {"w": 1}, {"tag": "x"})]


def test_the_sync_checkpointer_returns_loaded_state():
    reader = _Reader({"w": tp.ones(1)})
    checkpointer = SyncCheckpointer(_Writer(), reader)

    loaded = checkpointer.load("path", default_map_location="cpu")

    assert loaded["w"].tolist() == [1.0]
    assert reader.reads[0][2] == {"map_location": "cpu"}


def test_strict_loading_rejects_missing_keys():
    checkpointer = SyncCheckpointer(_Writer(), _Reader({}, missing=["w"]))

    with pytest.raises(RuntimeError, match="missing keys"):
        checkpointer.load("path", strict=True)


def test_closing_the_sync_checkpointer_closes_the_writer():
    writer = _Writer()
    SyncCheckpointer(writer, _Reader({})).close()

    assert writer.closed is True


def test_the_checkpointer_base_is_abstract():
    with pytest.raises(TypeError):
        Checkpointer()


# --- asynchronous checkpointer --------------------------------------------

class _Stager:
    def __init__(self):
        self.closed = False

    def stage(self, state_dict):
        return {"staged": state_dict}

    def close(self):
        self.closed = True


class _Process:
    def __init__(self):
        self.writes = []
        self.closed = False

    def write(self, path, stage_future, **kwargs):
        future = Future()
        future.set_result((path, stage_future))
        self.writes.append((path, kwargs))
        return future

    def close(self):
        self.closed = True


def test_the_async_checkpointer_stages_and_writes():
    stager = _Stager()
    process = _Process()
    checkpointer = AsyncCheckpointer(stager, process, _Reader({}))

    stage_future, write_future = checkpointer.save("path", {"w": 1}, tag="x")

    assert stage_future.result() == {"staged": {"w": 1}}
    write_future.result()
    assert process.writes == [("path", {"tag": "x"})]
    checkpointer.close()


def test_an_async_stage_may_already_be_a_future():
    class FutureStager(_Stager):
        def stage(self, state_dict):
            future = Future()
            future.set_result(state_dict)
            return future

    checkpointer = AsyncCheckpointer(FutureStager(), _Process(), _Reader({}))

    stage_future, write_future = checkpointer.save("path", {"w": 1})

    assert stage_future.result() == {"w": 1}
    write_future.result()
    checkpointer.close()


def test_a_closed_async_checkpointer_rejects_saves():
    checkpointer = AsyncCheckpointer(_Stager(), _Process(), _Reader({}))
    checkpointer.close()

    with pytest.raises(RuntimeError, match="closed"):
        checkpointer.save("path", {})


def test_closing_an_async_checkpointer_is_idempotent():
    stager = _Stager()
    process = _Process()
    checkpointer = AsyncCheckpointer(stager, process, _Reader({}))

    checkpointer.close()
    checkpointer.close()

    assert stager.closed is True
    assert process.closed is True


def test_the_async_checkpointer_reads_through_the_reader():
    reader = _Reader({"w": tp.ones(1)})
    checkpointer = AsyncCheckpointer(_Stager(), _Process(), reader)
    try:
        assert checkpointer.load("path")["w"].tolist() == [1.0]
    finally:
        checkpointer.close()
