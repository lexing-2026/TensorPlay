"""Saving logic for distributed checkpoints."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint import state_dict_saver as saver
from tensorplay.distributed.checkpoint.metadata import Metadata


# --- value classification --------------------------------------------------

class DistributedLike:
    def __init__(self):
        self.device_mesh = object()
        self.placements = object()

    def to_local(self):
        return None


def test_distributed_values_need_mesh_placements_and_local_access():
    assert saver._is_distributed_tensor(DistributedLike()) is True
    assert saver._is_distributed_tensor(SimpleNamespace(device_mesh=object())) is False
    assert saver._is_distributed_tensor(object()) is False


class ShardMeta:
    def __init__(self, offsets, sizes):
        self.shard_offsets = offsets
        self.shard_sizes = sizes


class Shard:
    def __init__(self, tensor, metadata):
        self.tensor = tensor
        self.metadata = metadata


class ShardedLike:
    def __init__(self, metadata, shards):
        self._metadata = metadata
        self._shards = shards
        self._sharding_spec = "spec"
        self._process_group = "group"

    def local_shards(self):
        return self._shards

    def metadata(self):
        return self._metadata

    @classmethod
    def _init_from_local_shards_and_global_metadata(
        cls, shards, metadata, spec=None, process_group=None
    ):
        value = cls(metadata, shards)
        value._sharding_spec = spec
        value._process_group = process_group
        return value


class GlobalMeta:
    def __init__(self):
        self.shards_metadata = [ShardMeta([0], [2])]
        self.tensor_properties = {"dtype": "float32"}


def test_sharded_values_need_all_three_protocol_members():
    value = ShardedLike(GlobalMeta(), [])
    assert saver._is_sharded_tensor(value) is True
    assert saver._is_sharded_tensor(SimpleNamespace(local_shards=lambda: [])) is False


def test_copying_sharded_values_deep_copies_metadata_and_shards():
    metadata = GlobalMeta()
    shard = Shard(tp.arange(2), ShardMeta([0], [2]))
    value = ShardedLike(metadata, [shard])

    copied = saver._copy_sharded_tensor(value, {})

    assert copied is not value
    assert copied._metadata is not metadata
    assert copied._metadata.shards_metadata[0] is not metadata.shards_metadata[0]
    assert copied._metadata.shards_metadata[0].shard_offsets == [0]
    assert copied.local_shards()[0] is not shard
    assert copied.local_shards()[0].tensor.tolist() == [0, 1]
    assert copied.local_shards()[0].metadata.shard_offsets == [0]


def test_copying_sharded_values_keeps_the_sharding_context():
    value = ShardedLike(GlobalMeta(), [Shard(tp.arange(2), ShardMeta([0], [2]))])

    copied = saver._copy_sharded_tensor(value, {})

    assert copied._sharding_spec == "spec"
    assert copied._process_group == "group"


def test_copying_sharded_values_registers_the_copy_in_the_memo():
    value = ShardedLike(GlobalMeta(), [])
    memo = {}

    copied = saver._copy_sharded_tensor(value, memo)

    assert memo[id(value)] is copied


def test_copying_sharded_tensors_does_not_alias_shard_storage():
    shard = Shard(tp.arange(2), ShardMeta([0], [2]))
    value = ShardedLike(GlobalMeta(), [shard])

    copied = saver._copy_sharded_tensor(value, {})
    copied.local_shards()[0].tensor[0] = 42

    assert shard.tensor.tolist() == [0, 1]


# --- generic value copying -------------------------------------------------

def test_copying_tensors_detaches_and_copies_attributes():
    tensor = tp.arange(3)
    tensor.shadow = tp.full((2,), 7.0)

    copied = saver._copy_state_value(tensor, {})

    assert copied is not tensor
    assert copied.tolist() == [0, 1, 2]
    assert copied.requires_grad is False
    assert copied.shadow is not tensor.shadow
    assert copied.shadow.tolist() == [7.0, 7.0]


def test_copying_reuses_memoized_values():
    tensor = tp.arange(3)
    memo = {}
    first = saver._copy_state_value(tensor, memo)
    second = saver._copy_state_value(tensor, memo)

    assert first is second


def test_copying_handles_reference_cycles():
    payload = {}
    payload["self"] = payload

    copied = saver._copy_state_value(payload, {})

    assert copied is not payload
    assert copied["self"] is copied


def test_copying_dictionaries_copies_keys_and_values():
    tensor = tp.arange(2)
    payload = {("key",): {"value": tensor}}

    copied = saver._copy_state_value(payload, {})

    assert copied is not payload
    assert list(copied)[0] == ("key",)
    assert copied[("key",)]["value"] is not tensor


def test_copying_lists_and_tuples_preserves_structure():
    payload = [tp.arange(2), (1, 2)]

    copied = saver._copy_state_value(payload, {})

    assert isinstance(copied, list)
    assert copied[0].tolist() == [0, 1]
    assert isinstance(copied[1], tuple)


def test_copying_objects_uses_their_state_dict():
    class Stateful:
        def state_dict(self):
            return {"weight": tp.arange(2)}

    copied = saver._copy_state_value(Stateful(), {})

    assert copied["weight"].tolist() == [0, 1]


def test_copying_objects_that_refuse_state_dict_falls_back_to_deep_copy():
    class Stubborn:
        def state_dict(self):
            raise TypeError("unsupported")

    original = Stubborn()

    copied = saver._copy_state_value(original, {})

    assert isinstance(copied, Stubborn)
    assert copied is not original


def test_snapshotting_requires_a_dictionary():
    with pytest.raises(TypeError, match="state_dict must be a dictionary"):
        saver._snapshot_state_dict([])


def test_snapshotting_detaches_every_value():
    state_dict = {"a": tp.arange(2), "b": {"c": tp.ones(1)}}

    snapshot = saver._snapshot_state_dict(state_dict)

    assert snapshot["a"].tolist() == [0, 1]
    assert snapshot["a"] is not state_dict["a"]
    assert snapshot["b"]["c"] is not state_dict["b"]["c"]


def test_stateful_conversion_flattens_objects_only():
    class Stateful:
        def state_dict(self):
            return {"weight": 1}

    converted = saver._stateful_to_state_dict(
        {
            "object": Stateful(),
            "tensor": tp.arange(1),
            "dict": {"a": 1},
            "list": [1],
        }
    )

    assert converted["object"] == {"weight": 1}
    assert isinstance(converted["tensor"], tp.Tensor)
    assert converted["dict"] == {"a": 1}
    assert converted["list"] == [1]


def test_stateful_conversion_requires_a_dictionary():
    with pytest.raises(TypeError, match="state_dict must be a dictionary"):
        saver._stateful_to_state_dict(())


# --- writer lifecycle ------------------------------------------------------

class RecordingWriter:
    def __init__(self):
        self.calls = []

    def abort(self):
        self.calls.append("abort")

    def mark_committed(self):
        self.calls.append("commit")


def test_aborting_swallows_writer_errors():
    class Failing:
        def abort(self):
            raise RuntimeError("cannot abort")

    saver._abort_writer(Failing())


def test_aborting_a_writer_without_abort_is_a_noop():
    saver._abort_writer(object())


def test_committing_is_skipped_without_the_hook():
    saver._mark_writer_committed(object())


def test_committing_calls_the_hook():
    writer = RecordingWriter()

    saver._mark_writer_committed(writer)

    assert writer.calls == ["commit"]


# --- coordinated save flow -------------------------------------------------

class FakeDistWrapper:
    def __init__(self, process_group, use_dist, coordinator_rank):
        self.process_group = process_group
        self.use_dist = use_dist
        self.coordinator_rank = coordinator_rank
        self.rank = 3 if use_dist else 0
        self.is_coordinator = True
        self.calls = []

    def reduce_scatter(self, name, local_step, global_step):
        self.calls.append(("reduce_scatter", name))
        return global_step([local_step()])[0]

    def all_reduce(self, name, map_fun, reduce_fun):
        self.calls.append(("all_reduce", name))
        return reduce_fun([map_fun()])

    def barrier(self):
        if self.use_dist:
            self.calls.append("barrier")


def _install_wrapper(monkeypatch):
    created = []

    def factory(process_group, use_dist, coordinator_rank):
        wrapper = FakeDistWrapper(process_group, use_dist, coordinator_rank)
        created.append(wrapper)
        return wrapper

    monkeypatch.setattr(saver, "_DistWrapper", factory)
    return created


class FakePlanner:
    def __init__(self, global_result=None):
        self.calls = []
        self.global_result = global_result

    def set_up_planner(self, **kwargs):
        self.calls.append(("setup", kwargs))

    def create_local_plan(self):
        self.calls.append("local")
        return "local-plan"

    def create_global_plan(self, plans):
        self.calls.append(("global", plans))
        if self.global_result is not None:
            return self.global_result
        return [], Metadata({})

    def finish_plan(self, plan):
        self.calls.append(("finish", plan))
        return "final-plan"


class FakeWriter:
    def __init__(self):
        self.calls = []
        self.fail_write = False

    def reset(self):
        self.calls.append("reset")

    def storage_meta(self):
        self.calls.append("storage_meta")
        return "storage-meta"

    def set_up_storage_writer(self, is_coordinator, rank=None, use_collectives=True):
        self.calls.append(("setup", is_coordinator, rank, use_collectives))

    def prepare_local_plan(self, plan):
        self.calls.append(("prepare-local", plan))
        return "prepared-local"

    def prepare_global_plan(self, plans):
        self.calls.append(("prepare-global", plans))
        return ["prepared-global"]

    def write_data(self, plan, planner):
        self.calls.append(("write", plan))
        if self.fail_write:
            raise RuntimeError("write failed")
        future = Future()
        future.set_result(["written"])
        return future

    def finish(self, metadata, results):
        self.calls.append(("finish", metadata, results))

    def abort(self):
        self.calls.append("abort")

    def mark_committed(self):
        self.calls.append("commit")


def test_saving_without_collectives_runs_the_plan_locally(monkeypatch):
    created = _install_wrapper(monkeypatch)
    writer = FakeWriter()
    planner = FakePlanner()

    metadata = saver._save_state_dict(
        {"a": tp.arange(2)}, writer, no_dist=True, planner=planner, use_collectives=False
    )

    assert isinstance(metadata, Metadata)
    assert created[0].use_dist is False
    # The barrier is a no-op without distributed collectives.
    assert created[0].calls == []
    assert writer.calls == [
        "storage_meta",
        ("setup", True, 0, False),
        ("prepare-local", "local-plan"),
        ("prepare-global", []),
        ("write", "final-plan"),
        ("finish", metadata, [["written"]]),
        "commit",
    ]
    setup_kwargs = planner.calls[0][1]
    assert setup_kwargs["storage_meta"] == "storage-meta"
    assert setup_kwargs["is_coordinator"] is True
    assert setup_kwargs["state_dict"]["a"].tolist() == [0, 1]
    assert [call[0] if isinstance(call, tuple) else call for call in planner.calls] == [
        "setup",
        "local",
        "global",
        "finish",
    ]
    assert planner.calls[2][1] == ["prepared-local"]
    assert planner.calls[3][1] == "prepared-global"


def test_saving_with_collectives_coordinates_the_write(monkeypatch):
    created = _install_wrapper(monkeypatch)
    writer = FakeWriter()
    planner = FakePlanner()

    saver._save_state_dict({"a": 1}, writer, no_dist=False, planner=planner, use_collectives=True)

    assert created[0].use_dist is True
    assert created[0].calls == [
        ("reduce_scatter", "checkpoint plan"),
        ("all_reduce", "checkpoint write"),
    ]
    assert ("setup", True, 3, True) in writer.calls


def test_saving_marks_the_writer_committed_only_after_success(monkeypatch):
    _install_wrapper(monkeypatch)
    writer = FakeWriter()

    saver._save_state_dict(
        {"a": 1}, writer, no_dist=True, planner=FakePlanner(), use_collectives=False
    )

    assert writer.calls[-1] == "commit"
    assert "abort" not in writer.calls


def test_saving_rejects_planners_without_metadata(monkeypatch):
    _install_wrapper(monkeypatch)
    writer = FakeWriter()

    with pytest.raises(TypeError, match=r"must return \(plans, metadata\)"):
        saver._save_state_dict(
            {"a": 1},
            writer,
            no_dist=True,
            planner=FakePlanner(global_result=(["only"],)),
        )

    assert writer.calls[-1] == "abort"


def test_saving_rejects_missing_global_metadata(monkeypatch):
    _install_wrapper(monkeypatch)
    writer = FakeWriter()

    with pytest.raises(RuntimeError, match="metadata was not created"):
        saver._save_state_dict(
            {"a": 1},
            writer,
            no_dist=True,
            planner=FakePlanner(global_result=([], None)),
        )

    assert writer.calls[-1] == "abort"


def test_saving_aborts_the_writer_on_write_failure(monkeypatch):
    _install_wrapper(monkeypatch)
    writer = FakeWriter()
    writer.fail_write = True

    with pytest.raises(RuntimeError, match="write failed"):
        saver._save_state_dict(
            {"a": 1}, writer, no_dist=True, planner=FakePlanner(), use_collectives=False
        )

    assert writer.calls[-1] == "abort"
    assert "commit" not in writer.calls


# --- public entry points ---------------------------------------------------

def test_save_converts_stateful_values_and_forwards_options(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        saver,
        "_storage_setup",
        lambda storage_writer, checkpoint_id, reader: recorded.append(
            ("setup", storage_writer, checkpoint_id, reader)
        )
        or "writer",
    )
    monkeypatch.setattr(
        saver,
        "_save_state_dict",
        lambda state_dict, writer, **kwargs: recorded.append(
            ("save", state_dict, writer, kwargs)
        )
        or "metadata",
    )
    monkeypatch.setattr(saver.dist, "is_initialized", lambda: False)

    class Stateful:
        def state_dict(self):
            return {"weight": 1}

    result = saver.save({"a": Stateful(), "b": 2}, checkpoint_id="checkpoint")

    assert result == "metadata"
    assert recorded[0] == ("setup", None, "checkpoint", False)
    state_dict, writer, kwargs = recorded[1][1], recorded[1][2], recorded[1][3]
    assert state_dict == {"a": {"weight": 1}, "b": 2}
    assert writer == "writer"
    assert kwargs["no_dist"] is True
    assert kwargs["use_collectives"] is True


def test_save_state_dict_resets_the_writer(monkeypatch):
    recorded = []
    monkeypatch.setattr(saver.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(
        saver,
        "_save_state_dict",
        lambda state_dict, writer, **kwargs: recorded.append(kwargs) or "metadata",
    )

    class Writer:
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

    writer = Writer()
    result = saver.save_state_dict(
        {"a": 1}, writer, coordinator_rank=2, no_dist=False, planner="planner"
    )

    assert result == "metadata"
    assert writer.resets == 1
    assert recorded == [
        {
            "process_group": None,
            "coordinator_rank": 2,
            "no_dist": True,
            "planner": "planner",
        }
    ]


def test_save_state_dict_keeps_collectives_when_distributed(monkeypatch):
    recorded = []
    monkeypatch.setattr(saver.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        saver,
        "_save_state_dict",
        lambda state_dict, writer, **kwargs: recorded.append(kwargs) or "metadata",
    )

    class Writer:
        def reset(self):
            pass

    saver.save_state_dict({"a": 1}, Writer(), no_dist=False)

    assert recorded[0]["no_dist"] is False


# --- asynchronous saving ---------------------------------------------------

def _install_executors(monkeypatch):
    created = []

    class FakeExecutor:
        def __init__(self):
            self.calls = []
            self.future = Future()

        def execute_save(self, staged, **kwargs):
            self.calls.append((staged, kwargs))
            return self.future

    def factory():
        executor = FakeExecutor()
        created.append(executor)
        return executor

    import tensorplay.distributed.checkpoint._async_process_executor as process_module
    import tensorplay.distributed.checkpoint._async_thread_executor as thread_module

    monkeypatch.setattr(thread_module, "_ThreadBasedAsyncCheckpointExecutor", factory)
    monkeypatch.setattr(process_module, "_ProcessBasedAsyncCheckpointExecutor", factory)
    return created


class FakeStager:
    _synchronize_after_execute = True

    def __init__(self, staged=None, error=None):
        self.calls = []
        self.staged = {} if staged is None else staged
        self.error = error

    @property
    def should_synchronize_after_execute(self):
        return self._synchronize_after_execute

    def stage(self, state_dict, **kwargs):
        self.calls.append(("stage", state_dict))
        if self.error is not None:
            raise self.error
        return self.staged

    def synchronize_staging(self):
        self.calls.append("synchronize")

    def close(self):
        self.calls.append("close")


def test_async_save_returns_the_upload_future_and_synchronizes(monkeypatch):
    created = _install_executors(monkeypatch)
    stager = FakeStager()

    result = saver.async_save({"a": tp.arange(2)}, async_stager=stager)

    assert result is created[0].future
    assert stager.calls[0][0] == "stage"
    assert stager.calls[0][1]["a"].tolist() == [0, 1]
    assert stager.calls[-1] == "synchronize"
    _, kwargs = created[0].calls[0]
    assert kwargs["checkpoint_id"] is None
    assert kwargs["no_dist"] is False


def test_async_save_reports_staging_completion_for_future_results(monkeypatch):
    _install_executors(monkeypatch)
    staged = Future()
    result = saver.async_save({"a": 1}, async_stager=FakeStager(staged=staged))

    assert isinstance(result, saver.AsyncSaveResponse)
    assert result.staging_completion.done() is False

    staged.set_result(None)

    assert result.staging_completion.done() is True
    assert result.staging_completion.result() is None


def test_async_save_forwards_staging_failures(monkeypatch):
    _install_executors(monkeypatch)
    staged = Future()
    result = saver.async_save({"a": 1}, async_stager=FakeStager(staged=staged))

    staged.set_exception(RuntimeError("staging failed"))

    assert isinstance(result.staging_completion.exception(), RuntimeError)


def test_async_save_returns_a_failed_future_when_staging_raises(monkeypatch):
    created = _install_executors(monkeypatch)
    stager = FakeStager(error=RuntimeError("cannot stage"))

    result = saver.async_save({"a": 1}, async_stager=stager)

    assert isinstance(result, Future)
    assert isinstance(result.exception(), RuntimeError)
    assert created == []


def test_async_save_closes_an_owned_stager_after_staging_failure(monkeypatch):
    _install_executors(monkeypatch)
    created = []

    class Stager(FakeStager):
        def __init__(self, options):
            super().__init__(error=RuntimeError("cannot stage"))
            created.append(self)

    monkeypatch.setattr(saver, "DefaultStager", Stager)
    monkeypatch.setattr(saver, "StagingOptions", lambda **kwargs: object())

    result = saver.async_save({"a": 1})

    assert isinstance(result, Future)
    assert created[0].calls[-1] == "close"


def test_async_save_uses_a_storage_writer_that_stages(monkeypatch):
    created = _install_executors(monkeypatch)
    stager = FakeStager()

    saver.async_save({"a": 1}, storage_writer=stager)

    assert stager.calls[0][0] == "stage"
    assert created[0].calls[0][1]["storage_writer"] is stager


def test_async_save_skips_synchronization_when_disabled(monkeypatch):
    _install_executors(monkeypatch)
    stager = FakeStager()
    stager._synchronize_after_execute = False

    saver.async_save({"a": 1}, async_stager=stager)

    assert "synchronize" not in stager.calls


def test_async_save_selects_the_process_executor(monkeypatch):
    created = _install_executors(monkeypatch)
    stager = FakeStager()

    saver.async_save(
        {"a": 1},
        async_stager=stager,
        async_checkpointer_type=saver.AsyncCheckpointerType.PROCESS,
    )

    assert len(created) == 1
    assert created[0].calls[0][1]["use_collectives"] is True


def test_async_save_of_an_owned_stager_closes_it_when_upload_finishes(monkeypatch):
    created = _install_executors(monkeypatch)
    stagers = []

    class Stager(FakeStager):
        def __init__(self, options):
            super().__init__()
            stagers.append(self)

    monkeypatch.setattr(saver, "DefaultStager", Stager)
    monkeypatch.setattr(saver, "StagingOptions", lambda **kwargs: object())

    saver.async_save({"a": 1})
    created[0].future.set_result("uploaded")

    assert stagers[0].calls[-1] == "close"


def test_async_checkpointer_types_have_stable_values():
    assert saver.AsyncCheckpointerType.THREAD.value == "thread"
    assert saver.AsyncCheckpointerType.PROCESS.value == "process"


def test_async_response_exposes_both_futures():
    staging = Future()
    upload = Future()

    response = saver.AsyncSaveResponse(staging, upload)

    assert response.staging_completion is staging
    assert response.upload_completion is upload
