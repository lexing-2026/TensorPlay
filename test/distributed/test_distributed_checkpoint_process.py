"""The checkpoint process and its asynchronous executor."""

import dataclasses
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from tensorplay.distributed.checkpoint import _async_process_executor as executor
from tensorplay.distributed.checkpoint import state_dict_saver
from tensorplay.distributed.checkpoint.metadata import Metadata


def metadata():
    return Metadata({})


class _Pipe:
    def __init__(self, payload=None, error=None, poll=True):
        self.payload = payload
        self.error = error
        self.poll_result = poll
        self.sent = []
        self.timeouts = []
        self.send_error = None

    def poll(self, timeout=None):
        self.timeouts.append(timeout)
        return self.poll_result

    def recv(self):
        if self.error is not None:
            raise self.error
        return self.payload

    def send(self, value):
        if self.send_error is not None:
            raise self.send_error
        self.sent.append(value)


class _Process:
    def __init__(self, alive=True, exitcode=None):
        self._alive = alive
        self.exitcode = exitcode
        self.joined = False
        self.terminated = False

    def is_alive(self):
        return self._alive

    def join(self, timeout=None):
        self.joined = True

    def terminate(self):
        self.terminated = True


def process_object(pipe, process):
    instance = object.__new__(executor._AsyncCheckpointProcess)
    instance._process_pipe = pipe
    instance._save_process = process
    return instance


def set_env(monkeypatch, **values):
    for name, value in values.items():
        monkeypatch.setenv(name, value)


# --- small data types ------------------------------------------------------

def test_control_messages_have_compatibility_aliases():
    options = executor._CheckpointSaveProcessControlOpts

    assert options.START is options.INIT_COMPLETE
    assert options.STOP is options.TERMINATE
    assert options.SAVE.value == "save"


def test_a_request_identifier_gets_a_fresh_uuid():
    first = executor._CheckpointRequestIdentifier("id")
    second = executor._CheckpointRequestIdentifier("id")

    assert first.checkpoint_id == "id"
    assert first.uuid != second.uuid
    assert hash(first) != hash(second)


def test_a_request_identifier_is_immutable():
    identifier = executor._CheckpointRequestIdentifier(None)

    with pytest.raises(dataclasses.FrozenInstanceError):
        identifier.uuid = "other"


def test_an_async_request_has_conservative_defaults():
    request = executor._AsyncCheckpointRequest(
        staged_state_dict={}, checkpoint_request_id=None
    )

    assert request.storage_writer is None
    assert request.planner is None
    assert request.no_dist is False
    assert request.use_collectives is True


# --- process group information --------------------------------------------

def test_the_default_ranks_describe_a_single_process(monkeypatch):
    monkeypatch.setattr(executor.dist, "is_available", lambda: False)
    monkeypatch.setattr(executor.dist, "is_initialized", lambda: False)
    set_env(monkeypatch, LOCAL_RANK="0", MASTER_ADDR="host", MASTER_PORT="29500")

    info = executor._ProcessGroupInitInfo()

    assert (info.local_rank, info.global_rank, info.world_size) == (0, 0, 1)
    assert info.tcp_store_master_addr == "host"
    assert info.tcp_store_master_port == 29500


def test_store_flags_come_from_the_environment(monkeypatch):
    monkeypatch.setattr(executor.dist, "is_available", lambda: False)
    monkeypatch.setattr(executor.dist, "is_initialized", lambda: False)
    set_env(
        monkeypatch,
        MASTER_PORT="29500",
        DCP_USE_PREFIX_STORE="1",
        DCP_DISABLE_AUTOMATIC_GC="1",
        DCP_DISABLE_MANUAL_GC="1",
    )

    info = executor._ProcessGroupInitInfo()

    assert info.use_prefix_store is True
    assert info.disable_automatic_gc is True
    assert info.disable_manual_gc is True


def test_a_non_integer_port_is_rejected(monkeypatch):
    monkeypatch.setattr(executor.dist, "is_available", lambda: False)
    monkeypatch.setattr(executor.dist, "is_initialized", lambda: False)
    set_env(monkeypatch, MASTER_PORT="abc")

    with pytest.raises(ValueError, match="must be an integer"):
        executor._ProcessGroupInitInfo()


def test_a_port_outside_the_valid_range_is_rejected(monkeypatch):
    monkeypatch.setattr(executor.dist, "is_available", lambda: False)
    monkeypatch.setattr(executor.dist, "is_initialized", lambda: False)
    set_env(monkeypatch, MASTER_PORT="0")

    with pytest.raises(ValueError, match="valid range"):
        executor._ProcessGroupInitInfo()


def test_a_missing_address_falls_back_to_the_host_name(monkeypatch):
    monkeypatch.setattr(executor.dist, "is_available", lambda: False)
    monkeypatch.setattr(executor.dist, "is_initialized", lambda: False)
    monkeypatch.delenv("MASTER_ADDR", raising=False)
    set_env(monkeypatch, MASTER_PORT="29500")

    info = executor._ProcessGroupInitInfo()

    assert info.tcp_store_master_addr


# --- saving ----------------------------------------------------------------

def test_saving_without_distributed_delegates_to_the_writer(monkeypatch):
    calls = []
    monkeypatch.setattr(
        state_dict_saver,
        "save",
        lambda state_dict, **kwargs: calls.append((state_dict, kwargs)) or metadata(),
    )
    identifier = executor._CheckpointRequestIdentifier("run/checkpoint")

    result = executor._execute_save(
        {"w": 1},
        checkpoint_request_id=identifier,
        storage_writer="writer",
        planner="planner",
        no_dist=True,
        use_collectives=False,
    )

    assert isinstance(result, Metadata)
    state_dict, kwargs = calls[0]
    assert state_dict == {"w": 1}
    assert kwargs == {
        "checkpoint_id": "run/checkpoint",
        "storage_writer": "writer",
        "planner": "planner",
        "no_dist": True,
        "use_collectives": False,
    }


def test_saving_must_produce_metadata(monkeypatch):
    monkeypatch.setattr(state_dict_saver, "save", lambda *a, **k: {"not": "metadata"})

    with pytest.raises(TypeError, match="checkpoint save returned"):
        executor._execute_save(
            {}, checkpoint_request_id=executor._CheckpointRequestIdentifier(None)
        )


# --- process communication ------------------------------------------------

def test_a_broken_pipe_is_reported():
    pipe = _Pipe()
    pipe.send_error = BrokenPipeError()
    instance = process_object(pipe, _Process())

    with pytest.raises(RuntimeError, match="terminated unexpectedly"):
        instance._send("payload")


def test_a_dead_process_is_reported():
    process = _Process(alive=False, exitcode=17)
    instance = process_object(_Pipe(), process)

    with pytest.raises(RuntimeError, match="exit code 17"):
        instance._wait_for_response()
    assert process.joined is True


def test_waiting_can_time_out():
    instance = process_object(_Pipe(poll=False), _Process())

    with pytest.raises(TimeoutError, match="timed out"):
        instance._wait_for_response(timeout=2)

    assert instance._process_pipe.timeouts == [2]


def test_a_dropped_connection_is_reported():
    instance = process_object(_Pipe(error=EOFError()), _Process())

    with pytest.raises(RuntimeError, match="terminated unexpectedly"):
        instance._wait_for_response()


def test_an_exception_from_the_child_is_raised():
    instance = process_object(_Pipe(payload=ValueError("child failed")), _Process())

    with pytest.raises(ValueError, match="child failed"):
        instance._wait_for_response()


def test_a_response_is_returned_verbatim():
    instance = process_object(_Pipe(payload="payload"), _Process())

    assert instance._wait_for_response(timeout=1) == "payload"


# --- save requests ---------------------------------------------------------

def test_a_save_request_is_forwarded_and_returns_metadata():
    pipe = _Pipe(payload=metadata())
    instance = process_object(pipe, _Process())

    result = instance.save({"w": 1}, checkpoint_id="id", no_dist=True)

    assert isinstance(result, Metadata)
    request = pipe.sent[0]
    assert isinstance(request, executor._AsyncCheckpointRequest)
    assert request.staged_state_dict == {"w": 1}
    assert request.checkpoint_request_id.checkpoint_id == "id"
    assert request.no_dist is True


def test_a_save_request_must_return_metadata():
    instance = process_object(_Pipe(payload="nope"), _Process())

    with pytest.raises(TypeError, match="checkpoint process returned"):
        instance.save({})


# --- executor --------------------------------------------------------------

class _FakeChild:
    def __init__(self, result=None):
        self.result = result
        self.calls = []

    def save(self, state_dict, **kwargs):
        self.calls.append((state_dict, kwargs))
        return self.result if self.result is not None else metadata()


def test_the_executor_requires_process_initialization(monkeypatch):
    monkeypatch.setattr(executor, "_CHECKPOINT_PROCESS", None)

    with pytest.raises(RuntimeError, match="initialization is missing"):
        executor._ProcessBasedAsyncCheckpointExecutor._execute_save_impl(
            pg_init_info=None, staging_future_or_state_dict={}
        )


def test_the_executor_waits_for_a_staged_future(monkeypatch):
    child = _FakeChild()
    monkeypatch.setattr(executor, "_CHECKPOINT_PROCESS", child)
    staged = Future()
    staged.set_result({"w": 2})

    result = executor._ProcessBasedAsyncCheckpointExecutor._execute_save_impl(
        pg_init_info=None,
        staging_future_or_state_dict=staged,
        checkpoint_id="id",
        storage_writer="writer",
    )

    assert isinstance(result, Metadata)
    state_dict, kwargs = child.calls[0]
    assert state_dict == {"w": 2}
    assert kwargs["checkpoint_id"] == "id"
    assert kwargs["storage_writer"] == "writer"


def test_the_executor_accepts_a_plain_dictionary(monkeypatch):
    child = _FakeChild()
    monkeypatch.setattr(executor, "_CHECKPOINT_PROCESS", child)

    executor._ProcessBasedAsyncCheckpointExecutor._execute_save_impl(
        pg_init_info=None, staging_future_or_state_dict={"w": 3}
    )

    assert child.calls[0][0] == {"w": 3}


def test_the_executive_returns_a_pending_future(monkeypatch):
    child = _FakeChild()
    monkeypatch.setattr(executor, "_CHECKPOINT_PROCESS", child)
    instance = executor._ProcessBasedAsyncCheckpointExecutor()

    future = instance.execute_save({"w": 4})

    assert future.result().state_dict_metadata == {}
    assert child.calls[0][0] == {"w": 4}


def test_a_failing_save_is_reported_through_the_future(monkeypatch):
    class Broken(_FakeChild):
        def save(self, state_dict, **kwargs):
            raise RuntimeError("save failed")

    monkeypatch.setattr(executor, "_CHECKPOINT_PROCESS", Broken())
    instance = executor._ProcessBasedAsyncCheckpointExecutor()

    future = instance.execute_save({})

    with pytest.raises(RuntimeError, match="save failed"):
        future.result()


def test_closing_the_executor_is_safe():
    instance = executor._ProcessBasedAsyncCheckpointExecutor()

    instance.close()
    instance.close()


def test_the_daemon_process_is_created_once(monkeypatch):
    child = _FakeChild()
    monkeypatch.setattr(executor, "_CHECKPOINT_PROCESS", child)

    assert executor.create_checkpoint_daemon_process() is child


def test_a_missing_daemon_is_constructed_from_the_init_info(monkeypatch):
    created = []

    class Child(_FakeChild):
        def __init__(self, info):
            super().__init__()
            created.append(info)

    monkeypatch.setattr(executor, "_CHECKPOINT_PROCESS", None)
    monkeypatch.setattr(executor, "_AsyncCheckpointProcess", Child)

    result = executor.create_checkpoint_daemon_process()

    assert isinstance(result, Child)
    assert len(created) == 1
    assert isinstance(created[0], executor._ProcessGroupInitInfo)
