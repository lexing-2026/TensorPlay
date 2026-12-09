"""The process-backed asynchronous checkpoint executor."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint import _async_process_executor as executor
from tensorplay.distributed.checkpoint.metadata import Metadata


# --- control protocol ------------------------------------------------------

def test_control_options_expose_aliases():
    options = executor._CheckpointSaveProcessControlOpts

    assert options.START is options.INIT_COMPLETE
    assert options.STOP is options.TERMINATE
    assert options.INIT_COMPLETE.value == "init_complete"


def test_request_identifiers_are_unique_per_request():
    first = executor._CheckpointRequestIdentifier("step-1")
    second = executor._CheckpointRequestIdentifier("step-1")

    assert first.checkpoint_id == "step-1"
    assert first.uuid != second.uuid
    assert hash(first) == hash(first)


def test_a_request_carries_its_defaults():
    request = executor._AsyncCheckpointRequest({}, executor._CheckpointRequestIdentifier("c"))

    assert request.storage_writer is None
    assert request.planner is None
    assert request.no_dist is False
    assert request.use_collectives is True


# --- process-group information --------------------------------------------

def clear_environment(monkeypatch):
    for name in (
        "MASTER_ADDR",
        "MASTER_PORT",
        "LOCAL_RANK",
        "DCP_USE_PREFIX_STORE",
        "DCP_DISABLE_AUTOMATIC_GC",
        "DCP_DISABLE_MANUAL_GC",
    ):
        monkeypatch.delenv(name, raising=False)


def test_an_uninitialised_group_defaults_to_a_single_rank(monkeypatch):
    clear_environment(monkeypatch)
    monkeypatch.setenv("MASTER_ADDR", "host")

    info = executor._ProcessGroupInitInfo()

    assert info.global_rank == 0
    assert info.world_size == 1
    assert info.local_rank == 0
    assert info.tcp_store_master_addr == "host"
    assert 0 < info.tcp_store_master_port <= 65535


def test_environment_flags_are_read(monkeypatch):
    clear_environment(monkeypatch)
    monkeypatch.setenv("MASTER_PORT", "1234")
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setenv("DCP_USE_PREFIX_STORE", "1")
    monkeypatch.setenv("DCP_DISABLE_AUTOMATIC_GC", "1")
    monkeypatch.setenv("DCP_DISABLE_MANUAL_GC", "1")

    info = executor._ProcessGroupInitInfo()

    assert info.local_rank == 2
    assert info.tcp_store_master_port == 1234
    assert info.use_prefix_store is True
    assert info.disable_automatic_gc is True
    assert info.disable_manual_gc is True


def test_a_non_integer_master_port_is_rejected(monkeypatch):
    clear_environment(monkeypatch)
    monkeypatch.setenv("MASTER_PORT", "not-a-port")

    with pytest.raises(ValueError, match="MASTER_PORT must be an integer"):
        executor._ProcessGroupInitInfo()


def test_a_port_outside_the_valid_range_is_rejected(monkeypatch):
    clear_environment(monkeypatch)
    monkeypatch.setenv("MASTER_PORT", "99999")

    with pytest.raises(ValueError, match="valid range"):
        executor._ProcessGroupInitInfo()


# --- saving ----------------------------------------------------------------

def test_execute_save_forwards_every_option(monkeypatch):
    from tensorplay.distributed.checkpoint import state_dict_saver

    calls = []
    metadata = Metadata({}, {})
    monkeypatch.setattr(
        state_dict_saver,
        "save",
        lambda state, **kwargs: calls.append((state, kwargs)) or metadata,
    )
    request = executor._CheckpointRequestIdentifier("step-2")

    result = executor._execute_save(
        {"w": 1},
        checkpoint_request_id=request,
        storage_writer="writer",
        planner="planner",
        no_dist=True,
        use_collectives=False,
    )

    assert result is metadata
    assert calls == [
        (
            {"w": 1},
            {
                "checkpoint_id": "step-2",
                "storage_writer": "writer",
                "planner": "planner",
                "no_dist": True,
                "use_collectives": False,
            },
        )
    ]


def test_execute_save_requires_metadata(monkeypatch):
    from tensorplay.distributed.checkpoint import state_dict_saver

    monkeypatch.setattr(state_dict_saver, "save", lambda state, **kwargs: {"not": "metadata"})

    with pytest.raises(TypeError, match="checkpoint save returned dict"):
        executor._execute_save(
            {}, checkpoint_request_id=executor._CheckpointRequestIdentifier("c")
        )


# --- the child process wrapper --------------------------------------------

class FakeProcess:
    def __init__(self, alive=True, exitcode=1):
        self.alive = alive
        self.exitcode = exitcode
        self.joined = False
        self.terminated = False

    def is_alive(self):
        return self.alive

    def join(self, *args, **kwargs):
        self.joined = True

    def terminate(self):
        self.terminated = True


class FakePipe:
    def __init__(self, responses=(), polls=True):
        self.responses = list(responses)
        self.polls = polls
        self.sent = []
        self.closed = False

    def send(self, data):
        self.sent.append(data)

    def poll(self, timeout):
        return self.polls

    def recv(self):
        value = self.responses.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value

    def close(self):
        self.closed = True


def make_process(responses=(), alive=True, exitcode=1, polls=True):
    process = object.__new__(executor._AsyncCheckpointProcess)
    process._process_pipe = FakePipe(responses, polls)
    process._save_process = FakeProcess(alive=alive, exitcode=exitcode)
    return process


def test_a_response_is_returned_verbatim():
    process = make_process([{"answer": 1}])

    assert process._wait_for_response() == {"answer": 1}


def test_an_error_response_is_raised():
    process = make_process([ValueError("child failed")])

    with pytest.raises(ValueError, match="child failed"):
        process._wait_for_response()


def test_a_dead_child_is_reported_with_its_exit_code():
    process = make_process(alive=False, exitcode=9)

    with pytest.raises(RuntimeError, match="exit code 9"):
        process._wait_for_response()
    assert process._save_process.joined is True


def test_waiting_past_the_timeout_is_reported():
    process = make_process(polls=False)

    with pytest.raises(TimeoutError, match="timed out"):
        process._wait_for_response(timeout=0.01)


def test_a_closed_pipe_is_reported_as_a_termination():
    process = make_process([EOFError()])

    with pytest.raises(RuntimeError, match="terminated unexpectedly"):
        process._wait_for_response()


def test_sending_on_a_closed_pipe_is_reported():
    class BrokenPipe(FakePipe):
        def send(self, data):
            raise BrokenPipeError()

    process = make_process()
    process._process_pipe = BrokenPipe()

    with pytest.raises(RuntimeError, match="terminated unexpectedly"):
        process._send("data")


def test_save_sends_a_request_and_returns_the_metadata():
    process = make_process([Metadata({}, {})])

    result = process.save({"w": 1}, checkpoint_id="step-3")

    assert isinstance(result, Metadata)
    request = process._process_pipe.sent[0]
    assert isinstance(request, executor._AsyncCheckpointRequest)
    assert request.checkpoint_request_id.checkpoint_id == "step-3"
    assert request.staged_state_dict == {"w": 1}


def test_save_rejects_a_non_metadata_answer():
    process = make_process([42])

    with pytest.raises(TypeError, match="checkpoint process returned int"):
        process.save({})


def test_an_exited_child_is_not_touched_by_destruction():
    process = make_process(alive=False)
    process.__del__()

    assert process._process_pipe.sent == []
    assert process._save_process.terminated is False


def test_a_stuck_child_is_terminated_by_destruction():
    process = make_process()
    process._save_process.alive = True
    process.__del__()

    assert [type(item) for item in process._process_pipe.sent] == [
        executor._CheckpointSaveProcessControlOpts
    ]
    assert process._save_process.terminated is True


# --- executor plumbing -----------------------------------------------------

def test_execute_save_impl_requires_initialisation(monkeypatch):
    monkeypatch.setattr(executor, "_CHECKPOINT_PROCESS", None)

    with pytest.raises(RuntimeError, match="initialization is missing"):
        executor._ProcessBasedAsyncCheckpointExecutor._execute_save_impl(
            pg_init_info=None, staging_future_or_state_dict={}
        )


def test_execute_save_impl_resolves_a_staged_future(monkeypatch):
    recorded = {}
    metadata = Metadata({}, {})

    class Process:
        def save(self, state, **kwargs):
            recorded["state"] = state
            recorded["kwargs"] = kwargs
            return metadata

    monkeypatch.setattr(executor, "_CHECKPOINT_PROCESS", Process())
    future = Future()
    future.set_result({"w": 5})

    result = executor._ProcessBasedAsyncCheckpointExecutor._execute_save_impl(
        pg_init_info=None,
        staging_future_or_state_dict=future,
        checkpoint_id="step-4",
        no_dist=True,
    )

    assert result is metadata
    assert recorded["state"] == {"w": 5}
    assert recorded["kwargs"]["checkpoint_id"] == "step-4"
    assert recorded["kwargs"]["no_dist"] is True


def test_execute_save_impl_creates_the_process_once(monkeypatch):
    created = []
    metadata = Metadata({}, {})

    class Process:
        def __init__(self, info):
            created.append(info)

        def save(self, state, **kwargs):
            return metadata

    monkeypatch.setattr(executor, "_CHECKPOINT_PROCESS", None)
    monkeypatch.setattr(executor, "_AsyncCheckpointProcess", Process)

    result = executor._ProcessBasedAsyncCheckpointExecutor._execute_save_impl(
        pg_init_info="info", staging_future_or_state_dict={}
    )

    assert result is metadata
    assert created == ["info"]


def test_the_executor_runs_saves_in_a_worker_thread(monkeypatch):
    metadata = Metadata({}, {})

    class Process:
        def save(self, state, **kwargs):
            return metadata

    monkeypatch.setattr(executor, "_CHECKPOINT_PROCESS", Process())
    instance = executor._ProcessBasedAsyncCheckpointExecutor()

    future = instance.execute_save({"w": 1}, checkpoint_id="step-5")

    assert future.result() is metadata
    instance.close()


def test_the_daemon_process_is_cached(monkeypatch):
    created = []

    class Process:
        def __init__(self, info):
            created.append(info)

    monkeypatch.setattr(executor, "_CHECKPOINT_PROCESS", None)
    monkeypatch.setattr(executor, "_AsyncCheckpointProcess", Process)

    first = executor.create_checkpoint_daemon_process("info")
    second = executor.create_checkpoint_daemon_process("other")

    assert first is second
    assert created == ["info"]
