"""Process-backed checkpoint workers.

The worker loop and the parent-side handle are exercised against in-memory
pipes so no real child process is required; a separate check drives the real
spawn context only when it is available.
"""

from concurrent.futures import Future

import pytest

from tensorplay.distributed.checkpoint._experimental import checkpoint_process as module
from tensorplay.distributed.checkpoint._experimental.checkpoint_process import (
    CheckpointProcess,
    CheckpointProcessConfig,
    RequestType,
    WorkerRequest,
    WorkerResponse,
    _call_writer_factory,
    _subprocess_entry,
)
from tensorplay.distributed.checkpoint._experimental.types import RankInfo

RANK = RankInfo(global_rank=0, global_world_size=1)


# --- configuration and messages -------------------------------------------


def test_process_defaults_match_the_process_start_method():
    config = CheckpointProcessConfig()

    assert config.process_start_method == "spawn"
    assert config.subprocess_init_timeout_secs == 30.0
    assert config.subprocess_shutdown_timeout_secs == 60.0


def test_request_types_have_concise_aliases():
    assert RequestType.WRITE is RequestType.WRITE_CHECKPOINT
    assert RequestType.CLOSE is RequestType.TERMINATE_PROCESS
    assert RequestType.PING.value == "ping"


def test_responses_expose_their_error_message():
    response = WorkerResponse(RequestType.WRITE, False, error_msg="boom")

    assert response.error == "boom"
    assert WorkerResponse(RequestType.PING, True).error is None


# --- writer construction --------------------------------------------------


class _Writer:
    def __init__(self):
        self.writes = []
        self.closed = False
        self.close_count = 0

    def write(self, **kwargs):
        self.writes.append(kwargs)

    def close(self):
        self.closed = True
        self.close_count += 1


def test_factories_receive_keyword_arguments():
    writer = _Writer()
    seen = []

    def factory(**kwargs):
        seen.append(kwargs)
        return writer

    result = _call_writer_factory(factory, RANK, {"root": "path"})

    assert result is writer
    assert seen == [{"root": "path", "rank_info": RANK}]


def test_factories_can_require_a_positional_rank():
    writer = _Writer()
    seen = []

    def factory(info, **kwargs):
        seen.append((info, kwargs))
        return writer

    result = _call_writer_factory(factory, RANK, {"root": "path"})

    assert result is writer
    assert seen == [(RANK, {"root": "path"})]


def test_explicit_rank_arguments_are_not_retried():
    def factory(rank_info, **kwargs):
        raise TypeError("keyword rank not accepted")

    with pytest.raises(TypeError, match="keyword rank not accepted"):
        _call_writer_factory(factory, RANK, {"rank_info": RANK})


def test_failed_fallbacks_keep_the_keyword_error():
    def factory(*, rank_info=None, **kwargs):
        raise TypeError("keyword rank not accepted")

    with pytest.raises(TypeError, match="keyword rank not accepted"):
        _call_writer_factory(factory, RANK, {})


def test_invalid_writer_objects_are_rejected():
    with pytest.raises(TypeError, match="invalid writer"):
        _call_writer_factory(lambda **kwargs: object(), RANK, {})


def test_duck_typed_writers_are_accepted():
    writer = _Writer()

    assert _call_writer_factory(lambda **kwargs: writer, RANK, {}) is writer


# --- worker loop ----------------------------------------------------------


class _Pipe:
    def __init__(self, requests=(), fail_send_once=False):
        self.requests = list(requests)
        self.sent = []
        self.closed = False
        self.fail_send_once = fail_send_once
        self.received = 0

    def recv(self):
        self.received += 1
        return self.requests.pop(0)

    def send(self, value):
        if self.fail_send_once:
            self.fail_send_once = False
            raise BrokenPipeError("closed")
        self.sent.append(value)

    def close(self):
        self.closed = True


def _entry(pipe, writer, init=None):
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return writer

    _subprocess_entry(
        RANK,
        pipe,
        init if init is not None else (lambda *args: calls.append(args)),
        ("init-arg",),
        factory,
        {"writer": "arg"},
    )
    return calls


def test_workers_ping_write_and_close():
    writer = _Writer()
    pipe = _Pipe(
        [
            WorkerRequest(RequestType.PING, {}),
            WorkerRequest(
                RequestType.WRITE,
                {"path": "/tmp/state", "state_dict": {"a": 1}, "kwargs": {"tag": 2}},
            ),
            WorkerRequest(RequestType.CLOSE, {}),
        ]
    )

    calls = _entry(pipe, writer)

    assert pipe.sent[0] == WorkerResponse(RequestType.PING, True)
    assert pipe.sent[1] == WorkerResponse(RequestType.WRITE, True)
    assert writer.writes == [
        {"path": "/tmp/state", "state_dict": {"a": 1}, "tag": 2}
    ]
    assert ("init-arg",) in calls
    assert {"writer": "arg", "rank_info": RANK} in calls
    assert writer.close_count == 2
    assert pipe.closed is True


def test_workers_wait_for_asynchronous_writes():
    completed = []

    class _AsyncWriter(_Writer):
        def write(self, **kwargs):
            future = Future()
            future.set_result("done")
            completed.append(future)
            return future

    pipe = _Pipe(
        [
            WorkerRequest(RequestType.WRITE, {"path": "/tmp/x", "state_dict": {}}),
            WorkerRequest(RequestType.CLOSE, {}),
        ]
    )

    _entry(pipe, _AsyncWriter())

    assert len(completed) == 1
    assert completed[0].done()
    assert pipe.sent[0].success is True


def test_invalid_requests_are_reported():
    pipe = _Pipe([object()])

    _entry(pipe, _Writer())

    response = pipe.sent[-1]
    assert response.success is False
    assert response.request_type is RequestType.PING
    assert "invalid request" in response.error_msg
    assert pipe.closed is True


def test_unknown_request_types_are_reported():
    pipe = _Pipe([WorkerRequest("mystery", {})])

    _entry(pipe, _Writer())

    response = pipe.sent[-1]
    assert response.success is False
    assert "unknown checkpoint worker request" in response.error
    assert "mystery" in response.error


def test_initialisation_errors_are_reported():
    def fail(*args):
        raise RuntimeError("cannot initialise")

    pipe = _Pipe()

    _entry(pipe, _Writer(), init=fail)

    response = pipe.sent[-1]
    assert response.success is False
    assert response.error == "RuntimeError: cannot initialise"
    assert pipe.closed is True


def test_writer_errors_are_reported_and_the_writer_closes():
    class _FailingWriter(_Writer):
        def write(self, **kwargs):
            raise ValueError("write failed")

    writer = _FailingWriter()
    pipe = _Pipe(
        [WorkerRequest(RequestType.WRITE, {"path": "/tmp/x", "state_dict": {}})]
    )

    _entry(pipe, writer)

    response = pipe.sent[-1]
    assert response.success is False
    assert response.error == "ValueError: write failed"
    assert writer.closed is True


def test_broken_pipes_do_not_mask_worker_failures():
    def fail(*args):
        raise RuntimeError("boom")

    pipe = _Pipe(fail_send_once=True)

    _entry(pipe, _Writer(), init=fail)

    assert pipe.sent == []
    assert pipe.closed is True


# --- parent handle --------------------------------------------------------


class _Connection:
    def __init__(self, responses=None, fail_send=None):
        self.responses = list(responses or [])
        self.sent = []
        self.closed = False
        self.fail_send = fail_send

    def send(self, value):
        if self.fail_send is not None:
            raise self.fail_send
        self.sent.append(value)

    def recv(self):
        return self.responses.pop(0)

    def poll(self, timeout=None):
        return bool(self.responses)

    def close(self):
        self.closed = True


class _Process:
    def __init__(self, target=None, args=(), daemon=False):
        self.target = target
        self.args = args
        self.daemon = daemon
        self.started = False
        self.alive = True
        self.joins = []
        self.terminated = False
        self.killed = False

    def start(self):
        self.started = True

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        self.joins.append(timeout)

    def terminate(self):
        self.terminated = True
        self.alive = False

    def kill(self):
        self.killed = True
        self.alive = False


class _Context:
    def __init__(self, responses):
        self.responses = responses
        self.pipes = []
        self.process = None

    def Pipe(self, duplex=True):
        parent = _Connection(self.responses)
        child = _Connection()
        self.pipes.append((parent, child))
        return parent, child

    def Process(self, target=None, args=(), daemon=False):
        self.process = _Process(target, args, daemon)
        return self.process


class _InlineExecutor:
    def __init__(self, max_workers=1):
        self.shutdown_called = False

    def submit(self, function, *args, **kwargs):
        future = Future()
        try:
            future.set_result(function(*args, **kwargs))
        except BaseException as error:
            future.set_exception(error)
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        self.shutdown_called = True


@pytest.fixture
def process_setup(monkeypatch):
    responses = [WorkerResponse(RequestType.PING, True)]
    context = _Context(responses)
    monkeypatch.setattr(module, "ThreadPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(module.mp, "get_context", lambda method: context)
    return context, responses


def _make(context, **config_overrides):
    config = CheckpointProcessConfig(**config_overrides)
    return CheckpointProcess(RANK, config, lambda: None, (), lambda **kwargs: _Writer(), {})


def test_timeouts_must_be_positive(process_setup):
    context, _ = process_setup

    with pytest.raises(ValueError, match="init_timeout_secs must be positive"):
        _make(context, subprocess_init_timeout_secs=0)
    with pytest.raises(ValueError, match="shutdown_timeout_secs must be positive"):
        _make(context, subprocess_shutdown_timeout_secs=-1)


def test_creation_starts_a_child_and_pings_it(process_setup):
    context, _ = process_setup

    handle = _make(context)
    handle.process_creation_future.result()

    parent, child = context.pipes[0]
    assert context.process.started is True
    assert context.process.daemon is True
    assert child.closed is True
    assert parent.sent[0].request_type is RequestType.PING
    assert handle.process is context.process


def test_unknown_start_methods_are_rejected(monkeypatch):
    def fail(method):
        raise ValueError("unknown method")

    monkeypatch.setattr(module.mp, "get_context", fail)
    monkeypatch.setattr(module, "ThreadPoolExecutor", _InlineExecutor)
    handle = CheckpointProcess(
        RANK,
        CheckpointProcessConfig(),
        lambda: None,
        (),
        lambda **kwargs: _Writer(),
        {},
    )

    with pytest.raises(ValueError, match="unknown checkpoint process start method 'spawn'"):
        handle.process_creation_future.result()


def test_creation_after_closing_is_rejected(process_setup):
    context, _ = process_setup
    handle = _make(context)
    handle._closed = True

    with pytest.raises(RuntimeError, match="checkpoint process is closing"):
        handle._create_subprocess()

    for connection in context.pipes[-1]:
        assert connection.closed is True


def test_writes_are_forwarded_to_the_worker(process_setup):
    context, responses = process_setup
    responses.append(WorkerResponse(RequestType.WRITE, True, payload="saved"))
    handle = _make(context)

    future = handle.write({"a": 1}, "/tmp/state", tag=2)

    assert future.result() == "saved"
    parent, _ = context.pipes[0]
    request = parent.sent[-1]
    assert request.request_type is RequestType.WRITE
    assert request.payload == {
        "path": "/tmp/state",
        "state_dict": {"a": 1},
        "kwargs": {"tag": 2},
    }


def test_paths_can_come_first(process_setup):
    context, responses = process_setup
    responses.append(WorkerResponse(RequestType.WRITE, True, payload="saved"))
    handle = _make(context)

    future = handle.write("/tmp/state", {"a": 1})

    assert future.result() == "saved"
    assert context.pipes[0][0].sent[-1].payload["path"] == "/tmp/state"


def test_write_states_can_be_futures(process_setup):
    context, responses = process_setup
    responses.append(WorkerResponse(RequestType.WRITE, True, payload="saved"))
    handle = _make(context)
    state = Future()
    state.set_result({"a": 2})

    handle.write(state, "/tmp/state").result()

    assert context.pipes[0][0].sent[-1].payload["state_dict"] == {"a": 2}


def test_future_states_must_resolve_to_dictionaries(process_setup):
    context, responses = process_setup
    responses.append(WorkerResponse(RequestType.WRITE, True, payload="saved"))
    handle = _make(context)
    state = Future()
    state.set_result([1, 2])

    future = handle.write(state, "/tmp/state")

    with pytest.raises(TypeError, match="must resolve to a dictionary"):
        future.result()


def test_write_arguments_are_validated(process_setup):
    context, _ = process_setup
    handle = _make(context)

    with pytest.raises(TypeError, match="path must be a string"):
        handle.write({"a": 1})
    with pytest.raises(TypeError, match="state_dict must be a dictionary or Future"):
        handle.write("/tmp/state", [1, 2])


def test_sending_requires_an_initialised_open_process(process_setup):
    context, _ = process_setup
    handle = _make(context)

    handle._closed = True
    with pytest.raises(RuntimeError, match="checkpoint process is closed"):
        handle._send(RequestType.PING, {})
    handle._closed = False
    handle._parent_end = None
    with pytest.raises(RuntimeError, match="not initialized"):
        handle._send(RequestType.PING, {})


def test_broken_connections_are_reported(process_setup):
    context, _ = process_setup
    handle = _make(context)
    handle._parent_end.fail_send = BrokenPipeError("gone")

    with pytest.raises(RuntimeError, match="terminated unexpectedly"):
        handle._send(RequestType.PING, {})


def test_receiving_requires_an_initialised_process(process_setup):
    context, _ = process_setup
    handle = _make(context)
    handle._parent_end = None

    with pytest.raises(RuntimeError, match="not initialized"):
        handle._recv()


def test_receiving_rejects_negative_timeouts(process_setup):
    context, _ = process_setup
    handle = _make(context)

    with pytest.raises(ValueError, match="timeout must be non-negative"):
        handle._recv(-1)


def test_receiving_times_out_without_a_response(process_setup):
    context, _ = process_setup
    handle = _make(context)

    with pytest.raises(TimeoutError, match="Timed out"):
        handle._recv(0.01)


def test_invalid_responses_are_rejected(process_setup):
    context, responses = process_setup
    responses.append("not a response")
    handle = _make(context)

    with pytest.raises(RuntimeError, match="invalid response"):
        handle._recv()


def test_failed_responses_are_raised(process_setup):
    context, responses = process_setup
    responses.append(WorkerResponse(RequestType.PING, False, error_msg="bad"))
    handle = _make(context)

    with pytest.raises(RuntimeError, match="bad"):
        handle._recv()


def test_failed_responses_without_messages_use_a_default(process_setup):
    context, responses = process_setup
    responses.append(WorkerResponse(RequestType.PING, False))
    handle = _make(context)

    with pytest.raises(RuntimeError, match="checkpoint worker failed"):
        handle._recv()


def test_closing_shuts_the_worker_down(process_setup):
    context, responses = process_setup
    responses.append(WorkerResponse(RequestType.CLOSE, True))
    handle = _make(context)

    handle.close()

    parent, _ = context.pipes[0]
    assert parent.sent[-1].request_type is RequestType.CLOSE
    assert context.process.terminated is True
    assert parent.closed is True
    assert handle._closed is True

    handle.close()
    assert handle._closed is True


def test_closing_after_a_failed_start_is_harmless(monkeypatch, process_setup):
    context, responses = process_setup

    def fail(method):
        raise ValueError("unknown")

    monkeypatch.setattr(module.mp, "get_context", fail)
    handle = CheckpointProcess(
        RANK,
        CheckpointProcessConfig(),
        lambda: None,
        (),
        lambda **kwargs: _Writer(),
        {},
    )

    handle.close()

    assert handle._closed is True


def test_writes_after_closing_are_rejected(process_setup):
    context, _ = process_setup
    handle = _make(context)
    handle._closed = True

    future = handle.write({"a": 1}, "/tmp/state")

    with pytest.raises(RuntimeError, match="closed"):
        future.result()
