"""File-based elastic timers: request files, client and server."""

import datetime
import io
import json
import os
import signal
import time

import pytest

from tensorplay.distributed.elastic.timer import file_based_local_timer as timer
from tensorplay.distributed.elastic.timer.api import TimerRequest


# --- retry decorator -------------------------------------------------------

def test_retry_returns_once_the_call_succeeds():
    attempts = []

    @timer._retry(max_retries=3, sleep_time=0)
    def flaky():
        attempts.append(1)
        if len(attempts) < 2:
            raise RuntimeError("again")
        return "ok"

    assert flaky() == "ok"
    assert len(attempts) == 2


def test_retry_raises_after_the_final_attempt():
    attempts = []

    @timer._retry(max_retries=2, sleep_time=0)
    def failing():
        attempts.append(1)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        failing()

    assert len(attempts) == 2


# --- request serialization -------------------------------------------------

def test_a_request_round_trips_through_json():
    request = timer.FileTimerRequest(
        worker_pid=5, scope_id="scope", expiration_time=1.5, signal=9
    )

    restored = timer.FileTimerRequest.from_json(request.to_json())

    assert restored == request
    assert restored.worker_pid == 5
    assert restored.scope_id == "scope"
    assert restored.expiration_time == 1.5
    assert restored.signal == 9


def test_legacy_field_names_are_accepted():
    payload = json.dumps({"worker_id": 3, "scope": "s", "expire_time": 2.0})

    request = timer.FileTimerRequest.from_json(payload)

    assert request.worker_id == 3
    assert request.scope_id == "s"
    assert request.expiration_time == 2.0


def test_positional_arguments_are_accepted():
    request = timer.FileTimerRequest(7, "s", 3.0, 15)

    assert (request.worker_id, request.scope_id, request.expiration_time) == (
        7,
        "s",
        3.0,
    )
    assert request.signal == 15


def test_the_default_worker_is_this_process():
    assert timer.FileTimerRequest(scope_id="s", expiration_time=0).worker_pid == os.getpid()


def test_requests_compare_by_identity_fields():
    first = timer.FileTimerRequest(1, "s", 1.0)
    second = timer.FileTimerRequest(1, "s", 1.0)
    third = timer.FileTimerRequest(2, "s", 1.0)

    assert first == second
    assert first != third
    assert first != object()


# --- request queue ---------------------------------------------------------

def test_the_queue_starts_empty(tmp_path):
    queue = timer.FileTimerRequestQueue(str(tmp_path))

    assert queue.size() == 0
    assert queue.get(timeout=0) == []


def test_a_queued_request_is_consumed(tmp_path):
    queue = timer.FileTimerRequestQueue(str(tmp_path))
    request = timer.FileTimerRequest(1, "s", 1.0)

    queue.put(request)

    assert queue.size() == 1
    assert queue.get(1, timeout=0) == [request]
    assert queue.size() == 0


def test_several_requests_are_consumed_up_to_the_limit(tmp_path):
    queue = timer.FileTimerRequestQueue(str(tmp_path))
    for index in range(3):
        queue.put(timer.FileTimerRequest(index, f"s{index}", 1.0))

    first = queue.get(2, timeout=0)

    assert len(first) == 2
    assert queue.size() == 1


def test_malformed_files_are_skipped(tmp_path):
    queue = timer.FileTimerRequestQueue(str(tmp_path))
    (tmp_path / "timer_bad.json").write_text("{not json")

    assert queue.get(1, timeout=0.1) == []
    # A malformed file is left in place rather than deleted.
    assert queue.size() == 1


def test_non_json_files_are_ignored(tmp_path):
    queue = timer.FileTimerRequestQueue(str(tmp_path))
    (tmp_path / "notes.txt").write_text("ignored")

    assert queue.size() == 0


# --- client ----------------------------------------------------------------

def test_a_client_queues_requests(tmp_path):
    queue = timer.FileTimerRequestQueue(str(tmp_path))
    client = timer.FileTimerClient(queue, signal=15)

    client.acquire("scope", 3.0)

    request = queue.get()[0]
    assert request.scope_id == "scope"
    assert request.expiration_time == 3.0
    assert request.signal == 15


def test_a_client_queues_a_cancellation(tmp_path):
    queue = timer.FileTimerRequestQueue(str(tmp_path))
    client = timer.FileTimerClient(queue)

    client.release("scope")

    request = queue.get()[0]
    assert request.expiration_time == -1
    assert request.signal == 0


def test_start_timer_writes_a_serializable_request_through_the_queue(tmp_path):
    queue = timer.FileTimerRequestQueue(str(tmp_path))
    client = timer.FileTimerClient(queue, signal=2)

    client.start_timer(timer.FileTimerRequest(1, "scope", 4.0, signal=7))

    request = queue.get()[0]
    assert request.scope_id == "scope"
    # The request keeps its own signal rather than the client's default.
    assert request.signal == 7


def test_a_plain_request_cannot_be_queued(tmp_path):
    queue = timer.FileTimerRequestQueue(str(tmp_path))
    client = timer.FileTimerClient(queue, signal=2)

    # Only the file-backed request type knows how to serialize itself.
    with pytest.raises(AttributeError, match="to_json"):
        client.start_timer(TimerRequest(1, "scope", 4.0))


def test_scope_acquisition_uses_a_datetime(tmp_path):
    queue = timer.FileTimerRequestQueue(str(tmp_path))
    client = timer.FileTimerClient(queue)
    moment = datetime.datetime.fromtimestamp(10.0)

    client.acquire_scope("scope", moment)

    assert queue.get()[0].expiration_time == 10.0


def test_scope_cancellation_releases(tmp_path):
    queue = timer.FileTimerRequestQueue(str(tmp_path))
    client = timer.FileTimerClient(queue)

    client.cancel_scope("scope")

    assert queue.get()[0].expiration_time == -1


def test_a_string_queue_argument_is_a_file_path(tmp_path):
    client = timer.FileTimerClient(str(tmp_path / "timer.fifo"))

    assert client._request_queue is None
    assert client._file_path == str(tmp_path / "timer.fifo")


def test_an_os_error_is_reported_as_an_unavailable_server():
    client = timer.FileTimerClient(file_path=None)
    client._open_non_blocking = lambda: (_ for _ in ()).throw(OSError("nope"))

    with pytest.raises(BrokenPipeError, match="not available") as info:
        client._send_request(timer.FileTimerRequest(1, "s", 1.0))

    assert isinstance(info.value.__cause__, OSError)


def test_a_configured_file_path_receives_json(tmp_path):
    path = tmp_path / "timer.fifo"
    path.touch()
    client = timer.FileTimerClient(file_path=str(path))

    client._send_request(timer.FileTimerRequest(1, "s", 2.0, 9))

    lines = path.read_text().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["scope_id"] == "s"
    assert payload["signal"] == 9


# --- server registration ---------------------------------------------------

def server(tmp_path, **kwargs):
    options = {"request_dir": str(tmp_path), "signal": None, "max_interval": 0.01}
    options.update(kwargs)
    return timer.FileTimerServer(**options)


def test_a_server_requires_a_request_source():
    with pytest.raises(TypeError, match="request_dir or file_path"):
        timer.FileTimerServer()


def test_a_server_accepts_a_legacy_run_id(tmp_path):
    # The second positional argument is a string run id; the first then names
    # the request pipe instead of a directory.
    instance = timer.FileTimerServer(str(tmp_path / "timer.fifo"), "run-id")

    assert instance._run_id == "run-id"
    assert instance._file_path == str(tmp_path / "timer.fifo")
    assert os.path.exists(instance._file_path)


def test_registered_timers_are_tracked(tmp_path):
    instance = server(tmp_path)

    instance.register_timers([timer.FileTimerRequest(1, "s", 5.0)])

    assert (1, "s") in instance._timers
    assert instance._request_count == 1


def test_a_negative_expiration_cancels_a_timer(tmp_path):
    instance = server(tmp_path)
    instance.register_timers([timer.FileTimerRequest(1, "s", 5.0)])

    instance.register_timers([timer.FileTimerRequest(1, "s", -1)])

    assert instance._timers == {}


def test_a_plain_timer_request_is_converted(tmp_path):
    instance = server(tmp_path)

    instance.register_timers([TimerRequest(1, "s", 5.0)])

    assert isinstance(instance._timers[(1, "s")], timer.FileTimerRequest)


def test_clearing_by_worker_removes_its_timers(tmp_path):
    instance = server(tmp_path)
    instance.register_timers(
        [
            timer.FileTimerRequest(2**30 + 1, "a", 1.0),
            timer.FileTimerRequest(os.getpid(), "b", 1.0),
        ]
    )

    instance.clear_timers({2**30 + 1})

    assert set(instance._timers) == {(os.getpid(), "b")}


def test_clearing_removes_timers_of_dead_workers(tmp_path):
    instance = server(tmp_path)
    instance.register_timers(
        [timer.FileTimerRequest(2**30, "a", 1.0), timer.FileTimerRequest(os.getpid(), "b", 1.0)]
    )

    instance.clear_timers(set())

    assert list(instance._timers) == [(os.getpid(), "b")]


def test_expired_timers_are_grouped_by_worker(tmp_path):
    instance = server(tmp_path)
    instance.register_timers(
        [
            timer.FileTimerRequest(1, "a", 1.0),
            timer.FileTimerRequest(1, "b", 2.0),
            timer.FileTimerRequest(2, "c", 9.0),
        ]
    )

    expired = instance.get_expired_timers(5.0)

    assert {pid: len(items) for pid, items in expired.items()} == {1: 2}


def test_scopes_are_listed_from_requests(tmp_path):
    instance = server(tmp_path)

    assert instance._get_scopes(
        [timer.FileTimerRequest(1, "a", 1.0), timer.FileTimerRequest(1, "b", 1.0)]
    ) == ["a", "b"]


# --- reaping ---------------------------------------------------------------

def test_reaping_without_a_signal_succeeds(tmp_path):
    instance = server(tmp_path)
    instance.register_timers([timer.FileTimerRequest(123, "s", 1.0)])

    assert instance._reap_worker(123) is True


def test_reaping_uses_a_per_request_signal(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(timer.os, "kill", lambda pid, sig: calls.append((pid, sig)))
    instance = server(tmp_path)
    instance.register_timers([timer.FileTimerRequest(123, "s", 1.0, signal=9)])

    assert instance._reap_worker(123) is True
    assert calls == [(123, 9)]


def test_a_missing_worker_counts_as_reaped(tmp_path, monkeypatch):
    def missing(pid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(timer.os, "kill", missing)
    instance = server(tmp_path)
    instance.register_timers([timer.FileTimerRequest(123, "s", 1.0, signal=9)])

    assert instance._reap_worker(123) is True


def test_an_unexpected_kill_error_is_reported(tmp_path, monkeypatch):
    def failing(pid, sig):
        raise PermissionError

    monkeypatch.setattr(timer.os, "kill", failing)
    instance = server(tmp_path)
    instance.register_timers([timer.FileTimerRequest(123, "s", 1.0, signal=9)])

    assert instance._reap_worker(123) is False


def test_a_noop_signal_is_treated_as_reaped(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(timer.os, "kill", lambda pid, sig: calls.append(pid))
    instance = server(tmp_path)
    instance._timers[(123, "s")] = timer.FileTimerRequest(123, "s", 1.0, signal=0)
    instance.signal = 0

    assert instance._reap_worker(123) is True
    assert calls == []


def test_the_timer_handler_returns_true_without_a_signal(tmp_path):
    instance = server(tmp_path)

    assert instance._handle_timer(timer.FileTimerRequest(1, "s", 1.0)) is True


def test_the_handler_delivers_the_configured_signal(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(timer.os, "kill", lambda pid, sig: calls.append((pid, sig)))
    instance = server(tmp_path, signal=signal.SIGTERM)

    assert instance._handle_timer(timer.FileTimerRequest(1, "s", 1.0)) is True
    assert calls == [(os.getpid(), signal.SIGTERM)]


# --- watchdog --------------------------------------------------------------

def test_the_watchdog_reaps_and_clears(tmp_path, monkeypatch):
    events = []
    killed = []
    monkeypatch.setattr(timer.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    instance = server(tmp_path, log_event=lambda name, request: events.append(name))
    instance.register_timers([timer.FileTimerRequest(123, "s", 0.0, signal=9)])
    instance._stop_signaled = True

    def contacts(fd, timeout):
        return []

    instance._get_requests = contacts
    instance._run_watchdog(object())

    assert "timer expired" in events
    assert "kill worker process" in events
    assert killed == [(123, 9), (os.getpid(), 9)]
    assert instance._timers == {}


def test_a_watchdog_without_a_file_uses_the_request_queue(tmp_path):
    instance = server(tmp_path)
    instance.register_timers(
        [timer.FileTimerRequest(os.getpid(), "s", time.time() + 60)]
    )

    instance._run_watchdog()

    # There is no request source, so the watch simply re-registers nothing.
    assert instance._file_path is None
    assert set(instance._timers) == {(os.getpid(), "s")}


def test_progress_time_reflects_client_activity(tmp_path):
    instance = server(tmp_path)
    instance._last_progress_time = 123

    assert instance.get_last_progress_time() != 123
    instance._is_client_started = True
    assert instance.get_last_progress_time() == 123


def test_process_liveness_checks(tmp_path):
    assert timer.FileTimerServer.is_process_running(os.getpid()) is True
    assert timer.FileTimerServer.is_process_running(2**30 + 123) is False


def test_start_and_stop_manage_the_watchdog(tmp_path):
    instance = server(tmp_path, max_interval=0.01)

    instance.start()
    instance.start()
    assert instance._watchdog_thread is not None

    instance.stop()

    assert instance._watchdog_thread is None
    assert instance._stop_signaled is True
