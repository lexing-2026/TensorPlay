"""Timeout handles and the polling watchdog.

The loop runs on a daemon thread with a long poll interval, so the monitors are
driven directly and the callbacks are recorded without waiting on wall time.
"""

import threading
import time
from datetime import timedelta

import pytest

import tensorplay as tp
from tensorplay.distributed import _watchdog


class _Event:
    def __init__(self, completed):
        self.completed = completed

    def query(self):
        return self.completed


@pytest.fixture
def watchdog():
    instance = _watchdog._Watchdog(poll_interval=3600.0, health_interval=1.0)
    try:
        yield instance
    finally:
        instance.shutdown()


# --- cancellation handles --------------------------------------------------


def test_a_handle_starts_uncancelled():
    handle = _watchdog._CancelHandle()

    assert handle.is_cancelled is False
    assert handle.cancelled is False


def test_cancelling_is_idempotent():
    handle = _watchdog._CancelHandle()

    handle.cancel()
    handle.cancel()

    assert handle.is_cancelled is True


def test_a_timer_registered_after_cancellation_is_stopped():
    class _Timer:
        def __init__(self):
            self.cancelled = False

        def cancel(self):
            self.cancelled = True

    handle = _watchdog._CancelHandle()
    handle.cancel()
    timer = _Timer()

    handle._set_timer_handle(timer)

    assert timer.cancelled is True
    assert handle._timer is None


def test_a_monitor_registered_after_cancellation_is_marked():
    handle = _watchdog._CancelHandle()
    handle.cancel()
    monitor = _watchdog._StreamMonitor(object(), time.monotonic(), lambda: None)

    handle._set_stream_monitor(monitor)

    assert monitor.cancelled is True
    assert handle._monitor is None


def test_a_monitor_is_cleared_when_the_handle_is_cancelled():
    handle = _watchdog._CancelHandle()
    monitor = _watchdog._StreamMonitor(object(), time.monotonic(), lambda: None)
    handle._set_stream_monitor(monitor)

    handle.cancel()

    assert monitor.cancelled is True
    assert handle._monitor is None


def test_a_stream_monitor_has_a_fresh_identity():
    monitor = _watchdog._StreamMonitor(object(), 0.0, lambda: None)

    assert monitor.cancelled is False
    assert monitor.monitor_id == 0


# --- watchdog construction -------------------------------------------------


def test_the_defaults_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("TP_WATCHDOG_POLL_INTERVAL_SECS", "2.5")
    monkeypatch.setenv("TP_WATCHDOG_HEALTH_INTERVAL_SECS", "5")
    monkeypatch.setenv("TP_WATCHDOG_STUCK_ACTION", "EXIT")

    instance = _watchdog._Watchdog()
    try:
        assert instance._poll_interval == 2.5
        assert instance._health_interval == 5.0
        assert instance._stuck_action == "exit"
        assert instance._thread.name == "tp-watchdog"
        assert instance._thread.daemon is True
    finally:
        instance.shutdown()


def test_explicit_arguments_win_over_the_environment(monkeypatch):
    monkeypatch.setenv("TP_WATCHDOG_POLL_INTERVAL_SECS", "2.5")

    instance = _watchdog._Watchdog(poll_interval=0.5, stuck_action="abort")
    try:
        assert instance._poll_interval == 0.5
        assert instance._stuck_action == "abort"
    finally:
        instance.shutdown()


# --- monitor polling -------------------------------------------------------


def test_monitors_receive_increasing_identities(watchdog):
    first = _watchdog._StreamMonitor(object(), 0.0, lambda: None)
    second = _watchdog._StreamMonitor(object(), 0.0, lambda: None)

    watchdog._add_monitor(first, _watchdog._CancelHandle())
    watchdog._add_monitor(second, _watchdog._CancelHandle())

    assert (first.monitor_id, second.monitor_id) == (0, 1)
    assert sorted(watchdog._monitors) == [0, 1]


def test_polling_drops_completed_and_expired_monitors(watchdog):
    fired = []
    completed = _watchdog._StreamMonitor(
        _Event(True), time.monotonic() + 100, lambda: fired.append("completed")
    )
    expired = _watchdog._StreamMonitor(
        _Event(False), time.monotonic() - 1, lambda: fired.append("expired")
    )
    waiting = _watchdog._StreamMonitor(
        _Event(False), time.monotonic() + 100, lambda: fired.append("waiting")
    )
    for monitor in (completed, expired, waiting):
        watchdog._add_monitor(monitor, _watchdog._CancelHandle())

    watchdog._poll_monitors()

    assert sorted(watchdog._monitors) == [waiting.monitor_id]
    assert fired == ["expired"]


def test_a_monitor_without_a_query_method_is_polled_by_deadline(watchdog):
    fired = []
    monitor = _watchdog._StreamMonitor(
        object(), time.monotonic() - 1, lambda: fired.append("fired")
    )
    watchdog._add_monitor(monitor, _watchdog._CancelHandle())

    watchdog._poll_monitors()

    assert fired == ["fired"]
    assert watchdog._monitors == {}


def test_a_cancelled_handle_removes_its_monitor(watchdog):
    handle = _watchdog._CancelHandle()
    monitor = _watchdog._StreamMonitor(
        _Event(False), time.monotonic() + 100, lambda: None
    )
    watchdog._add_monitor(monitor, handle)

    handle.cancel()
    watchdog._poll_monitors()

    assert watchdog._monitors == {}


# --- callbacks -------------------------------------------------------------


def test_a_custom_callback_is_invoked(watchdog):
    fired = []

    watchdog._fire_callback(lambda: fired.append("called"), "cpu", 3)

    assert fired == ["called"]


def test_a_failing_callback_is_swallowed(watchdog):
    def fail():
        raise ValueError("callback")

    watchdog._fire_callback(fail, "cpu", 3)


def test_the_default_callback_is_invoked_directly(monkeypatch, watchdog):
    calls = []
    monkeypatch.setattr(
        _watchdog, "_default_timeout_callback", lambda: calls.append("default")
    )

    watchdog._fire_callback(_watchdog._default_timeout_callback, "stream", 1)

    assert calls == ["default"]


# --- CPU timeouts ----------------------------------------------------------


def test_a_cpu_timeout_fires_its_callback(watchdog):
    fired = threading.Event()

    handle = watchdog.cpu_timeout(0.01, fired.set)

    try:
        assert fired.wait(2.0) is True
    finally:
        handle.cancel()


def test_a_cancelled_cpu_timeout_is_flagged(watchdog):
    handle = watchdog.cpu_timeout(timedelta(seconds=30), lambda: None)

    handle.cancel()

    assert handle.is_cancelled is True


# --- stream timeouts -------------------------------------------------------


def test_a_stream_timeout_requires_an_accelerator_stream(watchdog, monkeypatch):
    cuda = getattr(tp, "cuda", None)
    if cuda is None:
        pytest.skip("no accelerator module")

    def fail(**kwargs):
        raise RuntimeError("no stream")

    monkeypatch.setattr(cuda, "Event", fail)

    with pytest.raises(RuntimeError, match="active accelerator stream"):
        watchdog.stream_timeout(5.0)


def test_a_stream_timeout_tracks_a_recorded_event(watchdog, monkeypatch):
    cuda = getattr(tp, "cuda", None)
    if cuda is None:
        pytest.skip("no accelerator module")

    class _RecordingEvent(_Event):
        def __init__(self, enable_timing=False):
            super().__init__(False)

        def record(self):
            return None

    monkeypatch.setattr(cuda, "Event", _RecordingEvent)

    handle = watchdog.stream_timeout(5.0)

    try:
        assert handle.is_cancelled is False
        assert len(watchdog._monitors) == 1
    finally:
        handle.cancel()

    watchdog._poll_monitors()
    assert watchdog._monitors == {}


# --- stuck actions and shutdown -------------------------------------------


def test_a_logged_stuck_action_does_nothing(watchdog):
    watchdog._stuck_action = "log"

    assert watchdog._handle_stuck_loop() is None


def test_an_exiting_stuck_action_raises(watchdog):
    watchdog._stuck_action = "exit"

    with pytest.raises(SystemExit):
        watchdog._handle_stuck_loop()


def test_an_aborting_stuck_action_calls_abort(watchdog, monkeypatch):
    calls = []
    monkeypatch.setattr(_watchdog.os, "abort", lambda: calls.append("abort"))
    watchdog._stuck_action = "abort"

    watchdog._handle_stuck_loop()

    assert calls == ["abort"]


def test_stopping_the_watchdog_joins_the_thread(watchdog):
    watchdog.shutdown()

    assert watchdog._stop.is_set() is True
    assert watchdog._thread.is_alive() is False


# --- module level helpers --------------------------------------------------


def test_the_operation_timeout_cancels_its_handle(monkeypatch):
    calls = []

    class _Handle:
        def cancel(self):
            calls.append("cancel")

    monkeypatch.setattr(_watchdog, "cpu_timeout", lambda timeout, callback: _Handle())

    with _watchdog.op_timeout(1.0):
        assert calls == []

    assert calls == ["cancel"]


def test_the_operation_timeout_cancels_after_an_exception(monkeypatch):
    calls = []

    class _Handle:
        def cancel(self):
            calls.append("cancel")

    monkeypatch.setattr(_watchdog, "cpu_timeout", lambda timeout, callback: _Handle())

    with pytest.raises(RuntimeError):
        with _watchdog.op_timeout(1.0):
            raise RuntimeError("stop")

    assert calls == ["cancel"]
