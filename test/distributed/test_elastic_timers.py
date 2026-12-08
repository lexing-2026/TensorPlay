"""Elastic timer client, queue and server on an in-process queue."""

import os
import queue
from datetime import datetime

from tensorplay.distributed.elastic.timer import local_timer
from tensorplay.distributed.elastic.timer.api import TimerRequest


def make_queue():
    return queue.Queue()


# --- client ----------------------------------------------------------------


def test_starting_a_timer_forwards_the_request():
    transport = make_queue()
    client = local_timer.LocalTimerClient(transport)
    request = TimerRequest(1, "scope", 10.0)

    client.start_timer(request)

    assert transport.get() == request


def test_acquiring_a_scope_converts_a_datetime():
    transport = make_queue()
    client = local_timer.LocalTimerClient(transport)

    client.acquire_scope("scope", datetime.fromtimestamp(50.0))

    request = transport.get()
    assert isinstance(request, local_timer._ProcessTimerRequest)
    assert request.worker_id == os.getpid()
    assert request.scope_id == "scope"
    assert request.expiration_time == 50.0


def test_acquiring_a_scope_accepts_a_number():
    transport = make_queue()

    local_timer.LocalTimerClient(transport).acquire_scope("scope", 12.5)

    assert transport.get().expiration_time == 12.5


def test_acquiring_and_releasing_publish_a_request():
    transport = make_queue()
    client = local_timer.LocalTimerClient(transport)

    client.acquire("scope", 60.5)
    acquire = transport.get()
    client.release("scope")
    release = transport.get()

    assert acquire.scope_id == "scope"
    assert acquire.expiration_time == 60.5
    assert release.scope_id == "scope"
    assert release.expiration_time == 0.0


def test_cancelling_a_scope_releases_it():
    transport = make_queue()
    client = local_timer.LocalTimerClient(transport)

    client.cancel_scope("scope")

    request = transport.get()
    assert request.scope_id == "scope"
    assert request.expiration_time == 0.0


# --- request queue ---------------------------------------------------------


def test_the_queue_reports_its_size():
    transport = make_queue()
    requests = local_timer.MultiprocessingRequestQueue(transport)

    requests.put(TimerRequest(1, "a", 1.0))

    assert requests.size() == 1


def test_a_queue_without_a_size_returns_zero():
    class _Queue:
        def qsize(self):
            raise NotImplementedError

    assert local_timer.MultiprocessingRequestQueue(_Queue()).size() == 0


def test_getting_one_request_returns_none_when_empty():
    requests = local_timer.MultiprocessingRequestQueue(make_queue())

    assert requests.get() is None


def test_getting_a_batch_collects_available_requests():
    transport = make_queue()
    requests = local_timer.MultiprocessingRequestQueue(transport)
    requests.put(TimerRequest(1, "a", 1.0))
    requests.put(TimerRequest(2, "b", 2.0))

    batch = requests.get(size=3, timeout=0.01)

    assert [request.scope_id for request in batch] == ["a", "b"]


def test_an_empty_batch_is_empty():
    requests = local_timer.MultiprocessingRequestQueue(make_queue())

    assert requests.get(size=3, timeout=0.01) == []


# --- server ----------------------------------------------------------------


def server():
    return local_timer.LocalTimerServer(make_queue())


def test_registering_keeps_one_timer_per_worker_and_scope():
    instance = server()
    instance.register_timers(
        [
            local_timer._ProcessTimerRequest("a", datetime.fromtimestamp(10), 1),
            local_timer._ProcessTimerRequest("b", datetime.fromtimestamp(20), 2),
        ]
    )

    assert sorted(instance._timers) == [(1, "a"), (2, "b")]


def test_a_negative_expiration_removes_the_timer():
    instance = server()
    instance.register_timers(
        [local_timer._ProcessTimerRequest("a", datetime.fromtimestamp(10), 1)]
    )

    instance.register_timers(
        [local_timer._ProcessTimerRequest("a", -1.0, 1)]
    )

    assert instance._timers == {}


def test_clearing_drops_every_timer_of_a_worker():
    instance = server()
    instance.register_timers(
        [
            local_timer._ProcessTimerRequest("a", 10.0, 1),
            local_timer._ProcessTimerRequest("b", 20.0, 2),
            local_timer._ProcessTimerRequest("c", 30.0, 2),
        ]
    )

    instance.clear_timers({2})

    assert sorted(instance._timers) == [(1, "a")]


def test_expired_timers_are_grouped_by_worker():
    instance = server()
    instance.register_timers(
        [
            local_timer._ProcessTimerRequest("a", 10.0, 1),
            local_timer._ProcessTimerRequest("b", 20.0, 1),
            local_timer._ProcessTimerRequest("c", 30.0, 1),
        ]
    )

    expired = instance.get_expired_timers(20.0)

    assert {worker: [request.scope_id for request in requests] for worker, requests in expired.items()} == {
        1: ["a", "b"]
    }


def test_reaping_a_missing_worker_succeeds():
    assert server()._reap_worker(999_999) is True


def test_a_request_without_a_worker_is_ignored():
    instance = server()

    assert instance._handle_timer(type("_Request", (), {"worker_id": None})()) is True


def test_a_failed_reap_is_reported(monkeypatch):
    instance = server()

    def fail(worker_id):
        raise OSError("no permission")

    monkeypatch.setattr(instance, "_reap_worker", fail)

    assert instance._handle_timer(type("_Request", (), {"worker_id": 5})()) is False


class _ScriptedQueue:
    def __init__(self, items):
        self._items = list(items)

    def get(self, *args, **kwargs):
        return self._items.pop(0) if self._items else None


def test_waiting_timers_are_registered_and_zero_deadlines_removed():
    expired = type(
        "_Request", (), {"scope": "old", "expire_time": datetime.fromtimestamp(0)}
    )
    instance = server()
    instance.register_timers(
        [local_timer._ProcessTimerRequest("old", 40.0, os.getpid())]
    )
    instance._request_queue = _ScriptedQueue(
        [TimerRequest(7, "fresh", 5.0), expired()]
    )

    instance._process_waiting_timers()

    assert sorted(instance._timers) == [(os.getpid(), "fresh")]

    instance.register_timers(
        [local_timer._ProcessTimerRequest("old", 40.0, os.getpid())]
    )
    instance._request_queue = _ScriptedQueue([expired()])
    instance._process_waiting_timers()

    assert sorted(instance._timers) == [(os.getpid(), "fresh")]
