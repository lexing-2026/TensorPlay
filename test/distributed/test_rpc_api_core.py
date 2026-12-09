"""RPC runtime state, futures, worker lookups and reference handles."""

import collections
from concurrent.futures import Future as ConcurrentFuture

import pytest

from tensorplay.distributed.rpc import api, internal


@pytest.fixture
def clean_runtime(monkeypatch):
    monkeypatch.setattr(api, "_agent", None)
    monkeypatch.setattr(api, "_workers", {})
    monkeypatch.setattr(api, "_current_worker", None)
    monkeypatch.setattr(api, "_native_runtime", None)
    monkeypatch.setattr(api, "_ALL_WORKER_NAMES", set())
    monkeypatch.setattr(
        api,
        "_all_gather_sequence_id_to_states",
        collections.defaultdict(api.AllGatherStates),
    )
    return api


# --- worker info -----------------------------------------------------------


def test_a_worker_info_renders_its_name_and_id():
    info = api.WorkerInfo(name="worker-1", id=7)

    assert str(info) == "WorkerInfo(name='worker-1', id=7)"


def test_worker_info_needs_an_initialized_runtime(clean_runtime):
    with pytest.raises(RuntimeError, match="not been initialized"):
        api.get_worker_info()


def test_worker_info_can_be_fetched_by_name(clean_runtime, monkeypatch):
    class _Agent:
        def get_worker_info(self, name=None):
            return api.WorkerInfo(name or "self", 1)

    monkeypatch.setattr(api, "_agent", _Agent())

    assert api.get_worker_info().name == "self"
    assert api.get_worker_info("peer").name == "peer"


def test_the_current_agent_requires_initialization(clean_runtime):
    with pytest.raises(RuntimeError, match="not been initialized"):
        api._get_current_rpc_agent()


# --- futures ---------------------------------------------------------------


def test_a_completed_future_holds_its_value():
    future = api._Future.completed(5)

    assert future.done() is True
    assert future.wait() == 5
    assert future.value() == 5
    assert future.exception() is None


def test_a_failed_future_reports_its_exception():
    future = api._Future()
    error = ValueError("boom")
    future.set_exception(error)

    assert future.done() is True
    assert future.exception() is error
    with pytest.raises(ValueError, match="boom"):
        future.value()


def test_a_later_result_does_not_replace_a_settled_future():
    future = api._Future.completed(1)

    future.set_result(2)
    future.set_exception(ValueError("ignored"))

    assert future.value() == 1


def test_a_callback_chains_a_value():
    chained = api._Future.completed(3).then(lambda future: future.value() + 1)

    assert chained.value() == 4


def test_a_callback_can_return_another_future():
    chained = api._Future.completed(3).then(
        lambda future: api._Future.completed(future.value() * 2)
    )

    assert chained.value() == 6


def test_a_callback_can_wait_for_a_concurrent_future():
    concurrent = ConcurrentFuture()
    chained = api._Future(concurrent).then(lambda future: future.value() * 2)

    assert chained.done() is False

    concurrent.set_result(4)

    assert chained.value() == 8


def test_a_callback_error_is_forwarded():
    def broken(future):
        raise RuntimeError("callback failed")

    chained = api._Future.completed(1).then(broken)

    with pytest.raises(RuntimeError, match="callback failed"):
        chained.value()


def test_a_future_with_wait_and_then_is_resolved():
    class _Awaitable:
        def wait(self, timeout=None):
            return 9

        def then(self, callback):
            return self

    assert api._resolve_future(_Awaitable()) == 9
    assert api._resolve_future(api._Future.completed(2)) == 2
    assert api._resolve_future(7) == 7


# --- worker resolution -----------------------------------------------------


def test_a_worker_info_is_returned_unchanged():
    info = api.WorkerInfo("w", 1)

    assert api._to_worker_info(info) is info


def test_an_integer_is_a_worker_id(clean_runtime, monkeypatch):
    monkeypatch.setattr(
        api, "get_worker_info", lambda target: api.WorkerInfo(f"id-{target}", target)
    )

    assert api._to_worker_info(3).name == "id-3"


def test_a_rank_prefix_names_a_rank(clean_runtime, monkeypatch):
    monkeypatch.setattr(
        api, "get_worker_info", lambda target: api.WorkerInfo(f"rank-{target}", target)
    )

    assert api._to_worker_info("rank:4").name == "rank-4"


def test_a_known_name_uses_the_worker_table(clean_runtime, monkeypatch):
    monkeypatch.setattr(
        api, "_workers", {"peer": api.WorkerInfo("peer", 2)}
    )

    assert api._to_worker_info("peer").id == 2


def test_an_unknown_name_is_asked_of_the_agent(clean_runtime, monkeypatch):
    class _Agent:
        def get_worker_info(self, name):
            return api.WorkerInfo(name, 5)

    monkeypatch.setattr(api, "_agent", _Agent())

    assert api._to_worker_info("other").id == 5


def test_an_unknown_worker_is_rejected(clean_runtime):
    with pytest.raises(ValueError, match="cannot resolve worker"):
        api._to_worker_info("missing")


# --- timeouts --------------------------------------------------------------


def test_an_unset_timeout_uses_the_global_value(clean_runtime, monkeypatch):
    monkeypatch.setattr(api, "get_rpc_timeout", lambda: 42.0)

    assert api._resolve_timeout(None) == 42.0
    assert api._resolve_timeout(-1.0) == 42.0


def test_a_zero_timeout_means_no_timeout(clean_runtime):
    assert api._resolve_timeout(0) is None


def test_a_positive_timeout_is_a_float(clean_runtime):
    assert api._resolve_timeout(2) == 2.0


def test_the_default_timeout_is_used_without_an_agent(clean_runtime):
    assert api.get_rpc_timeout() == 60.0


def test_a_native_timeout_is_preferred(clean_runtime, monkeypatch):
    class _Native:
        def get_rpc_timeout(self):
            return 12.5

    class _Agent:
        native = _Native()

    monkeypatch.setattr(api, "_agent", _Agent())

    assert api.get_rpc_timeout() == 12.5


def test_the_options_timeout_is_the_fallback(clean_runtime, monkeypatch):
    class _Options:
        rpc_timeout = 7.0

    class _Agent:
        native = None

        @staticmethod
        def get_backend_options():
            return _Options()

    monkeypatch.setattr(api, "_agent", _Agent())

    assert api.get_rpc_timeout() == 7.0


def test_a_negative_timeout_is_rejected(clean_runtime):
    with pytest.raises(ValueError, match="non-negative"):
        api._set_rpc_timeout(-1)


def test_setting_a_timeout_needs_a_runtime(clean_runtime):
    with pytest.raises(RuntimeError, match="not been initialized"):
        api._set_rpc_timeout(1)


def test_setting_a_timeout_updates_the_runtime(clean_runtime, monkeypatch):
    class _Native:
        def __init__(self):
            self.seen = None

        def set_rpc_timeout(self, timeout):
            self.seen = timeout

    class _Options:
        rpc_timeout = 1.0

    native = _Native()
    options = _Options()

    class _Agent:
        pass

    agent = _Agent()
    agent.native = native
    agent.get_backend_options = lambda: options
    monkeypatch.setattr(api, "_agent", agent)

    api._set_rpc_timeout(9)

    assert native.seen == 9.0
    assert options.rpc_timeout == 9.0


# --- call validation -------------------------------------------------------


def test_a_non_callable_is_rejected():
    with pytest.raises(TypeError, match="callable"):
        api._validate_rpc_call(3, (), {})


def test_a_callable_with_picklable_arguments_is_accepted():
    api._validate_rpc_call(len, ([1, 2],), {})


def test_the_initialized_decorator_guards_calls(clean_runtime):
    @api._require_initialized
    def guarded():
        return "ok"

    with pytest.raises(RuntimeError, match="init_rpc"):
        guarded()


def test_the_initialized_decorator_passes_through(clean_runtime, monkeypatch):
    monkeypatch.setattr(api, "_agent", object())

    @api._require_initialized
    def guarded():
        return "ok"

    assert guarded() == "ok"


# --- local execution -------------------------------------------------------


def test_a_local_call_runs_in_the_rpc_thread_state(clean_runtime):
    seen = {}

    def work(value):
        seen["in_rpc"] = api._thread_local.in_rpc
        return value + 1

    result = api._execute(work, (1,), {}, api.WorkerInfo("peer", 1))

    assert result == 2
    assert seen["in_rpc"] is True
    assert api._thread_local.in_rpc is False


def test_an_async_function_result_is_resolved(clean_runtime):
    def work(value):
        return api._Future.completed(value * 2)

    work._wrapped_async_rpc_function = True

    assert api._execute(work, (2,), {}, api.WorkerInfo("peer", 1)) == 4


def test_a_remote_exception_is_raised(clean_runtime):
    def work():
        return internal.RemoteException("remote problem", ValueError)

    with pytest.raises(ValueError, match="remote problem"):
        api._execute(work, (), {}, api.WorkerInfo("peer", 1))


def test_execution_records_a_profile_event(clean_runtime, monkeypatch):
    events = []
    monkeypatch.setattr(api, "_current_worker", None)
    from tensorplay.distributed.rpc import server_process_global_profiler

    monkeypatch.setattr(server_process_global_profiler, "_events", events)

    api._execute(len, ([1, 2],), {}, api.WorkerInfo("peer", 1))

    assert events
    assert events[0].destination == "peer"


# --- profiling context -----------------------------------------------------


def test_a_record_context_emits_an_event(clean_runtime, monkeypatch):
    events = []
    from tensorplay.distributed.rpc import server_process_global_profiler

    monkeypatch.setattr(server_process_global_profiler, "_events", events)
    monkeypatch.setattr(
        api, "get_worker_info", lambda: api.WorkerInfo("self", 0)
    )

    with api._record_context("rpc_sync#f") as key:
        assert key == "rpc_sync#f"

    assert events
    assert events[0].name == "rpc_sync#f"
    assert events[0].caller == "self"


def test_profiling_can_be_disabled(clean_runtime):
    context = api._enable_rpc_profiler(
        False, "f", len, internal.RPCExecMode.SYNC, api.WorkerInfo("peer", 1)
    )

    with context as value:
        assert value is None


def test_profiling_keys_name_the_endpoints(clean_runtime, monkeypatch):
    monkeypatch.setattr(
        api, "get_worker_info", lambda: api.WorkerInfo("self", 0)
    )

    context = api._enable_rpc_profiler(
        True, "run", len, internal.RPCExecMode.SYNC, api.WorkerInfo("peer", 1)
    )

    with context as key:
        assert key == "rpc_sync#run(self -> peer)"


# --- all gather ------------------------------------------------------------


def test_gathering_waits_for_every_worker(clean_runtime, monkeypatch):
    monkeypatch.setattr(api, "_ALL_WORKER_NAMES", {"a", "b"})
    states = api._all_gather_sequence_id_to_states["seq"]

    api._gather_to_leader("seq", "a", 1)

    assert states.gathered_objects == {"a": 1}
    assert states.proceed_signal.is_set() is False

    api._gather_to_leader("seq", "b", 2)

    assert states.gathered_objects == {"a": 1, "b": 2}
    assert states.proceed_signal.is_set() is True


def test_an_unexpected_gather_is_rejected(clean_runtime, monkeypatch):
    api._all_gather_sequence_id_to_states["seq"]

    with pytest.raises(AssertionError, match="not expected"):
        api._gather_to_leader("seq", "b", 1, worker_names={"a"})


def test_a_worker_cannot_gather_twice(clean_runtime, monkeypatch):
    api._all_gather_sequence_id_to_states["seq"]

    api._gather_to_leader("seq", "a", 1, worker_names={"a", "b"})

    with pytest.raises(AssertionError, match="twice"):
        api._gather_to_leader("seq", "a", 2, worker_names={"a", "b"})


def test_broadcasting_publishes_the_gathered_map(clean_runtime):
    states = api._all_gather_sequence_id_to_states["seq"]

    api._broadcast_to_followers("seq", {"a": 1})

    assert states.gathered_objects == {"a": 1}
    assert states.proceed_signal.is_set() is True


def test_broadcasting_twice_is_rejected(clean_runtime):
    api._all_gather_sequence_id_to_states["seq"]
    api._broadcast_to_followers("seq", {})

    with pytest.raises(AssertionError, match="twice"):
        api._broadcast_to_followers("seq", {})


# --- invocation dispatch ---------------------------------------------------


def test_invocation_requires_a_callable():
    with pytest.raises(TypeError, match="callable"):
        api._invoke_rpc("peer", 3, internal.RPCExecMode.SYNC)


def test_invocation_dispatches_by_mode(monkeypatch):
    calls = []
    monkeypatch.setattr(api, "rpc_sync", lambda *a, **k: calls.append(("sync", a)) or "s")
    monkeypatch.setattr(api, "rpc_async", lambda *a, **k: calls.append(("async", a)) or "a")
    monkeypatch.setattr(api, "remote", lambda *a, **k: calls.append(("remote", a)) or "r")

    assert api._invoke_rpc("peer", len, internal.RPCExecMode.SYNC, ([1],), {}) == "s"
    assert api._invoke_rpc("peer", len, internal.RPCExecMode.ASYNC, ([1],), {}) == "a"
    assert api._invoke_rpc("peer", len, internal.RPCExecMode.REMOTE, ([1],), {}) == "r"

    assert [mode for mode, _ in calls] == ["sync", "async", "remote"]


# --- reference handles -----------------------------------------------------


def test_a_reference_wraps_a_local_value(clean_runtime):
    reference = api.RRef(5)

    assert reference.owner() == "local"
    assert reference.local_value() == 5
    assert reference.confirmed_by_owner() is True
    assert reference.is_owner() is False
    assert reference._get_type() is int
    assert "owner='local'" in repr(reference)


def test_a_reference_requires_a_value(clean_runtime):
    with pytest.raises(TypeError, match="requires a value"):
        api.RRef()


def test_a_reference_type_can_be_fetched_without_blocking(clean_runtime):
    reference = api.RRef("text")

    future = reference._get_type(blocking=False)

    assert isinstance(future, api._Future)
    assert future.value() is str


def test_a_reference_round_trips_through_serialization(clean_runtime, monkeypatch):
    monkeypatch.setattr(api, "_workers", {"local": api.WorkerInfo("local", 0)})
    reference = api.RRef(11)

    payload = reference._serialize()
    restored = api.RRef._deserialize(payload)

    assert payload == {
        "owner": "local",
        "id": reference._id,
        "value": 11,
    }
    assert restored.local_value() == 11


def test_a_reference_reduces_to_its_deserializer(clean_runtime, monkeypatch):
    monkeypatch.setattr(api, "_workers", {"local": api.WorkerInfo("local", 0)})
    reference = api.RRef(3)

    function, payload = reference.__reduce__()
    restored = function(payload[0])

    assert payload[0]["value"] == 3
    assert restored.local_value() == 3


def test_forking_a_reference_shares_its_value(clean_runtime):
    reference = api.RRef(4)

    forked = reference.fork()

    assert forked is not reference
    assert forked._id != reference._id
    assert forked.local_value() == 4
    assert forked.owner() == reference.owner()


def test_backward_needs_a_native_reference(clean_runtime):
    reference = api.RRef(1)

    with pytest.raises(RuntimeError, match="native runtime"):
        reference.backward()


def test_reference_proxies_pick_their_api(clean_runtime):
    reference = api.RRef(1)

    assert reference.rpc_sync().rpc_api is api.rpc_sync
    assert reference.rpc_async().rpc_api is api.rpc_async
    assert reference.remote().rpc_api is api.remote
