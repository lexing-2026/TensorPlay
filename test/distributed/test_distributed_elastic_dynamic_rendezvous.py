"""Dynamic rendezvous state machine, settings and handler plumbing.

The state machine is driven with in-memory backends and fake state holders so
each transition can be checked without any real store or worker process.
"""

import dataclasses
import pickle
import socket
import time
import weakref
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import tensorplay.distributed as dist
from tensorplay.distributed.elastic.events import NodeState
from tensorplay.distributed.elastic.rendezvous import dynamic_rendezvous as module
from tensorplay.distributed.elastic.rendezvous.api import (
    RendezvousClosedError,
    RendezvousError,
    RendezvousGracefulExitError,
    RendezvousParameters,
    RendezvousStateError,
    RendezvousTimeout,
    RendezvousTimeoutError,
)
from tensorplay.distributed.elastic.rendezvous.dynamic_rendezvous import (
    DynamicRendezvousHandler,
    RendezvousSettings,
    _Action,
    _BackendRendezvousStateHolder,
    _DistributedRendezvousOpExecutor,
    _NodeDesc,
    _NodeDescGenerator,
    _RendezvousCloseOp,
    _RendezvousContext,
    _RendezvousExitOp,
    _RendezvousJoinOp,
    _RendezvousKeepAliveOp,
    _RendezvousState,
    _remove_participant_epilogue,
    _should_keep_alive,
    create_handler,
    get_method_name,
)

# --- fixtures and helpers -------------------------------------------------


def _node(addr="host", pid=1, local_id=0):
    return _NodeDesc(addr=addr, pid=pid, local_id=local_id)


def _settings(min_nodes=1, max_nodes=2, **overrides):
    values = dict(
        run_id="run",
        min_nodes=min_nodes,
        max_nodes=max_nodes,
        timeout=RendezvousTimeout(
            join=timedelta(seconds=600),
            last_call=timedelta(seconds=30),
            close=timedelta(seconds=30),
            heartbeat=timedelta(seconds=5),
        ),
        keep_alive_interval=timedelta(hours=1),
        keep_alive_max_attempt=3,
    )
    values.update(overrides)
    return RendezvousSettings(**values)


def _ctx(node, settings=None, state=None, **state_kwargs):
    settings = settings or _settings()
    state = state or _RendezvousState()
    for key, value in state_kwargs.items():
        setattr(state, key, value)
    return _RendezvousContext(node, state, settings)


def _heartbeat_ago(state, node, seconds):
    state.last_heartbeats[node] = datetime.now(timezone.utc) - timedelta(
        seconds=seconds
    )


class _Backend:
    def __init__(self, store=None, set_response=None, get_response=None, name="fake"):
        self._store = store
        self._set_response = set_response
        self._get_response = get_response
        self.name = name
        self.set_calls = []
        self.get_calls = 0

    def set_state(self, state, token):
        self.set_calls.append((state, token))
        return self._set_response

    def get_state(self):
        self.get_calls += 1
        return self._get_response


class _Holder(module._RendezvousStateHolder):
    def __init__(self, state=None, backend=None):
        self._state = state or _RendezvousState()
        self._backend = backend
        self.syncs = 0
        self.dirty = 0

    @property
    def state(self):
        return self._state

    def sync(self):
        self.syncs += 1

    def mark_dirty(self):
        self.dirty += 1


class _Executor:
    def __init__(self):
        self.calls = []
        self.error = None

    def run(self, op, deadline, update_deadline=None):
        self.calls.append((op, deadline, update_deadline))
        if self.error is not None:
            raise self.error


class _Sequence:
    def __init__(self, actions):
        self.actions = list(actions)

    def __call__(self, ctx, deadline):
        return self.actions.pop(0)


# --- caller names ---------------------------------------------------------


def test_method_names_use_the_requested_stack_depth():
    assert get_method_name(0) == "get_method_name"


def test_out_of_range_depths_have_a_fallback():
    assert get_method_name(500) == "no_method_name"


# --- settings -------------------------------------------------------------


def test_default_settings_describe_a_single_node():
    settings = RendezvousSettings(run_id="run")

    assert (settings.min_nodes, settings.max_nodes) == (1, 1)
    assert settings.join == timedelta(seconds=600)
    assert settings.last_call == timedelta(seconds=30)
    assert settings.close == timedelta(seconds=30)
    assert settings.heartbeat == timedelta(seconds=5)
    assert settings.keep_alive_interval == timedelta(seconds=5) / 3
    assert settings.keep_alive_max_attempt == 3


def test_leading_string_arguments_fill_the_core_fields():
    settings = RendezvousSettings("run", 2, 4)

    assert settings.run_id == "run"
    assert (settings.min_nodes, settings.max_nodes) == (2, 4)


def test_timedelta_arguments_fill_the_timeouts():
    settings = RendezvousSettings(
        timedelta(seconds=1),
        timedelta(seconds=2),
        timedelta(seconds=3),
        timedelta(seconds=4),
        2,
        3,
    )

    assert settings.join == timedelta(seconds=1)
    assert settings.last_call == timedelta(seconds=2)
    assert settings.close == timedelta(seconds=3)
    assert settings.heartbeat == timedelta(seconds=4)
    assert (settings.min_nodes, settings.max_nodes) == (2, 3)
    assert settings.keep_alive_interval == timedelta(seconds=4) / 3


def test_explicit_timeouts_drive_the_default_keep_alive_interval():
    settings = RendezvousSettings(
        run_id="run", timeout=RendezvousTimeout(heartbeat=timedelta(seconds=9))
    )

    assert settings.keep_alive_interval == timedelta(seconds=3)


def test_explicit_intervals_are_preserved():
    settings = RendezvousSettings(
        run_id="run", keep_alive_interval=timedelta(seconds=7)
    )

    assert settings.keep_alive_interval == timedelta(seconds=7)


def test_node_counts_are_coerced_to_integers():
    settings = RendezvousSettings("run", "2", "3")

    assert (settings.min_nodes, settings.max_nodes) == (2, 3)


def test_node_descriptors_report_their_identity():
    node = _node("addr", 7, 2)

    assert repr(node) == "addr_7_2"
    assert node < _node("addr", 7, 3)


def test_node_descriptors_are_immutable():
    node = _node()

    with pytest.raises(dataclasses.FrozenInstanceError):
        node.addr = "other"


def test_generated_descriptors_are_unique_per_instance():
    generator = _NodeDescGenerator()

    first = generator.generate("local")
    second = generator.generate("local")

    assert (first.addr, second.addr) == ("local", "local")
    assert (first.local_id, second.local_id) == (0, 1)
    assert first.pid == second.pid


def test_generated_descriptors_default_to_the_host_name(monkeypatch):
    monkeypatch.setattr(module.socket, "getfqdn", lambda: "machine")

    node = _NodeDescGenerator().generate()

    assert node.addr == "machine"


# --- state and pruning ----------------------------------------------------


def test_dead_nodes_are_pruned_from_every_collection():
    dead = _node("dead")
    alive = _node("alive")
    state = _RendezvousState()
    state.participants = {dead: 0, alive: 1}
    state.wait_list = {dead}
    state.redundancy_list = {dead}
    _heartbeat_ago(state, dead, 10)
    _heartbeat_ago(state, alive, 1)

    removed = state.prune_dead_nodes(5_000)

    assert removed == [dead]
    assert state.participants == {alive: 1}
    assert dead not in state.wait_list
    assert dead not in state.redundancy_list
    assert dead not in state.last_heartbeats


def test_living_nodes_are_kept():
    state = _RendezvousState()
    node = _node()
    state.participants = {node: 0}
    _heartbeat_ago(state, node, 1)

    assert state.prune_dead_nodes(60_000) == []
    assert state.participants == {node: 0}


def test_a_completed_round_without_participants_advances():
    state = _RendezvousState()
    state.complete = True

    _remove_participant_epilogue(state, _settings())

    assert state.complete is False
    assert state.round == 1


def test_a_completed_round_with_participants_stays_put():
    state = _RendezvousState()
    state.complete = True
    state.participants = {_node(): 0}

    _remove_participant_epilogue(state, _settings())

    assert state.complete is True
    assert state.round == 0


def test_an_incomplete_round_below_min_nodes_forgets_its_deadline():
    state = _RendezvousState()
    state.deadline = datetime.now(timezone.utc)
    state.participants = {_node(): 0}

    _remove_participant_epilogue(state, _settings(min_nodes=2))

    assert state.deadline is None


def test_an_incomplete_round_with_enough_nodes_keeps_its_deadline():
    state = _RendezvousState()
    deadline = datetime.now(timezone.utc)
    state.deadline = deadline
    state.participants = {_node(): 0}

    _remove_participant_epilogue(state, _settings(min_nodes=1))

    assert state.deadline is deadline


# --- backend-backed state holder ------------------------------------------


def _holder(backend=None, settings=None, **kwargs):
    return _BackendRendezvousStateHolder(
        backend or _Backend(), settings or _settings(), **kwargs
    )


def test_dirty_syncs_persist_the_state_and_track_the_token():
    stored = _RendezvousState()
    stored.round = 4
    backend = _Backend(set_response=(pickle.dumps(stored), "token", True))
    holder = _holder(backend)
    holder.mark_dirty()

    has_set = holder.sync()

    assert has_set is True
    assert holder.state.round == 4
    assert holder._token == "token"
    assert holder._dirty is False


def test_two_element_write_responses_compare_the_candidate():
    stored = _RendezvousState()
    stored.round = 2

    accepted = _holder(_Backend(set_response=(pickle.dumps(stored), "t")))
    accepted.mark_dirty()
    accepted._state.round = 2

    other = _RendezvousState()
    other.round = 9
    rejected = _holder(_Backend(set_response=(pickle.dumps(other), "t")))
    rejected.mark_dirty()

    assert accepted.sync() is True
    assert rejected.sync() is False
    assert rejected.state.round == 9


def test_a_missing_write_response_resets_the_state():
    holder = _holder(_Backend(set_response=None))
    holder.mark_dirty()

    assert holder.sync() is False
    assert holder.state.round == 0


def test_recent_syncs_are_cached():
    state = _RendezvousState()
    state.round = 3
    backend = _Backend(get_response=(pickle.dumps(state), "token"))
    holder = _holder(backend, cache_duration=60)

    assert holder.sync() is None
    assert holder.sync() is None
    assert backend.get_calls == 1
    assert holder.state.round == 3
    assert holder._token == "token"


def test_a_zero_cache_duration_always_reads():
    state = _RendezvousState()
    backend = _Backend(get_response=(pickle.dumps(state), "token"))
    holder = _holder(backend, cache_duration=0)

    holder.sync()
    holder.sync()

    assert backend.get_calls == 2


def test_corrupt_states_are_reported():
    holder = _holder(_Backend(get_response=(b"not-a-pickle", "token")))

    with pytest.raises(RendezvousStateError, match="corrupt"):
        holder.sync()


def test_wrong_state_types_are_reported():
    holder = _holder(_Backend(get_response=(pickle.dumps({"round": 1}), "token")))

    with pytest.raises(RendezvousStateError, match="invalid type"):
        holder.sync()


def test_sanitising_removes_dead_participants_and_marks_dirty():
    dead = _node("dead")
    state = _RendezvousState()
    state.participants = {dead: 0}
    _heartbeat_ago(state, dead, 10)
    settings = _settings(
        keep_alive_interval=timedelta(seconds=1), keep_alive_max_attempt=1
    )
    holder = _holder(
        _Backend(get_response=(pickle.dumps(state), "token")), settings=settings
    )

    holder.sync()

    assert holder._dead_nodes == [dead]
    assert dead not in holder.state.participants
    assert holder._dirty is True


def test_sanitising_keeps_live_participants_clean():
    node = _node()
    state = _RendezvousState()
    state.participants = {node: 0}
    _heartbeat_ago(state, node, 1)
    holder = _holder(
        _Backend(get_response=(pickle.dumps(state), "token")),
        settings=_settings(
            keep_alive_interval=timedelta(seconds=60), keep_alive_max_attempt=3
        ),
    )

    holder.sync()

    assert holder._dead_nodes == []
    assert holder.state.participants == {node: 0}
    assert holder._dirty is False


def test_holders_can_be_marked_dirty_explicitly():
    holder = _holder()

    holder.mark_dirty()

    assert holder._dirty is True


def test_holder_events_carry_the_run_id(monkeypatch):
    events = []
    monkeypatch.setattr(
        module, "construct_and_record_rdzv_event", lambda **kwargs: events.append(kwargs)
    )
    holder = _holder()

    holder._record("hello", NodeState.FAILED)

    assert events == [
        dict(node_state=NodeState.FAILED, run_id="run", message="hello")
    ]


def test_holders_reject_non_positive_cache_durations():
    holder = _holder(cache_duration=-5)

    assert holder._cache_duration == 0


# --- operation executor ---------------------------------------------------


def _run(holder, actions, **kwargs):
    executor = _DistributedRendezvousOpExecutor(
        kwargs.get("node", _node()), holder, kwargs.get("settings", _settings())
    )
    executor.run(_Sequence(actions), kwargs.get("deadline", time.monotonic() + 30))
    return executor


def test_executor_marks_two_transitions_per_action():
    holder = _Holder()

    _run(holder, [_Action.KEEP_ALIVE, _Action.FINISH])

    assert holder.syncs == 2
    assert holder.dirty == 1
    assert holder.state.last_heartbeats


def test_executor_reports_closed_rendezvous():
    holder = _Holder()

    with pytest.raises(RendezvousClosedError):
        _run(holder, [_Action.ERROR_CLOSED])


def test_executor_reports_timeouts():
    holder = _Holder()

    with pytest.raises(RendezvousTimeoutError):
        _run(holder, [_Action.ERROR_TIMEOUT])


def test_executor_sync_actions_pause_before_retrying(monkeypatch):
    delays = []
    monkeypatch.setattr(module, "_delay", delays.append)

    _run(_Holder(), [_Action.SYNC, _Action.FINISH])

    assert delays == [1]
    assert delays is not None


def test_executor_adds_participants_and_sets_the_last_call_deadline():
    node = _node()
    holder = _Holder()

    _run(holder, [_Action.ADD_TO_PARTICIPANTS, _Action.FINISH], node=node)

    assert holder.state.participants[node] == 0
    assert holder.state.deadline is not None
    assert holder.state.complete is False


def test_executor_completes_when_the_maximum_is_reached():
    node = _node()
    holder = _Holder()

    _run(
        holder,
        [_Action.ADD_TO_PARTICIPANTS, _Action.FINISH],
        node=node,
        settings=_settings(min_nodes=1, max_nodes=1),
    )

    assert holder.state.complete is True
    assert holder.state.deadline is None


def test_executor_adds_nodes_to_the_wait_and_redundancy_lists():
    node = _node()
    holder = _Holder()
    holder.state.redundancy_list.add(node)

    _run(holder, [_Action.ADD_TO_WAIT_LIST, _Action.FINISH], node=node)
    assert node in holder.state.wait_list
    assert node not in holder.state.redundancy_list

    _run(holder, [_Action.ADD_TO_REDUNDANCY_LIST, _Action.FINISH], node=node)
    assert node in holder.state.redundancy_list


def test_executor_removing_a_participant_advances_the_round():
    node = _node()
    holder = _Holder()
    holder.state.complete = True
    holder.state.participants = {node: 0}

    _run(holder, [_Action.REMOVE_FROM_PARTICIPANTS, _Action.FINISH], node=node)

    assert holder.state.participants == {}
    assert holder.state.round == 1


def test_executor_removing_from_wait_and_redundancy_lists_forgets_heartbeats():
    node = _node()
    holder = _Holder()
    holder.state.wait_list.add(node)
    holder.state.redundancy_list.add(node)
    holder.state.last_heartbeats[node] = datetime.now(timezone.utc)

    _run(holder, [_Action.REMOVE_FROM_WAIT_LIST, _Action.FINISH], node=node)
    assert node not in holder.state.wait_list

    _run(holder, [_Action.REMOVE_FROM_REDUNDANCY_LIST, _Action.FINISH], node=node)
    assert node not in holder.state.redundancy_list
    assert node not in holder.state.last_heartbeats


def test_executor_updates_the_deadline_after_leaving_the_redundancy_list():
    node = _node()
    holder = _Holder()
    holder.state.redundancy_list.add(node)
    executor = _DistributedRendezvousOpExecutor(node, holder, _settings())
    deadlines = []

    executor.run(
        _Sequence([_Action.REMOVE_FROM_REDUNDANCY_LIST, _Action.FINISH]),
        time.monotonic() + 1,
        update_deadline=lambda timeout: deadlines.append(timeout) or 123.0,
    )

    assert deadlines == [_settings().timeout.join]


def test_executor_assigns_ranks_when_completing():
    first = _node("a")
    second = _node("b")
    holder = _Holder()
    holder.state.participants = {second: 4, first: 7}

    _run(holder, [_Action.MARK_RENDEZVOUS_COMPLETE, _Action.FINISH])

    assert holder.state.complete is True
    assert holder.state.participants == {first: 0, second: 1}
    assert holder.state.deadline is None


def test_executor_marks_the_rendezvous_closed():
    holder = _Holder()

    _run(holder, [_Action.MARK_RENDEZVOUS_CLOSED, _Action.FINISH])

    assert holder.state.closed is True


def test_executor_events_include_the_node_identity(monkeypatch):
    events = []
    monkeypatch.setattr(
        module, "construct_and_record_rdzv_event", lambda **kwargs: events.append(kwargs)
    )
    node = _node("addr", 9, 1)
    executor = _DistributedRendezvousOpExecutor(node, _Holder(), _settings())

    executor._record("message")

    assert events == [
        dict(
            node_state=NodeState.RUNNING,
            run_id="run",
            message="message",
            hostname="addr",
            pid=9,
            local_id=1,
        )
    ]


# --- keep-alive decisions -------------------------------------------------


def test_keep_alive_is_needed_only_for_stale_heartbeats():
    node = _node()
    ctx = _ctx(node)

    assert _should_keep_alive(ctx) is False

    _heartbeat_ago(ctx.state, node, 7200)
    assert _should_keep_alive(ctx) is True


def test_recent_heartbeats_do_not_need_an_update():
    node = _node()
    ctx = _ctx(node)
    _heartbeat_ago(ctx.state, node, 1)

    assert _should_keep_alive(ctx) is False


# --- exit operation -------------------------------------------------------


def test_exit_finishes_for_non_participants():
    assert _RendezvousExitOp()(_ctx(_node()), time.monotonic() + 1) is _Action.FINISH


def test_exit_removes_participants_before_the_deadline():
    node = _node()
    ctx = _ctx(node, participants={node: 0})

    assert _RendezvousExitOp()(ctx, time.monotonic() + 1) is _Action.REMOVE_FROM_PARTICIPANTS


def test_exit_times_out_after_the_deadline():
    node = _node()
    ctx = _ctx(node, participants={node: 0})

    assert _RendezvousExitOp()(ctx, time.monotonic() - 1) is _Action.ERROR_TIMEOUT


# --- join operation -------------------------------------------------------


def test_join_rejects_new_nodes_once_closed():
    ctx = _ctx(_node(), closed=True)

    assert _RendezvousJoinOp()(ctx, time.monotonic() + 1) is _Action.ERROR_CLOSED


def test_join_lets_redundant_nodes_leave_a_closed_round():
    node = _node()
    ctx = _ctx(node, closed=True, redundancy_list={node})

    with pytest.raises(RendezvousGracefulExitError):
        _RendezvousJoinOp()(ctx, time.monotonic() + 1)


def test_join_keeps_redundant_nodes_alive_when_the_round_is_full():
    node = _node()
    other = _node("other")
    ctx = _ctx(node, participants={node: 0, other: 1}, redundancy_list={node})

    assert _RendezvousJoinOp()(ctx, time.monotonic() + 1) is _Action.SYNC


def test_join_moves_redundant_nodes_back_when_a_slot_opens():
    node = _node()
    ctx = _ctx(node, participants={}, redundancy_list={node})

    assert (
        _RendezvousJoinOp()(ctx, time.monotonic() + 1)
        is _Action.REMOVE_FROM_REDUNDANCY_LIST
    )


def test_join_finishes_completed_participants():
    node = _node()
    ctx = _ctx(node, participants={node: 0}, complete=True)

    assert _RendezvousJoinOp()(ctx, time.monotonic() + 1) is _Action.FINISH


def test_join_times_out_new_nodes_after_the_grace_period():
    ctx = _ctx(_node())

    assert (
        _RendezvousJoinOp()(ctx, time.monotonic() - 10) is _Action.ERROR_TIMEOUT
    )


def test_join_removes_participants_that_missed_the_deadline():
    node = _node()
    ctx = _ctx(node, participants={node: 0})

    assert (
        _RendezvousJoinOp()(ctx, time.monotonic() - 1)
        is _Action.REMOVE_FROM_PARTICIPANTS
    )


def test_join_removes_waiting_nodes_that_missed_the_deadline():
    node = _node()
    ctx = _ctx(node, wait_list={node})

    assert (
        _RendezvousJoinOp()(ctx, time.monotonic() - 1) is _Action.REMOVE_FROM_WAIT_LIST
    )


def test_join_queues_new_nodes_behind_a_completed_round():
    ctx = _ctx(_node(), complete=True, participants={_node("a"): 0})

    assert _RendezvousJoinOp()(ctx, time.monotonic() + 1) is _Action.ADD_TO_WAIT_LIST


def test_join_marks_full_completed_rounds_as_redundant():
    node = _node()
    ctx = _ctx(
        node,
        complete=True,
        participants={_node("a"): 0, _node("b"): 1},
    )

    assert (
        _RendezvousJoinOp()(ctx, time.monotonic() + 1) is _Action.ADD_TO_REDUNDANCY_LIST
    )


def test_join_completes_a_round_whose_last_call_deadline_passed():
    node = _node()
    ctx = _ctx(node, participants={node: 0})
    ctx.state.deadline = datetime.now(timezone.utc) - timedelta(seconds=1)

    assert (
        _RendezvousJoinOp()(ctx, time.monotonic() + 10)
        is _Action.MARK_RENDEZVOUS_COMPLETE
    )


def test_join_adds_new_nodes_while_a_round_is_open():
    ctx = _ctx(_node())

    assert (
        _RendezvousJoinOp()(ctx, time.monotonic() + 10) is _Action.ADD_TO_PARTICIPANTS
    )


def test_join_keeps_old_participants_alive_between_rounds():
    node = _node()
    ctx = _ctx(node, participants={node: 0})
    _heartbeat_ago(ctx.state, node, 7200)

    assert (
        _RendezvousJoinOp()(ctx, time.monotonic() + 10) is _Action.KEEP_ALIVE
    )


# --- close and keep-alive operations --------------------------------------


def test_close_finishes_when_already_closed():
    assert _RendezvousCloseOp()(_ctx(_node(), closed=True), time.monotonic() + 1) is _Action.FINISH


def test_close_times_out_after_the_deadline():
    assert _RendezvousCloseOp()(_ctx(_node()), time.monotonic() - 1) is _Action.ERROR_TIMEOUT


def test_close_marks_the_round_closed():
    assert _RendezvousCloseOp()(_ctx(_node()), time.monotonic() + 1) is _Action.MARK_RENDEZVOUS_CLOSED


def test_keep_alive_finishes_for_fresh_heartbeats():
    node = _node()
    ctx = _ctx(node)
    _heartbeat_ago(ctx.state, node, 1)

    assert _RendezvousKeepAliveOp()(ctx, time.monotonic() + 1) is _Action.FINISH


def test_keep_alive_refreshes_stale_heartbeats():
    node = _node()
    ctx = _ctx(node)
    _heartbeat_ago(ctx.state, node, 7200)

    assert _RendezvousKeepAliveOp()(ctx, time.monotonic() + 1) is _Action.KEEP_ALIVE


def test_keep_alive_times_out_after_the_deadline():
    node = _node()
    ctx = _ctx(node)
    _heartbeat_ago(ctx.state, node, 7200)

    assert _RendezvousKeepAliveOp()(ctx, time.monotonic() - 1) is _Action.ERROR_TIMEOUT


# --- handler construction -------------------------------------------------


def _handler(monkeypatch=None, store=None, settings=None, **kwargs):
    backend = kwargs.pop("backend", None) or _Backend(store or object())
    return DynamicRendezvousHandler(
        backend=backend,
        settings=settings or _settings(),
        **kwargs,
    )


def test_handlers_need_a_backend_and_settings():
    with pytest.raises(TypeError, match="backend and settings"):
        DynamicRendezvousHandler(backend=None, settings=_settings())
    with pytest.raises(TypeError, match="backend and settings"):
        DynamicRendezvousHandler(backend=_Backend(object()), settings=None)


def test_handlers_need_a_non_empty_run_id():
    with pytest.raises(ValueError, match="run id"):
        DynamicRendezvousHandler(
            backend=_Backend(object()), settings=RendezvousSettings()
        )


def test_handlers_validate_node_counts():
    with pytest.raises(ValueError, match="minimum number of nodes"):
        _handler(settings=_settings(min_nodes=0, max_nodes=1))
    with pytest.raises(ValueError, match="maximum number of nodes"):
        _handler(settings=_settings(min_nodes=3, max_nodes=2))


def test_handlers_need_a_store():
    backend = _Backend(store=None)

    with pytest.raises(ValueError, match="rendezvous store"):
        DynamicRendezvousHandler(backend=backend, settings=_settings())


def test_handlers_expose_their_backend_and_run_id():
    handler = _handler(backend=_Backend(object(), name="tcp"), backend_name="tcp")

    assert handler.get_backend() == "tcp"
    assert handler.get_run_id() == "run"
    assert handler.settings is handler._settings


def test_handlers_derive_the_store_from_the_backend():
    store = object()
    handler = _handler(store=store)

    assert handler._store is store


def test_handlers_generate_a_node_descriptor(monkeypatch):
    monkeypatch.setattr(module.socket, "getfqdn", lambda: "machine")

    handler = _handler(local_addr="local")

    assert handler._this_node.addr == "local"


def test_handlers_accept_an_explicit_node_positionally(tmp_path):
    node = _node("explicit", 3, 1)
    store = dist.FileStore(str(tmp_path / "store"))
    holder = _Holder(backend=_Backend(store))

    handler = DynamicRendezvousHandler(
        node,
        _settings(),
        "explicit",
        store,
        holder,
    )

    assert handler._this_node is node
    assert handler._store is store
    assert handler.get_backend() == "explicit"
    handler._stop_heartbeats()


def test_non_node_backends_still_need_a_store():
    with pytest.raises(ValueError, match="rendezvous store"):
        DynamicRendezvousHandler(backend="not-a-node", settings=_settings())


# --- handler construction from parameters ---------------------------------


def test_from_backend_accepts_positional_runtime_arguments():
    store = object()
    backend = _Backend(store, name="core")

    handler = DynamicRendezvousHandler.from_backend(
        "run",
        store,
        backend,
        2,
        4,
        "local",
        RendezvousTimeout(join=timedelta(seconds=12)),
        7,
        2,
    )

    assert (handler.settings.min_nodes, handler.settings.max_nodes) == (2, 4)
    assert handler.settings.join == timedelta(seconds=12)
    assert handler.settings.keep_alive_interval == timedelta(seconds=7)
    assert handler.settings.keep_alive_max_attempt == 2
    assert handler._local_addr == "local"
    assert handler.get_backend() == "core"
    handler._stop_heartbeats()


def test_from_backend_folds_keyword_runtime_arguments_into_positionals():
    store = object()
    backend = _Backend(store)

    handler = DynamicRendezvousHandler.from_backend(
        "run",
        store=store,
        backend=backend,
        min_nodes=2,
        max_nodes=3,
        local_addr="local",
        keep_alive_interval=6,
        keep_alive_max_attempt=4,
    )

    assert (handler.settings.min_nodes, handler.settings.max_nodes) == (2, 3)
    assert handler.settings.keep_alive_interval == timedelta(seconds=6)
    assert handler.settings.keep_alive_max_attempt == 4
    handler._stop_heartbeats()


def test_from_backend_uses_the_supplied_settings():
    settings = _settings()

    handler = DynamicRendezvousHandler.from_backend(
        "renamed", endpoint="host:1", settings=settings, store=object()
    )

    assert settings.run_id == "renamed"
    assert handler.get_run_id() == "renamed"
    handler._stop_heartbeats()


def test_from_backend_creates_a_backend_from_parameters(monkeypatch):
    backend = _Backend(object(), name="created")
    store = object()
    recorded = []

    def create(params, store_type="tcp"):
        recorded.append((params, store_type))
        return backend, store

    monkeypatch.setattr(module, "create_backend", create)

    handler = DynamicRendezvousHandler.from_backend(
        "run",
        endpoint="host:1234",
        min_nodes=2,
        max_nodes=3,
        local_addr="local",
        local_world_size=4,
        node_rank=1,
        store_type="file",
        config={"alpha": 1},
    )

    params, store_type = recorded[0]
    assert store_type == "file"
    assert params.backend == "core"
    assert params.endpoint == "host:1234"
    assert params.run_id == "run"
    assert params.local_addr == "local"
    assert params.local_world_size == 4
    assert params.node_rank == 1
    assert params.config == {"alpha": 1}
    assert handler._store is store
    handler._stop_heartbeats()


# --- handler runtime ------------------------------------------------------


def test_agent_stores_follow_the_environment(monkeypatch):
    handler = _handler()

    monkeypatch.delenv("TORCH_DISABLE_SHARE_RDZV_TCP_STORE", raising=False)
    assert handler.use_agent_store is True
    monkeypatch.setenv("TORCH_DISABLE_SHARE_RDZV_TCP_STORE", "1")
    assert handler.use_agent_store is False


def test_next_rendezvous_runs_exit_then_join(monkeypatch):
    handler = _handler()
    holder = _Holder()
    executor = _Executor()
    handler._state_holder = holder
    handler._executor = executor
    node = handler._this_node
    holder.state.participants = {node: 2, _node("other"): 0}
    monkeypatch.setenv("TORCH_DISABLE_SHARE_RDZV_TCP_STORE", "1")
    monkeypatch.setattr(
        module,
        "RendezvousStoreInfo",
        SimpleNamespace(build=lambda rank, store, local_addr: "bootstrap"),
    )

    info = handler.next_rendezvous()

    assert [type(call[0]) for call in executor.calls] == [
        _RendezvousExitOp,
        _RendezvousJoinOp,
    ]
    assert info.rank == 2
    assert info.world_size == 2
    assert info.bootstrap_store_info == "bootstrap"
    assert info.participants == sorted(holder.state.participants)
    assert info.wait_list == []
    handler._stop_heartbeats()


def test_first_rounds_pause_before_joining(monkeypatch):
    delays = []
    monkeypatch.setattr(module, "_delay", delays.append)
    handler = _handler()
    handler._state_holder = _Holder()
    handler._state_holder.state.participants = {handler._this_node: 0}
    handler._executor = _Executor()
    monkeypatch.setenv("TORCH_DISABLE_SHARE_RDZV_TCP_STORE", "1")
    monkeypatch.setattr(
        module, "RendezvousStoreInfo", SimpleNamespace(build=lambda *a, **k: None)
    )

    handler.next_rendezvous()

    assert delays == [(0, 0.3)]
    handler._stop_heartbeats()


def test_agent_store_reuses_the_shared_server_for_rank_zero(monkeypatch):
    handler = _handler()
    holder = _Holder()
    holder.state.participants = {handler._this_node: 0}
    handler._state_holder = holder
    handler._executor = _Executor()
    created = []

    class _Server:
        port = 25500

    handler._create_tcp_store_server = lambda addr, port: created.append(
        (addr, port)
    ) or _Server()
    monkeypatch.setattr(module, "PrefixStore", lambda prefix, store: ("wrapped", prefix))
    recorded = []
    monkeypatch.setattr(
        module,
        "RendezvousStoreInfo",
        SimpleNamespace(
            build=lambda rank, store, local_addr, server_port: recorded.append(
                (rank, server_port)
            )
            or "bootstrap"
        ),
    )

    info = handler.next_rendezvous()

    assert created == [(handler._this_node.addr, 0)]
    assert recorded == [(0, 25500)]
    assert info.store == (
        "wrapped",
        f"tp_elastic/rendezvous/run/{holder.state.round}",
    )
    handler._stop_heartbeats()


def test_agent_stores_reuse_bootstrap_information_for_later_ranks(monkeypatch):
    handler = _handler()
    holder = _Holder()
    holder.state.participants = {handler._this_node: 1, _node("r0"): 0}
    handler._state_holder = holder
    handler._executor = _Executor()
    handler._bootstrap_store_info = "existing"
    handler._create_tcp_store_server = lambda *args: pytest.fail("server created")
    monkeypatch.setattr(module, "PrefixStore", lambda prefix, store: "wrapped")

    info = handler.next_rendezvous()

    assert info.bootstrap_store_info == "existing"
    handler._stop_heartbeats()


def test_bootstrap_failures_leave_no_store_info(monkeypatch):
    handler = _handler()
    holder = _Holder()
    holder.state.participants = {handler._this_node: 0}
    handler._state_holder = holder
    handler._executor = _Executor()

    def fail(*args, **kwargs):
        raise RendezvousError("no store")

    monkeypatch.setattr(module, "PrefixStore", lambda prefix, store: "wrapped")
    monkeypatch.setattr(module, "RendezvousStoreInfo", SimpleNamespace(build=fail))

    info = handler.next_rendezvous()

    assert info.bootstrap_store_info is None
    handler._stop_heartbeats()


def test_closed_state_is_read_through_the_holder():
    handler = _handler()
    holder = _Holder()
    holder.state.closed = True
    handler._state_holder = holder

    assert handler.is_closed() is True
    assert holder.syncs == 1


def test_setting_closed_runs_the_close_operation():
    handler = _handler()
    holder = _Holder()
    executor = _Executor()
    handler._state_holder = holder
    handler._executor = executor

    handler.set_closed()

    assert isinstance(executor.calls[0][0], _RendezvousCloseOp)


def test_waiting_nodes_are_counted_through_the_holder():
    handler = _handler()
    holder = _Holder()
    holder.state.wait_list = {_node("a"), _node("b")}
    handler._state_holder = holder

    assert handler.num_nodes_waiting() == 2
    assert holder.syncs == 1


def test_shutdown_closes_the_rendezvous():
    handler = _handler()
    executor = _Executor()
    handler._executor = executor

    assert handler.shutdown() is True
    assert isinstance(executor.calls[0][0], _RendezvousCloseOp)
    handler._stop_heartbeats()


def test_shutdown_reports_backend_failures():
    handler = _handler()
    executor = _Executor()
    executor.error = RendezvousTimeoutError("late")
    handler._executor = executor

    assert handler.shutdown() is False


def test_weak_keep_alive_ignores_collected_handlers(monkeypatch):
    handler = _handler()
    reference = weakref.ref(handler)
    del handler

    module.DynamicRendezvousHandler._keep_alive_weak(reference)


def test_heartbeat_timers_can_be_stopped():
    handler = _handler()

    class _Timer:
        def __init__(self):
            self.cancelled = False

        def cancel(self):
            self.cancelled = True

    timer = _Timer()
    handler._keep_alive_timer = timer

    handler._stop_heartbeats()

    assert timer.cancelled is True
    assert handler._keep_alive_timer is None


def test_world_ranks_come_from_the_participant_table():
    handler = _handler()
    other = _node("other")
    handler._state_holder = _Holder()
    handler._state_holder.state.participants = {handler._this_node: 1, other: 0}

    assert handler._get_world() == (1, 2)


def test_round_stores_are_prefixed(monkeypatch):
    handler = _handler()
    store = object()
    handler._store = store
    handler._state_holder = _Holder()
    recorded = []
    monkeypatch.setattr(
        module, "PrefixStore", lambda prefix, value: recorded.append((prefix, value)) or "wrapped"
    )

    result = handler._get_store()

    assert result == "wrapped"
    assert recorded == [(f"tp_elastic/rendezvous/run/0", store)]


def test_deadlines_are_based_on_the_monotonic_clock():
    handler = _handler()

    before = time.monotonic()
    deadline = handler._get_deadline(timedelta(seconds=2))
    after = time.monotonic()

    assert before + 2 <= deadline <= after + 2


def test_tcp_store_servers_are_created_as_masters(monkeypatch):
    handler = _handler()
    recorded = []

    class _Store:
        def __init__(self, *args, **kwargs):
            recorded.append((args, kwargs))

    monkeypatch.setattr(dist, "TCPStore", _Store)

    handler._create_tcp_store_server("host", 29500)

    assert recorded == [
        (("host", 29500), dict(world_size=1, is_master=True, wait_for_workers=False))
    ]


def test_handler_events_include_the_rank(monkeypatch):
    events = []
    monkeypatch.setattr(
        module, "construct_and_record_rdzv_event", lambda **kwargs: events.append(kwargs)
    )
    handler = _handler()

    handler._record("message", rank=3)

    record = events[0]
    assert record["rank"] == 3
    assert record["run_id"] == "run"
    assert record["hostname"] == handler._this_node.addr


# --- timeouts and handler factory -----------------------------------------


def test_factory_timeouts_are_optional():
    params = RendezvousParameters(backend="core", endpoint="host:1", run_id="run")

    assert module._get_timeout(params, "join") is None


def test_factory_timeouts_are_read_from_configuration():
    params = RendezvousParameters(
        backend="core",
        endpoint="host:1",
        run_id="run",
        config={"join_timeout": 12, "close_timeout": "9"},
    )

    assert module._get_timeout(params, "join") == timedelta(seconds=12)
    assert module._get_timeout(params, "close") == timedelta(seconds=9)


def test_factory_rejects_unknown_argument_shapes():
    with pytest.raises(TypeError, match="create_handler expects"):
        create_handler()
    with pytest.raises(TypeError, match="create_handler expects"):
        create_handler("a", "b")


def _capture_from_backend(monkeypatch):
    recorded = []

    def from_backend(run_id, *args, **kwargs):
        recorded.append((run_id, args, kwargs))
        return "handler"

    monkeypatch.setattr(
        module.DynamicRendezvousHandler, "from_backend", from_backend
    )
    return recorded


def test_factory_creates_handlers_from_parameters(monkeypatch):
    recorded = _capture_from_backend(monkeypatch)
    params = RendezvousParameters(
        backend="core",
        endpoint="host:1",
        run_id="run",
        min_nodes=2,
        max_nodes=3,
        local_addr="local",
        node_rank=1,
        local_world_size=2,
        config={
            "join_timeout": 5,
            "last_call_timeout": 6,
            "close_timeout": 7,
            "heartbeat_timeout": 8,
            "keep_alive_interval": 9,
            "keep_alive_max_attempt": 2,
            "store_type": "file",
        },
    )

    assert create_handler(params) == "handler"

    run_id, args, kwargs = recorded[0]
    assert run_id == "run"
    assert args == ()
    assert kwargs["endpoint"] == "host:1"
    assert kwargs["local_addr"] == "local"
    assert kwargs["node_rank"] == 1
    assert kwargs["local_world_size"] == 2
    assert kwargs["store_type"] == "file"
    settings = kwargs["settings"]
    assert settings.run_id == "run"
    assert (settings.min_nodes, settings.max_nodes) == (2, 3)
    assert settings.join == timedelta(seconds=5)
    assert settings.last_call == timedelta(seconds=6)
    assert settings.close == timedelta(seconds=7)
    assert settings.heartbeat == timedelta(seconds=8)
    assert settings.keep_alive_interval == timedelta(seconds=9)
    assert settings.keep_alive_max_attempt == 2


def test_factory_uses_default_configuration(monkeypatch):
    recorded = _capture_from_backend(monkeypatch)
    params = RendezvousParameters(backend="core", endpoint="host:1", run_id="run")

    create_handler(params)

    settings = recorded[0][2]["settings"]
    assert settings.keep_alive_interval == timedelta(seconds=5)
    assert settings.keep_alive_max_attempt == 3
    assert recorded[0][2]["store_type"] == "tcp"


def test_factory_handles_explicit_stores_and_backends(monkeypatch):
    recorded = _capture_from_backend(monkeypatch)
    store = object()
    backend = object()
    params = RendezvousParameters(
        backend="core",
        endpoint="host:1",
        run_id="run",
        min_nodes=2,
        max_nodes=4,
        local_addr="local",
        config={"keep_alive_interval": 8, "keep_alive_max_attempt": 2},
    )

    create_handler(store, backend, params)

    run_id, args, kwargs = recorded[0]
    assert run_id == "run"
    assert args[:5] == (store, backend, 2, 4, "local")
    assert isinstance(args[5], RendezvousTimeout)
    assert kwargs == {"keep_alive_interval": 8, "keep_alive_max_attempt": 2}
