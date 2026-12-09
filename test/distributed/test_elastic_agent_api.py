"""Elastic agent contracts: worker specs, rank assignment and run results."""

import json
import os

import pytest

from tensorplay.distributed.elastic.agent.server import api
from tensorplay.distributed.elastic.multiprocessing.errors import ProcessFailure


class _RdzvHandler:
    def __init__(self, run_id="run-1", backend="etcd"):
        self._run_id = run_id
        self._backend = backend
        self.stopped = False

    def get_run_id(self):
        return self._run_id

    def get_backend(self):
        return self._backend

    def shutdown(self):
        self.stopped = True


class _Agent(api.SimpleElasticAgent):
    def __init__(self, spec, **kwargs):
        super().__init__(spec, **kwargs)
        self.started = False
        self.stopped = False

    def _start_workers(self, worker_group):
        self.started = True
        return {}

    def _stop_workers(self, worker_group, is_restart=False):
        self.stopped = True

    def _monitor_workers(self, worker_group):
        return api.RunResult(state=api.WorkerState.SUCCEEDED)

    def _invoke_run(self, role=api.DEFAULT_ROLE):
        return api.RunResult(state=api.WorkerState.SUCCEEDED)


class _Store:
    def __init__(self):
        self.data = {}

    def set(self, key, value):
        self.data[key] = value.encode() if isinstance(value, str) else value

    def get(self, key):
        return self.data[key]


def make_spec(**overrides):
    options = dict(
        role="train",
        local_world_size=2,
        rdzv_handler=_RdzvHandler(),
        entrypoint="module:main",
    )
    options.update(overrides)
    return api.WorkerSpec(**options)


# --- worker specs ----------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"local_world_size": 0},
        {"monitor_interval": 0},
        {"entrypoint": None},
    ],
)
def test_an_invalid_spec_is_rejected(overrides):
    with pytest.raises(AssertionError):
        make_spec(**overrides)


def test_a_string_entrypoint_is_named_by_its_file():
    spec = make_spec(entrypoint="/opt/train/run.py")

    assert spec.get_entrypoint_name() == "run.py"


def test_a_callable_entrypoint_is_named_by_its_qualname():
    def launch():
        pass

    assert make_spec(entrypoint=launch).get_entrypoint_name().endswith("launch")


def test_an_entrypoint_without_a_name_is_rejected():
    spec = make_spec()
    spec.entrypoint = None

    with pytest.raises(AssertionError):
        spec.get_entrypoint_name()


# --- workers and groups ----------------------------------------------------


def test_a_worker_renders_all_of_its_ranks():
    worker = api.Worker(
        local_rank=1,
        global_rank=3,
        role_rank=1,
        world_size=4,
        role_world_size=2,
        id="pid-3",
    )

    assert str(worker) == (
        "Worker(id=pid-3, local_rank=1, global_rank=3, role_rank=1, "
        "world_size=4, role_world_size=2)"
    )
    assert repr(worker) == str(worker)


def test_a_group_starts_with_one_worker_per_local_slot():
    group = api.WorkerGroup(make_spec(local_world_size=3))

    assert len(group.workers) == 3
    assert [worker.local_rank for worker in group.workers] == [0, 1, 2]
    assert group.state is api.WorkerState.INIT


@pytest.mark.parametrize(
    ("state", "running"),
    [
        (api.WorkerState.INIT, False),
        (api.WorkerState.HEALTHY, True),
        (api.WorkerState.UNHEALTHY, True),
        (api.WorkerState.STOPPED, False),
        (api.WorkerState.SUCCEEDED, False),
        (api.WorkerState.FAILED, False),
    ],
)
def test_only_healthy_and_unhealthy_groups_are_running(state, running):
    assert api.WorkerState.is_running(state) is running


def test_a_run_result_is_failed_only_in_the_failed_state():
    assert api.RunResult(state=api.WorkerState.FAILED).is_failed() is True
    assert api.RunResult(state=api.WorkerState.SUCCEEDED).is_failed() is False


# --- role descriptors ------------------------------------------------------


def test_a_role_descriptor_round_trips_through_json():
    info = api._RoleInstanceInfo("train", 2, 3)

    restored = api._RoleInstanceInfo.deserialize(info.serialize())

    assert (restored.role, restored.rank, restored.local_world_size) == (
        "train",
        2,
        3,
    )


def test_a_two_argument_descriptor_names_a_single_slot():
    info = api._RoleInstanceInfo("train", 5)

    assert info.rank == 0
    assert info.local_world_size == 5


def test_descriptors_order_by_role_then_rank():
    assert api._RoleInstanceInfo.compare(
        api._RoleInstanceInfo("a", 1, 1), api._RoleInstanceInfo("a", 1, 1)
    ) == 0
    assert api._RoleInstanceInfo.compare(
        api._RoleInstanceInfo("a", 1, 1), api._RoleInstanceInfo("a", 2, 1)
    ) < 0
    assert api._RoleInstanceInfo.compare(
        api._RoleInstanceInfo("b", 0, 1), api._RoleInstanceInfo("a", 9, 1)
    ) > 0


def test_role_boundaries_cover_the_matching_entries():
    infos = [
        api._RoleInstanceInfo("a", 0, 1),
        api._RoleInstanceInfo("b", 1, 1),
        api._RoleInstanceInfo("a", 2, 1),
    ]

    assert api._RoleInstanceInfo.find_role_boundaries(infos, "a") == (0, 2)
    assert api._RoleInstanceInfo.find_role_boundaries(infos, "b") == (1, 1)
    assert api._RoleInstanceInfo.find_role_boundaries(infos, "missing") == (-1, -1)


# --- rank assignment -------------------------------------------------------


def test_identical_workers_derive_ranks_from_the_group_rank(monkeypatch):
    monkeypatch.setenv("TP_ELASTIC_WORKER_IDENTICAL", "1")
    agent = _Agent(make_spec(local_world_size=2))

    workers = agent._assign_worker_ranks(
        _Store(), group_rank=1, group_world_size=2, spec=make_spec()
    )

    assert [
        (w.local_rank, w.global_rank, w.role_rank)
        for w in workers
    ] == [(0, 2, 2), (1, 3, 3)]
    assert [w.world_size for w in workers] == [4, 4]
    assert [w.role_world_size for w in workers] == [4, 4]


def test_mixed_roles_are_assigned_by_the_first_agent(monkeypatch):
    monkeypatch.delenv("TP_ELASTIC_WORKER_IDENTICAL", raising=False)
    store = _Store()
    store.set(
        "tp_elastic/role_info/1",
        api._RoleInstanceInfo("infer", 1, 1).serialize().decode(),
    )
    agent = _Agent(make_spec())

    training = agent._assign_worker_ranks(
        store, group_rank=0, group_world_size=2, spec=make_spec()
    )

    inference = agent._assign_worker_ranks(
        store,
        group_rank=1,
        group_world_size=2,
        spec=make_spec(role="infer", local_world_size=1),
    )

    assert [
        (w.global_rank, w.role_rank, w.world_size, w.role_world_size)
        for w in training
    ] == [(0, 0, 3, 2), (1, 1, 3, 2)]
    assert [
        (w.global_rank, w.role_rank, w.world_size, w.role_world_size)
        for w in inference
    ] == [(2, 0, 3, 1)]

    assigned = json.loads(store.get("tp_elastic/assigned_ranks/1"))
    assert assigned == [2, 3, 0, 1]


def test_the_second_agent_reads_its_assignment(monkeypatch):
    monkeypatch.delenv("TP_ELASTIC_WORKER_IDENTICAL", raising=False)
    store = _Store()
    store.set(
        "tp_elastic/role_info/1",
        api._RoleInstanceInfo("train", 1, 2).serialize().decode(),
    )
    agent = _Agent(make_spec())

    agent._assign_worker_ranks(
        store, group_rank=0, group_world_size=2, spec=make_spec()
    )
    workers = agent._assign_worker_ranks(
        store, group_rank=1, group_world_size=2, spec=make_spec()
    )

    assert [(w.global_rank, w.role_rank) for w in workers] == [(2, 2), (3, 3)]


# --- events ----------------------------------------------------------------


def test_an_event_names_the_role_run_and_worker(monkeypatch):
    agent = _Agent(make_spec(max_restarts=4))
    group = agent.get_worker_group()
    group.group_world_size = 3
    group.group_rank = 1
    worker = group.workers[0]
    worker.global_rank = 2
    worker.id = "pid-2"

    event = agent._construct_event(
        "HEALTHY",
        api.EventSource.WORKER,
        worker=worker,
        exit_code=0,
        worker_pid=9,
        duration_ms=1.5,
    )

    assert event.source is api.EventSource.WORKER
    assert event.event_type == "tp_elastic.worker.status.HEALTHY"
    metadata = event.metadata
    assert metadata["group_world_size"] == 3
    assert metadata["entry_point"] == "module:main"
    assert metadata["run_id"] == "run-1"
    assert metadata["group_rank"] == 1
    assert metadata["role"] == "train"
    assert metadata["rdzv_backend"] == "etcd"
    assert metadata["agent_restarts"] == 0
    assert metadata["global_rank"] == 2
    assert metadata["worker_id"] == "pid-2"
    assert metadata["duration_ms"] == 1.5

    worker_metadata = json.loads(metadata["metadata"])
    assert worker_metadata["local_rank"] == [0]
    assert worker_metadata["exit_code"] == [0]
    assert worker_metadata["worker_pid"] == [9]


def test_an_event_needs_a_worker_group():
    agent = _Agent(None)

    with pytest.raises(RuntimeError, match="no worker group"):
        agent._construct_event("HEALTHY", api.EventSource.AGENT)


def test_failure_and_success_events_name_their_state():
    agent = _Agent(make_spec())

    assert agent.get_event_failed().event_type == (
        "tp_elastic.worker.status.FAILED"
    )
    assert agent.get_event_succeeded().event_type == (
        "tp_elastic.worker.status.SUCCEEDED"
    )


def test_a_duration_block_records_completion():
    agent = _Agent(make_spec())

    with agent.record_duration("SUCCEEDED"):
        pass


# --- per-worker states -----------------------------------------------------


def _failed_worker_result():
    return api.RunResult(
        state=api.WorkerState.FAILED,
        failures={2: ProcessFailure(local_rank=0, pid=1, exitcode=1)},
        return_values={0: 5},
    )


def test_a_reported_failure_keeps_the_run_state():
    agent = _Agent(make_spec())
    worker = api.Worker(global_rank=2)

    assert agent._get_worker_state(worker, _failed_worker_result()) == "FAILED"


def test_an_unhealthy_worker_without_a_failure_was_terminated():
    agent = _Agent(make_spec())
    worker = api.Worker(global_rank=2)
    result = api.RunResult(state=api.WorkerState.UNHEALTHY)

    assert agent._get_worker_state(worker, result) == "TERMINATED"


def test_a_worker_with_a_return_value_succeeded():
    agent = _Agent(make_spec())
    worker = api.Worker(global_rank=2)
    result = api.RunResult(
        state=api.WorkerState.SUCCEEDED, return_values={2: 1}
    )

    assert agent._get_worker_state(worker, result) == "SUCCEEDED"


def test_an_unaccounted_worker_is_rejected():
    agent = _Agent(make_spec())

    with pytest.raises(ValueError, match="Unknown worker"):
        agent._get_worker_state(
            api.Worker(global_rank=2),
            api.RunResult(state=api.WorkerState.SUCCEEDED),
        )


# --- metrics ---------------------------------------------------------------


def test_retry_counts_feed_the_flakiness_metric(monkeypatch):
    captured = []
    monkeypatch.setattr(api, "put_metric", lambda name, value: captured.append((name, value)))
    agent = _Agent(make_spec(max_restarts=4))
    agent._remaining_restarts = 2

    agent._record_metrics(api.RunResult(state=api.WorkerState.SUCCEEDED))

    assert captured[0] == ("workers.train.flakiness", 40)
    assert ("workers.train.run_total", 1) in captured
    assert ("workers.train.run_success_with_retries", 1) in captured
    assert ("workers.train.run_success_no_retries", 0) in captured
    assert ("workers.train.run_failed_with_retries", 0) in captured
    assert ("workers.train.run_failed_no_retries", 0) in captured


def test_a_failed_run_is_fully_flaky(monkeypatch):
    captured = []
    monkeypatch.setattr(api, "put_metric", lambda name, value: captured.append((name, value)))
    agent = _Agent(make_spec(max_restarts=4))
    agent._remaining_restarts = 4

    agent._record_metrics(api.RunResult(state=api.WorkerState.FAILED))

    assert captured[0] == ("workers.train.flakiness", 100)
    assert ("workers.train.run_failed_no_retries", 1) in captured
    assert ("workers.train.run_success_no_retries", 0) in captured


def test_metrics_are_skipped_without_a_group(monkeypatch):
    captured = []
    monkeypatch.setattr(api, "put_metric", lambda name, value: captured.append((name, value)))
    agent = _Agent(None)

    agent._record_metrics(api.RunResult(state=api.WorkerState.SUCCEEDED))
    agent._record_flakiness_metric()
    agent._record_metric_with_condition("anything", True)

    assert captured == []


# --- shutdown --------------------------------------------------------------


def test_shutdown_stops_the_group_and_the_rendezvous():
    spec = make_spec()
    agent = _Agent(spec)
    agent.get_worker_group().state = api.WorkerState.HEALTHY

    agent._shutdown()

    assert agent.stopped is True
    assert spec.rdzv_handler.stopped is True


def test_an_already_stopped_group_is_not_stopped_again():
    spec = make_spec()
    agent = _Agent(spec)
    agent.get_worker_group().state = api.WorkerState.STOPPED

    agent._shutdown()

    assert agent.stopped is False
    assert spec.rdzv_handler.stopped is True


def test_a_rendezvous_shutdown_error_does_not_propagate():
    class _BrokenRdzv(_RdzvHandler):
        def shutdown(self):
            raise RuntimeError("backend is gone")

    spec = make_spec(rdzv_handler=_BrokenRdzv())
    agent = _Agent(spec)

    agent._shutdown()

    assert agent.stopped is True


def test_shutdown_without_a_group_is_a_no_op():
    agent = _Agent(None)

    assert agent._shutdown() is None


# --- run loop --------------------------------------------------------------


def test_a_graceful_exit_reports_success_and_shuts_down():
    spec = make_spec()

    class _Graceful(_Agent):
        def _invoke_run(self, role=api.DEFAULT_ROLE):
            raise api.RendezvousGracefulExitError("nothing to do")

    agent = _Graceful(spec)

    result = agent.run()

    assert result.state is api.WorkerState.SUCCEEDED
    assert agent.stopped is True
    assert spec.rdzv_handler.stopped is True


def test_a_normal_run_is_recorded_and_shut_down(monkeypatch):
    monkeypatch.setattr(api, "put_metric", lambda name, value: None)
    spec = make_spec()

    class _Finished(_Agent):
        def _invoke_run(self, role=api.DEFAULT_ROLE):
            group = self.get_worker_group()
            for rank, worker in enumerate(group.workers):
                worker.global_rank = rank
            return api.RunResult(
                state=api.WorkerState.SUCCEEDED,
                return_values={rank: None for rank in range(len(group.workers))},
            )

    agent = _Finished(spec)

    result = agent.run()

    assert result.state is api.WorkerState.SUCCEEDED
    assert agent.stopped is True
    assert spec.rdzv_handler.stopped is True
    assert agent._total_execution_time >= 0
