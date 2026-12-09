"""Local elastic agent helpers: watchdog, health check and timeouts."""

import json

import pytest

from tensorplay.distributed.elastic.agent.server import local_elastic_agent as local
from tensorplay.distributed.elastic.agent.server import api


class _RdzvHandler:
    def get_run_id(self):
        return "run-2"

    def get_backend(self):
        return "etcd"

    def shutdown(self):
        pass


def make_spec():
    return api.WorkerSpec(
        role="train",
        local_world_size=2,
        rdzv_handler=_RdzvHandler(),
        entrypoint="module:main",
    )


def make_agent(tmp_path, **kwargs):
    return local.LocalElasticAgent(
        make_spec(), logs_specs=str(tmp_path / "logs"), **kwargs
    )


# --- timeout resolution ----------------------------------------------------


def test_an_explicit_timeout_is_used():
    assert local._resolve_uninterruptible_state_timeout(5) == 5.0
    assert local._resolve_uninterruptible_state_timeout("2.5") == 2.5


def test_a_negative_timeout_is_clamped_to_zero():
    assert local._resolve_uninterruptible_state_timeout(-3) == 0.0


def test_an_unparseable_timeout_is_zero():
    assert local._resolve_uninterruptible_state_timeout("soon") == 0.0
    assert local._resolve_uninterruptible_state_timeout(object()) == 0.0


def test_the_environment_is_the_fallback(monkeypatch):
    monkeypatch.setenv(local.TORCHELASTIC_UNINTERRUPTIBLE_STATE_TIMEOUT, "7")

    assert local._resolve_uninterruptible_state_timeout(None) == 7.0


def test_an_invalid_environment_value_is_zero(monkeypatch):
    monkeypatch.setenv(local.TORCHELASTIC_UNINTERRUPTIBLE_STATE_TIMEOUT, "later")

    assert local._resolve_uninterruptible_state_timeout(None) == 0.0


def test_a_missing_environment_value_is_zero(monkeypatch):
    monkeypatch.delenv(
        local.TORCHELASTIC_UNINTERRUPTIBLE_STATE_TIMEOUT, raising=False
    )

    assert local._resolve_uninterruptible_state_timeout(None) == 0.0


# --- alive callback --------------------------------------------------------


def test_the_alive_callback_falls_back_to_the_clock():
    proxy = local._AliveCallbackProxy()

    assert proxy() == pytest.approx(__import__("time").time(), abs=5)


def test_a_delegate_replaces_the_clock():
    proxy = local._AliveCallbackProxy()

    proxy.set_delegate(lambda: 42)

    assert proxy() == 42


# --- agent time and directories -------------------------------------------


def test_the_log_directory_is_exposed(tmp_path):
    agent = make_agent(tmp_path)

    assert agent.log_dir == str(tmp_path / "logs")


def test_a_path_can_stand_in_for_log_specs(tmp_path):
    agent = local.LocalElasticAgent(
        make_spec(), logs_specs=str(tmp_path / "direct")
    )

    assert agent.log_dir == str(tmp_path / "direct")


def test_the_clock_is_in_seconds():
    assert abs(
        local.LocalElasticAgent._get_current_time_secs()
        - int(__import__("time").time())
    ) <= 1


def test_an_exit_barrier_counts_as_alive(tmp_path):
    agent = make_agent(tmp_path)
    agent._in_exit_barrier = True
    agent._worker_watchdog = type(
        "_Watchdog", (), {"get_last_progress_time": lambda self: 1}
    )()

    assert agent._get_alive_time() == pytest.approx(
        __import__("time").time(), abs=5
    )


def test_the_watchdog_progress_is_used_outside_the_barrier(tmp_path):
    agent = make_agent(tmp_path)
    agent._in_exit_barrier = False
    agent._worker_watchdog = type(
        "_Watchdog", (), {"get_last_progress_time": lambda self: 123}
    )()

    assert agent._get_alive_time() == 123


def test_without_a_watchdog_the_clock_is_used(tmp_path):
    agent = make_agent(tmp_path)

    assert agent._get_alive_time() == pytest.approx(
        __import__("time").time(), abs=5
    )


# --- local watchdog --------------------------------------------------------


def test_a_disabled_watchdog_only_forwards_an_existing_path(tmp_path, monkeypatch):
    monkeypatch.delenv(local.TORCHELASTIC_ENABLE_FILE_TIMER, raising=False)
    monkeypatch.delenv(local.TORCHELASTIC_TIMER_FILE, raising=False)
    agent = make_agent(tmp_path)
    envs = {0: {}, 1: {}}

    agent._setup_local_watchdog(envs)

    assert agent._worker_watchdog is None
    assert envs == {0: {}, 1: {}}


def test_a_configured_timer_path_is_forwarded(tmp_path, monkeypatch):
    monkeypatch.delenv(local.TORCHELASTIC_ENABLE_FILE_TIMER, raising=False)
    monkeypatch.setenv(local.TORCHELASTIC_TIMER_FILE, "/tmp/timer-file")
    agent = make_agent(tmp_path)
    envs = {0: {}, 1: {}}

    agent._setup_local_watchdog(envs)

    assert envs[0][local.TORCHELASTIC_TIMER_FILE] == "/tmp/timer-file"
    assert envs[1][local.TORCHELASTIC_TIMER_FILE] == "/tmp/timer-file"
    assert agent._worker_watchdog is None


def test_enabling_the_watchdog_starts_a_server(tmp_path, monkeypatch):
    monkeypatch.setenv(local.TORCHELASTIC_ENABLE_FILE_TIMER, "1")
    monkeypatch.delenv(local.TORCHELASTIC_TIMER_FILE, raising=False)
    seen = {}

    class _TimerServer:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.started = False

        def start(self):
            self.started = True

    monkeypatch.setattr(local.timer, "FileTimerServer", _TimerServer)
    agent = make_agent(tmp_path)
    envs = {0: {"TORCHELASTIC_RUN_ID": "job-3"}, 1: {}}

    agent._setup_local_watchdog(envs)

    assert agent._worker_watchdog.started is True
    assert seen["run_id"] == "job-3"
    assert seen["max_interval"] == 0.1
    assert seen["daemon"] is True
    assert isinstance(agent._worker_watchdog, _TimerServer)
    path = envs[0][local.TORCHELASTIC_TIMER_FILE]
    assert path == envs[1][local.TORCHELASTIC_TIMER_FILE]
    assert path.startswith("/tmp/watchdog_timer_")


# --- health check ----------------------------------------------------------


def test_a_health_check_needs_a_port(tmp_path, monkeypatch):
    monkeypatch.delenv(local.TORCHELASTIC_HEALTH_CHECK_PORT, raising=False)
    agent = make_agent(tmp_path)

    agent._setup_healthcheck()

    assert agent._health_check_server is None


def test_an_invalid_health_check_port_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv(local.TORCHELASTIC_HEALTH_CHECK_PORT, "eighty")
    agent = make_agent(tmp_path)

    agent._setup_healthcheck()

    assert agent._health_check_server is None


def test_a_health_check_server_is_created_and_started(tmp_path, monkeypatch):
    monkeypatch.setenv(local.TORCHELASTIC_HEALTH_CHECK_PORT, "1234")
    seen = {}

    class _Server:
        def __init__(self):
            self.started = False

        def start(self):
            self.started = True

    server = _Server()

    def factory(alive_callback, port, timeout):
        seen.update(alive_callback=alive_callback, port=port, timeout=timeout)
        return server

    monkeypatch.setattr(local, "create_healthcheck_server", factory)
    agent = make_agent(tmp_path)

    agent._setup_healthcheck()

    assert agent._health_check_server is server
    assert server.started is True
    assert seen["port"] == 1234
    assert seen["timeout"] == 60
    assert seen["alive_callback"]() == pytest.approx(
        __import__("time").time(), abs=5
    )


def test_an_existing_health_check_server_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv(local.TORCHELASTIC_HEALTH_CHECK_PORT, "1234")
    existing = object()
    agent = make_agent(tmp_path, health_check_server=existing)

    agent._setup_healthcheck()

    assert agent._health_check_server is existing


# --- watchdog events -------------------------------------------------------


def test_a_watchdog_event_carries_the_timer_details(tmp_path, monkeypatch):
    agent = make_agent(tmp_path)
    group = agent.get_worker_group()
    group.group_rank = 2
    captured = []
    monkeypatch.setattr(local.events, "record", lambda event, handler: captured.append(event))
    request = type(
        "_Request",
        (),
        {
            "worker_pid": 11,
            "scope_id": "scope",
            "expiration_time": 99.0,
            "signal": 15,
        },
    )()

    agent._log_watchdog_event("WATCHDOG_TIMER", request)

    assert len(captured) == 1
    event = captured[0]
    assert event.name == "WATCHDOG_TIMER"
    assert event.metadata["run_id"] == "run-2"
    assert event.metadata["group_rank"] == 2
    assert event.metadata["state"] == "RUNNING"
    details = json.loads(event.metadata["metadata"])
    assert details == {
        "watchdog_event": "WATCHDOG_TIMER",
        "worker_pid": 11,
        "scope_id": "scope",
        "expiration_time": 99.0,
        "signal": 15,
    }


def test_a_watchdog_event_without_a_request_has_no_worker_details(tmp_path, monkeypatch):
    agent = make_agent(tmp_path)
    captured = []
    monkeypatch.setattr(local.events, "record", lambda event, handler: captured.append(event))

    agent._log_watchdog_event("WATCHDOG_TIMER", None)

    details = json.loads(captured[0].metadata["metadata"])
    assert details == {"watchdog_event": "WATCHDOG_TIMER"}
