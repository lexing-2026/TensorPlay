"""Process-group lifecycle: launch, polling, failure capture and shutdown."""

import os
import signal
import sys
import time

import pytest

from tensorplay.distributed.elastic.multiprocessing import api


def _double(value):
    return value * 2


def _explode():
    raise ValueError("worker exploded")


def envs(count, **extra):
    result = {}
    for rank in range(count):
        values = {"TORCHELASTIC_RESTART_COUNT": "0"}
        values.update(extra)
        result[rank] = values
    return result


def command_context(tmp_path, code="import sys; sys.exit(0)", count=1):
    return api.SubprocessContext(
        "worker",
        sys.executable,
        {rank: ("-c", code) for rank in range(count)},
        envs(count),
        logs_specs=api.DefaultLogsSpecs(log_dir=str(tmp_path / "logs")),
    )


# --- result reporting ------------------------------------------------------

def test_a_result_without_failures_is_successful():
    result = api.RunProcsResult(state="SUCCEEDED")

    assert result.is_failed() is False


def test_a_result_with_failures_is_failed():
    failure = api.RunProcsResult(
        failures={0: api.ProcessFailure(local_rank=0, pid=1, exitcode=3)}
    )

    assert failure.is_failed() is True


# --- signal helpers --------------------------------------------------------

def test_the_default_shutdown_signal_terminates():
    assert api._get_default_signal() == signal.SIGTERM


def test_the_hard_shutdown_signal_kills():
    assert api._get_kill_signal() == signal.SIGKILL


# --- base context ----------------------------------------------------------

def test_the_base_context_cannot_be_instantiated():
    with pytest.raises(TypeError):
        api.PContext("worker", len, (), {0: {}})


def test_a_context_reports_its_configuration(tmp_path):
    context = command_context(tmp_path, count=2)

    assert context.name == "worker"
    assert context.nprocs == 2
    assert context.is_started is False
    assert set(context.envs) == {0, 1}
    assert set(context.error_files) == {0, 1}


def test_polling_before_start_is_an_error(tmp_path):
    context = command_context(tmp_path)

    with pytest.raises(RuntimeError, match="not started"):
        context.poll()


def test_a_context_starts_only_once(tmp_path):
    context = command_context(tmp_path)

    context.start()

    assert context.is_started is True
    with pytest.raises(RuntimeError, match="already started"):
        context.start()

    context.close()


def test_closing_an_unstarted_context_is_a_no_op(tmp_path):
    context = command_context(tmp_path)

    context.close()

    assert context.is_started is False


# --- subprocess workers ----------------------------------------------------

def test_a_successful_group_reports_every_rank(tmp_path):
    context = command_context(tmp_path, count=2)

    context.start()
    result = context.wait(timeout=30)

    assert result.state == "SUCCEEDED"
    assert result.return_values == {0: None, 1: None}
    assert result.failures == {}
    assert set(context.pids()) == {0, 1}
    assert all(pid > 0 for pid in context.pids().values())


def test_a_failing_rank_is_reported_with_its_exit_code(tmp_path):
    code = "import os, sys; sys.exit(int(os.environ['FAIL_CODE']))"
    context = api.SubprocessContext(
        "worker",
        sys.executable,
        {0: ("-c", code), 1: ("-c", code)},
        {
            0: {"FAIL_CODE": "0", "TORCHELASTIC_RESTART_COUNT": "0"},
            1: {"FAIL_CODE": "7", "TORCHELASTIC_RESTART_COUNT": "0"},
        },
        logs_specs=api.DefaultLogsSpecs(log_dir=str(tmp_path / "logs")),
    )

    context.start()
    result = context.wait(timeout=30)

    assert result.state == "FAILED"
    assert set(result.failures) == {1}
    assert result.failures[1].exitcode == 7
    assert result.failures[1].local_rank == 1
    # A plain exit writes no report, so the failure is synthesized locally.
    assert result.failures[1].error_file == "<N/A>"
    assert "exited with exit code 7" in result.failures[1].message


def test_waiting_with_a_short_timeout_returns_nothing(tmp_path):
    context = command_context(
        tmp_path, code="import time; time.sleep(30)", count=1
    )

    context.start()
    try:
        assert context.wait(timeout=0.2) is None
        assert context.poll() is None
    finally:
        context.close()


def test_closing_a_running_group_stops_it(tmp_path):
    context = command_context(
        tmp_path, code="import time; time.sleep(30)", count=2
    )

    context.start()
    started = time.monotonic()
    context.close(timeout=10)

    assert time.monotonic() - started < 20
    for process in context._handlers.values():
        assert process.poll() is not None


# --- multiprocessing workers ----------------------------------------------

def test_function_entrypoint_results_are_collected(tmp_path):
    context = api.start_processes(
        "worker",
        _double,
        {0: (2,), 1: (5,)},
        {0: {"TORCHELASTIC_RESTART_COUNT": "0"}, 1: {"TORCHELASTIC_RESTART_COUNT": "0"}},
        log_dir=str(tmp_path / "logs"),
        start_method="fork",
    )
    try:
        result = context.wait(timeout=30)
    finally:
        context.close()

    assert result.state == "SUCCEEDED"
    assert result.return_values == {0: 4, 1: 10}


def test_function_entrypoint_failures_are_collected(tmp_path):
    context = api.start_processes(
        "worker",
        _explode,
        (),
        {0: {"TORCHELASTIC_RESTART_COUNT": "0"}},
        log_dir=str(tmp_path / "logs"),
        start_method="fork",
    )
    try:
        result = context.wait(timeout=30)
    finally:
        context.close()

    assert result.state == "FAILED"
    assert set(result.failures) == {0}
    assert "worker exploded" in result.failures[0].message


def test_a_function_rank_must_receive_an_argument_tuple(tmp_path):
    context = api.MultiprocessContext(
        "worker",
        _double,
        {0: 2},
        {0: {}},
        log_dir=str(tmp_path / "logs"),
        start_method="fork",
    )

    with pytest.raises(ValueError, match="per-rank argument tuples"):
        context.start()


# --- argument validation ---------------------------------------------------

def test_sparse_environments_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        api.start_processes(
            "worker",
            sys.executable,
            ("-c", "pass"),
            {0: {}, 2: {}},
            log_dir=str(tmp_path / "logs"),
        )


def test_per_rank_arguments_must_cover_every_rank(tmp_path):
    with pytest.raises(ValueError):
        api.start_processes(
            "worker",
            _double,
            {0: (1,)},
            envs(2),
            log_dir=str(tmp_path / "logs"),
            start_method="fork",
        )


# --- stream redirection ----------------------------------------------------

def test_rank_output_is_redirected_to_its_own_log(tmp_path):
    code = "import os; print('rank-' + os.environ['RANK'])"
    context = api.start_processes(
        "worker",
        sys.executable,
        ("-c", code),
        {
            0: {"RANK": "0", "TORCHELASTIC_RESTART_COUNT": "0"},
            1: {"RANK": "1", "TORCHELASTIC_RESTART_COUNT": "0"},
        },
        log_dir=str(tmp_path / "logs"),
        redirects=api.Std.OUT,
    )
    try:
        result = context.wait(timeout=30)
    finally:
        context.close()

    assert result.state == "SUCCEEDED"
    for rank in (0, 1):
        path = context.stdouts[rank]
        assert path
        with open(path) as stream:
            assert stream.read().strip() == f"rank-{rank}"
