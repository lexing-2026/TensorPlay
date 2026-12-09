"""The subprocess wrapper used by the worker context."""

import os
import signal
import subprocess
import sys
import time

import pytest

from tensorplay.distributed.elastic.multiprocessing.subprocess_handler.subprocess_handler import (
    SubprocessHandler,
    _get_default_signal,
)


def python(code):
    return (sys.executable, "-c", code)


def test_the_default_death_signal_is_terminate():
    assert _get_default_signal() == signal.SIGTERM


def test_identical_log_paths_are_rejected(tmp_path):
    target = str(tmp_path / "log.txt")

    with pytest.raises(ValueError, match="must not be the same"):
        SubprocessHandler(python("pass"), {}, stdout=target, stderr=target)


def test_equivalent_log_paths_are_rejected(tmp_path):
    first = str(tmp_path / "log.txt")
    second = str(tmp_path / "nested" / ".." / "log.txt")
    (tmp_path / "nested").mkdir()

    with pytest.raises(ValueError, match="must not be the same"):
        SubprocessHandler(python("pass"), {}, stdout=first, stderr=second)


def test_a_worker_runs_to_completion():
    handler = SubprocessHandler(python("print('done')"), {})

    try:
        assert handler.wait(timeout=10) == 0
        assert handler.poll() == 0
    finally:
        handler.close()


def test_stdout_is_redirected_to_a_file(tmp_path):
    target = tmp_path / "out.txt"
    handler = SubprocessHandler(
        python("print('hello worker')"), {}, stdout=str(target)
    )

    try:
        handler.wait(timeout=10)
    finally:
        handler.close()

    assert "hello worker" in target.read_text()


def test_stderr_is_redirected_to_a_file(tmp_path):
    target = tmp_path / "err.txt"
    handler = SubprocessHandler(
        python("import sys; sys.stderr.write('bad\\n')"), {}, stderr=str(target)
    )

    try:
        handler.wait(timeout=10)
    finally:
        handler.close()

    assert "bad" in target.read_text()


def test_environment_values_reach_the_worker(tmp_path):
    target = tmp_path / "env.txt"
    handler = SubprocessHandler(
        python("import os; print(os.environ['WORKER_FLAG'])"),
        {"WORKER_FLAG": "enabled"},
        stdout=str(target),
    )

    try:
        handler.wait(timeout=10)
    finally:
        handler.close()

    assert target.read_text().strip() == "enabled"


def test_waiting_with_a_short_timeout_returns_none():
    handler = SubprocessHandler(python("import time; time.sleep(30)"), {})

    try:
        assert handler.wait(timeout=0.05) is None
        assert handler.poll() is None
    finally:
        handler.close()


def test_closing_stops_a_running_worker():
    handler = SubprocessHandler(python("import time; time.sleep(30)"), {})

    handler.close(timeout=10)

    assert handler.poll() is not None
    assert handler._stdout_file is None
    assert handler._stderr_file is None


def test_closing_an_exited_worker_is_harmless():
    handler = SubprocessHandler(python("pass"), {})
    handler.wait(timeout=10)

    handler.close()

    assert handler.poll() is not None


def test_closing_twice_is_harmless():
    handler = SubprocessHandler(python("import time; time.sleep(30)"), {})
    handler.close(timeout=10)

    handler.close(timeout=10)

    assert handler.poll() is not None


def test_the_local_rank_is_recorded():
    handler = SubprocessHandler(python("pass"), {}, local_rank_id=3)

    try:
        assert handler.local_rank_id == 3
    finally:
        handler.wait(timeout=10)
        handler.close()


def test_the_worker_is_started_in_its_own_session():
    handler = SubprocessHandler(python("import time; time.sleep(30)"), {})

    try:
        if os.name != "nt":
            # A session leader has its process id as its session id.
            assert os.getsid(handler.proc.pid) == handler.proc.pid
    finally:
        handler.close()


def test_a_missing_executable_is_reported():
    with pytest.raises((FileNotFoundError, PermissionError)):
        SubprocessHandler(("/definitely/not/a/program",), {})


def test_closing_after_a_crash_still_closes_streams(tmp_path):
    handler = SubprocessHandler(
        python("raise SystemExit(7)"), {}, stdout=str(tmp_path / "out.txt")
    )
    handler.wait(timeout=10)

    handler.close()

    assert handler.poll() == 7
    assert handler._stdout_file is None
