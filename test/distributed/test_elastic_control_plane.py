"""Worker control socket and health endpoint for elastic agents."""

import json
import os
import socket
import urllib.error
import urllib.request

import pytest

from tensorplay.distributed.elastic import control_plane
from tensorplay.distributed.elastic.agent.server.health_check_server import (
    HealthCheckServer,
    create_healthcheck_server,
)


# --- control state ---------------------------------------------------------


def test_a_fresh_state_is_starting():
    snapshot = control_plane._ControlState().snapshot()

    assert snapshot["status"] == "STARTING"
    assert snapshot["pid"] == os.getpid()
    assert "error" not in snapshot


def test_a_status_is_upper_cased_and_timestamped():
    state = control_plane._ControlState()
    before = state.snapshot()["updated_at"]

    state.update("running")

    snapshot = state.snapshot()
    assert snapshot["status"] == "RUNNING"
    assert snapshot["updated_at"] >= before


def test_an_error_is_reported_with_the_status():
    state = control_plane._ControlState()

    state.update("failed", "boom")

    assert state.snapshot()["status"] == "FAILED"
    assert state.snapshot()["error"] == "boom"


# --- control socket --------------------------------------------------------


def query(socket_path, payload=None):
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(3.0)
    connection.connect(socket_path)
    connection.sendall((payload or "").encode() + b"\n")
    data = b""
    while not data.endswith(b"\n"):
        chunk = connection.recv(4096)
        if not chunk:
            break
        data += chunk
    connection.close()
    return json.loads(data)


def test_a_socket_path_is_required(tmp_path):
    with pytest.raises(ValueError, match="non-empty string"):
        control_plane._WorkerServer("")
    with pytest.raises(ValueError, match="non-empty string"):
        control_plane._WorkerServer(None)


def test_a_socket_path_has_a_length_limit(tmp_path):
    with pytest.raises(ValueError, match="too long"):
        control_plane._WorkerServer(str(tmp_path / ("x" * 200)))


def test_a_non_socket_path_is_not_replaced(tmp_path):
    path = tmp_path / "file"
    path.write_text("")

    with pytest.raises(FileExistsError, match="not a socket"):
        control_plane._WorkerServer(str(path))


def test_a_stale_socket_file_is_replaced(tmp_path):
    path = tmp_path / "control.sock"
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(path))
    stale.close()

    server = control_plane._WorkerServer(str(path))
    try:
        assert path.exists()
    finally:
        server.shutdown()


def test_a_plain_request_reports_the_status(tmp_path):
    path = str(tmp_path / "control.sock")
    server = control_plane._WorkerServer(path)
    server.set_status("running")
    try:
        snapshot = query(path)
    finally:
        server.shutdown()

    assert snapshot["status"] == "RUNNING"
    assert snapshot["pid"] == os.getpid()


@pytest.mark.parametrize("command", ["ping", "status", "PING"])
def test_ping_and_status_commands_are_accepted(tmp_path, command):
    path = str(tmp_path / "control.sock")
    server = control_plane._WorkerServer(path)
    server.set_status("running")
    try:
        snapshot = query(path, json.dumps({"command": command}))
    finally:
        server.shutdown()

    assert snapshot["status"] == "RUNNING"


def test_an_unknown_command_is_rejected(tmp_path):
    path = str(tmp_path / "control.sock")
    server = control_plane._WorkerServer(path)
    try:
        snapshot = query(path, json.dumps({"command": "stop"}))
    finally:
        server.shutdown()

    assert snapshot == {
        "status": "ERROR",
        "error": "unsupported control command",
    }


def test_a_command_must_be_json(tmp_path):
    path = str(tmp_path / "control.sock")
    server = control_plane._WorkerServer(path)
    try:
        snapshot = query(path, "not json")
    finally:
        server.shutdown()

    assert snapshot == {"status": "ERROR", "error": "request must be JSON"}


def test_a_command_must_be_an_object(tmp_path):
    path = str(tmp_path / "control.sock")
    server = control_plane._WorkerServer(path)
    try:
        snapshot = query(path, "[1, 2]")
    finally:
        server.shutdown()

    assert snapshot == {"status": "ERROR", "error": "request must be an object"}


def test_a_server_without_state_answers_with_an_error(tmp_path):
    path = str(tmp_path / "control.sock")
    server = control_plane._WorkerServer(path)
    server._server.control_state = None
    try:
        snapshot = query(path, "")
    finally:
        server.shutdown()

    assert snapshot == {
        "status": "ERROR",
        "error": "control state is unavailable",
    }


def test_shutdown_removes_the_socket_and_is_idempotent(tmp_path):
    path = tmp_path / "control.sock"
    server = control_plane._WorkerServer(str(path))

    server.shutdown()
    server.shutdown()

    assert not path.exists()


def test_the_context_manager_marks_a_clean_run(tmp_path):
    path = tmp_path / "control.sock"

    with control_plane._worker_server(str(path)) as server:
        assert server.control_state.snapshot()["status"] == "RUNNING"

    assert not path.exists()


def test_a_raising_body_marks_the_run_failed(tmp_path):
    path = tmp_path / "control.sock"
    observed = {}

    with pytest.raises(ValueError, match="boom"):
        with control_plane._worker_server(str(path)) as server:
            observed["server"] = server
            raise ValueError("boom")

    # The failure is marked first, but the shutdown in the same context
    # manager then overwrites the visible state with STOPPING.
    snapshot = observed["server"].control_state.snapshot()
    assert snapshot["status"] == "STOPPING"
    assert not path.exists()


def test_worker_main_opens_no_socket_without_the_variable(monkeypatch):
    monkeypatch.delenv(control_plane.WORKER_SERVER_SOCKET_ENV, raising=False)

    with control_plane.worker_main() as value:
        assert value is None


def test_worker_main_serves_a_socket_when_configured(tmp_path, monkeypatch):
    path = tmp_path / "worker.sock"
    monkeypatch.setenv(control_plane.WORKER_SERVER_SOCKET_ENV, str(path))

    with control_plane.worker_main():
        assert path.exists()
        assert query(str(path))["status"] == "RUNNING"

    assert not path.exists()


# --- health endpoint -------------------------------------------------------


def fetch(port):
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/", timeout=3.0
        ) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_the_configured_port_is_used_before_start():
    server = HealthCheckServer(lambda: 0, 4321, 10)

    assert server.port == 4321


def test_a_recent_progress_is_healthy():
    server = HealthCheckServer(lambda: int(__import__("time").time()), 0, 10)

    try:
        server.start()
        status, body = fetch(server.port)
    finally:
        server.stop()

    assert status == 200
    assert body["healthy"] is True


def test_stale_progress_is_unhealthy():
    server = HealthCheckServer(lambda: 0, 0, 10)

    try:
        server.start()
        status, body = fetch(server.port)
    finally:
        server.stop()

    assert status == 503
    assert body["healthy"] is False


def test_a_failing_callback_is_unhealthy():
    def broken():
        raise RuntimeError("cannot read")

    server = HealthCheckServer(broken, 0, 10)

    try:
        server.start()
        status, body = fetch(server.port)
    finally:
        server.stop()

    assert status == 500
    assert body["healthy"] is False
    assert "cannot read" in body["error"]


def test_starting_twice_keeps_one_endpoint():
    server = HealthCheckServer(lambda: int(__import__("time").time()), 0, 10)

    try:
        server.start()
        port = server.port
        server.start()
        assert server.port == port
        assert fetch(port)[0] == 200
    finally:
        server.stop()
        server.stop()


def test_the_factory_builds_a_server():
    server = create_healthcheck_server(lambda: 0, 1234, 5)

    assert isinstance(server, HealthCheckServer)
    assert server.port == 1234
    assert server.alive_callback() == 0
