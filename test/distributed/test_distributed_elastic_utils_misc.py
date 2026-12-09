"""Elastic utility helpers: store bootstrap, launch macros and logging.

The store bootstrapping paths are exercised with a file-backed store and with
recording stand-ins for ``TCPStore``, so no port or peer process is needed.
"""

import logging
import os
import socket

import pytest

from tensorplay.distributed import FileStore
from tensorplay.distributed.elastic.utils import api
from tensorplay.distributed.elastic.utils import distributed
from tensorplay.distributed.elastic.utils.logging import (
    _derive_module_name,
    _setup_logger,
    get_logger,
)


# --- store bootstrap -------------------------------------------------------


def test_file_based_store_skips_tcp(tmp_path):
    store = distributed.create_core_store(
        "file://" + str(tmp_path / "store"), port=0, rank=0, world_size=1
    )

    assert isinstance(store, FileStore)
    store.set("key", "value")
    assert store.get("key") == b"value"


def test_core_store_retries_until_success(monkeypatch):
    attempts = []
    store = object()

    class FakeStore:
        def __init__(self, *args, **kwargs):
            attempts.append(kwargs)
            if len(attempts) < 3:
                raise OSError("not yet")

    monkeypatch.setattr(distributed, "TCPStore", FakeStore)

    assert distributed.create_core_store(
        "localhost", 1234, 0, 1, retries=4
    ) is not None
    assert len(attempts) == 3
    assert all(call["is_master"] for call in attempts)


def test_core_store_propagates_the_last_error(monkeypatch):
    def failing_store(*args, **kwargs):
        raise OSError("bind failed")

    monkeypatch.setattr(distributed, "TCPStore", failing_store)

    with pytest.raises(OSError, match="bind failed"):
        distributed.create_core_store("localhost", 1, 0, 1, retries=1)


def test_tp_store_requires_a_port_for_multiple_workers():
    with pytest.raises(ValueError, match="server_port must be specified"):
        distributed.create_tp_store(True, "localhost", server_port=-1, world_size=2)


def test_tp_store_uses_a_free_port_when_master(monkeypatch):
    recorded = {}
    store = object()

    def fake_store(address, port, **kwargs):
        recorded["address"] = address
        recorded["port"] = port
        recorded["kwargs"] = kwargs
        return store

    monkeypatch.setattr(distributed, "TCPStore", fake_store)
    monkeypatch.setattr(distributed, "get_free_port", lambda: 4321)

    assert distributed.create_tp_store(True, "localhost") is store
    assert recorded["address"] == "localhost"
    assert recorded["port"] == 4321
    assert recorded["kwargs"]["is_master"] is True
    assert recorded["kwargs"]["world_size"] == 1


def test_tp_store_honours_the_supplied_port(monkeypatch):
    recorded = {}

    def fake_store(address, port, **kwargs):
        recorded["port"] = port
        return object()

    monkeypatch.setattr(distributed, "TCPStore", fake_store)
    monkeypatch.setattr(
        distributed,
        "get_free_port",
        lambda: pytest.fail("a supplied port must be reused"),
    )

    distributed.create_tp_store(False, "localhost", server_port=9999)

    assert recorded["port"] == 9999


def test_tp_store_can_skip_the_worker_wait(monkeypatch):
    waited = []

    class FakeStore:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(distributed, "TCPStore", FakeStore)
    monkeypatch.setattr(
        distributed, "_check_full_rank", lambda *args: waited.append(args)
    )

    distributed.create_tp_store(True, "localhost", wait_for_workers=False)

    assert waited == []


def test_tp_store_waits_for_every_worker(monkeypatch):
    waited = []

    monkeypatch.setattr(distributed, "TCPStore", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        distributed,
        "_check_full_rank",
        lambda store, world_size, timeout: waited.append(world_size),
    )

    distributed.create_tp_store(True, "localhost", server_port=1, world_size=3)

    assert waited == [3]


def test_tp_store_retries_are_bounded(monkeypatch):
    calls = []

    def failing_store(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("nope")

    monkeypatch.setattr(distributed, "TCPStore", failing_store)
    monkeypatch.setattr(distributed, "get_free_port", lambda: 1)

    with pytest.raises(RuntimeError, match="nope"):
        distributed.create_tp_store(True, "localhost", retries=4)

    assert len(calls) == 4


def test_tp_store_with_a_port_tries_once(monkeypatch):
    calls = []

    def failing_store(*args, **kwargs):
        calls.append(1)
        raise OSError("nope")

    monkeypatch.setattr(distributed, "TCPStore", failing_store)

    with pytest.raises(OSError, match="nope"):
        distributed.create_tp_store(True, "localhost", server_port=5, retries=4)

    assert len(calls) == 1


def _recording_store(values):
    class RecordingStore:
        def __init__(self):
            self.values = list(values)
            self.added = []
            self.deleted = []

        def add(self, key, value):
            self.added.append(value)
            return self.values.pop(0)

        def get(self, key, timeout=None):
            return self.values[0]

        def delete_key(self, key):
            self.deleted.append(key)

    return RecordingStore()


def test_full_rank_check_is_a_no_op_for_one_worker():
    store = _recording_store([])

    assert distributed._check_full_rank(store, 1, 5) is None
    assert store.added == []


def test_full_rank_check_clears_the_counter_once_everyone_joined():
    store = _recording_store([1, 2])

    distributed._check_full_rank(store, 2, 5)

    assert store.added == [1]
    assert store.deleted == ["tp_elastic/store_full_rank_check"]


def test_full_rank_check_times_out_without_everyone():
    store = _recording_store([1, 1])

    with pytest.raises(TimeoutError, match="Only 1/2 ranks joined"):
        distributed._check_full_rank(store, 2, 0)

    assert store.added == [1, -1]


# --- sockets and environment ----------------------------------------------


def test_free_port_is_usable():
    port = distributed.get_free_port()

    assert isinstance(port, int)
    assert 0 < port <= 65535


def test_store_socket_is_bound_and_listening():
    sock = distributed.get_socket_with_port()
    try:
        assert sock.getsockname()[1] > 0
        assert sock.fileno() >= 0
    finally:
        sock.close()


def test_api_socket_is_bound_to_a_local_port():
    sock = api.get_socket_with_port()
    try:
        assert isinstance(sock, socket.socket)
        assert sock.getsockname()[0] == "127.0.0.1"
        assert sock.getsockname()[1] > 0
    finally:
        sock.close()


def test_required_environment_variable_is_returned(monkeypatch):
    monkeypatch.setenv("TP_ELASTIC_TEST_VALUE", "present")

    assert api.get_env_variable_or_raise("TP_ELASTIC_TEST_VALUE") == "present"


def test_missing_environment_variable_raises(monkeypatch):
    monkeypatch.delenv("TP_ELASTIC_TEST_VALUE", raising=False)

    with pytest.raises(ValueError, match="required but has no value"):
        api.get_env_variable_or_raise("TP_ELASTIC_TEST_VALUE")


def test_an_empty_environment_variable_is_returned_as_is(monkeypatch):
    monkeypatch.setenv("TP_ELASTIC_TEST_VALUE", "")

    assert api.get_env_variable_or_raise("TP_ELASTIC_TEST_VALUE") == ""


# --- macro substitution ----------------------------------------------------


def test_macros_read_the_running_process_environment(monkeypatch):
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run")
    monkeypatch.setenv("ROLE_NAME", "worker")
    monkeypatch.setenv("ROLE_RANK", "2")
    monkeypatch.setenv("ROLE_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")

    assert api.macros.to_map() == {
        "record_id": "run",
        "role_name": "worker",
        "role_rank": "2",
        "role_world_size": "4",
        "local_rank": "1",
        "local_world_size": "2",
    }


def test_macros_are_substituted_from_the_environment(monkeypatch):
    monkeypatch.setenv("ROLE_NAME", "worker")
    monkeypatch.setenv("ROLE_RANK", "3")

    assert api.macros.substitute(["${role_name}", "${role_rank}", "plain"]) == [
        "worker",
        "3",
        "plain",
    ]


def test_unknown_macros_are_preserved(monkeypatch):
    monkeypatch.setenv("ROLE_NAME", "worker")

    assert api.macros.substitute(["${role_name}", "${unknown}"]) == [
        "worker",
        "${unknown}",
    ]


def test_local_rank_substitution_only_touches_local_rank():
    assert api.macros.substitute(
        ["${local_rank} ${role_rank}"], local_rank="7"
    ) == ["7 ${role_rank}"]


def test_arguments_without_macros_are_returned_unchanged():
    args = ["python", "-m", "module"]

    assert api.macros.substitute(args) is args


# --- logging ---------------------------------------------------------------


def test_logger_defaults_to_info(monkeypatch):
    monkeypatch.delenv("LOGLEVEL", raising=False)

    assert _setup_logger("tp.elastic.default").level == logging.INFO


def test_logger_honours_the_environment_level(monkeypatch):
    monkeypatch.setenv("LOGLEVEL", "debug")

    assert get_logger("tp.elastic.debug").level == logging.DEBUG


def test_logger_name_defaults_to_the_calling_module():
    logger = get_logger()

    assert logger.name == __name__


def test_module_name_derivation_returns_the_caller():
    assert _derive_module_name() == __name__
