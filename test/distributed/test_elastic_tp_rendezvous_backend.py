"""Shared-store rendezvous backend and store construction."""

import os

import pytest

from tensorplay.distributed import FileStore
from tensorplay.distributed.elastic.events import NodeState
from tensorplay.distributed.elastic.rendezvous import tp_rendezvous_backend as backend_module
from tensorplay.distributed.elastic.rendezvous.api import (
    RendezvousConnectionError,
    RendezvousParameters,
    RendezvousStateError,
)
from tensorplay.distributed.elastic.rendezvous.tp_rendezvous_backend import (
    DEFAULT_PORT,
    TpRendezvousBackend,
    create_backend,
)


class _MemoryStore:
    """Byte store with the compare-and-set semantics used by the backend."""

    def __init__(self):
        self.data = {}

    @staticmethod
    def _as_bytes(value):
        return value.encode() if isinstance(value, str) else value

    def get(self, key):
        return self.data.get(key, b"")

    def set(self, key, value):
        self.data[key] = self._as_bytes(value)

    def compare_set(self, key, expected, desired):
        expected = self._as_bytes(expected)
        current = self.data.get(key, b"")
        if current == expected:
            self.data[key] = self._as_bytes(desired)
            return self.data[key]
        return current


def _parameters(endpoint="localhost:29400", **config):
    return RendezvousParameters(
        backend="c10d", endpoint=endpoint, run_id="run", config=config
    )


# --- backend state handling ------------------------------------------------


def test_the_backend_is_named_after_the_store_protocol():
    backend = TpRendezvousBackend(_MemoryStore(), "run")

    assert backend.name == "c10d"


def test_creation_seeds_the_state_key_with_a_null_sentinel():
    store = _MemoryStore()

    TpRendezvousBackend(store, "run")

    assert store.data["tp.rendezvous.run"] == b"Y2FuaW1hZGFt"


def test_missing_run_ids_are_rejected():
    with pytest.raises(ValueError, match="run id must be a non-empty string"):
        TpRendezvousBackend(_MemoryStore(), "")


def test_an_unset_state_reads_as_none():
    backend = TpRendezvousBackend(_MemoryStore(), "run")

    assert backend.get_state() is None


def test_the_first_write_succeeds(tmp_path):
    store = FileStore(str(tmp_path / "store"))
    backend = TpRendezvousBackend(store, "run")

    state, token, applied = backend.set_state(b"hello")

    assert state == b"hello"
    assert token == b"aGVsbG8="
    assert applied is True


def test_states_round_trip_through_the_token(tmp_path):
    backend = TpRendezvousBackend(FileStore(str(tmp_path / "store")), "run")
    _, token, _ = backend.set_state(b"first")

    state, new_token, applied = backend.set_state(b"second", token)

    assert state == b"second"
    assert new_token == b"c2Vjb25k"
    assert applied is True
    assert backend.get_state() == (b"second", b"c2Vjb25k")


def test_rewriting_the_same_state_reports_success(tmp_path):
    backend = TpRendezvousBackend(FileStore(str(tmp_path / "store")), "run")
    _, token, _ = backend.set_state(b"same")

    state, _, applied = backend.set_state(b"same", token)

    assert state == b"same"
    assert applied is True


def test_a_stale_token_returns_the_current_state(tmp_path):
    backend = TpRendezvousBackend(FileStore(str(tmp_path / "store")), "run")
    backend.set_state(b"first")

    state, token, applied = backend.set_state(b"second", b"c3RhbGU=")

    assert state == b"first"
    assert token == b"Zmlyc3Q="
    assert applied is False


def test_non_byte_tokens_behave_as_reads(tmp_path):
    backend = TpRendezvousBackend(FileStore(str(tmp_path / "store")), "run")
    backend.set_state(b"current")

    state, token, applied = backend.set_state(b"ignored", 123)

    assert state == b"current"
    assert token == b"Y3VycmVudA=="
    assert applied is False


def test_non_byte_tokens_without_state_return_none():
    backend = TpRendezvousBackend(_MemoryStore(), "run")

    assert backend.set_state(b"ignored", 123) is None


def test_empty_tokens_are_reads_not_writes(tmp_path):
    backend = TpRendezvousBackend(FileStore(str(tmp_path / "store")), "run")
    backend.set_state(b"first")

    state, _, applied = backend.set_state(b"second", b"")

    assert state == b"first"
    assert applied is False
    assert backend.get_state()[0] == b"first"


def test_corrupt_state_is_reported():
    store = _MemoryStore()
    backend = TpRendezvousBackend(store, "run")
    store.data[backend._key] = b"a"

    with pytest.raises(RendezvousStateError, match="state object is corrupt"):
        backend.get_state()



@pytest.mark.parametrize("error", [ValueError, RuntimeError, TimeoutError])
def test_store_failures_become_connection_errors(error):
    class _FailingStore:
        def compare_set(self, *args):
            raise error("store offline")

    with pytest.raises(RendezvousConnectionError, match="connection to the rendezvous"):
        TpRendezvousBackend(_FailingStore(), "run")


def test_read_failures_become_connection_errors():
    store = _MemoryStore()
    backend = TpRendezvousBackend(store, "run")

    def fail(key):
        raise RuntimeError("read failed")

    store.get = fail

    with pytest.raises(RendezvousConnectionError, match="connection to the rendezvous"):
        backend.get_state()


# --- TCP store construction ------------------------------------------------


class _FakeTCPStore:
    def __init__(self, host, port, is_master=False, timeout=0.0, wait_for_workers=True):
        self.host = host
        self.port = port
        self.is_master = is_master
        self.timeout = timeout
        self.wait_for_workers = wait_for_workers


@pytest.fixture
def tcp_store(monkeypatch):
    calls = []

    def factory(host, port, is_master=False, timeout=0.0, wait_for_workers=True):
        calls.append((host, port, is_master, timeout, wait_for_workers))
        return _FakeTCPStore(host, port, is_master, timeout, wait_for_workers)

    monkeypatch.setattr(backend_module, "TCPStore", factory)
    return calls


@pytest.fixture
def rdzv_events(monkeypatch):
    events = []
    monkeypatch.setattr(
        backend_module,
        "construct_and_record_rdzv_event",
        lambda **kwargs: events.append(kwargs),
    )
    return events


def test_local_hosts_serve_the_store(monkeypatch, tcp_store, rdzv_events):
    monkeypatch.setattr(
        backend_module, "_matches_machine_hostname", lambda host: host == "local"
    )

    store = backend_module._create_tcp_store(_parameters("local:1234"))

    assert store.is_master is True
    assert tcp_store == [("local", 1234, True, 60.0, False)]
    assert rdzv_events[0]["node_state"] is NodeState.INITIALIZED


def test_remote_hosts_connect_to_the_store(monkeypatch, tcp_store):
    monkeypatch.setattr(backend_module, "_matches_machine_hostname", lambda host: False)

    store = backend_module._create_tcp_store(_parameters("remote:1234"))

    assert store.is_master is False
    assert tcp_store == [("remote", 1234, False, 60.0, False)]


def test_host_roles_can_be_forced(monkeypatch, tcp_store):
    monkeypatch.setattr(backend_module, "_matches_machine_hostname", lambda host: False)
    backend_module._create_tcp_store(_parameters("remote:1", is_host=True))
    monkeypatch.setattr(backend_module, "_matches_machine_hostname", lambda host: True)
    backend_module._create_tcp_store(_parameters("local:1", is_host=False))

    assert [call[2] for call in tcp_store] == [True, False]


def test_endpoints_without_ports_use_the_default(tcp_store):
    backend_module._create_tcp_store(_parameters("localhost"))

    assert tcp_store[0][1] == DEFAULT_PORT


def test_the_connect_timeout_is_configurable(tcp_store):
    backend_module._create_tcp_store(_parameters("remote:1", read_timeout=5))

    assert tcp_store[0][3] == 5.0


@pytest.mark.parametrize("timeout", [0, -1])
def test_non_positive_timeouts_are_rejected(timeout, tcp_store):
    with pytest.raises(ValueError, match="read timeout must be a positive integer"):
        backend_module._create_tcp_store(_parameters("remote:1", read_timeout=timeout))


def test_servers_fall_back_to_connecting(monkeypatch, rdzv_events):
    calls = []

    class _FallbackStore(_FakeTCPStore):
        def __init__(self, host, port, is_master=False, timeout=0.0, wait_for_workers=True):
            calls.append(is_master)
            if is_master:
                raise OSError("port busy")
            super().__init__(host, port, is_master, timeout, wait_for_workers)

    monkeypatch.setattr(backend_module, "TCPStore", _FallbackStore)
    monkeypatch.setattr(backend_module, "_matches_machine_hostname", lambda host: True)

    store = backend_module._create_tcp_store(_parameters("local:1"))

    assert calls == [True, False]
    assert store.is_master is False


def test_failed_connections_report_an_error(monkeypatch):
    class _FailingStore(_FakeTCPStore):
        def __init__(self, *args, **kwargs):
            raise OSError("unreachable")

    monkeypatch.setattr(backend_module, "TCPStore", _FailingStore)
    monkeypatch.setattr(backend_module, "_matches_machine_hostname", lambda host: True)

    with pytest.raises(RendezvousConnectionError, match="connection to the rendezvous"):
        backend_module._create_tcp_store(_parameters("local:1"))


def test_forced_servers_do_not_fall_back(monkeypatch):
    calls = []

    class _FailingStore(_FakeTCPStore):
        def __init__(self, *args, **kwargs):
            calls.append(kwargs.get("is_master"))
            raise OSError("unreachable")

    monkeypatch.setattr(backend_module, "TCPStore", _FailingStore)

    with pytest.raises(RendezvousConnectionError, match="connection to the rendezvous"):
        backend_module._create_tcp_store(_parameters("remote:1", is_host=True))
    assert len(calls) == 1


# --- file store construction ----------------------------------------------


def test_file_stores_use_the_endpoint(tmp_path):
    store = backend_module._create_file_store(_parameters(str(tmp_path / "state")))

    assert isinstance(store, FileStore)


def test_missing_endpoints_create_temporary_files(monkeypatch, tmp_path):
    path = str(tmp_path / "temporary")
    monkeypatch.setattr(backend_module.tempfile, "mkstemp", lambda: (0, path))

    store = backend_module._create_file_store(_parameters(""))

    assert isinstance(store, FileStore)
    assert os.path.exists(path)


def test_temporary_file_failures_are_reported(monkeypatch):
    def fail():
        raise OSError("no space")

    monkeypatch.setattr(backend_module.tempfile, "mkstemp", fail)

    with pytest.raises(backend_module.RendezvousError, match="file creation"):
        backend_module._create_file_store(_parameters(""))


def test_file_store_failures_are_connection_errors(monkeypatch):
    def fail(path):
        raise RuntimeError("locked")

    monkeypatch.setattr(backend_module, "FileStore", fail)

    with pytest.raises(RendezvousConnectionError, match="connection to the rendezvous"):
        backend_module._create_file_store(_parameters("/tmp/state"))


# --- backend selection -----------------------------------------------------


def test_file_backends_are_created_from_parameters(monkeypatch, tmp_path):
    backend, store = create_backend(_parameters(str(tmp_path / "state"), store_type="file"))

    assert isinstance(backend, TpRendezvousBackend)
    assert isinstance(store, FileStore)
    assert backend.name == "c10d"


def test_store_types_are_normalised(monkeypatch, tmp_path):
    backend, _ = create_backend(
        _parameters(str(tmp_path / "state"), store_type=" FiLe ")
    )

    assert isinstance(backend, TpRendezvousBackend)


def test_tcp_is_the_default_store_type(monkeypatch):
    store = _MemoryStore()
    monkeypatch.setattr(backend_module, "_create_tcp_store", lambda params: store)

    backend, returned = create_backend(_parameters("remote:1"))

    assert isinstance(backend, TpRendezvousBackend)
    assert returned is store


def test_unknown_store_types_are_rejected(rdzv_events):
    with pytest.raises(ValueError, match="Invalid store type"):
        create_backend(_parameters("remote:1", store_type="redis"))

    assert rdzv_events[-1]["node_state"] is NodeState.FAILED


def test_backend_failures_are_recorded(monkeypatch, rdzv_events):
    def fail(params):
        raise RuntimeError("cannot connect")

    monkeypatch.setattr(backend_module, "_create_tcp_store", fail)

    with pytest.raises(RuntimeError, match="cannot connect"):
        create_backend(_parameters("remote:1"))

    assert "RuntimeError: cannot connect" in rdzv_events[-1]["message"]
    assert rdzv_events[-1]["node_state"] is NodeState.FAILED
