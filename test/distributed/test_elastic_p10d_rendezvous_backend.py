"""Store rendezvous backend with integer version tokens."""

import os

import pytest

from tensorplay.distributed import FileStore
from tensorplay.distributed.elastic.events import NodeState
from tensorplay.distributed.elastic.rendezvous import p10d_rendezvous_backend as backend_module
from tensorplay.distributed.elastic.rendezvous.api import (
    RendezvousConnectionError,
    RendezvousParameters,
    RendezvousStateError,
)
from tensorplay.distributed.elastic.rendezvous.p10d_rendezvous_backend import (
    DEFAULT_PORT,
    P10dRendezvousBackend,
    create_backend,
)


class _MemoryStore:
    def __init__(self):
        self.data = {}
        self.swaps = []

    def get(self, key):
        return self.data.get(key, b"")

    def compare_and_swap(self, key, expected, desired):
        self.swaps.append((key, expected, desired))
        current = self.data.get(key, b"")
        if current == expected:
            self.data[key] = desired
            return True, desired
        return False, current


def _parameters(endpoint="localhost:29400", **config):
    return RendezvousParameters(
        backend="p10d", endpoint=endpoint, run_id="run", config=config
    )


def _state(raw_state, token):
    import base64

    return f"{token}:{base64.b64encode(raw_state).decode()}".encode()


# --- backend state handling ------------------------------------------------


def test_the_backend_reports_its_protocol():
    backend = P10dRendezvousBackend(_MemoryStore(), "run")

    assert backend.name == "p10d"


def test_creation_seeds_the_state_key():
    store = _MemoryStore()

    P10dRendezvousBackend(store, "run")

    assert store.data["tp.rendezvous.run"] == b"tp-rendezvous-null"


def test_missing_run_ids_are_rejected():
    with pytest.raises(ValueError, match="run id must be a non-empty string"):
        P10dRendezvousBackend(_MemoryStore(), "")


def test_an_unset_state_reads_as_none():
    backend = P10dRendezvousBackend(_MemoryStore(), "run")

    assert backend.get_state() is None


def test_the_first_write_uses_token_one(tmp_path):
    backend = P10dRendezvousBackend(FileStore(str(tmp_path / "store")), "run")

    assert backend.set_state(b"hello") == (b"hello", 1)
    assert backend.get_state() == (b"hello", 1)


def test_writes_advance_the_token(tmp_path):
    backend = P10dRendezvousBackend(FileStore(str(tmp_path / "store")), "run")
    backend.set_state(b"first")

    assert backend.set_state(b"second", 1) == (b"second", 2)
    assert backend.get_state() == (b"second", 2)


def test_rewriting_with_the_current_token_advances_it(tmp_path):
    backend = P10dRendezvousBackend(FileStore(str(tmp_path / "store")), "run")
    backend.set_state(b"same")

    assert backend.set_state(b"same", 1) == (b"same", 2)


def test_stale_tokens_return_the_current_state(tmp_path):
    backend = P10dRendezvousBackend(FileStore(str(tmp_path / "store")), "run")
    backend.set_state(b"first")
    backend.set_state(b"second", 1)

    assert backend.set_state(b"third", 1) == (b"second", 2)


def test_non_integer_tokens_behave_as_reads(tmp_path):
    backend = P10dRendezvousBackend(FileStore(str(tmp_path / "store")), "run")
    backend.set_state(b"current")

    assert backend.set_state(b"ignored", "token") == (b"current", 1)


def test_absent_states_reject_later_tokens():
    backend = P10dRendezvousBackend(_MemoryStore(), "run")

    assert backend.set_state(b"ignored", 5) is None


def test_failed_swaps_return_the_observed_state():
    class _RacingStore(_MemoryStore):
        def get(self, key):
            return _state(b"before", 3)

        def compare_and_swap(self, key, expected, desired):
            return False, _state(b"winner", 7)

    backend = P10dRendezvousBackend(_RacingStore(), "run")

    assert backend.set_state(b"mine", 3) == (b"winner", 7)


def test_failed_swaps_against_an_absent_state_return_none():
    class _RacingStore(_MemoryStore):
        def get(self, key):
            return b"tp-rendezvous-null"

        def compare_and_swap(self, key, expected, desired):
            return False, b"tp-rendezvous-null"

    backend = P10dRendezvousBackend(_RacingStore(), "run")

    assert backend.set_state(b"mine") is None


def test_the_expected_value_is_the_current_raw_state():
    store = _MemoryStore()
    backend = P10dRendezvousBackend(store, "run")
    backend.set_state(b"first")
    raw = store.data[backend._key]

    backend.set_state(b"second", 1)

    assert store.swaps[-1][1] == raw
    assert store.swaps[-1][2] == _state(b"second", 2)


@pytest.mark.parametrize(
    "raw",
    [
        b"missing-separator",
        b"not-int:cGF5bG9hZA==",
        b"1:not-base64",
        b"\xff\xfe",
    ],
)
def test_corrupt_states_are_reported(raw):
    store = _MemoryStore()
    backend = P10dRendezvousBackend(store, "run")
    store.data[backend._key] = raw

    with pytest.raises(RendezvousStateError, match="state object is corrupt"):
        backend.get_state()


@pytest.mark.parametrize("error", [ValueError, RuntimeError, TimeoutError])
def test_store_failures_become_connection_errors(error):
    class _FailingStore:
        def compare_and_swap(self, *args):
            raise error("store offline")

    with pytest.raises(RendezvousConnectionError, match="connection to the rendezvous"):
        P10dRendezvousBackend(_FailingStore(), "run")


def test_read_failures_become_connection_errors():
    store = _MemoryStore()
    backend = P10dRendezvousBackend(store, "run")

    def fail(key):
        raise RuntimeError("read failed")

    store.get = fail

    with pytest.raises(RendezvousConnectionError, match="connection to the rendezvous"):
        backend.get_state()


def test_write_failures_become_connection_errors():
    store = _MemoryStore()
    backend = P10dRendezvousBackend(store, "run")

    def fail(*args):
        raise TimeoutError("write failed")

    store.compare_and_swap = fail

    with pytest.raises(RendezvousConnectionError, match="connection to the rendezvous"):
        backend.set_state(b"hello")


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


def test_servers_fall_back_to_connecting(monkeypatch):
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
    recorded = []

    def mkstemp(prefix=None):
        recorded.append(prefix)
        return 0, path

    monkeypatch.setattr(backend_module.tempfile, "mkstemp", mkstemp)

    store = backend_module._create_file_store(_parameters(""))

    assert isinstance(store, FileStore)
    assert os.path.exists(path)
    assert recorded == ["tp_rendezvous_"]


def test_temporary_file_failures_are_reported(monkeypatch):
    def fail(prefix=None):
        raise OSError("no space")

    monkeypatch.setattr(backend_module.tempfile, "mkstemp", fail)

    with pytest.raises(backend_module.RendezvousError, match="could not be created"):
        backend_module._create_file_store(_parameters(""))


def test_file_store_failures_are_connection_errors(monkeypatch):
    def fail(path):
        raise RuntimeError("locked")

    monkeypatch.setattr(backend_module, "FileStore", fail)

    with pytest.raises(RendezvousConnectionError, match="connection to the rendezvous"):
        backend_module._create_file_store(_parameters("/tmp/state"))


# --- backend selection -----------------------------------------------------


def test_file_backends_are_created_from_parameters(tmp_path):
    backend, store = create_backend(
        _parameters(str(tmp_path / "state"), store_type="file")
    )

    assert isinstance(backend, P10dRendezvousBackend)
    assert isinstance(store, FileStore)
    assert backend.name == "p10d"


def test_store_types_are_normalised(tmp_path):
    backend, _ = create_backend(
        _parameters(str(tmp_path / "state"), store_type=" FiLe ")
    )

    assert isinstance(backend, P10dRendezvousBackend)


def test_tcp_is_the_default_store_type(monkeypatch):
    store = _MemoryStore()
    monkeypatch.setattr(backend_module, "_create_tcp_store", lambda params: store)

    backend, returned = create_backend(_parameters("remote:1"))

    assert isinstance(backend, P10dRendezvousBackend)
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
