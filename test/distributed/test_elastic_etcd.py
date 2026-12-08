"""In-memory etcd store, rendezvous backend and server helpers."""

import datetime
import itertools
import subprocess

import pytest

from tensorplay.distributed import StoreTimeoutError
from tensorplay.distributed.elastic.rendezvous import _etcd_stub
from tensorplay.distributed.elastic.rendezvous.api import (
    RendezvousConnectionError,
    RendezvousParameters,
    RendezvousStateError,
)
from tensorplay.distributed.elastic.rendezvous.etcd_rendezvous_backend import (
    EtcdRendezvousBackend,
    create_backend,
)
from tensorplay.distributed.elastic.rendezvous.etcd_server import (
    EtcdServer,
    find_free_port,
    stop_etcd,
)
from tensorplay.distributed.elastic.rendezvous.etcd_store import EtcdStore


_HOST = "store-host"
_COUNTER = itertools.count()


@pytest.fixture(autouse=True)
def _isolated_database():
    global _HOST
    _HOST = f"store-host-{next(_COUNTER)}"


def client():
    return _etcd_stub.Client(_HOST, 2379)


def store(prefix="/prefix"):
    return EtcdStore(client(), prefix)


# --- store values ----------------------------------------------------------


def test_the_prefix_is_normalized_with_a_trailing_slash():
    assert store("/prefix/").prefix == "/prefix/"


def test_a_value_round_trips_as_bytes():
    instance = store()
    instance.set("key", "value")

    assert instance.get("key") == b"value"


def test_raw_bytes_round_trip_unchanged():
    instance = store()
    instance.set("key", b"\x00\x01\x02")

    assert instance.get("key") == b"\x00\x01\x02"


def test_only_text_and_bytes_can_be_stored():
    instance = store()

    with pytest.raises(ValueError, match="str or bytes"):
        instance.set("key", 3)


def test_encoding_rejects_other_types():
    with pytest.raises(ValueError, match="str or bytes"):
        store()._encode(object())
    with pytest.raises(ValueError, match="str or bytes"):
        store()._decode(object())


def test_a_missing_key_times_out():
    with pytest.raises(StoreTimeoutError, match="was not published"):
        store().get("missing", timeout=0.02)


def test_the_default_timeout_is_five_minutes():
    assert store().timeout == datetime.timedelta(minutes=5)


# --- store counters --------------------------------------------------------


def test_add_creates_then_increments_a_counter():
    instance = store()

    assert instance.add("counter", 3) == 3
    assert instance.add("counter", 2) == 5
    assert instance.add("counter", -1) == 4


def test_add_can_start_from_a_negative_value():
    assert store().add("counter", -5) == -5


def test_waiting_returns_as_soon_as_every_key_exists():
    instance = store()
    instance.set("a", "1")
    instance.set("b", "2")

    instance.wait(["a", "b"], datetime.timedelta(seconds=0.5))


def test_check_reports_presence_of_every_key():
    instance = store()
    instance.set("a", "1")

    assert instance.check(["a"]) is True
    assert instance.check(["a", "b"]) is False


def test_try_wait_get_returns_none_for_a_missing_key():
    instance = store()
    instance.set("a", "1")
    encoded_key = instance.prefix + instance._encode("a")

    assert instance._try_wait_get([encoded_key])[encoded_key] == "MQ=="
    assert instance._try_wait_get([encoded_key, "missing"]) is None


# --- backend ---------------------------------------------------------------


def backend(run_id="run", **kwargs):
    return EtcdRendezvousBackend(client(), run_id, **kwargs)


def test_the_backend_name_and_key_are_exposed():
    instance = backend(key_prefix="/prefix", ttl=30)

    assert instance.name == "etcd-v2"
    assert instance._key == "/prefix/run"
    assert instance._ttl == 30


def test_the_default_ttl_is_used_for_missing_or_zero_values():
    assert backend()._ttl == 7200
    assert backend(ttl=0)._ttl == 7200


def test_an_empty_run_id_is_rejected():
    with pytest.raises(ValueError, match="run_id must be non-empty"):
        backend(run_id="")


def test_state_starts_absent_then_round_trips():
    instance = backend()

    assert instance.get_state() is None

    value, token = instance.set_state(b"state")
    assert value == b"state"
    assert instance.get_state() == (b"state", token)


def test_a_stale_token_returns_the_current_state():
    instance = backend()
    _, token = instance.set_state(b"first")

    value, returned = instance.set_state(b"second", token=token + 100)

    assert value == b"first"
    assert returned == token


def test_a_matching_token_replaces_the_state():
    instance = backend()
    _, token = instance.set_state(b"first")

    value, returned = instance.set_state(b"second", token=token)

    assert value == b"second"
    assert returned != token


def test_invalid_state_bytes_are_rejected():
    instance = backend(run_id="bad")
    client().write("bad", "abc")

    with pytest.raises(RendezvousStateError, match="invalid rendezvous state"):
        instance.get_state()


def test_a_read_failure_is_wrapped():
    class _Broken:
        def read(self, key):
            raise OSError("connection refused")

    instance = EtcdRendezvousBackend(_Broken(), "run")

    with pytest.raises(RendezvousConnectionError, match="state read failed"):
        instance.get_state()


def test_a_write_failure_is_wrapped():
    class _Broken:
        def read(self, key):
            raise _etcd_stub.EtcdKeyNotFound(key)

        def write(self, *args, **kwargs):
            raise OSError("connection refused")

    instance = EtcdRendezvousBackend(_Broken(), "run")

    with pytest.raises(RendezvousConnectionError, match="state update failed"):
        instance.set_state(b"state")


# --- backend creation ------------------------------------------------------


def parameters(**config):
    return RendezvousParameters(
        "etcd", "host:2379", "run", min_nodes=1, max_nodes=2, config=config
    )


def test_creation_uses_the_default_prefixes():
    rendezvous, kv_store = create_backend(parameters())

    assert rendezvous._key == "/tp/elastic/rendezvous/run"
    assert kv_store.prefix == "/tp/elastic/store/"


def test_creation_honors_explicit_options():
    rendezvous, kv_store = create_backend(
        parameters(
            etcd_prefix="/custom/rdzv",
            store_prefix="/custom/store",
            ttl="5",
            read_timeout="30",
        )
    )

    assert rendezvous._key == "/custom/rdzv/run"
    assert kv_store.prefix == "/custom/store/"
    assert rendezvous._ttl == 5


@pytest.mark.parametrize("timeout", ["0", "-1"])
def test_a_non_positive_read_timeout_is_rejected(timeout):
    with pytest.raises(ValueError, match="read_timeout must be positive"):
        create_backend(parameters(read_timeout=timeout))


# --- server helpers --------------------------------------------------------


def test_a_free_port_can_be_allocated():
    sock = find_free_port()
    try:
        assert sock.getsockname()[1] > 0
    finally:
        sock.close()


def test_stopping_without_a_process_is_a_no_op():
    stop_etcd(None)


def test_stopping_a_process_and_removing_its_directory(tmp_path):
    class _Process:
        def __init__(self):
            self.terminated = False
            self.killed = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.killed = True

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    process = _Process()

    stop_etcd(process, str(data_dir))

    assert process.terminated is True
    assert process.killed is False
    assert not data_dir.exists()


def test_a_hung_process_is_killed(tmp_path):
    class _Process:
        def __init__(self):
            self.killed = False

        def poll(self):
            return None

        def terminate(self):
            return None

        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("server", timeout)
            return 0

        def kill(self):
            self.killed = True

    process = _Process()

    stop_etcd(process)

    assert process.killed is True


def test_a_server_starts_without_a_binary(tmp_path):
    server = EtcdServer(str(tmp_path))
    # No external server binary is launched for this check; the in-memory
    # client is still reachable through the allocated port.
    server._etcd_binary_path = "definitely-not-an-available-binary"

    assert server.get_host() == "localhost"
    assert server.get_port() == -1
    assert server.get_endpoint() == "localhost:-1"
    with pytest.raises(RuntimeError, match="not running"):
        server._get_etcd_server_process()

    server.start()
    try:
        assert server.get_port() > 0
        assert server.get_client().version == "tp-etcd-1"
    finally:
        server.stop()

    with pytest.raises(RuntimeError, match="call start before get_client"):
        server.get_client()


def test_stopping_an_unstarted_server_is_a_no_op():
    EtcdServer().stop()
