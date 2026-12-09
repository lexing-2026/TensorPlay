"""In-process key-value store behind the etcd rendezvous backend.

Every test uses its own host name so the shared database registry stays
isolated.  Watches use a short timeout so the waits finish quickly.
"""

import itertools
import time

import pytest

from tensorplay.distributed.elastic.rendezvous import _etcd_stub as stub

_HOSTS = itertools.count()


def client(name=None, port=2379):
    # A fresh host name isolates each test from the shared database registry.
    return stub.Client(host=name or f"unit-{next(_HOSTS)}", port=port, read_timeout=0.2)


# --- records and errors ----------------------------------------------------

def test_a_result_encodes_its_value_as_bytes():
    assert stub.EtcdResult("k", "text", 1, 1, 1).value_bytes == b"text"


def test_a_result_without_a_value_encodes_to_empty_bytes():
    assert stub.EtcdResult("k", None, 1, 1, 1).value_bytes == b""


def test_a_result_defaults_to_a_leaf_without_ttl():
    result = stub.EtcdResult("k", "v", 2, 2, 2)

    assert result.dir is False
    assert result.ttl is None
    assert result.children is None


def test_the_error_classes_are_distinct():
    assert issubclass(stub.EtcdStubError, ImportError)
    for error in (
        stub.EtcdAlreadyExist,
        stub.EtcdCompareFailed,
        stub.EtcdKeyNotFound,
        stub.EtcdWatchTimedOut,
        stub.EtcdEventIndexCleared,
        stub.EtcdException,
    ):
        assert issubclass(error, Exception)


# --- client identity -------------------------------------------------------

def test_a_client_exposes_its_endpoint_and_version():
    backend = stub.Client(host="example", port=1234)

    assert backend.host == "example"
    assert backend.port == 1234
    assert backend.machines == ["example:1234"]
    assert backend.version == "tp-etcd-1"
    assert backend.read_timeout == 60.0


def test_the_read_timeout_can_be_configured():
    assert client().read_timeout == 0.2


def test_clients_sharing_an_endpoint_share_a_database():
    first = client("shared")
    second = client("shared")

    first.write("/k", "v")

    assert second.get("/k").value == "v"


def test_different_ports_use_different_databases():
    first = client("split", 2379)
    second = client("split", 2380)

    first.write("/k", "v")

    with pytest.raises(stub.EtcdKeyNotFound):
        second.get("/k")


# --- basic reads and writes -----------------------------------------------

def test_a_written_value_can_be_read_back():
    backend = client()

    written = backend.write("/key", "value")

    assert written.value == "value"
    assert written.dir is False
    assert backend.get("/key").value == "value"
    assert backend.read("/key").value == "value"


def test_writing_again_preserves_the_creation_index():
    backend = client()

    first = backend.write("/key", "one")
    second = backend.write("/key", "two")

    assert second.createdIndex == first.createdIndex
    assert second.modifiedIndex > first.modifiedIndex


def test_reading_a_missing_key_is_rejected():
    with pytest.raises(stub.EtcdKeyNotFound):
        client().get("/absent")


def test_writing_through_set_stores_the_value():
    assert client().set("/key", "value").value == "value"


# --- conditional writes ---------------------------------------------------

def test_creating_an_existing_key_is_rejected():
    backend = client()
    backend.write("/key", "value")

    with pytest.raises(stub.EtcdAlreadyExist):
        backend.write("/key", "other", prevExist=False)


def test_creating_a_new_key_with_prev_exist_false_succeeds():
    assert client().write("/fresh", "value", prevExist=False).value == "value"


def test_updating_a_missing_key_is_rejected():
    with pytest.raises(stub.EtcdKeyNotFound):
        client().write("/absent", "value", prevExist=True)


def test_a_stale_previous_index_is_rejected():
    backend = client()
    backend.write("/key", "value")

    with pytest.raises(stub.EtcdCompareFailed):
        backend.write("/key", "other", prevIndex=12345)


def test_a_matching_previous_index_replaces_the_value():
    backend = client()
    first = backend.write("/key", "value")

    result = backend.write("/key", "other", prevIndex=first.modifiedIndex)

    assert result.value == "other"


def test_update_rewrites_the_value_it_was_read_from():
    backend = client()
    backend.write("/key", "value")
    read = backend.get("/key")

    assert backend.update(read).value == "value"


def test_test_and_set_swaps_a_matching_value():
    backend = client()
    backend.write("/key", "old")

    assert backend.test_and_set("/key", "new", "old").value == "new"
    assert backend.get("/key").value == "new"


def test_test_and_set_rejects_another_value():
    backend = client()
    backend.write("/key", "old")

    with pytest.raises(stub.EtcdCompareFailed):
        backend.test_and_set("/key", "new", "different")


# --- directories and prefixes ---------------------------------------------

def test_a_directory_write_carries_no_value():
    result = client().write("/dir", "ignored", dir=True)

    assert result.dir is True
    assert result.value is None


def test_children_are_reported_for_a_prefix():
    backend = client()
    backend.write("/prefix/a", "1")
    backend.write("/prefix/b", "2")

    result = backend.get("/prefix")

    assert result.dir is True
    assert sorted(child.key for child in result.children) == [
        "/prefix/a",
        "/prefix/b",
    ]


def test_nested_keys_are_not_listed_as_children():
    backend = client()
    backend.write("/prefix/a", "1")
    backend.write("/prefix/a/nested", "2")

    result = backend.get("/prefix")

    assert [child.key for child in result.children] == ["/prefix/a"]


# --- time to live ----------------------------------------------------------

def test_an_expired_key_is_removed_on_read():
    backend = client()
    backend.write("/key", "value", ttl=0.05)
    time.sleep(0.15)

    with pytest.raises(stub.EtcdKeyNotFound):
        backend.get("/key")


def test_refreshing_updates_the_ttl():
    backend = client()
    backend.write("/key", "value", ttl=5)

    assert backend.refresh("/key", ttl=0.05).ttl == 0.05


def test_refreshing_a_missing_key_is_rejected():
    with pytest.raises(stub.EtcdKeyNotFound):
        client().refresh("/absent")


# --- watching --------------------------------------------------------------

def test_a_watch_returns_a_key_written_after_the_index():
    backend = client()
    index = backend.write("/key", "value").modifiedIndex

    assert backend.watch("/key", index=index - 1).value == "value"


def test_a_watch_times_out_without_new_writes():
    backend = client()
    index = backend.write("/key", "value").modifiedIndex

    with pytest.raises(stub.EtcdWatchTimedOut):
        backend.watch("/key", index=index + 5, timeout=0.1)
