"""Key/value stores used for rendezvous and cross-process synchronization.

Every store shares the same surface: byte-string values, string keys,
monotonic counters, compare-and-swap and blocking waits.  The checks run the
same scenarios against the file, memory and TCP implementations.
"""

import time

import pytest

from tensorplay.distributed import (
    FileStore,
    HashStore,
    PrefixStore,
    StoreTimeoutError,
    TCPStore,
)


@pytest.fixture
def file_store(tmp_path):
    return FileStore(str(tmp_path / "store"))


@pytest.fixture
def tcp_pair():
    server = TCPStore("127.0.0.1", 0, is_master=True)
    client = TCPStore("127.0.0.1", server.port, is_master=False)
    try:
        yield server, client
    finally:
        server.stop()


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_set_and_get_return_bytes(factory, file_store, tmp_path):
    store = file_store if factory == "file" else HashStore()

    store.set("key", "value")

    assert store.get("key") == b"value"


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_set_overwrites_previous_value(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    store.set("key", "first")
    store.set("key", "second")

    assert store.get("key") == b"second"


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_values_are_stored_verbatim(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    store.set("raw", b"\x00\x01\xfe")

    assert store.get("raw") == b"\x00\x01\xfe"


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_add_counts_from_zero(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    assert store.add("counter", 1) == 1
    assert store.add("counter", 4) == 5


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_add_accepts_negative_amounts_and_returns_the_total(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    store.add("counter", 10)

    assert store.add("counter", -3) == 7


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_add_rejects_a_non_integer_amount(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    with pytest.raises(ValueError):
        store.add("counter", "not-an-int")


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_bytes_and_string_keys_name_the_same_entry(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    store.set("key", "1")
    store.add(b"key", 4)

    assert store.get(b"key") == b"5"


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_has_reports_presence(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    assert store.has("absent") is False
    store.set("present", "x")
    assert store.has("present") is True


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_delete_key_removes_the_entry(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    store.set("key", "x")
    store.delete_key("key")

    assert store.has("key") is False


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_delete_missing_key_is_a_no_op(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    store.delete_key("never-set")


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_get_of_a_missing_key_times_out(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    with pytest.raises(StoreTimeoutError):
        store.get("missing", timeout=0.05)


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_wait_returns_true_for_present_keys(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    store.set("a", "1")
    store.set("b", "2")

    assert store.wait(["a"], timeout=1) is True
    assert store.wait(["a", "b"], timeout=1) is True


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_wait_returns_false_when_the_deadline_expires(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    assert store.wait(["missing"], timeout=0.05) is False


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_wait_with_no_keys_is_immediately_satisfied(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    assert store.wait([], timeout=0.05) is True


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_compare_and_swap_returns_the_previous_value_on_success(factory, file_store):
    store = file_store if factory == "file" else HashStore()
    store.set("slot", "old")

    swapped, previous = store.compare_and_swap("slot", b"old", b"new")

    assert swapped is True
    assert previous == b"old"
    assert store.get("slot") == b"new"


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_compare_and_swap_leaves_the_value_alone_on_mismatch(factory, file_store):
    store = file_store if factory == "file" else HashStore()
    store.set("slot", "current")

    swapped, current = store.compare_and_swap("slot", b"stale", b"new")

    assert swapped is False
    assert current == b"current"
    assert store.get("slot") == b"current"


@pytest.mark.parametrize("factory", ["file", "hash"])
def test_compare_set_returns_the_stored_value(factory, file_store):
    store = file_store if factory == "file" else HashStore()

    # An absent key compares equal to the empty string and is created.
    assert store.compare_set("slot", "", "first") == b"first"
    # A second writer with the old expectation loses and sees the winner.
    assert store.compare_set("slot", "", "second") == b"first"
    # The winner can advance the value.
    assert store.compare_set("slot", "first", "third") == b"third"
    assert store.get("slot") == b"third"


def test_file_store_state_survives_a_reopen(tmp_path):
    path = str(tmp_path / "store")
    first = FileStore(path)
    first.set("key", "value")
    first.add("counter", 7)

    second = FileStore(path)

    assert second.get("key") == b"value"
    assert second.add("counter", 1) == 8


def test_hash_stores_do_not_share_state():
    first = HashStore()
    second = HashStore()

    first.set("key", "first-only")

    assert first.has("key") is True
    assert second.has("key") is False


def test_prefix_store_namespaces_keys(file_store):
    root = file_store
    scoped = PrefixStore("run", root)

    root.set("key", "root")
    scoped.set("key", "scoped")

    assert scoped.get("key") == b"scoped"
    assert root.get("key") == b"root"


def test_prefix_store_keeps_prefixes_independent(file_store):
    first = PrefixStore("first", file_store)
    second = PrefixStore("second", file_store)

    first.set("key", "a")
    second.set("key", "b")

    assert first.get("key") == b"a"
    assert second.get("key") == b"b"


def test_nested_prefixes_compose(file_store):
    outer = PrefixStore("outer", file_store)
    inner = PrefixStore("inner", outer)

    inner.set("key", "deep")

    # Each layer prepends one path segment.
    assert inner.get("key") == b"deep"
    assert outer.get("inner/key") == b"deep"
    assert file_store.has("outer/inner/key") is True
    assert file_store.has("key") is False


def test_prefix_store_delete_only_affects_its_namespace(file_store):
    scoped = PrefixStore("ns", file_store)
    file_store.set("key", "root")
    scoped.set("key", "scoped")

    scoped.delete_key("key")

    assert scoped.has("key") is False
    assert file_store.get("key") == b"root"


def test_prefix_store_waits_on_the_namespaced_key(file_store):
    scoped = PrefixStore("ns", file_store)

    assert scoped.wait(["key"], timeout=0.05) is False
    scoped.set("key", "1")
    assert scoped.wait(["key"], timeout=1) is True


def test_tcp_store_reports_its_endpoint(tcp_pair):
    server, client = tcp_pair

    assert server.port > 0
    assert server.host == "127.0.0.1"
    assert server.master_addr_port == ("127.0.0.1", server.port)
    assert server.timeout == 300.0


def test_tcp_store_supports_the_shared_surface(tcp_pair):
    server, client = tcp_pair

    server.set("key", "value")
    assert client.get("key") == b"value"
    assert client.add("key", 2) == 2
    assert server.get("key") == b"2"
    assert client.has("key") is True
    assert client.compare_and_swap("key", b"2", b"3") == (True, b"2")
    assert server.get("key") == b"3"
    client.delete_key("key")
    assert server.has("key") is False


def test_tcp_store_wait_and_timeout(tcp_pair):
    server, client = tcp_pair

    assert client.wait(["key"], timeout=0.05) is False
    with pytest.raises(StoreTimeoutError):
        client.get("key", timeout=0.05)

    server.set("key", "ready")

    assert client.wait(["key"], timeout=1) is True
    assert client.get("key") == b"ready"


def test_tcp_get_blocks_until_another_client_writes(tcp_pair):
    import threading

    server, client = tcp_pair
    received = []

    def read_later():
        received.append(client.get("late", timeout=5))

    reader = threading.Thread(target=read_later)
    reader.start()
    time.sleep(0.1)
    server.set("late", "here")
    reader.join(timeout=5)

    assert not reader.is_alive()
    assert received == [b"here"]


def test_tcp_server_can_be_stopped_more_than_once(tcp_pair):
    server, _ = tcp_pair

    server.stop()
    server.stop()
