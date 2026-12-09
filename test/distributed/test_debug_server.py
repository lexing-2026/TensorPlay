"""Interactive debug handlers, registry, socket server and store client."""

import json
import socket
import threading

import pytest

from tensorplay.distributed import debug
from tensorplay.distributed.debug import _handlers, _store, handlers, index, stacks, store


# --- handler registry ------------------------------------------------------

class _Handler(handlers.DebugHandler):
    def __init__(self, name="fake"):
        super().__init__(name=name)

    def handle_request(self, request):
        return {"seen": request}


handlers.register_handler(_Handler("_echo"))


def test_the_base_handler_is_abstract():
    with pytest.raises(TypeError):
        handlers.DebugHandler("x")


def test_a_handler_is_registered_under_its_name():
    handler = _Handler("custom")
    handlers.register_handler(handler)

    assert handlers.get_handler("custom") is handler
    assert "custom" in handlers.list_handlers()


def test_a_handler_listing_is_sorted():
    handlers.register_handler(_Handler("z-last"))
    handlers.register_handler(_Handler("a-first"))

    names = handlers.list_handlers()

    assert names == sorted(names)
    assert names.index("a-first") < names.index("z-last")


def test_an_unknown_handler_has_no_registration():
    assert handlers.get_handler("not-registered") is None


# --- built-in handlers -----------------------------------------------------

def test_the_index_handler_lists_every_handler():
    result = index.IndexHandler().handle_request({})

    assert result["handlers"] == handlers.list_handlers()


def test_the_stack_handler_reports_the_calling_thread():
    result = stacks.StacksHandler().handle_request(
        {"thread_id": threading.get_ident()}
    )

    stacks_by_id = result["stacks"]
    assert str(threading.get_ident()) in stacks_by_id
    entry = stacks_by_id[str(threading.get_ident())]
    assert entry["name"]
    assert isinstance(entry["stack"], list)
    assert len(entry["stack"]) <= 40


def test_the_stack_handler_can_select_an_absent_thread():
    assert stacks.StacksHandler().handle_request({"thread_id": -1}) == {"stacks": {}}


def test_the_store_handler_needs_an_endpoint():
    result = store.StoreDumpHandler().handle_request({"host": "localhost"})

    assert "requires 'host' and 'port'" in result["error"]


def test_the_store_handler_rejects_prefix_scans(monkeypatch):
    class _Store:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(store, "TCPStore", _Store)
    result = store.StoreDumpHandler().handle_request(
        {"host": "localhost", "port": 1, "prefix": "job"}
    )

    assert "prefix scanning is not supported" in result["error"]


def test_the_store_handler_reads_requested_keys(monkeypatch):
    class _Store:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, key, timeout=None):
            return b"value-for-" + key.encode()

    monkeypatch.setattr(store, "TCPStore", _Store)
    result = store.StoreDumpHandler().handle_request(
        {"host": "localhost", "port": 1, "keys": ["a"]}
    )

    assert result == {"values": {"a": "value-for-a"}}


def test_the_store_handler_marks_unreadable_keys(monkeypatch):
    class _Store:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, key, timeout=None):
            raise RuntimeError("gone")

    monkeypatch.setattr(store, "TCPStore", _Store)
    result = store.StoreDumpHandler().handle_request(
        {"host": "localhost", "port": 1, "keys": ["a"]}
    )

    assert "unreadable" in result["values"]["a"]


# --- low-level request helpers --------------------------------------------

def test_a_request_reads_the_first_query_value():
    request = _handlers._Request({"a": ["1", "2"]})

    assert request.get_param("a") == "1"
    assert request.get_param("b") is None
    assert request.get_param("b", "fallback") == "fallback"


def test_a_response_starts_as_empty_json():
    response = _handlers._Response()

    assert response.status_code == 200
    assert response.content == b""
    assert response.content_type == "application/json"

    response.set_content(b"payload", "text/plain")
    response.set_status(418)

    assert response.content == b"payload"
    assert response.content_type == "text/plain"
    assert response.status_code == 418


def test_an_unknown_route_is_a_404():
    response = _handlers.handle_request("definitely-unknown")

    assert response.status_code == 404
    assert "unknown handler" in json.loads(response.content)["error"]


def test_a_handler_exception_becomes_a_500():
    def _boom(request, response):
        raise RuntimeError("boom")

    _handlers.register_handler("_boom", _boom)
    response = _handlers.handle_request("_boom")

    assert response.status_code == 500
    assert "boom" in json.loads(response.content)["error"]


def test_a_registered_route_receives_the_query():
    _handlers.register_handler(
        "_echo",
        lambda request, response: response.set_content(
            json.dumps({"seen": request.query}).encode()
        ),
    )
    response = _handlers.handle_request("_echo")

    assert response.status_code == 200
    assert json.loads(response.content) == {"seen": {}}


def test_the_profile_route_emits_a_trace_event():
    response = _handlers.handle_request("debug_profile", {"duration": ["0"]})

    payload = json.loads(response.content)
    assert response.status_code == 200
    assert payload["displayTimeUnit"] == "ms"
    assert payload["traceEvents"][0]["name"] == "debug_profile"
    assert payload["traceEvents"][0]["dur"] >= 0


def test_a_negative_profile_duration_is_rejected():
    response = _handlers.handle_request("debug_profile", {"duration": ["-1"]})

    assert response.status_code == 500
    assert "non-negative" in json.loads(response.content)["error"]




# --- prefixed store --------------------------------------------------------

class _FakeStore:
    def __init__(self):
        self.values = {}
        self.calls = []

    def set(self, key, value):
        self.calls.append(("set", key))
        self.values[key] = value

    def get(self, key, timeout=None):
        self.calls.append(("get", key, timeout))
        return self.values.get(key, b"stored")

    def add(self, key, amount):
        self.calls.append(("add", key))
        return 1

    def compare_set(self, key, expected, value):
        self.calls.append(("compare_set", key))
        return value

    def compare_and_swap(self, key, expected, value):
        self.calls.append(("compare_and_swap", key))
        return True, value

    def has(self, key):
        self.calls.append(("has", key))
        return key in self.values

    def delete_key(self, key):
        self.calls.append(("delete_key", key))

    def wait(self, keys, timeout=None):
        self.calls.append(("wait", list(keys), timeout))
        return True


def test_a_prefix_is_normalized_and_applied():
    inner = _FakeStore()
    prefixed = _store._PrefixStore("job//", inner)

    prefixed.set("key", b"value")
    prefixed.get(b"bytes-key", timeout=2.0)
    prefixed.has("key")
    prefixed.add("counter", 3)
    prefixed.wait(["a", "b"], timeout=1.0)

    assert prefixed.prefix == "job/"
    assert inner.calls == [
        ("set", "job/key"),
        ("get", "job/bytes-key", 2.0),
        ("has", "job/key"),
        ("add", "job/counter"),
        ("wait", ["job/a", "job/b"], 1.0),
    ]


def test_an_empty_prefix_adds_nothing():
    inner = _FakeStore()
    prefixed = _store._PrefixStore("", inner)

    prefixed.delete_key("key")

    assert prefixed.prefix == ""
    assert inner.calls == [("delete_key", "key")]


def test_rank_and_world_size_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "8")

    assert _store.get_rank() == 3
    assert _store.get_world_size() == 8


def test_a_file_store_client_round_trips(tmp_path, monkeypatch):
    monkeypatch.delenv("MASTER_ADDR", raising=False)
    monkeypatch.delenv("MASTER_PORT", raising=False)
    monkeypatch.setenv("TP_DEBUG_STORE", str(tmp_path / "debug.store"))

    client = _store.tcpstore_client(prefix="job")

    client.set("key", b"value")

    assert client.get("key") == b"value"
    assert client.has("key") is True


# --- socket server ---------------------------------------------------------

def send_lines(port, lines):
    with socket.create_connection(("127.0.0.1", port), timeout=10) as connection:
        stream = connection.makefile("rwb")
        try:
            for line in lines:
                stream.write(line + b"\n")
                stream.flush()
                yield json.loads(stream.readline())
        finally:
            stream.close()


def test_the_server_answers_handler_requests():
    port = debug.start_debug_server(host="127.0.0.1")

    try:
        assert isinstance(port, int)
        assert debug.start_debug_server() == port
        responses = list(
            send_lines(
                port,
                [
                    json.dumps({"handler": "index"}).encode(),
                    json.dumps({"handler": "missing"}).encode(),
                    b"not json",
                ],
            )
        )
    finally:
        debug.stop_debug_server()

    assert "index" in responses[0]["handlers"]
    assert "unknown handler" in responses[1]["error"]
    assert "handlers" in responses[1]
    assert "error" in responses[2]


def test_stopping_an_inactive_server_is_a_no_op():
    debug.stop_debug_server()
    debug.stop_debug_server()


def test_default_handlers_are_fresh_instances():
    first = debug.default_handlers()
    second = debug.default_handlers()

    assert [handler.name for handler in first] == [
        "index",
        "stacks",
        "store",
    ]
    assert all(a is not b for a, b in zip(first, second))
