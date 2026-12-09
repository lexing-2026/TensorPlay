"""The debug frontend, HTTP handlers and periodic dump loop."""

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tensorplay.distributed.debug import _debug_handlers
from tensorplay.distributed.debug import _frontend as frontend


# --- response objects ------------------------------------------------------

def test_a_successful_response_is_accepted():
    frontend.Response(200, "ok").raise_for_status()


def test_an_error_response_raises_with_its_body():
    with pytest.raises(RuntimeError, match="HTTP 503: down"):
        frontend.Response(503, "down").raise_for_status()


def test_json_bodies_are_decoded():
    assert frontend.Response(200, '{"a": 1}').json() == {"a": 1}

    with pytest.raises(ValueError):
        frontend.Response(200, "not json").json()


def test_links_and_routes_are_value_objects():
    link = frontend.NavLink(path="/a", label="A")
    route = frontend.Route(path="/a", handler=len)

    assert (link.path, link.label) == ("/a", "A")
    assert route.path == "/a"
    assert route.handler is len


# --- handler contract ------------------------------------------------------

def test_the_handler_base_is_abstract():
    with pytest.raises(TypeError):
        frontend.DebugHandler()


def test_handler_defaults_are_empty():
    class Handler(frontend.DebugHandler):
        def routes(self):
            return []

        def nav_links(self):
            return []

    handler = Handler()

    assert handler.templates() == {}
    assert handler.dump() is None
    assert handler.dump_filename() == "handler"
    assert handler.fetch_timeout == frontend._DEFAULT_FETCH_TIMEOUT


# --- local http helpers ----------------------------------------------------

class Echo(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        if self.path == "/slow":
            time.sleep(0.5)
        if self.path == "/error":
            body = b"boom"
            self.send_response(500, "server error")
        else:
            body = self.path.encode()
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def log_message(self, *args):
        pass


@pytest.fixture
def echo_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Echo)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_posting_returns_the_status_and_body(echo_server):
    response = frontend._post(f"{echo_server}/ok", timeout=5)

    assert response.status_code == 200
    assert response.text == "/ok"


def test_a_non_success_status_is_reported_as_an_error(echo_server):
    # An error status raises from the standard library, so the body is only
    # available in the message and the code is normalized to 503.
    response = frontend._post(f"{echo_server}/error", timeout=5)

    assert response.status_code == 503
    assert "HTTP Error 500" in response.text


def test_posting_to_a_closed_port_is_a_connection_error():
    response = frontend._post("http://127.0.0.1:1/none", timeout=1)

    assert response.status_code == 503
    assert "ConnectionError" in response.text


def test_a_timeout_is_reported(monkeypatch):
    def timing_out(*args, **kwargs):
        raise TimeoutError("too slow")

    monkeypatch.setattr(frontend, "urlopen", timing_out)

    response = frontend._post("http://example/", timeout=1)

    assert response.status_code == 408
    assert "Timeout" in response.text


def test_an_unexpected_error_is_reported(monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(frontend, "urlopen", explode)

    response = frontend._post("http://example/", timeout=1)

    assert response.status_code == 502
    assert "RuntimeError: unexpected" in response.text


def test_thread_pool_fetching_posts_every_url(echo_server):
    responses = frontend.fetch_thread_pool(
        [f"{echo_server}/a", f"{echo_server}/b"], timeout=5
    )

    assert [response.text for response in responses] == ["/a", "/b"]


def test_aiohttp_fetching_posts_every_url(echo_server):
    pytest.importorskip("aiohttp")

    responses = frontend.fetch_aiohttp(
        [f"{echo_server}/a", f"{echo_server}/error"], timeout=5
    )

    assert [(response.status_code, response.text) for response in responses] == [
        (200, "/a"),
        (500, "boom"),
    ]


def test_aiohttp_timeouts_are_reported(echo_server):
    pytest.importorskip("aiohttp")

    responses = frontend.fetch_aiohttp([f"{echo_server}/slow"], timeout=0.05)

    assert responses[0].status_code == 408


def test_aiohttp_connection_errors_are_reported():
    pytest.importorskip("aiohttp")

    responses = frontend.fetch_aiohttp(["http://127.0.0.1:1/none"], timeout=1)

    assert responses[0].status_code == 503


# --- store and fan-out -----------------------------------------------------

class Store:
    def __init__(self, values):
        self.values = values
        self.asked = []

    def get(self, key, timeout=None):
        self.asked.append((key, timeout))
        return self.values[key]


def test_store_values_are_normalized_to_bytes():
    store = Store({"a": b"bytes", "b": "text"})

    assert frontend._store_values(store, ["a", "b"]) == [b"bytes", b"text"]
    assert store.asked == [("a", 5.0), ("b", 5.0)]


def test_fetching_fans_out_to_every_rank(monkeypatch):
    store = Store({"rank0": b"http://one", "rank1": b"http://two"})
    monkeypatch.setattr(frontend, "tcpstore_client", lambda: store)
    monkeypatch.setattr(frontend, "get_world_size", lambda: 2)
    captured = []

    def fetch(urls, timeout):
        captured.append((urls, timeout))
        return [frontend.Response(200, url) for url in urls]

    monkeypatch.setattr(frontend, "fetch_aiohttp", fetch)

    urls, responses = frontend.fetch_all("dump", "a=1", timeout=7)

    assert urls == ["http://one/handler/dump?a=1", "http://two/handler/dump?a=1"]
    assert captured == [(urls, 7)]
    assert [response.text for response in responses] == urls


def test_fetching_omits_the_query_suffix_when_empty(monkeypatch):
    monkeypatch.setattr(frontend, "tcpstore_client", lambda: Store({"rank0": b"http://one"}))
    monkeypatch.setattr(frontend, "get_world_size", lambda: 1)
    monkeypatch.setattr(
        frontend, "fetch_aiohttp", lambda urls, timeout: [frontend.Response(200, "") for _ in urls]
    )

    urls, _ = frontend.fetch_all("dump")

    assert urls == ["http://one/handler/dump"]


def test_fetching_falls_back_without_aiohttp(monkeypatch):
    monkeypatch.setattr(frontend, "tcpstore_client", lambda: Store({"rank0": b"http://one"}))
    monkeypatch.setattr(frontend, "get_world_size", lambda: 1)
    monkeypatch.setattr(
        frontend, "fetch_aiohttp", lambda urls, timeout: (_ for _ in ()).throw(ImportError())
    )
    monkeypatch.setattr(
        frontend, "fetch_thread_pool", lambda urls, timeout: [frontend.Response(200, "thread")]
    )

    _, responses = frontend.fetch_all("dump")

    assert responses[0].text == "thread"


def test_a_missing_store_reports_unavailable_workers(monkeypatch):
    monkeypatch.setattr(
        frontend, "tcpstore_client", lambda: (_ for _ in ()).throw(RuntimeError("no store"))
    )

    urls, responses = frontend.fetch_all("dump")

    assert urls == []
    assert responses[0].status_code == 503
    assert "debug workers unavailable: no store" in responses[0].text


# --- formatting ------------------------------------------------------------

def test_json_is_pretty_printed():
    assert frontend.format_json('{"b": 1, "a": 2}') == '{\n  "a": 2,\n  "b": 1\n}'


def test_non_json_text_is_returned_unchanged():
    assert frontend.format_json("plain") == "plain"


def test_a_complete_fetch_has_no_summary():
    responses = [frontend.Response(200, ""), frontend.Response(200, "")]

    assert frontend.format_fetch_summary(["a", "b"], responses) is None


def test_a_partial_fetch_lists_the_failed_ranks():
    responses = [frontend.Response(200, ""), frontend.Response(503, "down")]

    summary = frontend.format_fetch_summary(["a", "b"], responses)

    assert "PARTIAL DATA: 1/2" in summary
    assert "Rank 1: down" in summary


# --- frontend server -------------------------------------------------------

class FakeHandler(frontend.DebugHandler):
    def __init__(self, routes=None, links=None):
        self._routes = routes or []
        self._links = links or []

    def routes(self):
        return self._routes

    def nav_links(self):
        return self._links


def get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status, response.read()


@pytest.fixture
def server_factory():
    servers = []

    def make(handlers):
        instance = frontend.FrontendServer(0, handlers)
        servers.append(instance)
        return instance

    yield make

    for instance in servers:
        instance.shutdown()


def test_the_server_serves_a_registered_route(server_factory):
    instance = server_factory(
        [FakeHandler([frontend.Route(path="/hello", handler=lambda request: "hi")])]
    )

    status, body = get(f"http://127.0.0.1:{instance.port}/hello")

    assert (status, body) == (200, b"hi")


def test_a_bytes_body_is_served_unchanged(server_factory):
    instance = server_factory(
        [FakeHandler([frontend.Route(path="/raw", handler=lambda request: b"\x00\x01")])]
    )

    status, body = get(f"http://127.0.0.1:{instance.port}/raw")

    assert (status, body) == (200, b"\x00\x01")


def test_an_unknown_route_is_a_not_found(server_factory):
    instance = server_factory([FakeHandler()])

    with pytest.raises(urllib.error.HTTPError) as info:
        get(f"http://127.0.0.1:{instance.port}/missing")

    assert info.value.code == 404


def test_a_failing_route_is_a_server_error(server_factory):
    def explode(request):
        raise RuntimeError("route failed")

    instance = server_factory(
        [FakeHandler([frontend.Route(path="/boom", handler=explode)])]
    )

    with pytest.raises(urllib.error.HTTPError) as info:
        get(f"http://127.0.0.1:{instance.port}/boom")

    assert info.value.code == 500


def test_navigation_links_are_renderable(server_factory):
    instance = server_factory(
        [FakeHandler([], [frontend.NavLink(path="/page", label="<page>")])]
    )

    rendered = instance.render_template("title")

    assert b"href='/page'" in rendered
    assert b"&lt;page&gt;" in rendered


def test_default_handlers_are_used_when_none_are_given(server_factory, monkeypatch):
    handler = FakeHandler([frontend.Route(path="/default", handler=lambda request: "x")])
    monkeypatch.setattr(_debug_handlers, "default_handlers", lambda: [handler])

    instance = server_factory(None)

    status, body = get(f"http://127.0.0.1:{instance.port}/default")

    assert (status, body) == (200, b"x")


def test_templates_render_titles_and_content(server_factory):
    instance = server_factory([FakeHandler()])

    rendered = instance.render_template("page", title="<title>", content="<b>x</b>")

    assert b"&lt;title&gt;" in rendered
    assert b"<b>x</b>" in rendered


def test_templates_render_values_without_content(server_factory):
    instance = server_factory([FakeHandler()])

    rendered = instance.render_template("page", answer="<42>")

    assert b"<h2>answer</h2>" in rendered
    assert b"&lt;42&gt;" in rendered


# --- request parsing -------------------------------------------------------

def handler_with_path(path):
    request = object.__new__(frontend.HTTPRequestHandler)
    request.path = path
    return request


def test_the_path_is_extracted():
    assert handler_with_path("/a/b?x=1").get_path() == "/a/b"


def test_the_raw_query_is_extracted():
    assert handler_with_path("/a?x=1&y=2").get_raw_query() == "x=1&y=2"


def test_the_parsed_query_groups_values():
    request = handler_with_path("/a?x=1&x=2&y=3")

    assert request.get_query() == {"x": ["1", "2"], "y": ["3"]}


def test_a_query_argument_is_typed():
    request = handler_with_path("/a?n=4")

    assert request.get_query_arg("n", type=int) == 4
    assert request.get_query_arg("missing", default="fallback") == "fallback"


# --- periodic dumper -------------------------------------------------------

class Dumpable:
    def __init__(self, name="dumper", content="data"):
        self._name = name
        self._content = content
        self.calls = 0

    def dump(self):
        self.calls += 1
        if isinstance(self._content, Exception):
            raise self._content
        return self._content

    def dump_filename(self):
        return self._name


def wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_the_dumper_writes_named_files(tmp_path):
    handler = Dumpable()
    dumper = frontend.PeriodicDumper([handler], str(tmp_path), 0.01)

    dumper.start()
    try:
        assert wait_for(lambda: list(tmp_path.glob("dumper_*.txt")))
    finally:
        dumper.stop()

    content = list(tmp_path.glob("dumper_*.txt"))[0].read_text()
    assert content == "data"
    assert handler.calls > 0


def test_handlers_without_content_are_skipped(tmp_path):
    handler = Dumpable(content=None)
    dumper = frontend.PeriodicDumper([handler], str(tmp_path), 0.01)

    dumper.start()
    try:
        assert wait_for(lambda: handler.calls >= 2)
    finally:
        dumper.stop()

    assert list(tmp_path.iterdir()) == []


def test_a_failing_dump_does_not_stop_the_loop(tmp_path):
    handler = Dumpable(content=RuntimeError("dump failed"))
    dumper = frontend.PeriodicDumper([handler], str(tmp_path), 0.01)

    dumper.start()
    try:
        assert wait_for(lambda: handler.calls >= 2)
    finally:
        dumper.stop()

    assert list(tmp_path.iterdir()) == []


def test_the_output_directory_is_created(tmp_path):
    target = tmp_path / "nested" / "dumps"
    dumper = frontend.PeriodicDumper([Dumpable()], str(target), 0.01)

    dumper.start()
    try:
        assert target.exists()
    finally:
        dumper.stop()


def test_starting_twice_keeps_one_thread(tmp_path):
    dumper = frontend.PeriodicDumper([Dumpable()], str(tmp_path), 0.01)

    dumper.start()
    thread = dumper._thread
    dumper.start()
    try:
        assert dumper._thread is thread
    finally:
        dumper.stop()


def test_stopping_without_starting_is_harmless(tmp_path):
    dumper = frontend.PeriodicDumper([Dumpable()], str(tmp_path), 0.01)

    dumper.stop()

    assert dumper._thread is None


def test_the_interval_is_clamped(tmp_path):
    dumper = frontend.PeriodicDumper([], str(tmp_path), 0)

    assert dumper._interval_seconds == 0.01


# --- entry point -----------------------------------------------------------

def test_main_serves_and_dumps(monkeypatch, tmp_path):
    events = []

    class Server:
        def __init__(self, port, handlers):
            events.append(("server", port, handlers))

        def join(self):
            events.append(("join",))

    class Dumper:
        def __init__(self, handlers, directory, interval):
            events.append(("dumper", [handler.dump_filename() for handler in handlers], directory, interval))

        def start(self):
            events.append(("start",))

        def stop(self):
            events.append(("stop",))

    first = Dumpable("first")
    second = Dumpable("second")
    first.fetch_timeout = second.fetch_timeout = 0
    monkeypatch.setattr(frontend, "FrontendServer", Server)
    monkeypatch.setattr(frontend, "PeriodicDumper", Dumper)

    frontend.main(
        8080, str(tmp_path), 5.0, [first, second], {"second"}, fetch_timeout=12.0
    )

    assert first.fetch_timeout == 12.0
    assert second.fetch_timeout == 12.0
    assert ("dumper", ["second"], str(tmp_path), 5.0) in events
    assert events[-1] == ("stop",)


def test_main_without_a_dump_directory_does_not_dump(monkeypatch):
    events = []

    class Server:
        def __init__(self, port, handlers):
            pass

        def join(self):
            events.append("join")

    monkeypatch.setattr(frontend, "FrontendServer", Server)
    monkeypatch.setattr(
        frontend, "PeriodicDumper", lambda *args: events.append("dumper")
    )

    frontend.main(8080, None, 5.0, [], set())

    assert events == ["join"]
