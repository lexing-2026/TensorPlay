"""Default rendezvous backend registration and factory wiring."""

from types import SimpleNamespace

from tensorplay.distributed.elastic.rendezvous import registry as module
from tensorplay.distributed.elastic.rendezvous.api import (
    RendezvousHandlerRegistry,
    RendezvousParameters,
)
from tensorplay.distributed.elastic.rendezvous.dynamic_rendezvous import (
    RendezvousSettings,
)


def _params(backend="core", **config):
    return RendezvousParameters(
        backend=backend,
        endpoint="host:1234",
        run_id="run",
        min_nodes=2,
        max_nodes=3,
        local_addr="local",
        node_rank=1,
        config=config,
    )


class _Registry:
    def __init__(self):
        self.entries = {}

    def register(self, name, creator):
        self.entries[name] = creator


def _capture_from_backend(monkeypatch):
    recorded = []

    def from_backend(run_id, *args, **kwargs):
        recorded.append((run_id, args, kwargs))
        return "handler"

    from tensorplay.distributed.elastic.rendezvous import dynamic_rendezvous

    monkeypatch.setattr(
        dynamic_rendezvous.DynamicRendezvousHandler, "from_backend", from_backend
    )
    return recorded


# --- delegation wrappers --------------------------------------------------


def test_static_requests_delegate(monkeypatch):
    seen = []
    monkeypatch.setattr(module, "_static_creator", lambda params: seen.append(params) or "static")

    assert module._create_static_handler("params") == "static"
    assert seen == ["params"]


def test_etcd_requests_delegate(monkeypatch):
    seen = []
    monkeypatch.setattr(module, "_etcd_creator", lambda params: seen.append(params) or "etcd")

    assert module._create_etcd_handler("params") == "etcd"
    assert seen == ["params"]


# --- store-backed handlers ------------------------------------------------


def test_etcd_v2_handlers_use_the_backend_factory(monkeypatch):
    recorded = _capture_from_backend(monkeypatch)
    backend = SimpleNamespace(name="etcd-v2")
    store = object()
    seen = []

    def create(params):
        seen.append(params)
        return backend, store

    from tensorplay.distributed.elastic.rendezvous import etcd_rendezvous_backend

    monkeypatch.setattr(etcd_rendezvous_backend, "create_backend", create)
    params = _params("etcd-v2", join_timeout=12)

    assert module._create_etcd_v2_handler(params) == "handler"

    assert seen == [params]
    run_id, args, kwargs = recorded[0]
    assert run_id == "run"
    assert args == ()
    assert kwargs["backend"] is backend
    assert kwargs["store"] is store
    assert (kwargs["min_nodes"], kwargs["max_nodes"]) == (2, 3)
    assert kwargs["local_addr"] == "local"
    assert kwargs["timeout"].join == params.timeout.join


def test_tp_handlers_use_the_backend_factory(monkeypatch):
    recorded = _capture_from_backend(monkeypatch)
    backend = SimpleNamespace(name="c10d")
    store = object()
    from tensorplay.distributed.elastic.rendezvous import tp_rendezvous_backend

    monkeypatch.setattr(
        tp_rendezvous_backend, "create_backend", lambda params: (backend, store)
    )
    params = _params("c10d", close_timeout=4)

    assert module._create_tp_handler(params) == "handler"

    _, _, kwargs = recorded[0]
    assert kwargs["backend"] is backend
    assert kwargs["store"] is store
    assert kwargs["timeout"].join == params.timeout.join


def test_p10d_handlers_build_settings_from_the_parameters(monkeypatch):
    backend = SimpleNamespace(name="p10d")
    store = object()
    recorded = []

    class _Handler:
        def __init__(self, **kwargs):
            recorded.append(kwargs)
            self.settings = kwargs["settings"]

    from tensorplay.distributed.elastic.rendezvous import (
        dynamic_rendezvous,
        p10d_rendezvous_backend,
    )

    monkeypatch.setattr(
        p10d_rendezvous_backend, "create_backend", lambda params: (backend, store)
    )
    monkeypatch.setattr(dynamic_rendezvous, "DynamicRendezvousHandler", _Handler)
    params = _params(
        "p10d",
        join_timeout=11,
        last_call_timeout=12,
        close_timeout=13,
        heartbeat_timeout=14,
    )

    handler = module._create_p10d_handler(params)

    options = recorded[0]
    assert isinstance(handler, _Handler)
    assert options["backend"] is backend
    assert options["store"] is store
    assert options["run_id"] == "run"
    assert options["local_addr"] == "local"
    assert options["node_rank"] == 1
    assert options["backend_name"] == "p10d"
    settings = options["settings"]
    assert isinstance(settings, RendezvousSettings)
    assert (settings.min_nodes, settings.max_nodes) == (2, 3)
    assert settings.join.total_seconds() == 11
    assert settings.last_call.total_seconds() == 12
    assert settings.close.total_seconds() == 13
    assert settings.heartbeat.total_seconds() == 14


# --- default registration -------------------------------------------------


def test_default_handlers_are_registered():
    registry = _Registry()

    module._register_default_handlers(registry)

    assert list(registry.entries) == [
        "static",
        "core",
        "c10d",
        "p10d",
        "etcd",
        "etcd-v2",
    ]
    assert registry.entries["static"] is module._create_static_handler
    assert registry.entries["core"] is module._create_core_handler
    assert registry.entries["c10d"] is module._create_tp_handler
    assert registry.entries["p10d"] is module._create_p10d_handler
    assert registry.entries["etcd"] is module._create_etcd_handler
    assert registry.entries["etcd-v2"] is module._create_etcd_v2_handler


def test_default_registration_works_with_a_real_registry():
    registry = RendezvousHandlerRegistry()

    module._register_default_handlers(registry)

    assert set(registry._handlers) == {
        "static",
        "core",
        "c10d",
        "p10d",
        "etcd",
        "etcd-v2",
    }


def test_repeated_default_registration_is_idempotent():
    registry = RendezvousHandlerRegistry()

    module._register_default_handlers(registry)
    module._register_default_handlers(registry)

    assert len(registry._handlers) == 6


# --- external handlers ----------------------------------------------------


def test_external_handlers_are_discovered(monkeypatch):
    creator = lambda params: params
    entry = SimpleNamespace(name="custom", load=lambda: creator)
    monkeypatch.setattr(module, "entry_points", lambda group: [entry])
    registry = _Registry()

    module._register_out_of_tree_handlers(registry)

    assert registry.entries == {"custom": creator}


def test_failing_external_handlers_are_skipped(monkeypatch):
    warned = []

    def fail():
        raise ImportError("missing dependency")

    entry = SimpleNamespace(name="broken", load=fail)
    monkeypatch.setattr(module, "entry_points", lambda group: [entry])
    monkeypatch.setattr(
        module.logger, "warning", lambda message, *args, **kwargs: warned.append(message)
    )
    registry = _Registry()

    module._register_out_of_tree_handlers(registry)

    assert registry.entries == {}
    assert warned == ["Exception while registering external handler %s"]


def test_older_entry_point_apis_are_supported(monkeypatch):
    creator = lambda params: params
    entry = SimpleNamespace(name="legacy", load=lambda: creator)

    def entry_points(**kwargs):
        if kwargs:
            raise TypeError("group keyword unsupported")
        return {"tp.elastic.handlers": [entry]}

    monkeypatch.setattr(module, "entry_points", entry_points)
    registry = _Registry()

    module._register_out_of_tree_handlers(registry)

    assert registry.entries == {"legacy": creator}


# --- public factory -------------------------------------------------------


def test_the_public_factory_uses_the_process_registry(monkeypatch):
    from tensorplay.distributed.elastic.rendezvous import api

    seen = []
    monkeypatch.setattr(api, "create_handler", lambda params: seen.append(params) or "handler")
    params = _params()

    assert module.get_rendezvous_handler(params) == "handler"
    assert seen == [params]
