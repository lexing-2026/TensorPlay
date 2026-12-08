"""Rendezvous URLs: argument validation and the built-in handlers.

Every handler is a generator that yields ``(store, rank, world_size)`` on its
first step.  The checks below drive that first step directly, so the whole
negotiation runs inside one process.
"""

import importlib
import socket

import pytest

import tensorplay.distributed as dist

rendezvous_module = importlib.import_module("tensorplay.distributed.rendezvous")


ENVIRONMENT_KEYS = (
    "RANK",
    "WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "OMPI_COMM_WORLD_RANK",
    "OMPI_COMM_WORLD_SIZE",
    "PMI_RANK",
    "PMI_SIZE",
    "SLURM_PROCID",
    "SLURM_NPROCS",
    "TORCHELASTIC_USE_AGENT_STORE",
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in ENVIRONMENT_KEYS:
        monkeypatch.delenv(key, raising=False)


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def first_step(url, **kwargs):
    return next(rendezvous_module.rendezvous(url, **kwargs))


@pytest.mark.parametrize("url", [3, 1.5, None, ["file:///x"]])
def test_the_url_must_be_a_string(url):
    with pytest.raises(RuntimeError, match="must be a string"):
        rendezvous_module.rendezvous(url)


@pytest.mark.parametrize("field, value", [("rank", 1.5), ("world_size", "1")])
def test_rank_and_world_size_must_be_integers(field, value):
    with pytest.raises(RuntimeError, match="must be an integer"):
        rendezvous_module.rendezvous("file:///x", **{field: value})


def test_an_unknown_scheme_has_no_handler():
    with pytest.raises(RuntimeError, match="No rendezvous handler"):
        rendezvous_module.rendezvous("carrier-pigeon://nest", rank=0, world_size=1)


def test_query_parsing_drops_empty_pairs():
    assert rendezvous_module._query_to_dict("rank=0&world_size=2") == {
        "rank": "0",
        "world_size": "2",
    }
    assert rendezvous_module._query_to_dict("") == {}
    assert rendezvous_module._query_to_dict("a=1&&b=2&") == {"a": "1", "b": "2"}


def test_file_rendezvous_yields_the_shared_store(tmp_path):
    url = f"file://{tmp_path / 'store'}"

    store, rank, world_size = first_step(url, rank=0, world_size=1)

    assert isinstance(store, dist.FileStore)
    assert (rank, world_size) == (0, 1)
    store.set("key", "value")
    assert store.get("key") == b"value"


def test_file_rendezvous_shares_state_between_calls(tmp_path):
    url = f"file://{tmp_path / 'store'}"

    first, _, _ = first_step(url, rank=0, world_size=2)
    first.set("token", "0")

    second, rank, world_size = first_step(url, rank=1, world_size=2)

    assert (rank, world_size) == (1, 2)
    assert second.get("token") == b"0"


def test_file_rendezvous_reads_rank_from_the_query(tmp_path):
    url = f"file://{tmp_path / 'store'}?rank=0&world_size=1"

    store, rank, world_size = first_step(url)

    assert isinstance(store, dist.FileStore)
    assert (rank, world_size) == (0, 1)


@pytest.mark.parametrize(
    "url, message",
    [
        ("file://", "path missing"),
        # A bare "/" is a path; the missing query then fails the rank check.
        ("file:///", "rank parameter missing"),
    ],
)
def test_file_rendezvous_requires_a_path(url, message):
    with pytest.raises(ValueError, match=message):
        first_step(url)


@pytest.mark.parametrize(
    "suffix, message",
    [
        ("?world_size=1", "rank parameter missing"),
        ("?rank=0", "world size parameter missing"),
    ],
)
def test_file_rendezvous_requires_rank_and_world_size(tmp_path, suffix, message):
    url = f"file://{tmp_path / 'store'}{suffix}"

    with pytest.raises(ValueError, match=message):
        first_step(url)


def test_file_rendezvous_rejects_node_specific_arguments(tmp_path):
    url = f"file://{tmp_path / 'store'}?rank=0"

    with pytest.raises(AssertionError, match="node-specific arguments"):
        rendezvous_module.rendezvous(url, rank=0, world_size=1)


def test_file_rendezvous_cannot_be_repeated(tmp_path):
    generator = rendezvous_module.rendezvous(
        f"file://{tmp_path / 'store'}", rank=0, world_size=1
    )
    next(generator)

    with pytest.raises(RuntimeError, match="Unable to perform rerendezvous"):
        next(generator)


def test_env_rendezvous_reads_the_environment(monkeypatch, tmp_path):
    port = free_port()
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))

    store, rank, world_size = first_step("env://")

    assert isinstance(store, dist.TCPStore)
    assert (rank, world_size) == (0, 1)
    assert store.port == port


def test_env_rendezvous_prefers_the_query_over_the_environment(monkeypatch):
    port = free_port()
    monkeypatch.setenv("RANK", "5")
    monkeypatch.setenv("WORLD_SIZE", "9")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))

    _, rank, world_size = first_step("env://?rank=0&world_size=1")

    assert (rank, world_size) == (0, 1)


@pytest.mark.parametrize(
    "missing, message",
    [
        ("RANK", "environment variable RANK"),
        ("WORLD_SIZE", "environment variable WORLD_SIZE"),
        ("MASTER_ADDR", "environment variable MASTER_ADDR"),
        ("MASTER_PORT", "environment variable MASTER_PORT"),
    ],
)
def test_env_rendezvous_names_the_missing_variable(monkeypatch, missing, message):
    port = free_port()
    values = {
        "RANK": "0",
        "WORLD_SIZE": "1",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
    }
    for key, value in values.items():
        if key != missing:
            monkeypatch.setenv(key, value)

    with pytest.raises(ValueError, match=message):
        first_step("env://")


@pytest.mark.parametrize(
    "fallback_rank, fallback_size",
    [("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"), ("SLURM_PROCID", "SLURM_NPROCS")],
)
def test_env_rendezvous_accepts_scheduler_rank_variables(
    monkeypatch, fallback_rank, fallback_size
):
    port = free_port()
    monkeypatch.setenv(fallback_rank, "0")
    monkeypatch.setenv(fallback_size, "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))

    _, rank, world_size = first_step("env://")

    assert (rank, world_size) == (0, 1)


def test_tcp_rendezvous_yields_a_store_for_the_master():
    port = free_port()

    store, rank, world_size = first_step(
        f"tcp://127.0.0.1:{port}", rank=0, world_size=1
    )

    assert isinstance(store, dist.TCPStore)
    assert (rank, world_size) == (0, 1)
    assert store.host == "127.0.0.1"
    assert store.port == port


@pytest.mark.parametrize(
    "url, message, error",
    [
        ("tcp://127.0.0.1", "port number missing", ValueError),
        ("tcp://:12345?rank=0&world_size=1", "hostname cannot be None", AssertionError),
        ("tcp://127.0.0.1:12345", "rank parameter missing", ValueError),
        ("tcp://127.0.0.1:12345?rank=0", "world size parameter missing", ValueError),
    ],
)
def test_tcp_rendezvous_validates_the_endpoint(url, message, error):
    with pytest.raises(error, match=message):
        first_step(url)


@pytest.mark.parametrize("port", [-1, 2**16, 70000])
def test_core_store_rejects_ports_outside_the_16_bit_range(port):
    with pytest.raises(ValueError, match="port must have value"):
        rendezvous_module._create_core_store("127.0.0.1", port, 0, 1, 30)


def test_tcp_rendezvous_cannot_be_repeated():
    port = free_port()
    generator = rendezvous_module.rendezvous(
        f"tcp://127.0.0.1:{port}", rank=0, world_size=1
    )
    next(generator)

    with pytest.raises(RuntimeError, match="Unable to perform re-rendezvous"):
        next(generator)


def test_a_custom_handler_is_dispatched():
    scheme = "test-transport-42"
    calls = []

    def handler(url, **kwargs):
        calls.append(url)
        yield "store", 0, 1

    rendezvous_module.register_rendezvous_handler(scheme, handler)

    assert first_step(f"{scheme}://cluster", rank=0, world_size=1) == (
        "store",
        0,
        1,
    )
    assert calls == [f"{scheme}://cluster?rank=0&world_size=1"]


def test_a_scheme_can_only_be_registered_once():
    scheme = "test-transport-once"

    def handler(url, **kwargs):
        yield None, 0, 1

    rendezvous_module.register_rendezvous_handler(scheme, handler)

    with pytest.raises(RuntimeError, match="already registered"):
        rendezvous_module.register_rendezvous_handler(scheme, handler)


def test_create_store_from_options_uses_the_init_method(tmp_path):
    options = type("Options", (), {"init_method": f"file://{tmp_path / 'store'}"})()

    store = rendezvous_module._create_store_from_options(options, rank=0)

    assert isinstance(store, dist.FileStore)
    store.set("key", "value")
    assert store.get("key") == b"value"


def test_init_process_group_reports_an_unknown_scheme(tmp_path):
    with pytest.raises(RuntimeError, match="No rendezvous handler"):
        dist.init_process_group(
            backend="gloo",
            init_method="carrier-pigeon://nest",
            rank=0,
            world_size=1,
        )
