"""Single-participant rendezvous over the in-memory etcd client."""

import itertools

import pytest

from tensorplay.distributed.elastic.rendezvous import _etcd_stub
from tensorplay.distributed.elastic.rendezvous.api import (
    RendezvousParameters,
    RendezvousTimeoutError,
)
from tensorplay.distributed.elastic.rendezvous.etcd_rendezvous import (
    EtcdRendezvous,
    EtcdRendezvousHandler,
    _value,
    create_rdzv_handler,
)
from tensorplay.distributed.elastic.rendezvous.etcd_store import EtcdStore

_COUNTER = itertools.count()
_HOST = "rendezvous-host"


@pytest.fixture(autouse=True)
def _isolated_database():
    global _HOST
    _HOST = f"rendezvous-host-{next(_COUNTER)}"


def client():
    return _etcd_stub.Client(_HOST, 2379)


def rendezvous(run_id="run", prefix="/prefix", **options):
    return EtcdRendezvous(
        client(),
        prefix,
        run_id,
        1,
        1,
        options.get("timeout", 5.0),
        options.get("last_call_timeout", 5.0),
    )


# --- small helpers ---------------------------------------------------------


def test_a_missing_node_value_is_empty():
    assert _value(type("_Node", (), {"value": None})()) == ""


def test_a_present_node_value_is_text():
    assert _value(type("_Node", (), {"value": 5})()) == "5"


def test_a_path_is_normalized_and_scoped_to_the_run():
    instance = rendezvous(run_id="abc", prefix="/pre")

    assert instance.get_path("rdzv") == "/pre/run_abc/rdzv"
    assert instance.get_path("/rdzv") == "/pre/run_abc/rdzv"


# --- handler ---------------------------------------------------------------


def handler(local_addr="127.0.0.1:29500"):
    return EtcdRendezvousHandler(rendezvous(), local_addr)


def test_handler_properties():
    instance = handler()

    assert instance.get_backend() == "etcd"
    assert instance.use_agent_store is False
    assert instance.get_run_id() == "run"
    assert instance.is_closed() is False


def test_one_participant_completes_the_rendezvous():
    instance = handler()

    info = instance.next_rendezvous()

    assert info.rank == 0
    assert info.world_size == 1
    assert isinstance(info.store, EtcdStore)
    assert info.bootstrap_store_info.master_addr == "127.0.0.1:29500"
    assert info.bootstrap_store_info.port == 2379


def test_after_completion_the_handler_still_reports_state():
    instance = handler()
    instance.next_rendezvous()

    assert instance.is_closed() is False
    assert instance.num_nodes_waiting() == 0
    assert instance.shutdown() is True
    assert instance.is_closed() is True
    assert instance.shutdown() is True


def test_closing_a_handler_marks_the_rendezvous_closed():
    instance = handler()
    instance.next_rendezvous()

    instance.set_closed()

    assert instance.is_closed() is True


def test_closing_before_a_rendezvous_is_reported_as_a_failure():
    # There is no active rendezvous to close yet, so shutdown reports failure
    # instead of raising.
    assert handler().shutdown() is False


# --- validation ------------------------------------------------------------


@pytest.mark.parametrize(
    "run_id, minimum, maximum",
    [("", 1, 1), ("run", 0, 1), ("run", 2, 1)],
)
def test_invalid_parameters_are_rejected(run_id, minimum, maximum):
    with pytest.raises(ValueError, match="invalid rendezvous parameters"):
        EtcdRendezvous(client(), "/prefix", run_id, minimum, maximum, 1.0, 1.0)


# --- direct rendezvous -----------------------------------------------------


def test_a_single_call_produces_rank_zero_of_one():
    instance = rendezvous()

    version, rank, world_size = instance.rendezvous_barrier("participant")

    assert (version, rank, world_size) == (1, 0, 1)


def test_the_state_names_every_participant():
    instance = rendezvous()
    instance.rendezvous_barrier("participant")

    _, state = instance.get_rdzv_state()

    assert state["status"] == "final"
    assert state["version"] == 1
    assert state["participants"] == ["participant"]
    assert state["num_workers_waiting"] == 0


def test_a_closed_rendezvous_is_visible_in_the_state():
    instance = rendezvous()
    instance.rendezvous_barrier("participant")

    instance.set_closed()

    assert instance.is_closed() is True
    _, state = instance.get_rdzv_state()
    assert state["status"] == "closed"


def test_waiting_for_a_state_change_returns_the_current_state():
    instance = rendezvous()
    instance.rendezvous_barrier("participant")

    _, state = instance.try_wait_for_state_change(0, timeout=0.05)

    assert state["status"] == "final"


def test_extra_rendezvous_data_round_trips():
    instance = rendezvous()
    version, _, _ = instance.rendezvous_barrier("participant")

    instance.store_extra_data(version, "key", "value")

    assert instance.load_extra_data(version, "key") == "value"


def test_missing_extra_data_times_out():
    instance = rendezvous()
    version, _, _ = instance.rendezvous_barrier("participant")

    with pytest.raises(RendezvousTimeoutError, match="extra data"):
        instance.load_extra_data(version, "missing", timeout=0.02)


def test_the_kv_store_is_scoped_to_the_version():
    instance = rendezvous()
    version, _, _ = instance.rendezvous_barrier("participant")

    store = instance.setup_kv_store(version)

    assert isinstance(store, EtcdStore)
    assert store.prefix.endswith(f"/rdzv/v_{version}/kv/")
    store.set("key", "value")
    assert store.get("key") == b"value"


# --- creation --------------------------------------------------------------


def test_the_handler_can_be_created_from_parameters():
    parameters = RendezvousParameters(
        "etcd",
        f"{_HOST}:2379",
        "created",
        min_nodes=1,
        max_nodes=1,
        local_addr="127.0.0.1:29501",
    )

    instance = create_rdzv_handler(parameters)
    info = instance.next_rendezvous()

    assert isinstance(instance, EtcdRendezvousHandler)
    assert instance.get_run_id() == "created"
    assert (info.rank, info.world_size) == (0, 1)
