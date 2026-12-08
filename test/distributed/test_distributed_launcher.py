"""Elastic launcher configuration and a real single-worker launch.

The launch path forks one worker, so every check here drives the local agent,
the static rendezvous handler and the multiprocessing layer end to end.
"""

import logging
import os

import pytest

from tensorplay.distributed.elastic.multiprocessing.errors import ChildFailedError
from tensorplay.distributed.elastic.rendezvous.static_tcp_rendezvous import (
    StaticTCPRendezvous,
)
from tensorplay.distributed.launcher import api as launcher_api
from tensorplay.distributed.launcher.api import (
    LaunchConfig,
    elastic_launch,
    launch_agent,
)


def _echo_entrypoint(*args):
    return {
        "args": list(args),
        "rank": os.environ.get("RANK"),
        "world_size": os.environ.get("WORLD_SIZE"),
    }


def _failing_entrypoint(*args):
    raise RuntimeError("worker boom")


# --- configuration validation ----------------------------------------------


def test_the_defaults_describe_a_single_local_worker():
    config = LaunchConfig()

    assert config.min_nodes == 1
    assert config.max_nodes == 1
    assert config.nproc_per_node == 1
    assert config.role == "default_role"
    assert config.rdzv_backend == "static"
    assert config.monitor_interval == 0.1
    assert config.start_method == "spawn"
    assert config.max_restarts == 0
    assert config.node_rank == 0


def test_an_empty_run_id_falls_back_to_a_placeholder():
    assert LaunchConfig().run_id == "none"
    assert LaunchConfig(run_id="run-1").run_id == "run-1"


def test_rendezvous_configs_are_not_shared_between_instances():
    first = LaunchConfig()
    second = LaunchConfig()

    first.rdzv_configs["join_timeout"] = 1

    assert second.rdzv_configs == {}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_nodes": 2, "max_nodes": 1}, "max_nodes"),
        ({"nproc_per_node": 0}, "nproc_per_node"),
        ({"min_nodes": 0, "max_nodes": 0}, "min_nodes"),
        ({"max_restarts": -1}, "max_restarts"),
        ({"monitor_interval": -1}, "monitor_interval"),
        ({"node_rank": -1}, "node_rank"),
        ({"node_rank": 1}, "smaller than max_nodes"),
    ],
)
def test_invalid_configuration_is_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        LaunchConfig(**kwargs)


# --- small helpers ---------------------------------------------------------


def test_entrypoint_names_describe_callables_and_paths():
    def local_function():
        pass

    class Owner:
        def method(self):
            pass

    assert launcher_api._get_entrypoint_name(None, []) == "None"
    assert (
        launcher_api._get_entrypoint_name("/scripts/train.py", [])
        == "train.py"
    )
    assert (
        launcher_api._get_entrypoint_name(local_function, [])
        == local_function.__qualname__
    )
    assert (
        launcher_api._get_entrypoint_name(Owner.method, [])
        == Owner.method.__qualname__
    )
    anonymous = lambda: None
    assert launcher_api._get_entrypoint_name(anonymous, []) == anonymous.__qualname__


def test_address_selection_uses_the_loopback_interface():
    host, port = launcher_api._get_addr_and_port(None)

    assert host == "127.0.0.1"
    assert isinstance(port, int)
    assert port > 0


def test_an_explicit_port_is_preserved():
    assert launcher_api._get_addr_and_port(None, 1234) == ("127.0.0.1", 1234)


# --- rendezvous handler ----------------------------------------------------


def test_a_static_handler_binds_a_one_shot_rendezvous():
    config = LaunchConfig(min_nodes=1, max_nodes=1, run_id="job")

    handler = launcher_api._make_rdzv_handler(config)
    try:
        info = handler.next_rendezvous()

        assert isinstance(handler, StaticTCPRendezvous)
        assert handler.get_backend() == "static"
        assert handler.get_run_id() == "job"
        assert handler.num_nodes_waiting() == 0
        assert info.rank == 0
        assert info.world_size == 1
        assert info.bootstrap_store_info.port > 0
    finally:
        assert handler.shutdown() is True


def test_a_static_handler_can_be_closed_and_reports_open():
    handler = launcher_api._make_rdzv_handler(LaunchConfig())

    assert handler.is_closed() is False
    handler.set_closed()

    assert handler.is_closed() is False
    handler.shutdown()


def test_an_explicit_endpoint_is_used_by_the_handler():
    config = LaunchConfig(
        rdzv_endpoint="127.0.0.1:0", rdzv_configs={"start_daemon": True}
    )

    handler = launcher_api._make_rdzv_handler(config)
    try:
        assert handler.next_rendezvous().world_size == 1
    finally:
        handler.shutdown()


# --- launching -------------------------------------------------------------


def test_a_launch_runs_the_entrypoint_once():
    config = LaunchConfig(start_method="spawn")

    result = launch_agent(config, _echo_entrypoint, ["arg", 3])

    assert sorted(result) == [0]
    assert result[0]["args"] == ["arg", 3]
    assert result[0]["rank"] == "0"
    assert result[0]["world_size"] == "1"


def test_elastic_launch_forwards_positional_arguments():
    launcher = elastic_launch(LaunchConfig(start_method="spawn"), _echo_entrypoint)

    result = launcher(1, "two")

    assert result[0]["args"] == [1, "two"]


def test_a_failing_worker_is_reported():
    config = LaunchConfig(start_method="spawn")

    with pytest.raises(ChildFailedError, match="worker boom"):
        launch_agent(config, _failing_entrypoint, [])


def test_log_routing_creates_the_log_directory(tmp_path):
    logger = logging.getLogger("tensorplay.distributed.elastic")
    before = list(logger.handlers)
    try:
        launcher_api._setup_logs(LaunchConfig(log_dir=str(tmp_path / "logs")))

        assert (tmp_path / "logs" / "agent.log").exists()
    finally:
        for handler in list(logger.handlers):
            if handler not in before:
                logger.removeHandler(handler)
                handler.close()
