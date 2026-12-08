"""Parsing of worker, rank and device specifications.

A remote device names either a local device, a device owned by a worker, or a
device owned by a global rank.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.remote_device import _remote_device


# --- local devices ---------------------------------------------------------


def test_a_bare_device_is_local():
    device = _remote_device("cpu")

    assert device.worker_name() is None
    assert device.rank() is None
    assert device.device() == tp.device("cpu")
    assert repr(device) == "cpu"


def test_a_local_device_keeps_its_index():
    device = _remote_device("cuda:1")

    assert device.device() == tp.device("cuda:1")
    assert repr(device) == "cuda:1"


def test_a_device_object_can_be_passed_directly():
    device = _remote_device(tp.device("cpu"))

    assert device.device() == tp.device("cpu")


# --- ranks and workers -----------------------------------------------------


def test_a_rank_specification_is_normalized():
    device = _remote_device("rank:2/cuda:1")

    assert device.worker_name() is None
    assert device.rank() == 2
    assert device.device() == tp.device("cuda:1")
    assert repr(device) == "rank:2/cuda:1"


def test_a_rank_without_an_index_gets_device_zero():
    device = _remote_device("rank:0/cuda")

    assert device.rank() == 0
    assert device.device() == tp.device("cuda:0")


def test_a_worker_owns_its_device():
    device = _remote_device("worker1/cpu")

    assert device.worker_name() == "worker1"
    assert device.rank() is None
    assert device.device() == tp.device("cpu")
    assert repr(device) == "worker1/cpu"


def test_a_worker_without_a_device_defaults_to_cpu():
    device = _remote_device("worker1")

    assert device.worker_name() == "worker1"
    assert device.device() == tp.device("cpu")
    assert repr(device) == "worker1/cpu"


# --- validation ------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    ["", "/cpu", "worker:1/cpu", "rank:0/unknown", "a/b/c"],
)
def test_malformed_specifications_are_rejected(value):
    with pytest.raises(ValueError, match="Could not parse remote_device"):
        _remote_device(value)


def test_a_non_string_value_is_rejected():
    with pytest.raises(TypeError, match="Invalid type"):
        _remote_device(5)


# --- equality and hashing --------------------------------------------------


def test_equivalent_specifications_compare_and_hash_equal():
    first = _remote_device("rank:0/cpu")
    second = _remote_device("rank:0/cpu")

    assert first == second
    assert hash(first) == hash(second)


def test_a_rank_and_a_bare_device_differ():
    assert _remote_device("rank:0/cpu") != _remote_device("cpu")
    assert _remote_device("cpu") != tp.device("cpu")
