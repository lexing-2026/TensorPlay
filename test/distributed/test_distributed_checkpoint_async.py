"""Asynchronous save executors for checkpointing.

The executor only forwards its arguments to the save entry point, so the tests
replace that entry point with a recorder and resolve futures by hand.
"""

from concurrent.futures import Future

import pytest

from tensorplay.distributed.checkpoint import _async_executor
from tensorplay.distributed.checkpoint import _async_thread_executor
from tensorplay.distributed.checkpoint import state_dict_saver


@pytest.fixture
def recorder(monkeypatch):
    calls = []

    def save(state, **kwargs):
        calls.append((state, kwargs))
        return "saved"

    monkeypatch.setattr(state_dict_saver, "save", save)
    return calls


def resolved(value):
    future = Future()
    future.set_result(value)
    return future


# --- base class ------------------------------------------------------------


def test_the_base_executor_declares_only_execute_save():
    assert _async_executor._AsyncCheckpointExecutor.__abstractmethods__ == {
        "execute_save"
    }


def test_the_base_executor_cannot_be_instantiated():
    with pytest.raises(TypeError):
        _async_executor._AsyncCheckpointExecutor()


def test_the_thread_executor_implements_the_interface():
    assert issubclass(
        _async_thread_executor._ThreadBasedAsyncCheckpointExecutor,
        _async_executor._AsyncCheckpointExecutor,
    )


# --- save wrapper ----------------------------------------------------------


def test_a_plain_state_dict_is_forwarded(recorder):
    assert (
        _async_thread_executor.save_wrapper(
            {"weight": 1}, checkpoint_id="cp", no_dist=True
        )
        == "saved"
    )

    state, kwargs = recorder[0]
    assert state == {"weight": 1}
    assert kwargs["checkpoint_id"] == "cp"
    assert kwargs["no_dist"] is True
    assert kwargs["use_collectives"] is True


def test_a_staged_future_is_resolved_first(recorder):
    _async_thread_executor.save_wrapper(resolved({"weight": 2}))

    assert recorder[0][0] == {"weight": 2}


def test_a_failed_staging_future_propagates(recorder):
    future = Future()
    future.set_exception(RuntimeError("staging failed"))

    with pytest.raises(RuntimeError, match="staging failed"):
        _async_thread_executor.save_wrapper(future)


# --- thread executor -------------------------------------------------------


def test_executing_a_save_returns_the_result(recorder):
    executor = _async_thread_executor._ThreadBasedAsyncCheckpointExecutor()
    try:
        future = executor.execute_save({"weight": 3}, checkpoint_id="cp")
        assert future.result() == "saved"
    finally:
        executor.close()

    assert recorder[0][0] == {"weight": 3}


def test_executing_a_future_save_resolves_it(recorder):
    executor = _async_thread_executor._ThreadBasedAsyncCheckpointExecutor()
    try:
        future = executor.execute_save(resolved({"weight": 4}))
        assert future.result() == "saved"
    finally:
        executor.close()

    assert recorder[0][0] == {"weight": 4}


def test_a_failing_save_is_reported_by_the_future(monkeypatch):
    def save(state, **kwargs):
        raise RuntimeError("save failed")

    monkeypatch.setattr(state_dict_saver, "save", save)
    executor = _async_thread_executor._ThreadBasedAsyncCheckpointExecutor()
    try:
        future = executor.execute_save({"weight": 5})
        with pytest.raises(RuntimeError, match="save failed"):
            future.result()
    finally:
        executor.close()
