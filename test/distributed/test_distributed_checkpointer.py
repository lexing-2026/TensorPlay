"""The convenience checkpoint wrapper."""

import sys
from concurrent.futures import Future

import pytest

from tensorplay.distributed.checkpoint import _checkpointer


@pytest.fixture
def checkpointer():
    return _checkpointer._Checkpointer(
        storage_writer="writer",
        storage_reader="reader",
        process_group="group",
        no_dist=True,
        load_planner="load-planner",
        planner="save-planner",
        checkpoint_id="step-1",
    )


def test_the_constructor_records_its_configuration():
    checkpointer = _checkpointer._Checkpointer(
        coordinator_rank=3, save_planner="planner"
    )

    assert checkpointer.coordinator_rank == 3
    assert checkpointer.save_planner == "planner"
    assert checkpointer.storage_writer is None


def test_the_planner_is_a_fallback_save_planner():
    checkpointer = _checkpointer._Checkpointer(planner="shared", save_planner="explicit")

    assert checkpointer.save_planner == "explicit"


def test_save_forwards_the_defaults(monkeypatch, checkpointer):
    calls = []
    monkeypatch.setattr(_checkpointer, "save", lambda *args, **kwargs: calls.append((args, kwargs)))
    state = {"weight": 1}

    checkpointer.save(state)

    assert calls == [
        (
            (state,),
            {
                "checkpoint_id": "step-1",
                "storage_writer": "writer",
                "planner": "save-planner",
                "process_group": "group",
                "no_dist": True,
            },
        )
    ]


def test_save_lets_keywords_override_the_defaults(monkeypatch, checkpointer):
    calls = []
    monkeypatch.setattr(_checkpointer, "save", lambda *args, **kwargs: calls.append(kwargs))

    checkpointer.save({}, checkpoint_id="step-2", storage_writer="other", extra=True)

    assert calls[0] == {
        "checkpoint_id": "step-2",
        "storage_writer": "other",
        "planner": "save-planner",
        "process_group": "group",
        "no_dist": True,
        "extra": True,
    }


def test_load_forwards_the_defaults(monkeypatch, checkpointer):
    calls = []
    monkeypatch.setattr(_checkpointer, "load", lambda *args, **kwargs: calls.append((args, kwargs)))
    state = {}

    checkpointer.load(state)

    assert calls == [
        (
            (state,),
            {
                "checkpoint_id": "step-1",
                "storage_reader": "reader",
                "planner": "load-planner",
                "process_group": "group",
                "no_dist": True,
            },
        )
    ]


def test_load_lets_keywords_override_the_defaults(monkeypatch, checkpointer):
    calls = []
    monkeypatch.setattr(_checkpointer, "load", lambda *args, **kwargs: calls.append(kwargs))

    checkpointer.load({}, storage_reader="other")

    assert calls[0]["storage_reader"] == "other"


def test_async_save_returns_the_future(monkeypatch, checkpointer):
    from tensorplay.distributed.checkpoint import state_dict_saver

    future = Future()
    calls = []
    monkeypatch.setattr(
        state_dict_saver,
        "async_save",
        lambda *args, **kwargs: calls.append(kwargs) or future,
    )

    result = checkpointer.async_save({})

    assert result is future
    assert calls[0]["storage_writer"] == "writer"


class Uploading:
    def __init__(self):
        self.upload_completion = Future()


def test_async_save_unwraps_an_upload_completion(monkeypatch, checkpointer):
    from tensorplay.distributed.checkpoint import state_dict_saver

    response = Uploading()
    monkeypatch.setattr(state_dict_saver, "async_save", lambda *args, **kwargs: response)

    assert checkpointer.async_save({}) is response.upload_completion
