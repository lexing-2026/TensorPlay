"""Logging decorators around process-group operations.

The default destination is a null handler, so the tests inject a recording
handler or a stub logger and inspect the structured messages.
"""

import logging

import pytest

import tensorplay.distributed as dist
from tensorplay.distributed import p10d_logger


class _Recorder:
    def __init__(self):
        self.messages = []

    def debug(self, message):
        self.messages.append(message)


# --- handler lookup --------------------------------------------------------


def test_the_default_handler_is_a_null_handler():
    handler, name = p10d_logger._get_logging_handler()

    assert isinstance(handler, logging.NullHandler)
    assert name == "NullHandler-default"


def test_an_unknown_destination_is_rejected():
    with pytest.raises(KeyError):
        p10d_logger._get_logging_handler("missing")


def test_a_destination_logger_is_configured(monkeypatch):
    handler = logging.NullHandler()
    monkeypatch.setitem(p10d_logger._log_handlers, "custom", handler)

    logger = p10d_logger._get_or_create_logger("custom")

    try:
        assert logger.name == "p10d-NullHandler-custom"
        assert logger.level == logging.DEBUG
        assert logger.propagate is False
        assert handler in logger.handlers
        assert handler.formatter is not None
    finally:
        logger.removeHandler(handler)


# --- message dictionaries --------------------------------------------------


def test_an_uninitialised_group_only_reports_the_function(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    assert p10d_logger._get_msg_dict("all_reduce") == {"func_name": "all_reduce"}


def test_an_initialised_group_reports_the_ranks(single_rank_group):
    message = p10d_logger._get_msg_dict("all_reduce", group=dist.group.WORLD)

    assert message["func_name"] == "all_reduce"
    assert message["backend"] == "gloo"
    assert message["world_size"] == "1"
    assert message["group_size"] == "1"
    assert message["global_rank"] == "0"
    assert message["local_rank"] == "0"
    assert message["pg_name"] == ""


def test_a_process_group_keyword_is_reported_by_name(single_rank_group):
    message = p10d_logger._get_msg_dict("broadcast", pg=dist.group.WORLD)

    assert message["pg_name"] == "0"


# --- decorators ------------------------------------------------------------


def test_the_exception_logger_returns_the_result(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(p10d_logger, "_p10d_logger", recorder)

    @p10d_logger._exception_logger
    def add(first, second):
        return first + second

    assert add(1, 2) == 3
    assert add.__name__ == "add"
    assert recorder.messages == []


def test_the_exception_logger_records_and_reraises(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(p10d_logger, "_p10d_logger", recorder)

    @p10d_logger._exception_logger
    def fail():
        raise ValueError("broken")

    with pytest.raises(ValueError, match="broken"):
        fail()

    assert recorder.messages[0]["func_name"] == "fail"
    assert "broken" in recorder.messages[0]["error"]


def test_the_time_logger_records_the_elapsed_time(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(p10d_logger, "_p10d_logger", recorder)

    @p10d_logger._time_logger
    def add(first, second):
        return first + second

    assert add(1, 2) == 3
    assert recorder.messages[0]["func_name"] == "add"
    assert recorder.messages[0]["elapsed_ms"] >= 0.0


def test_the_time_logger_records_failures_too(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(p10d_logger, "_p10d_logger", recorder)

    @p10d_logger._time_logger
    def fail():
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        fail()

    assert recorder.messages[0]["func_name"] == "fail"
