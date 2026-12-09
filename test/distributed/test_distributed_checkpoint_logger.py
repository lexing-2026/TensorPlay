"""Checkpoint call logging and the dedicated logger registration."""

import logging
from pathlib import Path

import pytest

from tensorplay.distributed.checkpoint import logger as logger_module
from tensorplay.distributed.checkpoint.logging_handlers import DCP_LOGGER_NAME
from tensorplay.distributed.checkpoint.logger import (
    _dcp_method_logger,
    _get_msg_dict,
    _init_logger,
    _msg_dict_from_dcp_method_args,
)
from tensorplay.distributed.logging_handlers import _log_handlers


class _Storage:
    def __init__(self, checkpoint_id):
        self.checkpoint_id = checkpoint_id


class _Planner:
    pass


# --- logger registration ---------------------------------------------------


def test_the_checkpoint_logger_has_a_null_handler():
    assert DCP_LOGGER_NAME == "dcp_logger"
    assert isinstance(_log_handlers[DCP_LOGGER_NAME], logging.NullHandler)


# --- message construction --------------------------------------------------


def test_an_explicit_checkpoint_id_wins():
    message = _msg_dict_from_dcp_method_args(
        checkpoint_id="/tmp/ckpt", storage_writer=_Storage("/other")
    )

    assert message["checkpoint_id"] == "/tmp/ckpt"


def test_the_checkpoint_id_is_read_from_a_writer():
    message = _msg_dict_from_dcp_method_args(storage_writer=_Storage("/writer"))

    assert message["checkpoint_id"] == "/writer"
    assert message["storage_writer"] == "_Storage"


def test_the_checkpoint_id_is_read_from_a_reader():
    message = _msg_dict_from_dcp_method_args(storage_reader=_Storage(Path("/reader")))

    assert message["checkpoint_id"] == "/reader"
    assert message["storage_reader"] == "_Storage"


def test_a_writer_is_preferred_over_a_reader():
    message = _msg_dict_from_dcp_method_args(
        storage_writer=_Storage("/writer"), storage_reader=_Storage("/reader")
    )

    assert message["checkpoint_id"] == "/writer"


def test_missing_serializers_leave_the_checkpoint_id_unset():
    message = _msg_dict_from_dcp_method_args()

    assert message["checkpoint_id"] is None
    assert set(message) == {"checkpoint_id", "uuid"}


def test_the_planner_name_is_recorded():
    message = _msg_dict_from_dcp_method_args(planner=_Planner())

    assert message["planner"] == "_Planner"


def test_the_generated_uuid_is_a_decimal_string():
    message = _msg_dict_from_dcp_method_args()

    assert message["uuid"].isdigit()
    assert len(message["uuid"]) > 0


def test_each_call_gets_a_distinct_uuid():
    first = _msg_dict_from_dcp_method_args()
    second = _msg_dict_from_dcp_method_args()

    assert first["uuid"] != second["uuid"]


def test_positional_arguments_are_ignored():
    assert _msg_dict_from_dcp_method_args("ignored", 5)["checkpoint_id"] is None


def test_the_method_name_is_added():
    message = _get_msg_dict("save", checkpoint_id="/ckpt")

    assert message["method"] == "save"
    assert message["checkpoint_id"] == "/ckpt"


# --- decorator -------------------------------------------------------------


def test_successful_calls_log_start_and_end(monkeypatch):
    records = []
    monkeypatch.setattr(
        logger_module._dcp_logger, "debug", lambda record: records.append(dict(record))
    )

    @_dcp_method_logger()
    def save(state):
        return len(state)

    assert save([1, 2]) == 2
    assert [record["event"] for record in records] == ["start", "end"]
    assert records[0]["method"] == "save"
    assert records[1]["times_spent"] >= 0


def test_start_records_carry_the_exception_flag(monkeypatch):
    records = []
    monkeypatch.setattr(
        logger_module._dcp_logger, "debug", lambda record: records.append(dict(record))
    )

    @_dcp_method_logger(log_exceptions=True)
    def save():
        return None

    save()

    assert records[0]["log_exceptions"] is True


def test_wrapper_keywords_are_merged(monkeypatch):
    records = []
    monkeypatch.setattr(
        logger_module._dcp_logger, "debug", lambda record: records.append(dict(record))
    )

    @_dcp_method_logger(planner=_Planner())
    def save():
        return None

    save()

    assert records[0]["planner"] == "_Planner"


def test_call_keywords_override_wrapper_keywords(monkeypatch):
    records = []
    monkeypatch.setattr(
        logger_module._dcp_logger, "debug", lambda record: records.append(dict(record))
    )

    @_dcp_method_logger(checkpoint_id="/wrapped")
    def save(checkpoint_id=None):
        return None

    save(checkpoint_id="/call")

    assert records[0]["checkpoint_id"] == "/call"


def test_errors_are_logged_when_enabled(monkeypatch):
    debug_records = []
    error_records = []
    monkeypatch.setattr(
        logger_module._dcp_logger, "debug", lambda record: debug_records.append(dict(record))
    )
    monkeypatch.setattr(
        logger_module._dcp_logger, "error", lambda record: error_records.append(dict(record))
    )

    @_dcp_method_logger(log_exceptions=True)
    def save():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        save()

    assert [record["event"] for record in debug_records] == ["start"]
    assert len(error_records) == 1
    assert error_records[0]["event"] == "exception"
    assert error_records[0]["error"] == "boom"


def test_errors_are_not_logged_when_disabled(monkeypatch):
    debug_records = []
    error_records = []
    monkeypatch.setattr(
        logger_module._dcp_logger, "debug", lambda record: debug_records.append(dict(record))
    )
    monkeypatch.setattr(
        logger_module._dcp_logger, "error", lambda record: error_records.append(dict(record))
    )

    @_dcp_method_logger()
    def save():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        save()

    assert [record["event"] for record in debug_records] == ["start"]
    assert error_records == []


def test_the_wrapper_preserves_the_function_name():
    @_dcp_method_logger()
    def save_checkpoint():
        return None

    assert save_checkpoint.__name__ == "save_checkpoint"


# --- root logger configuration --------------------------------------------


def test_initializing_the_logger_adds_a_rank_prefixed_handler():
    root = logging.getLogger()
    original_level = root.level
    original_handlers = list(root.handlers)

    _init_logger(2)

    try:
        added = [handler for handler in root.handlers if handler not in original_handlers]
        assert len(added) == 1
        handler = added[0]
        assert isinstance(handler, logging.StreamHandler)
        assert handler.level == logging.INFO
        assert handler.formatter._fmt.startswith("[2] ")
        assert root.level == logging.INFO
    finally:
        for handler in list(root.handlers):
            if handler not in original_handlers:
                root.removeHandler(handler)
        root.setLevel(original_level)
