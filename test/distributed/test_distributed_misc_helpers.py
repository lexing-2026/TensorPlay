"""Tiny distributed helpers: process state, log levels and protocols."""

import logging
import os

import pytest

from tensorplay.distributed import logging_handlers
from tensorplay.distributed.checkpoint.stateful import Stateful
from tensorplay.distributed.elastic.timer import debug_info_logging
from tensorplay.distributed.elastic.utils import log_level, process_state


# --- process state ---------------------------------------------------------

def test_the_current_process_has_a_state():
    state = process_state.read_proc_state(os.getpid())

    assert isinstance(state, str)
    assert len(state) == 1


def test_a_missing_process_has_no_state():
    # No process can own pid -1, and the stat file is unreadable.
    assert process_state.read_proc_state(-1) is None


def test_a_non_integer_pid_has_no_state():
    assert process_state.read_proc_state("not-a-pid") is None


def test_disk_sleep_counts_as_uninterruptible():
    assert process_state.is_uninterruptible_state("D") is True
    assert process_state.is_uninterruptible_state("D+") is True
    assert process_state.is_uninterruptible_state("S") is False
    assert process_state.is_uninterruptible_state(None) is False


# --- log level -------------------------------------------------------------

def test_the_default_log_level_is_a_warning():
    assert log_level.get_log_level() == "WARNING"


# --- expired timer logging -------------------------------------------------

class Recorder:
    def __init__(self):
        self.infos = []

    def info(self, *args):
        self.infos.append(args)


def test_expired_timers_are_logged(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(debug_info_logging, "logger", recorder)

    debug_info_logging.log_debug_info_for_expired_timers("run", {1: ["a", "b"]})

    assert recorder.infos == [("Timers expired for run %s: %s", "run", {1: ["a", "b"]})]


def test_no_message_is_logged_without_expired_timers(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(debug_info_logging, "logger", recorder)

    debug_info_logging.log_debug_info_for_expired_timers("run", {})

    assert recorder.infos == []


# --- logging handlers ------------------------------------------------------

def test_the_log_handler_table_has_a_default():
    assert logging_handlers.__all__ == []
    assert isinstance(logging_handlers._log_handlers["default"], logging.NullHandler)


# --- checkpoint protocol ---------------------------------------------------

def test_the_stateful_protocol_describes_both_methods():
    assert hasattr(Stateful, "state_dict")
    assert hasattr(Stateful, "load_state_dict")
    # It is a plain typing protocol, so runtime checks are refused.
    with pytest.raises(TypeError):
        isinstance(object(), Stateful)


def test_a_stateful_implementation_can_be_used_directly():
    class Model:
        def __init__(self):
            self.value = 1

        def state_dict(self):
            return {"value": self.value}

        def load_state_dict(self, state_dict):
            self.value = state_dict["value"]

    model = Model()

    assert model.state_dict() == {"value": 1}
    model.load_state_dict({"value": 5})
    assert model.value == 5
