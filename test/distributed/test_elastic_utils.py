"""Small elastic utilities: log level and process state probing."""

import os

from tensorplay.distributed.elastic.utils import log_level, process_state


# --- log level -------------------------------------------------------------


def test_the_elastic_log_level_is_warning():
    assert log_level.get_log_level() == "WARNING"


# --- process state ---------------------------------------------------------


def test_the_current_process_state_is_reported():
    state = process_state.read_proc_state(os.getpid())

    assert isinstance(state, str)
    assert state in {"R", "S", "D", "T", "t", "Z", "X", "I"}


def test_a_missing_process_has_no_state():
    assert process_state.read_proc_state(999_999) is None


def test_an_invalid_identifier_has_no_state():
    assert process_state.read_proc_state("not-a-pid") is None


def test_only_uninterruptible_states_match():
    assert process_state.is_uninterruptible_state("D") is True
    assert process_state.is_uninterruptible_state("D+") is True
    assert process_state.is_uninterruptible_state("S") is False
    assert process_state.is_uninterruptible_state("R") is False
    assert process_state.is_uninterruptible_state(None) is False
