"""Small FSDP helpers: event queues, module traversal and compile marks.

The traversal helpers only inspect module registration state, so plain modules
exercise the empty-result paths without building a sharded model.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import (
    _compile_utils,
    _limiter_utils,
    _traversal_utils,
)


# --- free event queue ------------------------------------------------------


class _Event:
    def __init__(self, name):
        self.name = name
        self.waited = 0

    def wait(self):
        self.waited += 1


def test_a_queue_returns_nothing_below_its_limit():
    queue = _limiter_utils._FreeEventQueue(max_num=2)

    assert queue.max_num == 2
    assert queue.dequeue_if_needed() is None
    assert queue._dequeue() is None


def test_pushing_waits_on_events_that_exceed_the_limit():
    queue = _limiter_utils._FreeEventQueue(max_num=2)
    first = _Event("first")
    second = _Event("second")

    queue.push(first)
    assert first.waited == 0
    assert len(queue._queue) == 1

    queue.push(second)

    assert first.waited == 1
    assert len(queue._queue) == 1


def test_a_zero_limit_never_waits():
    queue = _limiter_utils._FreeEventQueue(max_num=0)
    event = _Event("event")

    queue.push(event)

    assert event.waited == 0


def test_recording_a_stream_pushes_the_recorded_event():
    class _Stream:
        def record_event(self):
            return _Event("recorded")

    queue = _limiter_utils._FreeEventQueue(max_num=4)

    queue.record(_Stream())

    assert len(queue._queue) == 1
    assert queue._queue[0].name == "recorded"


def test_a_stream_without_recording_is_ignored():
    queue = _limiter_utils._FreeEventQueue(max_num=4)

    queue.record(object())

    assert len(queue._queue) == 0


def test_draining_waits_on_every_event():
    queue = _limiter_utils._FreeEventQueue(max_num=4)
    events = [_Event("a"), _Event("b")]
    for event in events:
        queue.push(event)

    queue.drain()

    assert [event.waited for event in events] == [1, 1]
    assert len(queue._queue) == 0


# --- traversal -------------------------------------------------------------


def test_a_plain_module_has_no_sharding_state():
    module = tp.nn.Sequential(tp.nn.Linear(2, 2), tp.nn.ReLU())

    assert _traversal_utils._get_fsdp_states(module) == []
    assert _traversal_utils._get_fsdp_handles(module) == []
    assert _traversal_utils._get_fsdp_states_with_modules(module) == ([], [])


def test_a_plain_module_counts_as_composable():
    assert _traversal_utils._composable(tp.nn.Linear(2, 2)) is True


# --- compile marks ---------------------------------------------------------


def test_every_submodule_is_marked_for_compilation():
    module = tp.nn.Sequential(tp.nn.Linear(2, 2), tp.nn.ReLU())

    _compile_utils._annotate_modules_for_compile(module)

    for submodule in module.modules():
        assert submodule._is_fsdp_managed_module is True
        assert submodule._fsdp_use_orig_params is False


def test_ignored_modules_are_left_untouched():
    first = tp.nn.Linear(2, 2)
    module = tp.nn.Sequential(first, tp.nn.ReLU())

    _compile_utils._annotate_modules_for_compile(
        module, ignored_modules={first}, use_orig_params=True
    )

    assert getattr(first, "_is_fsdp_managed_module", None) is None
    assert module[1]._is_fsdp_managed_module is True
    assert module[1]._fsdp_use_orig_params is True
