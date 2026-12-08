"""Profiling accumulators and the module-tree dump."""

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import _debug_utils


@pytest.fixture(autouse=True)
def _reset_profiler():
    _debug_utils.SimpleProfiler.reset()
    try:
        yield
    finally:
        _debug_utils.SimpleProfiler.reset()


# --- profile types ---------------------------------------------------------


def test_the_profile_types_cover_the_communication_kinds():
    assert [kind.value for kind in _debug_utils.SimpleProfiler.Type] == [
        "all",
        "all_gather",
        "all_gather_object",
        "resharding",
        "H2D",
        "D2H",
    ]


# --- class level profile ---------------------------------------------------


def test_profiling_accumulates_elapsed_time(monkeypatch):
    timeline = iter([1.0, 3.0])
    monkeypatch.setattr(_debug_utils.time, "monotonic", lambda: next(timeline))

    with _debug_utils.SimpleProfiler.profile("H2D"):
        pass

    assert _debug_utils.SimpleProfiler.results["H2D"] == 2.0
    assert _debug_utils.SimpleProfiler.profiling == set()


def test_a_type_cannot_be_profiled_twice_at_once():
    with pytest.raises(AssertionError, match="already being profiled"):
        with _debug_utils.SimpleProfiler.profile("H2D"):
            with _debug_utils.SimpleProfiler.profile("H2D"):
                pass

    assert _debug_utils.SimpleProfiler.profiling == set()


def test_a_reset_clears_the_accumulated_times():
    with _debug_utils.SimpleProfiler.profile("D2H"):
        pass

    _debug_utils.SimpleProfiler.reset()

    assert dict(_debug_utils.SimpleProfiler.results) == {}
    assert _debug_utils.SimpleProfiler.profiling == set()


def test_dumping_with_a_message_logs_then_resets():
    class _Logger:
        def __init__(self):
            self.records = []

        def info(self, message, *args):
            self.records.append((message, args))

    recorder = _Logger()
    original = _debug_utils.logger
    _debug_utils.logger = recorder
    try:
        with _debug_utils.SimpleProfiler.profile("D2H"):
            pass
        _debug_utils.SimpleProfiler.dump_and_reset("summary")
    finally:
        _debug_utils.logger = original

    assert recorder.records[0][0] == "%s %s"
    assert recorder.records[0][1][0] == "summary"
    assert dict(_debug_utils.SimpleProfiler.results) == {}


# --- instance profiler -----------------------------------------------------


def test_an_instance_records_named_intervals():
    profiler = _debug_utils.SimpleProfiler()

    profiler.start("copy")
    elapsed = profiler.end("copy")

    assert elapsed >= 0.0
    assert profiler.events[0]["name"] == "copy"
    assert profiler.events[0]["duration"] == elapsed


def test_ending_an_unstarted_interval_still_records():
    profiler = _debug_utils.SimpleProfiler()

    assert profiler.end("missing") >= 0.0
    assert profiler.events[0]["name"] == "missing"


def test_the_context_manager_records_one_scope():
    with _debug_utils.SimpleProfiler() as profiler:
        pass

    assert len(profiler.events) == 1
    assert profiler.events[0]["name"] == "scope"


# --- module tree -----------------------------------------------------------


def test_a_plain_model_tree_has_no_sharded_marker():
    model = tp.nn.Sequential(tp.nn.Linear(3, 2), tp.nn.ReLU())

    tree, module_to_fqns = _debug_utils._get_sharded_module_tree_with_module_name_to_fqns(
        model
    )

    assert tree == "[Sequential]\n    0[Linear]\n    1[ReLU]\n"
    assert module_to_fqns == {}
    assert "FULLY SHARDED" not in tree
