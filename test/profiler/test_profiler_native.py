"""Profiler scheduling, tracing, export and summary views.

The recording paths themselves are exercised elsewhere; this suite pins the
pieces a caller composes around them: the step schedule, the optional Python
sampler, annotation handles, the chrome-trace document, the distributed merge,
and the event/summary containers built from raw tuples.  Those are all
deterministic, so every fixture here is synthetic rather than time-dependent
except where a background thread is the thing under test.
"""

import gzip
import json
import os
import time

import pytest

import tensorplay as tp
from tensorplay import profiler as tp_prof
from tensorplay.profiler import _memory_profiler as memory_prof
from tensorplay.profiler import _utils as prof_utils
from tensorplay.profiler import profiler_util as util
from tensorplay.profiler import python_tracer
from tensorplay.profiler.profiler import (
    ProfilerAction,
    _record_function_enter,
    _record_function_exit,
    schedule,
)


def event(
    name,
    kind="o",
    start_ns=0,
    end_ns=1000,
    tid=1,
    shapes=None,
    dtypes=None,
    site=None,
    gpu_ms=None,
    out_bytes=None,
    stack=None,
    kernels=0,
    flops=0,
    slot=0,
):
    """Build one raw profiler event with the full field layout."""

    return (
        name,
        kind,
        start_ns,
        end_ns,
        tid,
        shapes,
        dtypes,
        site,
        gpu_ms,
        out_bytes,
        stack,
        kernels,
        flops,
        slot,
    )


def write_trace(path, events, torch_compat=False, **kwargs):
    """Export a synthetic event list and read back its JSON document."""

    util.EventList(events, base_ns=0, **kwargs).export_chrome_trace(
        path, torch_compat=torch_compat
    )
    with open(path) as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# step schedule
# ---------------------------------------------------------------------------


def test_schedule_rejects_negative_wait():
    with pytest.raises(AssertionError):
        schedule(wait=-1, warmup=1, active=1)


def test_schedule_rejects_negative_warmup():
    with pytest.raises(AssertionError):
        schedule(wait=1, warmup=-1, active=1)


def test_schedule_requires_positive_active():
    with pytest.raises(AssertionError):
        schedule(wait=1, warmup=1, active=0)


def test_schedule_rejects_negative_repeat_or_skip_first():
    with pytest.raises(AssertionError):
        schedule(wait=1, warmup=1, active=1, repeat=-1)
    with pytest.raises(AssertionError):
        schedule(wait=1, warmup=1, active=1, skip_first=-1)


def test_schedule_treats_nonzero_skip_first_wait_as_true():
    step = schedule(wait=1, warmup=1, active=1, skip_first_wait=2)
    assert step(0).value == "warmup"


def test_schedule_rejects_a_negative_step():
    step = schedule(wait=1, warmup=1, active=1)
    with pytest.raises(AssertionError):
        step(-2)


def test_schedule_with_no_warmup_warns():
    with pytest.warns(UserWarning):
        schedule(wait=1, warmup=0, active=1)


def test_schedule_yields_wait_then_warmup_then_active():
    step = schedule(wait=1, warmup=1, active=2)
    actions = [step(index) for index in range(8)]
    assert [action.value for action in actions] == [
        "none",
        "warmup",
        "record",
        "record_and_save",
        "none",
        "warmup",
        "record",
        "record_and_save",
    ]


def test_schedule_repeat_bounds_the_number_of_cycles():
    step = schedule(wait=1, warmup=1, active=2, repeat=1)
    actions = [step(index).value for index in range(6)]
    assert actions == ["none", "warmup", "record", "record_and_save", "none", "none"]


def test_schedule_skip_first_prefixes_inactive_steps():
    step = schedule(wait=1, warmup=1, active=2, skip_first=2)
    actions = [step(index).value for index in range(6)]
    assert actions == ["none", "none", "none", "warmup", "record", "record_and_save"]


def test_schedule_skip_first_wait_omits_the_initial_wait():
    step = schedule(wait=1, warmup=1, active=2, skip_first_wait=1)
    actions = [step(index).value for index in range(6)]
    assert actions == ["warmup", "record", "record_and_save", "none", "warmup", "record"]


def test_profiler_action_values_are_stable_spellings():
    assert ProfilerAction.NONE.value == "none"
    assert ProfilerAction.WARMUP.value == "warmup"
    assert ProfilerAction.RECORD.value == "record"


# ---------------------------------------------------------------------------
# python sampling
# ---------------------------------------------------------------------------


def test_sample_interval_defaults_to_five_ms(monkeypatch):
    monkeypatch.delenv("TP_PROFILER_SAMPLE_MS", raising=False)
    assert python_tracer.sample_interval_ms() == 5.0


def test_sample_interval_reads_the_environment(monkeypatch):
    monkeypatch.setenv("TP_PROFILER_SAMPLE_MS", "12.5")
    assert python_tracer.sample_interval_ms() == 12.5


def test_sample_interval_ignores_invalid_or_nonpositive_values(monkeypatch):
    monkeypatch.setenv("TP_PROFILER_SAMPLE_MS", "not-a-number")
    assert python_tracer.sample_interval_ms() == 5.0
    monkeypatch.setenv("TP_PROFILER_SAMPLE_MS", "-3")
    assert python_tracer.sample_interval_ms() == 5.0


def test_tick_records_the_current_call_chain():
    sampler = python_tracer.PySampler(lambda: True)
    sampler._tick()
    assert sampler.samples
    _timestamp, _tid, chain = sampler.samples[0]
    assert chain
    assert all(":" in frame and "(" in frame for frame in chain)


def test_sampler_collects_samples_on_its_thread(monkeypatch):
    monkeypatch.setattr(python_tracer, "sample_interval_ms", lambda: 1.0)
    sampler = python_tracer.PySampler(lambda: True)
    sampler.start()
    try:
        time.sleep(0.05)
    finally:
        sampler.stop()
    assert sampler.samples


def test_sampler_start_and_stop_are_idempotent(monkeypatch):
    monkeypatch.setattr(python_tracer, "sample_interval_ms", lambda: 100.0)
    sampler = python_tracer.PySampler(lambda: True)
    sampler.start()
    sampler.start()
    sampler.stop()
    sampler.stop()
    assert sampler._thread is None


def test_sampler_skips_ticks_when_not_running(monkeypatch):
    monkeypatch.setattr(python_tracer, "sample_interval_ms", lambda: 1.0)
    sampler = python_tracer.PySampler(lambda: False)
    sampler.start()
    try:
        time.sleep(0.04)
    finally:
        sampler.stop()
    assert sampler.samples == []


# ---------------------------------------------------------------------------
# annotation handles
# ---------------------------------------------------------------------------


def test_record_function_records_a_user_span():
    with tp_prof.profile() as prof:
        with tp_prof.record_function("named span"):
            tp.ones(2) + tp.ones(2)
    assert any(
        name == "named span" and kind == "u" for name, kind, *_ in prof.events
    )


def test_record_function_coerces_the_name_to_text():
    with tp_prof.profile() as prof:
        with tp_prof.record_function(1234):
            pass
    names = [name for name, *_ in prof.events]
    assert "1234" in names


def test_record_function_accepts_an_argument_summary():
    with tp_prof.profile() as prof:
        with tp_prof.record_function("annotated", "1, 2, 3"):
            pass
    assert any(name == "annotated" and kind == "u" for name, kind, *_ in prof.events)


def test_record_function_rejects_reentry():
    handle = tp_prof.record_function("once")
    with tp_prof.profile():
        with handle:
            with pytest.raises(RuntimeError, match="not reentrant"):
                handle.__enter__()


def test_record_function_works_as_a_decorator():
    @tp_prof.record_function("decorated")
    def work():
        return 7

    with tp_prof.profile() as prof:
        assert work() == 7
    assert any(name == "decorated" for name, *_ in prof.events)


def test_record_function_outside_a_session_is_inert():
    with tp_prof.record_function("idle"):
        value = tp.ones(3)
    assert value.shape == (3,)


def test_manual_enter_and_exit_balance():
    with tp_prof.profile() as prof:
        span = _record_function_enter("manual")
        _record_function_exit(span)
        tp.ones(2)
    assert [name for name, kind, *_ in prof.events if kind == "u"] == ["manual"]


def test_nested_manual_spans_are_both_recorded():
    with tp_prof.profile() as prof:
        outer = _record_function_enter("outer")
        inner = _record_function_enter("inner")
        _record_function_exit(inner)
        _record_function_exit(outer)
    names = [name for name, kind, *_ in prof.events if kind == "u"]
    assert names == ["outer", "inner"]


# ---------------------------------------------------------------------------
# profile context options
# ---------------------------------------------------------------------------


def test_profile_is_not_reentrant():
    prof = tp_prof.profile()
    prof.__enter__()
    try:
        with pytest.raises(RuntimeError, match="not reentrant"):
            prof.__enter__()
    finally:
        prof.__exit__(None, None, None)


def test_profile_disabled_records_nothing():
    with tp_prof.profile(enabled=False) as prof:
        tp.ones(2) + tp.ones(2)
    assert prof.enabled is False
    assert len(prof.events) == 0


def test_flop_capture_implies_shape_capture():
    prof = tp_prof.profile(with_flops=True)
    assert prof.with_flops is True
    assert prof.record_shapes is True


def test_supported_activities_contains_cpu():
    assert tp_prof.ProfilerActivity.CPU in tp_prof.supported_activities()


def test_current_action_is_none_without_a_schedule():
    with tp_prof.profile() as prof:
        assert prof.current_action is None


def test_step_without_a_schedule_is_a_noop():
    with tp_prof.profile() as prof:
        assert prof.step() is None
        tp.ones(1)
    assert len(prof.events) > 0


def test_step_outside_the_context_is_rejected():
    prof = tp_prof.profile(schedule=schedule(wait=1, warmup=1, active=1))
    with pytest.raises(RuntimeError, match="outside its context"):
        prof.step()


def test_scheduled_profile_only_records_active_steps():
    notified = []
    prof_schedule = schedule(wait=1, warmup=1, active=1)
    with tp_prof.profile(
        schedule=prof_schedule, on_trace_ready=lambda p: notified.append(p)
    ) as prof:
        for _ in range(4):
            tp.ones(2) + tp.ones(2)
            prof.step()
    assert len(prof.events) > 0
    assert notified == [prof]


def test_export_stacks_requires_stack_capture(tmp_path):
    with tp_prof.profile() as prof:
        tp.ones(2)
    with pytest.raises(AssertionError, match="with_stack"):
        prof.export_stacks(tmp_path / "stacks.txt")


def test_group_by_shape_requires_shapes():
    with tp_prof.profile() as prof:
        tp.ones(2)
    with pytest.raises(ValueError, match="No shapes recorded"):
        prof.key_averages(group_by_input_shape=True)


def test_printing_a_session_renders_a_table():
    with tp_prof.profile() as prof:
        tp.ones(2) + tp.ones(2)
    rendered = str(prof)
    assert "Name" in rendered
    assert "Self CPU" in rendered


def test_total_average_and_self_total_are_consistent():
    with tp_prof.profile() as prof:
        tp.ones(2) + tp.ones(2)
    total = prof.total_average()
    assert total.name == "Total"
    assert total.self_cpu_time_total == pytest.approx(prof.self_cpu_time_total)


# ---------------------------------------------------------------------------
# tensorboard export
# ---------------------------------------------------------------------------


def test_tensorboard_handler_writes_one_trace(tmp_path):
    with tp_prof.profile() as prof:
        tp.ones(2)
    handler = tp_prof.tensorboard_trace_handler(str(tmp_path), worker_name="worker")
    handler(prof)
    files = [name for name in os.listdir(tmp_path) if name.endswith(".pt.trace.json")]
    assert len(files) == 1
    assert files[0].startswith("worker.")


def test_tensorboard_handler_can_compress(tmp_path):
    with tp_prof.profile() as prof:
        tp.ones(2)
    bp_handler = tp_prof.tensorboard_trace_handler(
        str(tmp_path), worker_name="worker", use_gzip=True
    )
    bp_handler(prof)
    files = os.listdir(tmp_path)
    assert len(files) == 1 and files[0].endswith(".pt.trace.json.gz")
    with gzip.open(tmp_path / files[0], "rt") as handle:
        document = json.load(handle)
    assert "traceEvents" in document


def test_export_tensorboard_trace_returns_the_written_path(tmp_path):
    with tp_prof.profile() as prof:
        tp.ones(2)
    output = prof.export_tensorboard_trace(str(tmp_path), run_name="run")
    assert os.path.exists(output)
    assert os.path.basename(output).startswith("run.")


# ---------------------------------------------------------------------------
# chrome trace document
# ---------------------------------------------------------------------------


def test_trace_document_has_metadata_and_trailing_marker(tmp_path):
    document = write_trace(
        tmp_path / "trace.json", [event("add", start_ns=10, end_ns=20)]
    )
    names = [item.get("name") for item in document["traceEvents"]]
    assert "process_name" in names
    assert "process_labels" in names
    assert "Record Window End" in names


def test_trace_categories_follow_event_kind(tmp_path):
    document = write_trace(
        tmp_path / "trace.json",
        [event("op"), event("span", kind="u"), event("back", kind="b")],
    )
    categories = {
        item["name"]: item["cat"]
        for item in document["traceEvents"]
        if item.get("ph") == "X"
    }
    assert categories["op"] == "cpu_op"
    assert categories["span"] == "user_annotation"
    assert categories["back"] == "backward"


def test_torch_compatible_export_remaps_backward_spans(tmp_path):
    document = write_trace(
        tmp_path / "trace.json", [event("back", kind="b")], torch_compat=True
    )
    categories = {
        item["name"]: item["cat"]
        for item in document["traceEvents"]
        if item.get("ph") == "X"
    }
    assert categories["back"] == "user_annotation"


def test_trace_records_shapes_and_call_site(tmp_path):
    document = write_trace(
        tmp_path / "trace.json",
        [
            event(
                "add",
                shapes=[[2, 3]],
                dtypes=[8],
                site="model.py:12",
            )
        ],
    )
    row = next(item for item in document["traceEvents"] if item.get("name") == "add")
    assert row["args"]["Input Dims"] == [[2, 3]]
    assert row["args"]["Input type"] == ["float32"]
    assert row["args"]["Call site"] == "model.py:12"


def test_trace_records_output_allocation(tmp_path):
    document = write_trace(
        tmp_path / "trace.json", [event("add", out_bytes=64)]
    )
    row = next(item for item in document["traceEvents"] if item.get("name") == "add")
    assert row["args"]["Output alloc (bytes)"] == 64


def test_torch_compatible_document_carries_schema_fields(tmp_path):
    document = write_trace(
        tmp_path / "trace.json",
        [event("add", shapes=[[1]], stack=["frame"])],
        torch_compat=True,
    )
    assert document["schemaVersion"] == 1
    assert document["displayTimeUnit"] == "ms"
    assert document["record_shapes"] is True
    assert document["with_stack"] is True
    assert document["baseTimeNanoseconds"] == 0


def test_export_accepts_a_gzip_suffix(tmp_path):
    path = tmp_path / "trace.json.gz"
    util.EventList([event("add")], base_ns=0).export_chrome_trace(path)
    with gzip.open(path, "rt") as handle:
        document = json.load(handle)
    assert "traceEvents" in document


def test_gpu_work_gets_its_own_process_lane(tmp_path):
    gpu = ("kernel", "k", 100, 900, 0, 3, 11, 0, 1, 0, 0, 0, 0)
    document = write_trace(tmp_path / "trace.json", [event("op", start_ns=0)], gpu_activities=[gpu])
    gpu_rows = [
        item
        for item in document["traceEvents"]
        if item.get("ph") == "X" and item.get("cat") == "kernel"
    ]
    assert len(gpu_rows) == 1
    assert gpu_rows[0]["pid"] >= 1_000_000
    assert gpu_rows[0]["args"]["correlation"] == 11


def test_gpu_work_flows_from_its_launching_operation(tmp_path):
    # External id 0 names the first span in the list, so a flow joins them.
    gpu = ("kernel", "k", 100, 900, 0, 3, 11, 0, 1, 0, 0, 0, 0)
    document = write_trace(
        tmp_path / "trace.json",
        [event("op", start_ns=0, end_ns=100)],
        gpu_activities=[gpu],
    )
    flows = [item for item in document["traceEvents"] if item.get("ph") in ("s", "f")]
    assert len(flows) == 2
    assert {item["id"] for item in flows} == {11}


def test_memory_events_render_as_annotations(tmp_path):
    memory = [(50, 1, 1024, True, False, 0, 0, 1)]
    document = write_trace(
        tmp_path / "trace.json", [event("op")], mem_events=memory
    )
    row = next(
        item for item in document["traceEvents"] if item.get("name") == "[memory]"
    )
    assert row["args"]["Bytes"] == 1024
    assert row["args"]["Allocation Type"] == "alloc"
    assert row["args"]["Device"] == "cpu"


def test_sample_points_render_as_instant_events(tmp_path):
    samples = [(25, 99, ["frame.py:1 (work)", "caller.py:2 (run)"])]
    document = write_trace(
        tmp_path / "trace.json", [event("op")], samples=samples
    )
    row = next(
        item for item in document["traceEvents"] if item.get("cat") == "python_function"
    )
    assert row["ph"] == "i"
    assert row["args"]["stack"][0] == "frame.py:1 (work)"


def test_empty_recording_still_writes_a_document(tmp_path):
    document = write_trace(tmp_path / "trace.json", [])
    assert document["traceEvents"]
    assert document["displayTimeUnit"] == "ns"


# ---------------------------------------------------------------------------
# distributed merge
# ---------------------------------------------------------------------------


def test_merge_offsets_each_rank_into_its_own_range(tmp_path):
    paths = []
    for rank in range(2):
        path = tmp_path / f"rank{rank}.json"
        doc = write_trace(path, [event("op")], torch_compat=True)
        doc["distributedInfo"] = {"rank": rank, "world_size": 2}
        with open(path, "w") as handle:
            json.dump(doc, handle)
        paths.append(path)

    merged_path = tmp_path / "merged.json"
    assert tp_prof.merge_distributed_traces(paths, merged_path) == str(merged_path)
    with open(merged_path) as handle:
        merged = json.load(handle)
    assert merged["distributedInfo"]["merged_ranks"] == [0, 1]
    assert merged["traceName"] == str(merged_path)
    pids = {
        item["pid"]
        for item in merged["traceEvents"]
        if item.get("ph") == "X"
    }
    assert pids == {0, 10_000_000}


# ---------------------------------------------------------------------------
# memory summaries
# ---------------------------------------------------------------------------


def test_allocator_summary_totals_peak_and_balance():
    events = [
        (10, 1, 100, True, False, 0, 0, 1),
        (20, 2, 40, True, False, 0, 0, 1),
        (30, 3, 60, False, False, 0, 0, 1),
    ]
    total, peak, timeline = memory_prof.allocator_memory_summary(events)
    assert total == 140
    assert peak == 140
    assert timeline == [
        (10, 100, "alloc"),
        (20, 40, "alloc"),
        (30, 60, "free"),
    ]


def test_allocator_summary_never_reports_negative_live_bytes():
    total, peak, _timeline = memory_prof.allocator_memory_summary(
        [(10, 1, 32, False, False, 0, 0, 1)]
    )
    assert total == 0
    assert peak == 0


def test_memory_timeline_writes_live_totals(tmp_path):
    events = [
        (10, 1, 100, True, False, 0, 0, 1),
        (20, 2, 40, True, False, 0, 0, 1),
    ]
    path = tmp_path / "timeline.csv"
    rows = memory_prof.export_memory_timeline(events, path)
    assert rows == [(10, "cpu", 100), (20, "cpu", 140)]
    text = path.read_text()
    assert text.startswith("timestamp_ns,device,allocated_bytes")
    assert "20,cpu,140" in text


def test_factory_summary_counts_only_factory_events_with_bytes():
    events = [
        event("empty", start_ns=5, out_bytes=64),
        event("randn_like", start_ns=6, out_bytes=16),
        event("add", start_ns=7, out_bytes=256),
        event("ones", start_ns=8, out_bytes=0),
    ]
    total, peak, timeline = memory_prof.factory_memory_summary(events)
    assert total == 80
    assert peak == 80
    assert [name for _ts, _nbytes, name in timeline] == ["empty", "randn_like"]


def test_memory_summary_prefers_exact_allocator_records():
    memory = [(10, 1, 100, True, False, 0, 0, 1)]
    events = [event("empty", out_bytes=999)]
    assert memory_prof.memory_summary(memory, events) == (
        100,
        100,
        [(10, 100, "alloc")],
    )


def test_memory_summary_falls_back_to_factory_volume():
    events = [event("empty", start_ns=5, out_bytes=64)]
    assert memory_prof.memory_summary([], events) == (64, 64, [(5, 64, "empty")])


# ---------------------------------------------------------------------------
# event containers
# ---------------------------------------------------------------------------


def test_appending_invalidates_the_cached_function_events():
    events = util.EventList([event("add", end_ns=100)])
    first = events.function_events
    events.append(event("mul", start_ns=100, end_ns=200))
    second = events.function_events
    assert first is not second
    assert len(second) == 2


def test_clearing_invalidates_the_cached_function_events():
    events = util.EventList([event("add")])
    assert len(events.function_events) == 1
    events.clear()
    assert events.function_events == []


def test_event_list_is_callable_as_its_function_events():
    events = util.EventList([event("add")])
    assert events() == events.function_events


def test_empty_event_list_renders_nothing():
    assert str(util.EventList([])) == ""


def test_event_list_string_is_its_table():
    events = util.EventList([event("add", end_ns=1000)])
    assert str(events) == events.table()


def test_device_time_by_span_is_cached():
    events = util.EventList([event("add")])
    assert events.device_time_by_span is events.device_time_by_span


def test_self_times_excludes_nested_children():
    own = util.self_times(
        [event("parent", start_ns=0, end_ns=100), event("child", start_ns=10, end_ns=30)]
    )
    assert own == [80, 20]


def test_key_averages_groups_repeated_names():
    events = util.EventList(
        [
            event("add", end_ns=100),
            event("add", start_ns=100, end_ns=300),
            event("mul", start_ns=300, end_ns=350),
        ]
    )
    table = events.key_averages()
    rows = {row.name: row for row in table}
    assert rows["add"].count == 2
    assert rows["add"].total_us == pytest.approx(0.3)
    assert rows["mul"].count == 1


def test_key_averages_can_group_by_input_shape():
    events = util.EventList(
        [
            event("add", end_ns=100, shapes=[[2, 3]]),
            event("add", end_ns=200, shapes=[[4, 5]]),
        ]
    )
    table = events.key_averages(group_by_input_shape=True)
    assert [(row.name, row.count) for row in table] == [("add", 1), ("add", 1)]


def test_key_averages_can_group_by_stack_suffix():
    events = util.EventList(
        [
            event("add", end_ns=100, stack=["outer", "inner"]),
            event("add", end_ns=200, stack=["other", "outer"]),
        ]
    )
    table = events.key_averages(group_by_stack_n=1)
    assert [row.count for row in table] == [1, 1]


def test_key_averages_rejects_unknown_sort_keys():
    events = util.EventList([event("add")])
    with pytest.raises(ValueError, match="unsupported sort_by"):
        events.key_averages().sort("not-a-column")


def test_key_averages_sorts_by_name_when_asked():
    events = util.EventList(
        [
            event("zeta", end_ns=100),
            event("alpha", end_ns=200),
        ]
    )
    table = events.key_averages()
    table.sort("name")
    assert [row.name for row in table] == ["alpha", "zeta"]


def test_key_averages_total_average_sums_every_row():
    events = util.EventList(
        [event("add", end_ns=100), event("mul", end_ns=200)]
    )
    total = events.key_averages().total_average()
    assert total.name == "Total"
    assert total.count == 2
    assert total.total_us == pytest.approx(0.3)


def test_device_kernel_table_aggregates_repeated_launches():
    activities = [
        ("kernel", "k", 0, 1000, 0, 1, 1, 0, 1, 0, 0, 0, 0),
        ("kernel", "k", 2000, 2500, 0, 1, 2, 0, 1, 0, 0, 0, 0),
        ("copy", "m", 3000, 3200, 0, 1, 3, 0, 1, 0, 64, 1, 0),
    ]
    table = util._DeviceKernelTable(activities)
    rows = {row.name: row for row in table}
    assert rows["kernel"].count == 2
    assert rows["kernel"].cuda_time_total == pytest.approx(1.5)
    assert rows["copy"].kind == "m"


def test_function_event_exposes_times_and_device_total():
    span = util.FunctionEvent(event("add", end_ns=2000, gpu_ms=0.5))
    assert span.cpu_time == pytest.approx(2.0)
    assert span.cuda_time_total == pytest.approx(500.0)
    assert "add" in repr(span)


def test_function_event_avg_derives_per_call_values():
    row = util.FunctionEventAvg("add", "o", 2, 10, 5, 15, None, cuda_us=100)
    assert row.avg_us == pytest.approx(0.01)
    assert row.min_us == pytest.approx(0.005)
    assert row.max_us == pytest.approx(0.015)
    assert row.total_us == pytest.approx(0.02)
    assert row.device_time == pytest.approx(50.0)


def test_interval_is_a_value_object():
    assert util.Interval(1.0, 2.0) == util.Interval(1.0, 2.0)
    with pytest.raises(Exception):
        util.Interval(1.0, 2.0).start = 3.0


def test_export_stacks_folds_identical_stacks(tmp_path):
    events = util.EventList(
        [
            event("add", end_ns=1000, stack=["outer", "inner"]),
            event("add", end_ns=2000, stack=["outer", "inner"]),
        ]
    )
    path = tmp_path / "stacks.txt"
    folded = events.export_stacks(path)
    assert folded["inner;outer"] == pytest.approx(2.0)
    assert path.read_text().strip().startswith("inner;outer")


def test_export_stacks_rejects_an_unsupported_metric(tmp_path):
    events = util.EventList([event("add", stack=["frame"])])
    with pytest.raises(ValueError, match="unsupported stack metric"):
        events.export_stacks(tmp_path / "stacks.txt", metric="bogus")


# ---------------------------------------------------------------------------
# device records
# ---------------------------------------------------------------------------


def test_device_activity_reports_kind_and_duration():
    record = util.DeviceActivity(("kernel", "k", 100, 500, 0, 3, 42, 0, 1, 0, 0, 0, 0))
    assert record.name() == "kernel"
    assert record.correlation_id() == 42
    assert record.duration_us() == pytest.approx(0.4)
    assert record.activity_type() == "gpu_kernel"
    assert record.device_type() == tp.DeviceType.CUDA


@pytest.mark.parametrize(
    ("kind", "activity_type"),
    [("m", "gpu_memcpy"), ("s", "gpu_memcpy"), ("r", "cuda_runtime"), ("d", "cuda_driver")],
)
def test_device_activity_maps_record_kinds(kind, activity_type):
    record = util.DeviceActivity((kind, kind, 0, 10, 0, 0, 1, 0, 1, 0, 0, 0, 0))
    assert record.activity_type() == activity_type


def test_device_activity_resolves_the_launching_slot():
    record = util.DeviceActivity(
        ("kernel", "k", 0, 10, 0, 0, 11, 7, 1, 0, 0, 0, 0),
        launch_to_slot={7: 3},
    )
    assert record.linked_correlation_id() == 7
    assert record.op_slot() == 7


def test_device_activity_without_a_launch_has_no_slot():
    record = util.DeviceActivity(
        ("kernel", "k", 0, 10, 0, 0, 11, util.DeviceActivity.NO_EXTERNAL_ID, 1, 0, 0, 0, 0),
        launch_to_slot={11: 4},
    )
    assert record.linked_correlation_id() == 4
    assert record.op_slot() == 4


def test_device_activities_wraps_each_record():
    wrapped = util.device_activities(
        [("kernel", "k", 0, 10, 0, 0, 1, 0, 1, 0, 0, 0, 0)]
    )
    assert len(wrapped) == 1
    assert isinstance(wrapped[0], util.DeviceActivity)


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------


def test_format_time_picks_a_readable_unit():
    assert util._format_time(0.5) == "0.500us"
    assert util._format_time(1500.0) == "1.500ms"
    assert util._format_time(2_500_000.0) == "2.500s"


def test_format_time_share_handles_empty_and_nonempty_totals():
    assert util._format_time_share(1.0, 4.0) == "25.00%"
    assert util._format_time_share(0.0, 0.0) == "NaN"
    assert util._format_time_share(1.0, 0.0) == "inf%"


def test_format_memory_picks_a_readable_unit():
    assert util._format_memory(0) == "0 B"
    assert util._format_memory(2048) == "2.00 KB"
    assert util._format_memory(5 * 1024 * 1024) == "5.00 MB"
    assert util._format_memory(2 * 1024**3) == "2.00 GB"


def test_auto_scale_flops_chooses_a_unit():
    assert util._auto_scale_flops(1) == (1.0, "FLOPs")
    assert util._auto_scale_flops(1500) == (0.001, "KFLOPs")
    assert util._auto_scale_flops(10**9) == (1e-09, "GFLOPs")


def test_override_time_unit_honours_the_requested_unit():
    assert util._override_time_unit(1500.0, "1.500ms", "us") == "1500.000us"
    assert util._override_time_unit(1500.0, "1.500ms", None) == "1.500ms"
    with pytest.raises(ValueError, match="unsupported time_unit"):
        util._override_time_unit(1.0, "1us", "ns")


def test_trim_path_keeps_the_end_of_a_long_location():
    assert util._trim_path("abc", 5) == "abc"
    assert util._trim_path("abcdefghij", 5) == "...ij"


def test_demangle_ignores_plain_names():
    assert util._demangle_all(["add", "mul"]) == {}


def test_device_label_defaults_and_reads_the_first_event():
    assert util._device_label([]) == "CUDA"
    span = util.FunctionEvent(event("add"))
    span.use_device = "mps"
    assert util._device_label([span]) == "MPS"


def test_dtype_name_converts_a_native_dtype_code():
    assert prof_utils.dtype_name(8) == "float32"
    assert prof_utils.dtype_name(None) is None


def test_event_gpu_us_reads_the_device_column():
    assert prof_utils.event_gpu_us(event("add")) == 0.0
    assert prof_utils.event_gpu_us(event("add", gpu_ms=0.5)) == pytest.approx(500.0)


def test_rank_world_reads_environment_variables(monkeypatch):
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "8")
    assert prof_utils.rank_world() == (3, 8)


def test_rank_world_ignores_unparseable_values(monkeypatch):
    monkeypatch.setenv("RANK", "not-a-rank")
    assert prof_utils.rank_world() == (None, None)
