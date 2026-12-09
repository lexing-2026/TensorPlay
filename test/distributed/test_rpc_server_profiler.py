"""Server-side process-global profiling event collection."""

import pytest

from tensorplay.distributed.rpc import server_process_global_profiler as profiler


@pytest.fixture
def clean_events(monkeypatch):
    monkeypatch.setattr(profiler, "_events", [])
    return profiler._events


def test_an_event_reports_cpu_time_in_microseconds():
    event = profiler._Event("forward", 1.0, 1.002, "rank0", "rank1")

    assert event.cpu_time_total == pytest.approx(2000.0)


def test_a_summary_averages_over_its_event_count():
    summary = profiler._EventSummary("forward", 4, 2000.0)

    assert summary.self_cpu_time_total == 2000.0
    assert summary.cpu_time_avg == 500.0


def test_a_summary_without_events_has_a_zero_average():
    assert profiler._EventSummary("forward", 0, 0.0).cpu_time_avg == 0.0


def test_events_are_averaged_by_name_in_sorted_order(clean_events):
    events = profiler._EventList(
        [
            profiler._Event("send", 0.0, 0.001, "a", "b"),
            profiler._Event("recv", 0.0, 0.002, "b", "a"),
            profiler._Event("recv", 0.0, 0.003, "b", "a"),
        ]
    )

    summaries = events.key_averages()

    assert [summary.key for summary in summaries] == ["recv", "send"]
    assert summaries[0].count == 2
    assert summaries[0].cpu_time_total == pytest.approx(5000.0)
    assert summaries[1].count == 1
    assert summaries[1].cpu_time_total == pytest.approx(1000.0)


def test_a_table_lists_one_row_per_name(clean_events):
    events = profiler._EventList(
        [
            profiler._Event("send", 0.0, 0.001, "a", "b"),
            profiler._Event("recv", 0.0, 0.002, "b", "a"),
        ]
    )

    assert events.table().splitlines() == [
        "recv\t1\t2000.000",
        "send\t1\t1000.000",
    ]


def test_recording_appends_an_event(clean_events):
    profiler._record_server_event("forward", 0.0, 0.5, "a", "b")

    assert len(clean_events) == 1
    assert clean_events[0].name == "forward"
    assert clean_events[0].caller == "a"
    assert clean_events[0].destination == "b"


def test_a_disabled_profile_is_inert(clean_events):
    profiler._record_server_event("forward", 0.0, 0.5, "a", "b")
    profile = profiler._server_process_global_profile(enabled=False)

    with profile as entered:
        assert entered is None
        profiler._record_server_event("backward", 0.0, 0.5, "b", "a")

    assert profile.function_events == []
    assert profile.process_global_function_events == []
    assert len(clean_events) == 2


def test_an_enabled_profile_collects_only_new_events(clean_events):
    profiler._record_server_event("before", 0.0, 0.1, "a", "b")
    profile = profiler._server_process_global_profile()

    with profile as entered:
        assert entered is profile
        assert profile.entered is True
        profiler._record_server_event("during", 0.0, 0.2, "b", "a")

    assert [event.name for event in profile.function_events] == ["during"]
    assert profile.process_global_function_events == [
        list(profile.function_events)
    ]
    assert profile.entered is False


def test_a_body_error_is_not_swallowed(clean_events):
    profile = profiler._server_process_global_profile()

    with pytest.raises(RuntimeError, match="boom"):
        with profile:
            profiler._record_server_event("failed", 0.0, 0.1, "a", "b")
            raise RuntimeError("boom")

    assert [event.name for event in profile.function_events] == ["failed"]
    assert profile.entered is False


def test_a_profile_cannot_be_reentered(clean_events):
    profile = profiler._server_process_global_profile()

    with profile:
        with pytest.raises(RuntimeError, match="not reentrant"):
            with profile:
                pass


def test_profile_flags_are_recorded():
    profile = profiler._server_process_global_profile(
        use_cuda=True, record_shapes=True, profile_memory=True
    )

    assert profile.enabled is True
    assert profile.use_cuda is True
    assert profile.record_shapes is True
    assert profile.profile_memory is True
