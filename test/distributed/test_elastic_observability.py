"""Event records, metric plumbing and worker failure reporting."""

import json
import logging
import os
import signal
from collections import defaultdict

import pytest

from tensorplay.distributed.elastic.events import handlers as event_handlers
from tensorplay.distributed.elastic.events.api import (
    Event,
    EventSource,
    NodeState,
    RdzvEvent,
)
from tensorplay.distributed.elastic.metrics import api as metrics
from tensorplay.distributed.elastic.multiprocessing.errors import (
    ChildFailedError,
    ProcessFailure,
    SignalException,
    _write_error_file,
    record,
)
from tensorplay.distributed.elastic.multiprocessing.errors import handlers as error_handlers
from tensorplay.distributed.elastic.multiprocessing.errors.error_handler import ErrorHandler


class _LogCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def capture_logs(monkeypatch, name):
    logger = logging.getLogger(name)
    monkeypatch.setattr(logger, "level", logging.INFO)
    handler = _LogCapture()
    logger.addHandler(handler)
    monkeypatch.setattr(logger, "handlers", [*logger.handlers, handler])
    return handler


# --- event records ---------------------------------------------------------


def test_an_event_gets_a_timestamp_and_empty_metadata():
    event = Event(name="RUNNING", source=EventSource.AGENT)

    assert event.event_type == "RUNNING"
    assert event.created > 0
    assert event.metadata == {}


def test_a_source_is_required():
    with pytest.raises(TypeError, match="source is required"):
        Event(name="RUNNING")


def test_a_source_name_is_coerced_to_the_enum():
    assert Event(name="x", source="WORKER").source is EventSource.WORKER


def test_positional_events_accept_source_first():
    event = Event(EventSource.AGENT, "RUNNING", {"rank": 0})

    assert event.name == "RUNNING"
    assert event.source is EventSource.AGENT
    assert event.metadata == {"rank": 0}


def test_positional_events_accept_name_first():
    event = Event("RUNNING", EventSource.WORKER, 5, {"rank": 1})

    assert event.name == "RUNNING"
    assert event.source is EventSource.WORKER
    assert event.timestamp == 5
    assert event.metadata == {"rank": 1}


def test_metadata_is_copied():
    metadata = {"rank": 1}
    event = Event(name="x", source=EventSource.AGENT, metadata=metadata)

    metadata["rank"] = 2

    assert event.metadata == {"rank": 1}


def test_an_event_round_trips_through_json():
    event = Event(
        name="FAILED",
        source=EventSource.WORKER,
        timestamp=99,
        metadata={"rank": 1, "reason": "oom", "ok": False},
    )

    restored = Event.deserialize(event.serialize())

    assert restored.name == "FAILED"
    assert restored.source is EventSource.WORKER
    assert restored.timestamp == 99
    assert restored.metadata == event.metadata


def test_deserializing_an_event_is_a_no_op():
    event = Event(name="x", source=EventSource.AGENT)

    assert Event.deserialize(event) is event


def test_malformed_event_json_is_rejected():
    with pytest.raises(json.JSONDecodeError):
        Event.deserialize("{not json")


# --- rendezvous events -----------------------------------------------------


def test_a_rendezvous_event_has_defaults():
    event = RdzvEvent()

    assert event.name == ""
    assert event.node_state is NodeState.RUNNING
    assert event.pid == 0
    assert event.local_id is None
    assert event.created > 0


def test_a_rendezvous_id_becomes_the_name_when_unnamed():
    event = RdzvEvent(rendezvous_id="rdzv-1")

    assert event.name == "rdzv-1"
    assert event.rendezvous_id == "rdzv-1"


def test_an_explicit_name_wins_over_the_rendezvous_id():
    event = RdzvEvent(name="named", rendezvous_id="ignored")

    assert event.name == "named"
    assert event.rendezvous_id == "named"


def test_a_local_rank_feeds_the_local_id():
    event = RdzvEvent(local_rank=3)

    assert event.local_id == 3
    assert event.local_rank == 3


def test_a_state_name_is_coerced_to_the_enum():
    assert RdzvEvent(node_state="FAILED").node_state is NodeState.FAILED


def test_positional_rendezvous_events_map_the_documented_fields():
    event = RdzvEvent("run", "message", NodeState.FAILED, "host", 12, "ep", 0, 2)

    assert event.run_id == "run"
    assert event.message == "message"
    assert event.node_state is NodeState.FAILED
    assert event.hostname == "host"
    assert event.pid == 12
    assert event.master_endpoint == "ep"
    assert event.rank == 0
    assert event.local_id == 2


def test_a_rendezvous_event_round_trips_through_json():
    event = RdzvEvent(
        run_id="run-1",
        message="attempting",
        node_state=NodeState.STARTING,
        hostname="host",
        pid=7,
        master_endpoint="host:29400",
        rank=1,
        local_rank=1,
        error_trace="trace",
    )

    restored = RdzvEvent.deserialize(event.serialize())

    assert restored.run_id == "run-1"
    assert restored.message == "attempting"
    assert restored.node_state is NodeState.STARTING
    assert restored.rank == 1
    assert restored.local_id == 1
    assert restored.error_trace == "trace"


def test_a_legacy_rendezvous_payload_is_upgraded():
    payload = {
        "rendezvous_id": "old",
        "run_id": "run",
        "local_rank": 2,
        "node_state": "SUCCEEDED",
    }

    restored = RdzvEvent.deserialize(json.dumps(payload))

    assert restored.name == "old"
    assert restored.local_id == 2
    assert restored.node_state is NodeState.SUCCEEDED


def test_the_string_form_is_serialized_json():
    event = RdzvEvent(run_id="run")

    assert json.loads(str(event))["run_id"] == "run"


# --- event handlers --------------------------------------------------------


@pytest.fixture
def isolated_event_handlers(monkeypatch):
    monkeypatch.setattr(event_handlers, "_event_handlers", {})
    return event_handlers


def test_the_default_handler_discards_events(isolated_event_handlers):
    handler = isolated_event_handlers.get_logging_handler()

    assert isinstance(handler, isolated_event_handlers.NullEventHandler)
    assert handler.record(Event(name="x", source=EventSource.AGENT)) is None


def test_the_console_handler_logs_json(isolated_event_handlers, monkeypatch):
    capture = capture_logs(monkeypatch, "tp_elastic_events")
    handler = isolated_event_handlers.get_logging_handler("console")
    event = Event(name="RUNNING", source=EventSource.AGENT, metadata={"rank": 3})

    handler.record(event)

    payload = json.loads(capture.messages[-1])
    assert payload["source"] == "AGENT"
    assert payload["event_type"] == "RUNNING"
    assert payload["metadata"] == {"rank": 3}


def test_a_registered_handler_is_returned(isolated_event_handlers):
    seen = []

    isolated_event_handlers.register_event_handler("own", seen.append)
    handler = isolated_event_handlers.get_logging_handler("own")

    assert handler.__self__ is seen


def test_a_later_registration_replaces_the_handler(isolated_event_handlers):
    isolated_event_handlers.register_event_handler("own", list.append)
    isolated_event_handlers.register_event_handler("own", set.add)

    assert isolated_event_handlers.get_logging_handler("own") is set.add


def test_the_handler_is_cached(isolated_event_handlers):
    first = isolated_event_handlers.get_logging_handler("console")
    second = isolated_event_handlers.get_logging_handler("console")

    assert first is second


# --- metric data and configuration -----------------------------------------


def test_metric_data_is_a_named_tuple():
    data = metrics.MetricData(1.0, "group", "name", 2.0)

    assert data.timestamp == 1.0
    assert data.group_name == "group"
    assert data.name == "name"
    assert data.value == 2.0


def test_configuration_maps_groups_to_handlers():
    config = metrics.MetricsConfig(cfg={"group": "console"})

    assert config.default_handler == "console"
    assert config.cfg == {"group": "console"}
    assert config.params == {"group": "console"}


def test_the_legacy_params_argument_is_accepted():
    config = metrics.MetricsConfig(
        params={"group": "null", "default_handler": "null"}
    )

    assert config.default_handler == "null"
    assert config.cfg == {"group": "null", "default_handler": "null"}


def test_the_null_handler_discards_metrics():
    assert metrics.NullMetricHandler().emit(metrics.MetricData(0, "g", "n", 1)) is None


def test_the_console_handler_logs_the_metric(monkeypatch):
    capture = capture_logs(monkeypatch, "tp_elastic_metrics")

    metrics.ConsoleMetricHandler().emit(
        metrics.MetricData(0, "g", "latency", 2.5)
    )

    payload = json.loads(capture.messages[-1])
    assert payload["metric_name"] == "latency"
    assert payload["value"] == 2.5


# --- metric streams --------------------------------------------------------


class _Recorder:
    def __init__(self):
        self.data = []

    def emit(self, metric_data):
        self.data.append(metric_data)


def test_a_stream_averages_and_resets_on_flush():
    stream = metrics.MetricStream("g", _Recorder())

    stream.add_value("latency", 1.0)
    stream.add_value("latency", 3.0)

    assert stream.flush() == {"latency": 2.0}
    assert stream.flush() == {}


def test_a_stream_counts_each_metric_separately():
    stream = metrics.MetricStream("g", _Recorder())

    stream.add_value("a", 2.0)
    stream.add_value("b", 10.0)
    stream.add_value("b", 20.0)

    assert stream.flush() == {"a": 2.0, "b": 15.0}


def test_a_legacy_triple_handler_is_supported():
    class _Legacy:
        def __init__(self):
            self.calls = []

        def emit(self, name, value, interval_ms):
            self.calls.append((name, value, interval_ms))

    legacy = _Legacy()
    stream = metrics.MetricStream("g", legacy)

    stream.add_value("count", 1.0)

    assert legacy.calls == [("count", 1.0, 1000)]


def test_a_handler_that_rejects_both_forms_reports_the_first_error():
    class _Broken:
        def emit(self, *args, **kwargs):
            raise TypeError("cannot emit")

    with pytest.raises(TypeError, match="cannot emit"):
        metrics.MetricStream("g", _Broken()).add_value("count", 1.0)


def test_the_window_name_is_used_as_the_group_name():
    stream = metrics.MetricStream("window", _Recorder())

    assert stream.name == "window"
    assert stream.group_name == "window"


# --- metric installation ---------------------------------------------------


@pytest.fixture
def isolated_metrics(monkeypatch):
    monkeypatch.setattr(metrics, "_default_handler", metrics.NullMetricHandler())
    monkeypatch.setattr(
        metrics,
        "_handler_by_group",
        defaultdict(metrics.NullMetricHandler, dict(metrics._handler_by_group)),
    )
    return metrics


def test_a_group_can_be_routed_to_a_handler(isolated_metrics):
    recorder = _Recorder()

    isolated_metrics.configure(recorder, group="mine")

    assert isolated_metrics.getStream("mine").handler is recorder


def test_the_default_handler_applies_to_unknown_groups(isolated_metrics):
    recorder = _Recorder()

    isolated_metrics.configure(recorder)

    assert isolated_metrics.getStream("anything").handler is recorder


def test_initializing_metrics_installs_configured_handlers(isolated_metrics):
    isolated_metrics.initialize_metrics(
        isolated_metrics.MetricsConfig(
            default_handler="console", cfg={"mine": "null"}
        )
    )

    assert isinstance(
        isolated_metrics.getStream("other").handler,
        isolated_metrics.ConsoleMetricHandler,
    )
    assert isinstance(
        isolated_metrics.getStream("mine").handler,
        isolated_metrics.NullMetricHandler,
    )


def test_an_unknown_default_handler_warns_and_disables_metrics(isolated_metrics):
    with pytest.warns(UserWarning, match="Unknown metric handler"):
        isolated_metrics.initialize_metrics(
            isolated_metrics.MetricsConfig(default_handler="missing")
        )

    assert isinstance(
        isolated_metrics.getStream("other").handler,
        isolated_metrics.NullMetricHandler,
    )


def test_put_metric_uses_the_named_group(isolated_metrics):
    recorder = _Recorder()
    isolated_metrics.configure(recorder, group="explicit")

    isolated_metrics.put_metric("count", 1.0, group="explicit")

    assert len(recorder.data) == 1
    assert recorder.data[0].group_name == "explicit"


def test_a_string_interval_is_treated_as_the_group(isolated_metrics):
    recorder = _Recorder()
    isolated_metrics.configure(recorder, group="shorthand")

    isolated_metrics.put_metric("count", 1.0, "shorthand")

    assert recorder.data[0].group_name == "shorthand"


def test_publish_metric_defaults_to_the_legacy_group(isolated_metrics):
    recorder = _Recorder()
    isolated_metrics.configure(recorder, group="torchelastic")

    isolated_metrics.publish_metric(None, "count", 1.0)

    assert recorder.data[0].name == "count"


# --- profiling decorators --------------------------------------------------


def test_the_profiling_decorator_reports_success_and_duration(isolated_metrics):
    recorder = _Recorder()
    isolated_metrics.configure(recorder, group="tp_elastic")

    @isolated_metrics.prof
    def work():
        return 7

    assert work() == 7

    names = [data.name for data in recorder.data]
    assert any(name.endswith(".success") for name in names)
    assert any(name.endswith(".duration.ms") for name in names)


def test_the_profiling_decorator_reports_failure_and_reraises(isolated_metrics):
    recorder = _Recorder()
    isolated_metrics.configure(recorder, group="tp_elastic")

    @isolated_metrics.prof()
    def fail():
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError, match="nope"):
        fail()

    names = [data.name for data in recorder.data]
    assert any(name.endswith(".failure") for name in names)
    assert any(name.endswith(".duration.ms") for name in names)


def test_the_profile_decorator_publishes_through_the_group(isolated_metrics):
    recorder = _Recorder()
    isolated_metrics.configure(recorder, group="compat")

    @isolated_metrics.profile(group="compat")
    def work():
        return 3

    assert work() == 3

    names = [data.name for data in recorder.data]
    assert "work.success" in names
    assert "work.duration.ms" in names


def test_the_profile_decorator_reports_failures(isolated_metrics):
    recorder = _Recorder()
    isolated_metrics.configure(recorder, group="compat")

    @isolated_metrics.profile(group="compat")
    def fail():
        raise ValueError("bad")

    with pytest.raises(ValueError, match="bad"):
        fail()

    assert any(data.name == "fail.failure" for data in recorder.data)


def test_elapsed_time_is_non_negative():
    assert metrics.get_elapsed_time_ms(0) >= 0


def test_a_nested_metric_name_keeps_its_qualname():
    def sample():
        pass

    assert metrics._get_metric_name(sample).endswith("sample")


def test_a_top_level_metric_name_is_prefixed_with_the_module():
    name = metrics._get_metric_name(signal.getsignal)

    assert "." in name


# --- failure records -------------------------------------------------------


def test_a_failure_without_an_error_file_uses_a_generic_message():
    failure = ProcessFailure(local_rank=0, pid=10, exitcode=1)

    assert failure.error_file == "<N/A>"
    assert failure.error_file_data == {"message": "<NONE>"}
    assert "exited with exit code 1" in failure.message
    assert failure.signal_name() == "<N/A>"


def test_a_negative_exit_code_is_reported_as_a_signal():
    failure = ProcessFailure(local_rank=0, pid=10, exitcode=-9)

    assert failure.signal_name() == "SIGKILL"
    assert failure.exit_code == -9
    assert "SIGKILL" in failure.message


def test_a_failure_reads_a_structured_error_file(tmp_path):
    error_file = tmp_path / "error.json"
    error_file.write_text(
        json.dumps(
            {
                "message": {
                    "message": "RuntimeError: boom",
                    "extraInfo": {"timestamp": "1700000000", "py_callstack": "tb"},
                }
            }
        )
    )

    failure = ProcessFailure(local_rank=1, pid=20, exitcode=1, error_file=str(error_file))

    assert failure.message == {
        "message": "RuntimeError: boom",
        "extraInfo": {"timestamp": "1700000000", "py_callstack": "tb"},
    }
    assert failure.timestamp == 1700000000
    assert failure.timestamp_isoformat().startswith("2023")


def test_a_plain_message_error_file_is_accepted(tmp_path):
    error_file = tmp_path / "plain.json"
    error_file.write_text(json.dumps({"message": "plain", "timestamp": 1234}))

    failure = ProcessFailure(local_rank=2, pid=30, exitcode=1, error_file=str(error_file))

    assert failure.message == "plain"
    assert failure.timestamp == 1234


def test_a_structured_extra_info_is_not_top_level():
    failure = ProcessFailure(local_rank=0, pid=10, exitcode=1)

    # The default record carries no nested extra info.
    assert failure.extra_info == {}


def test_a_failed_role_raises_a_formatted_report():
    failure = ProcessFailure(local_rank=0, pid=10, exitcode=-9)
    error = ChildFailedError("job", {0: failure})

    text = str(error)

    assert "job FAILED" in text
    assert "Root Cause" in text
    assert "SIGKILL" in text


def test_an_empty_failure_set_is_rejected():
    with pytest.raises(ValueError):
        ChildFailedError("job")


def test_the_first_failure_is_the_lowest_timestamp():
    late = ProcessFailure(local_rank=1, pid=2, exitcode=1)
    late.timestamp = 200
    early = ProcessFailure(local_rank=0, pid=1, exitcode=1)
    early.timestamp = 100

    error = ChildFailedError("job", {0: early, 1: late})

    assert error.get_first_failure()[0] == 0


# --- recording decorator ---------------------------------------------------


def test_a_recorded_failure_is_written_to_the_environment_file(tmp_path, monkeypatch):
    target = tmp_path / "worker-error.json"
    monkeypatch.setenv("TORCHELASTIC_ERROR_FILE", str(target))

    @record
    def fail():
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        fail()

    payload = json.loads(target.read_text())
    assert payload["message"].startswith("ValueError")


def test_the_recorder_can_be_used_as_a_context_manager():
    with record() as value:
        assert value is None


def test_a_successful_call_writes_nothing(tmp_path, monkeypatch):
    target = tmp_path / "never.json"
    monkeypatch.setenv("TORCHELASTIC_ERROR_FILE", str(target))

    @record
    def work():
        return 5

    assert work() == 5
    assert not target.exists()


def test_a_signal_failure_records_the_signal(tmp_path):
    target = tmp_path / "signal.json"

    _write_error_file(str(target), SignalException("boom", signal.SIGTERM))

    payload = json.loads(target.read_text())
    assert payload["extraInfo"]["signal"] == "SIGTERM"


def test_a_configured_recorder_cannot_be_used_as_a_decorator():
    # The parameterized form returns a context manager rather than a
    # decorator, so applying it to a function fails at definition time.
    with pytest.raises(TypeError, match="not callable"):
        @record(error_file="somewhere.json")
        def work():
            return 1


# --- default error handler -------------------------------------------------


def test_the_target_path_comes_from_the_environment(monkeypatch):
    handler = ErrorHandler()

    monkeypatch.delenv("TORCHELASTIC_ERROR_FILE", raising=False)
    assert handler._get_error_file_path() is None

    monkeypatch.setenv("TORCHELASTIC_ERROR_FILE", "/tmp/report.json")
    assert handler._get_error_file_path() == "/tmp/report.json"


def test_recording_an_exception_writes_json(tmp_path, monkeypatch):
    target = tmp_path / "nested" / "error.json"
    monkeypatch.setenv("TORCHELASTIC_ERROR_FILE", str(target))
    handler = ErrorHandler()

    handler.record_exception(RuntimeError("broken"))

    payload = json.loads(target.read_text())
    assert payload["message"]["message"] == "RuntimeError: broken"
    assert "py_callstack" in payload["message"]["extraInfo"]
    assert payload["message"]["extraInfo"]["timestamp"].isdigit()


def test_an_error_code_can_be_overridden_in_place():
    handler = ErrorHandler()
    payload = {"message": {"message": "m"}}

    handler.override_error_code_in_rootcause_data("ignored", payload, 7)

    assert payload["message"]["errorCode"] == 7


def test_an_unstructured_message_cannot_take_an_error_code():
    handler = ErrorHandler()
    payload = {"message": "plain"}

    handler.override_error_code_in_rootcause_data("ignored", payload)

    assert payload == {"message": "plain"}


def test_dumping_a_root_cause_copies_it_to_the_target(tmp_path, monkeypatch):
    target = tmp_path / "target.json"
    root = tmp_path / "root.json"
    root.write_text(json.dumps({"message": {"message": "m"}}))
    monkeypatch.setenv("TORCHELASTIC_ERROR_FILE", str(target))
    handler = ErrorHandler()

    handler.dump_error_file(str(root), 9)

    assert json.loads(target.read_text())["message"]["errorCode"] == 9


def test_the_signal_hint_is_passed_through():
    assert ErrorHandler().maybe_enrich_signal_failure_message("msg", "file") == "msg"


def test_a_missing_file_is_not_removed(tmp_path):
    ErrorHandler()._rm(str(tmp_path / "absent.json"))


# --- handler policies ------------------------------------------------------


def test_a_file_handler_needs_a_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        error_handlers.FileErrorHandler("bare-name.json")


def test_a_file_handler_creates_its_directory(tmp_path):
    target = tmp_path / "new" / "error.json"

    handler = error_handlers.FileErrorHandler(str(target))

    assert handler.error_file == str(target)
    assert target.parent.is_dir()


def test_a_file_handler_imports_a_missing_module(tmp_path):
    # The policy imports the failure type from a sibling module that does
    # not exist, so recording through this handler fails.
    handler = error_handlers.FileErrorHandler(str(tmp_path / "error.json"))

    with pytest.raises(ModuleNotFoundError):
        handler.record_exception(ValueError("boom"))


def test_a_signal_handler_ignores_plain_exceptions():
    assert error_handlers.SignalExceptionHandler().record_exception(ValueError("x")) is None


def test_a_signal_handler_imports_a_missing_module():
    # With a death signal attached the handler resolves the same missing
    # module before it can re-raise the structured failure.
    exc = SignalException("boom", signal.SIGTERM)

    with pytest.raises(ModuleNotFoundError):
        error_handlers.SignalExceptionHandler().record_exception(exc)


def test_the_default_policy_is_the_json_handler():
    assert isinstance(error_handlers.get_error_handler(), ErrorHandler)
