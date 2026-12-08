"""Mirroring of redirected worker log files back to the console."""

import threading

import pytest

from tensorplay.distributed.elastic.multiprocessing import tail_log
from tensorplay.distributed.elastic.multiprocessing.redirects import Std


class _Destination:
    def __init__(self):
        self.parts = []

    def write(self, text):
        self.parts.append(text)

    def flush(self):
        pass


def event():
    instance = threading.Event()
    instance.set()
    return instance


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


# --- tail_logfile ----------------------------------------------------------


def test_legacy_mode_appends_lines_without_terminators(tmp_path):
    source = write(tmp_path / "worker.log", "one\ntwo\n")
    received = []

    tail_log.tail_logfile(source, received.append, event().is_set, 0.01)

    assert received == ["one", "two"]


def test_a_missing_file_returns_when_done(tmp_path):
    destination = _Destination()

    tail_log.tail_logfile(
        str(tmp_path / "missing.log"),
        destination,
        event().is_set,
        0.01,
        finished=event(),
    )

    assert destination.parts == []


def test_no_file_returns_immediately():
    destination = _Destination()

    tail_log.tail_logfile(None, destination, event().is_set, 0.01)

    assert destination.parts == []


def test_source_mode_prefixes_each_line(tmp_path):
    source = write(tmp_path / "worker.log", "alpha\nbeta\n")
    destination = _Destination()

    tail_log.tail_logfile(
        header="[rank0]:",
        file=source,
        dst=destination,
        finished=event(),
        interval_sec=0.01,
    )

    assert destination.parts == ["[rank0]:alpha\n", "[rank0]:beta\n"]


def test_source_mode_filters_lines(tmp_path):
    source = write(tmp_path / "worker.log", "keep\nskip\nkeep two\n")
    destination = _Destination()

    tail_log.tail_logfile(
        header="",
        file=source,
        dst=destination,
        finished=event(),
        interval_sec=0.01,
        log_line_filter=lambda line: "keep" in line,
    )

    assert destination.parts == ["keep\n", "keep two\n"]


# --- TailLog source mode ---------------------------------------------------


def test_a_source_reader_uses_the_rank_prefix(tmp_path):
    source = write(tmp_path / "worker.log", "message\n")
    destination = _Destination()

    reader = tail_log.TailLog(
        "trainer", {0: source}, destination, {0: "[T0]:"}, 0.01
    ).start()
    reader.stop()

    assert destination.parts == ["[T0]:message\n"]
    assert reader.stopped() is True


def test_a_source_reader_defaults_the_prefix_to_the_name(tmp_path):
    source = write(tmp_path / "worker.log", "message\n")
    destination = _Destination()

    reader = tail_log.TailLog("trainer", {0: source}, destination).start()
    reader.stop()

    assert destination.parts == ["[trainer0]:message\n"]


def test_a_source_reader_without_a_destination_does_nothing(tmp_path):
    source = write(tmp_path / "worker.log", "message\n")

    reader = tail_log.TailLog("trainer", {0: source}, None).start()

    assert reader._threads == []
    assert reader.stopped() is False


# --- TailLog context mode --------------------------------------------------


def context_files(tmp_path):
    return {0: {"stdout": write(tmp_path / "out.log", "context\n")}}


def test_a_context_reader_prints_the_stdout_stream(tmp_path, capsys):
    reader = tail_log.TailLog(
        [object()], str(tmp_path), Std.OUT, context_files(tmp_path), {0: "[C0]:"}
    ).start()
    reader.stop()

    assert "[C0]:context" in capsys.readouterr().out
    assert len(reader._threads) == 1


def test_a_context_reader_without_redirection_does_not_start(tmp_path):
    reader = tail_log.TailLog(
        [object()], str(tmp_path), Std.NONE, context_files(tmp_path)
    ).start()

    assert reader._threads == []


def test_stopping_marks_the_reader_stopped(tmp_path):
    reader = tail_log.TailLog(
        [object()], str(tmp_path), Std.OUT, context_files(tmp_path)
    ).start()

    reader.stop()

    assert reader.stopped() is True
