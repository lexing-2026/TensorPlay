"""Flight-recorder dump loading and command-line configuration."""

import argparse
import json
import logging
import pickle

import pytest

from tensorplay.distributed.flight_recorder.components import loader
from tensorplay.distributed.flight_recorder.components.config_manager import JobConfig


def write_pickle(path, payload):
    with open(path, "wb") as stream:
        pickle.dump(payload, stream)
    return str(path)


def write_json_lines(path, rows):
    with open(path, "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return str(path)


# --- single dump -----------------------------------------------------------

def test_a_pickle_dump_is_read_with_its_rank(tmp_path):
    path = write_pickle(
        tmp_path / "rank3",
        {"entries": [{"id": 1}], "version": "2.6", "pg_config": {"g": {}}},
    )

    dump = loader.read_dump("rank", path)

    assert dump["rank"] == 3
    assert dump["host_name"] == "host_rank3"
    assert dump["entries"] == [{"id": 1}]
    assert dump["version"] == "2.6"
    assert dump["pg_config"] == {"g": {}}


def test_missing_fields_receive_defaults(tmp_path):
    path = write_pickle(tmp_path / "rank0", {})

    dump = loader.read_dump("rank", path)

    assert dump["rank"] == 0
    assert dump["entries"] == []
    assert dump["version"] == "0.0"
    assert dump["pg_config"] == {}


def test_a_text_dump_falls_back_to_json_lines(tmp_path):
    path = write_json_lines(
        tmp_path / "rank1", [{"id": 1}, {"id": 2}]
    )

    dump = loader.read_dump("rank", path)

    assert dump["rank"] == 1
    assert dump["entries"] == [{"id": 1}, {"id": 2}]
    assert dump["version"] == "0.0"


def test_the_rank_comes_from_the_file_name(tmp_path):
    path = write_pickle(tmp_path / "trace12", {"entries": []})

    assert loader.read_dump("trace", path)["rank"] == 12


# --- prefix inference ------------------------------------------------------

def test_a_common_prefix_is_inferred():
    assert loader._determine_prefix(["rank0", "rank1"]) == "rank"


def test_mixed_prefixes_are_rejected():
    with pytest.raises(ValueError, match="common trace filename prefix"):
        loader._determine_prefix(["rank0", "worker1"])


def test_files_without_a_numeric_suffix_are_ignored():
    assert loader._determine_prefix(["rank0", "notes.txt"]) == "rank"


# --- directory loading -----------------------------------------------------

def test_a_directory_is_loaded_by_inferred_prefix(tmp_path):
    write_pickle(tmp_path / "rank0", {"entries": [{"id": 0}], "version": "2.6"})
    write_pickle(tmp_path / "rank1", {"entries": [{"id": 1}], "version": "2.6"})
    (tmp_path / "notes.txt").write_text("ignored")

    dumps, version = loader.read_dir(argparse.Namespace(trace_dir=str(tmp_path), prefix=None))

    assert len(dumps) == 2
    assert version == "2.6"
    assert sorted(item["rank"] for item in dumps.values()) == [0, 1]


def test_an_explicit_prefix_selects_the_files(tmp_path):
    write_pickle(tmp_path / "worker0", {"entries": []})
    write_pickle(tmp_path / "other1", {"entries": []})

    dumps, _ = loader.read_dir(
        argparse.Namespace(trace_dir=str(tmp_path), prefix="worker")
    )

    assert [item["rank"] for item in dumps.values()] == [0]


def test_a_missing_directory_is_rejected(tmp_path):
    with pytest.raises(AssertionError, match="does not exist"):
        loader.read_dir(
            argparse.Namespace(trace_dir=str(tmp_path / "absent"), prefix=None)
        )


def test_an_empty_directory_has_no_prefix_to_infer(tmp_path):
    # Prefix inference runs before the empty-result check, so an empty
    # directory reports the missing prefix rather than missing traces.
    with pytest.raises(ValueError, match="common trace filename prefix"):
        loader.read_dir(argparse.Namespace(trace_dir=str(tmp_path), prefix=None))


def test_a_directory_without_matching_files_is_rejected(tmp_path):
    (tmp_path / "notes.txt").write_text("ignored")

    with pytest.raises(AssertionError, match="no trace files"):
        loader.read_dir(
            argparse.Namespace(trace_dir=str(tmp_path), prefix="rank")
        )


def test_loading_re_enables_garbage_collection(tmp_path):
    write_pickle(tmp_path / "rank0", {"entries": []})

    assert loader.gc.isenabled() is True
    loader.read_dir(argparse.Namespace(trace_dir=str(tmp_path), prefix=None))
    assert loader.gc.isenabled() is True


# --- command-line configuration -------------------------------------------

def test_defaults_are_filled_in():
    parsed = JobConfig().parse_args(["trace-dir"])

    assert parsed.trace_dir == "trace-dir"
    assert parsed.selected_ranks is None
    assert parsed.pg_filters is None
    assert parsed.just_print_entries is False
    assert parsed.mismatch_cap == 10
    assert parsed.group_world_size is None


def test_rank_filters_require_raw_entry_output():
    with pytest.raises(AssertionError, match="raw entry output"):
        JobConfig().parse_args(["trace-dir", "--selected-ranks", "0"])

    parsed = JobConfig().parse_args(
        ["trace-dir", "--selected-ranks", "0", "-j"]
    )
    assert parsed.selected_ranks == [0]


def test_process_group_filters_also_require_raw_output():
    with pytest.raises(AssertionError, match="raw entry output"):
        JobConfig().parse_args(["trace-dir", "--pg-filters", "g"])

    parsed = JobConfig().parse_args(["trace-dir", "--pg-filters", "g", "-j"])
    assert parsed.pg_filters == ["g"]


def test_verbose_raises_the_log_level(monkeypatch):
    levels = []
    from tensorplay.distributed.flight_recorder.components import fr_logger

    monkeypatch.setattr(
        fr_logger.FlightRecorderLogger,
        "set_log_level",
        lambda self, level: levels.append(level),
    )

    JobConfig().parse_args(["trace-dir", "-v"])

    assert levels == [logging.DEBUG]


def test_the_prefix_and_output_options_are_kept():
    parsed = JobConfig().parse_args(
        ["trace-dir", "-p", "rank", "-o", "report.txt"]
    )

    assert parsed.prefix == "rank"
    assert parsed.output == "report.txt"
