"""Log destination planning for elastic worker groups."""

import os
import tempfile

import pytest

from tensorplay.distributed.elastic.multiprocessing import api
from tensorplay.distributed.elastic.multiprocessing.redirects import Std


# --- rank maps -------------------------------------------------------------


def test_one_mode_expands_to_every_rank():
    assert api.to_map(Std.ALL, 3) == {0: Std.ALL, 1: Std.ALL, 2: Std.ALL}


def test_a_partial_map_is_completed_with_no_redirection():
    assert api.to_map({0: Std.OUT}, 3) == {
        0: Std.OUT,
        1: Std.NONE,
        2: Std.NONE,
    }


def test_a_full_rank_map_is_accepted():
    api._validate_full_rank({0: "a", 1: "b"}, 2, "redirects")


def test_a_sparse_rank_map_is_rejected():
    with pytest.raises(ValueError, match="must be a full-rank map"):
        api._validate_full_rank({0: "a", 2: "c"}, 3, "redirects")


# --- log destinations ------------------------------------------------------


def test_worker_destinations_record_the_streams_of_their_rank():
    dest = api.LogsDest(
        local_rank=2,
        log_dir="/logs/2",
        stdout="/logs/2/stdout.log",
        stderr="/logs/2/stderr.log",
        tee_mode=Std.ALL,
    )

    assert dest.local_rank == 2
    assert dest.log_dir == "/logs/2"
    assert dest.stdout == "/logs/2/stdout.log"
    assert dest.stderr == "/logs/2/stderr.log"
    assert dest.tee_mode == Std.ALL
    assert dest.stdouts == {2: "/logs/2/stdout.log"}
    assert dest.stderrs == {2: "/logs/2/stderr.log"}


def test_a_group_destination_carries_one_map_per_stream():
    dest = api.LogsDest(
        {
            0: "/logs/0/stdout.log",
            1: "/logs/1/stdout.log",
        },
        {0: "/logs/0/stderr.log"},
        {0: "/logs/0/stdout.log"},
        {0: "/logs/0/stderr.log"},
        {0: "/logs/0/error.json"},
        "/logs/filtered_stdout.log",
        "/logs/filtered_stderr.log",
    )

    assert dest.local_rank is None
    assert dest.log_dir == ""
    assert dest.stdouts[1] == "/logs/1/stdout.log"
    assert dest.stderrs == {0: "/logs/0/stderr.log"}
    assert dest.tee_stdouts == {0: "/logs/0/stdout.log"}
    assert dest.tee_stderrs == {0: "/logs/0/stderr.log"}
    assert dest.error_files == {0: "/logs/0/error.json"}
    assert dest.filtered_stdout == "/logs/filtered_stdout.log"
    assert dest.filtered_stderr == "/logs/filtered_stderr.log"


# --- log spec construction -------------------------------------------------


def test_the_log_directory_is_created(tmp_path):
    logs = tmp_path / "logs"

    spec = api.DefaultLogsSpecs(log_dir=str(logs))

    assert spec.root_log_dir == str(logs.resolve())
    assert logs.is_dir()


def test_a_file_cannot_be_used_as_the_log_directory(tmp_path):
    path = tmp_path / "file"
    path.write_text("")

    with pytest.raises(NotADirectoryError, match="is a file"):
        api.DefaultLogsSpecs(log_dir=str(path))


def test_the_null_device_disables_disk_logs():
    spec = api.DefaultLogsSpecs(log_dir=os.devnull)

    assert spec.root_log_dir == os.devnull


def test_specs_compare_by_their_configured_behavior(tmp_path):
    logs = str(tmp_path / "logs")

    left = api.DefaultLogsSpecs(logs, Std.ALL, Std.OUT)
    same = api.DefaultLogsSpecs(logs, Std.ALL, Std.OUT)
    different = api.DefaultLogsSpecs(logs, Std.ALL, Std.NONE)

    assert left == same
    assert left != different
    assert left != object()


def test_the_representation_names_the_configuration(tmp_path):
    spec = api.DefaultLogsSpecs(
        str(tmp_path / "logs"), redirects=Std.ALL, tee=Std.OUT
    )

    text = repr(spec)

    assert "DefaultLogsSpecs" in text
    assert "redirects=3" in text
    assert "tee=1" in text


# --- per-rank destinations -------------------------------------------------


def test_each_rank_gets_its_own_directory(tmp_path):
    spec = api.DefaultLogsSpecs(str(tmp_path / "logs"))
    envs = {0: {}, 1: {}}

    out = spec.reify(
        entrypoint="train", args=(), envs=envs, redirects=Std.ALL
    )

    assert sorted(out) == [0, 1]
    for rank in (0, 1):
        assert out[rank].local_rank == rank
        assert os.path.basename(os.path.dirname(out[rank].log_dir)) == f"attempt_0"
        assert out[rank].log_dir.endswith(os.path.join(f"attempt_0", str(rank)))
        assert out[rank].stdout.endswith("stdout.log")
        assert out[rank].stderr.endswith("stderr.log")
        assert out[rank].tee_mode == Std.NONE


def test_the_error_file_is_announced_to_the_worker(tmp_path):
    spec = api.DefaultLogsSpecs(str(tmp_path / "logs"))
    envs = {0: {}}

    out = spec.reify(entrypoint="train", envs=envs, redirects=Std.ALL)

    expected = os.path.join(out[0].log_dir, "error.json")
    assert envs[0]["TORCHELASTIC_ERROR_FILE"] == expected


def test_without_redirection_no_stream_path_is_planned(tmp_path):
    spec = api.DefaultLogsSpecs(str(tmp_path / "logs"))
    envs = {0: {}}

    out = spec.reify(entrypoint="train", envs=envs, redirects=Std.NONE)

    assert out[0].stdout is None
    assert out[0].stderr is None


def test_a_tee_also_enables_redirection(tmp_path):
    spec = api.DefaultLogsSpecs(str(tmp_path / "logs"))
    envs = {0: {}}

    out = spec.reify(entrypoint="train", envs=envs, tee=Std.ALL)

    assert out[0].stdout.endswith("stdout.log")
    assert out[0].stderr.endswith("stderr.log")
    assert out[0].tee_mode == Std.ALL


def test_the_attempt_directory_follows_the_restart_count(tmp_path):
    spec = api.DefaultLogsSpecs(str(tmp_path / "logs"))
    envs = {
        0: {
            "TORCHELASTIC_RUN_ID": "job",
            "TORCHELASTIC_RESTART_COUNT": "4",
        }
    }

    out = spec.reify(entrypoint="train", envs=envs, redirects=Std.ALL)

    assert os.path.basename(os.path.dirname(out[0].log_dir)) == "attempt_4"


def test_repeated_attempts_share_a_run_directory(tmp_path):
    spec = api.DefaultLogsSpecs(str(tmp_path / "logs"))
    first = spec.reify(
        entrypoint="train",
        envs={
            0: {
                "TORCHELASTIC_RUN_ID": "job",
                "TORCHELASTIC_RESTART_COUNT": "1",
            }
        },
        redirects=Std.ALL,
    )
    second = spec.reify(
        entrypoint="train",
        envs={
            0: {
                "TORCHELASTIC_RUN_ID": "job",
                "TORCHELASTIC_RESTART_COUNT": "2",
            }
        },
        redirects=Std.ALL,
    )

    run_of_first = os.path.dirname(os.path.dirname(first[0].log_dir))
    run_of_second = os.path.dirname(os.path.dirname(second[0].log_dir))

    assert run_of_first == run_of_second
    assert os.path.basename(run_of_first).startswith("job_")


def test_a_missing_run_id_is_named_run(tmp_path):
    spec = api.DefaultLogsSpecs(str(tmp_path / "logs"))

    out = spec.reify(entrypoint="train", envs={0: {}}, redirects=Std.ALL)

    run_dir = os.path.dirname(os.path.dirname(out[0].log_dir))
    assert os.path.basename(run_dir).startswith("run_")


def test_filtered_ranks_lose_their_tee_files(tmp_path):
    spec = api.DefaultLogsSpecs(
        str(tmp_path / "logs"), tee=Std.ALL, local_ranks_filter={0}
    )

    dest = spec.reify(
        entrypoint={
            0: {"TORCHELASTIC_RUN_ID": "job", "TORCHELASTIC_RESTART_COUNT": "0"},
            1: {},
        }
    )

    assert 0 in dest.tee_stdouts
    assert 1 not in dest.tee_stdouts
    assert 1 not in dest.tee_stderrs


def test_unredirected_filtered_ranks_are_sent_to_the_null_device(tmp_path):
    spec = api.DefaultLogsSpecs(
        str(tmp_path / "logs"), local_ranks_filter={0}
    )

    dest = spec.reify(
        entrypoint={
            0: {"TORCHELASTIC_RUN_ID": "job", "TORCHELASTIC_RESTART_COUNT": "0"},
            1: {},
        }
    )

    assert dest.stdouts[0] == ""
    assert dest.stdouts[1] == os.devnull
    assert dest.stderrs[1] == os.devnull


def test_the_null_device_needs_no_directory_or_error_file(tmp_path):
    spec = api.DefaultLogsSpecs(log_dir=os.devnull)
    envs = {0: {}}

    out = spec.reify(entrypoint="train", envs=envs, redirects=Std.ALL)

    assert out[0].log_dir == os.devnull
    assert out[0].stdout is None
    assert out[0].stderr is None
    assert out[0].tee_mode == Std.NONE
    assert envs[0]["TORCHELASTIC_ERROR_FILE"] == ""


# --- group destinations ----------------------------------------------------


def test_the_source_style_returns_one_group_destination(tmp_path):
    spec = api.DefaultLogsSpecs(str(tmp_path / "logs"), redirects=Std.ALL)
    envs = {
        0: {"TORCHELASTIC_RUN_ID": "job", "TORCHELASTIC_RESTART_COUNT": "0"},
        1: {},
    }

    dest = spec.reify(entrypoint=envs)

    assert isinstance(dest, api.LogsDest)
    assert sorted(dest.stdouts) == [0, 1]
    assert sorted(dest.stderrs) == [0, 1]
    assert dest.tee_stdouts == {}
    assert dest.filtered_stdout.endswith("filtered_stdout.log")
    assert dest.filtered_stderr.endswith("filtered_stderr.log")
    assert dest.error_files[0].endswith("error.json")


def test_the_source_style_keeps_the_configured_tee(tmp_path):
    spec = api.DefaultLogsSpecs(
        str(tmp_path / "logs"), redirects=Std.ALL, tee=Std.ALL
    )

    dest = spec.reify(
        entrypoint={
            0: {"TORCHELASTIC_RUN_ID": "job", "TORCHELASTIC_RESTART_COUNT": "0"},
            1: {},
        }
    )

    assert sorted(dest.tee_stdouts) == [0, 1]
    assert sorted(dest.tee_stderrs) == [0, 1]


# --- command contexts and results ------------------------------------------


def test_an_empty_path_needs_no_context_manager():
    context = api.get_std_cm("", lambda path: path)

    with context as value:
        assert value is None


def test_a_path_is_handed_to_the_factory():
    # The factory result is returned as-is; it is the caller's context manager.
    result = api.get_std_cm("/tmp/stream.log", lambda path: ("opened", path))

    assert result == ("opened", "/tmp/stream.log")


def test_a_result_is_failed_exactly_when_a_worker_failed():
    assert api.RunProcsResult().is_failed() is False
    assert api.RunProcsResult(failures={0: object()}).is_failed() is True
