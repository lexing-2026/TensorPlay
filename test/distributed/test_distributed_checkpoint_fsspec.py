"""Checkpoint storage backed by fsspec filesystems."""

import os
from pathlib import Path

import pytest

import tensorplay as tp
import tensorplay.distributed.checkpoint as dcp
from tensorplay.distributed.checkpoint import FileSystemReader
from tensorplay.distributed.checkpoint._fsspec_filesystem import (
    FileSystem,
    FsspecReader,
    FsspecWriter,
)


# --- path handling ---------------------------------------------------------

def test_a_local_path_selects_the_local_filesystem(tmp_path):
    fs = FileSystem()

    result = fs.init_path(tmp_path / "checkpoint")

    assert type(fs.fs).__name__ == "LocalFileSystem"
    assert os.fspath(result) == os.fspath(tmp_path / "checkpoint")


def test_a_url_selects_a_remote_filesystem():
    fs = FileSystem()

    result = fs.init_path("memory://bucket/checkpoint")

    assert fs.fs is not None
    assert result == "memory://bucket/checkpoint"


def test_paths_are_joined_with_a_suffix():
    fs = FileSystem()

    assert fs.concat_path("/root", "shard") == "/root/shard"


# --- local stream operations ----------------------------------------------

def test_a_local_stream_round_trips(tmp_path):
    fs = FileSystem()
    target = tmp_path / "value.bin"

    with fs.create_stream(target, "wb") as stream:
        stream.write(b"payload")

    with fs.create_stream(target, "rb") as stream:
        assert stream.read() == b"payload"


def test_a_failing_write_removes_the_partial_local_file(tmp_path):
    fs = FileSystem()
    target = tmp_path / "value.bin"

    with pytest.raises(RuntimeError, match="boom"):
        with fs.create_stream(target, "wb") as stream:
            stream.write(b"partial")
            raise RuntimeError("boom")

    assert not target.exists()


def test_a_failing_read_leaves_the_local_file_in_place(tmp_path):
    fs = FileSystem()
    target = tmp_path / "value.bin"
    target.write_bytes(b"payload")

    with pytest.raises(RuntimeError, match="boom"):
        with fs.create_stream(target, "rb") as stream:
            assert stream.read() == b"payload"
            raise RuntimeError("boom")

    assert target.exists()


def test_local_directories_and_files_are_managed(tmp_path):
    fs = FileSystem()
    directory = tmp_path / "checkpoint"

    fs.mkdir(directory)
    with fs.create_stream(directory / "a", "wb") as stream:
        stream.write(b"x")
    fs.rename(directory / "a", directory / "b")

    assert fs.exists(directory / "b") is True
    assert fs.ls(directory) == ["b"]

    fs.rm_file(directory / "b")
    assert fs.exists(directory / "b") is False


# --- remote stream operations ---------------------------------------------

def test_a_remote_stream_round_trips():
    fs = FileSystem()
    fs.init_path("memory://fsspec-streams")
    fs.mkdir("memory://fsspec-streams")

    with fs.create_stream("memory://fsspec-streams/a", "wb") as stream:
        stream.write(b"payload")

    assert fs.exists("memory://fsspec-streams/a") is True
    with fs.create_stream("memory://fsspec-streams/a", "rb") as stream:
        assert stream.read() == b"payload"


def test_a_failing_remote_write_removes_the_file():
    fs = FileSystem()
    fs.init_path("memory://fsspec-failure")
    fs.mkdir("memory://fsspec-failure")

    with pytest.raises(RuntimeError, match="boom"):
        with fs.create_stream("memory://fsspec-failure/a", "wb") as stream:
            stream.write(b"partial")
            raise RuntimeError("boom")

    assert fs.exists("memory://fsspec-failure/a") is False


# --- checkpoint id validation ---------------------------------------------

def test_a_path_object_is_not_a_checkpoint_id():
    assert FileSystem.validate_checkpoint_id(Path("checkpoint")) is False


def test_plain_strings_and_urls_are_checkpoint_ids():
    assert FileSystem.validate_checkpoint_id("checkpoint") is True
    assert FileSystem.validate_checkpoint_id("memory://bucket/checkpoint") is True


def test_an_empty_string_is_still_accepted():
    assert FileSystem.validate_checkpoint_id("") is True


def test_the_storage_classes_share_the_id_check():
    assert FsspecWriter.validate_checkpoint_id("checkpoint") is True
    assert FsspecReader.validate_checkpoint_id(Path("checkpoint")) is False


# --- full checkpoint round trip -------------------------------------------

def test_a_local_checkpoint_round_trips_through_fsspec(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    writer = FsspecWriter(checkpoint)
    saved = dcp.save({"w": tp.ones(3)}, storage_writer=writer)

    target = {"w": tp.zeros(3)}
    dcp.load(target, storage_reader=FsspecReader(checkpoint))

    assert "w" in saved.state_dict_metadata
    assert target["w"].tolist() == [1.0, 1.0, 1.0]


def test_a_memory_checkpoint_round_trips():
    checkpoint = "memory://fsspec-checkpoint/run"
    dcp.save({"w": tp.arange(3, dtype=tp.float32)}, storage_writer=FsspecWriter(checkpoint))

    target = {"w": tp.zeros(3)}
    dcp.load(target, storage_reader=FsspecReader(checkpoint))

    assert target["w"].tolist() == [0.0, 1.0, 2.0]
