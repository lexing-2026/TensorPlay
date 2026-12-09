"""Checkpointer factory helpers: default rank info and writer wiring.

The factories are checked against real writer/reader objects.  The only stand-in
is the checkpoint process, which would otherwise launch a worker process.
"""

import pytest

from tensorplay.distributed.checkpoint._experimental import barriers
from tensorplay.distributed.checkpoint._experimental import builder
from tensorplay.distributed.checkpoint._experimental.checkpoint_reader import (
    CheckpointReader,
)
from tensorplay.distributed.checkpoint._experimental.checkpoint_writer import (
    CheckpointWriter,
    CheckpointWriterConfig,
    WriterHook,
)
from tensorplay.distributed.checkpoint._experimental.checkpointer import (
    AsyncCheckpointer,
    SyncCheckpointer,
)
from tensorplay.distributed.checkpoint._experimental.config import CheckpointerConfig
from tensorplay.distributed.checkpoint._experimental.staging import DefaultStager
from tensorplay.distributed.checkpoint._experimental.types import RankInfo


class _Hook(WriterHook):
    def pre_commit(self, path, **kwargs):
        pass

    def post_commit(self, path, **kwargs):
        pass


class _FakeProcess:
    instances = []

    def __init__(self, rank_info, config, init_fn, init_args, writer_fn, writer_args):
        self.rank_info = rank_info
        self.config = config
        self.init_fn = init_fn
        self.init_args = init_args
        self.writer_fn = writer_fn
        self.writer_args = writer_args
        self.closed = False
        _FakeProcess.instances.append(self)

    def close(self):
        self.closed = True


@pytest.fixture
def fake_process(monkeypatch):
    _FakeProcess.instances = []
    monkeypatch.setattr(builder, "CheckpointProcess", _FakeProcess)
    return _FakeProcess


# --- rank information ------------------------------------------------------


def test_default_rank_info_without_a_process_group():
    assert builder._get_default_rank_info() == RankInfo(0, 1)


def test_default_rank_info_reads_the_process_group(single_rank_group):
    assert builder._get_default_rank_info() == RankInfo(0, 1)


# --- subprocess helpers ----------------------------------------------------


def test_default_subprocess_init_does_nothing():
    assert builder.default_subprocess_init_fn() is None
    assert builder.default_subprocess_init_fn(1, "x") is None


def test_default_writer_uses_the_config_defaults():
    writer = builder.default_writer_init_fn(RankInfo(0, 1))

    assert isinstance(writer, CheckpointWriter)
    assert writer._config == CheckpointWriterConfig()
    assert writer._barrier is None
    assert writer._commit_hook is None
    assert writer._rank_info == RankInfo(0, 1)


def test_default_writer_keeps_the_supplied_config_and_hook():
    config = CheckpointWriterConfig(write_barrier_timeout_secs=5)
    hook = _Hook()

    writer = builder.default_writer_init_fn(RankInfo(2, 4), config, None, hook)

    assert writer._config is config
    assert writer._commit_hook is hook
    assert writer._rank_info == RankInfo(2, 4)


def test_default_writer_builds_a_barrier_from_config():
    config = CheckpointerConfig()
    config.barrier_config = barriers.BarrierConfig(barrier_type=None)

    writer = builder.default_writer_init_fn(
        RankInfo(0, 1), barrier_config=config.barrier_config
    )

    assert writer._barrier is None


def test_default_writer_rejects_an_invalid_rank():
    with pytest.raises(ValueError, match="rank information is invalid"):
        builder.default_writer_init_fn(RankInfo(1, 1))


# --- synchronous checkpointer ---------------------------------------------


def test_sync_checkpointer_bundles_a_writer_and_reader():
    checkpointer = builder.make_sync_checkpointer(rank_info=RankInfo(0, 1))

    assert isinstance(checkpointer, SyncCheckpointer)
    assert isinstance(checkpointer._writer, CheckpointWriter)
    assert isinstance(checkpointer._reader, CheckpointReader)
    assert checkpointer._writer._rank_info == RankInfo(0, 1)


def test_sync_checkpointer_uses_the_given_rank_info():
    checkpointer = builder.make_sync_checkpointer(
        CheckpointerConfig(), RankInfo(2, 4)
    )

    assert checkpointer._writer._rank_info == RankInfo(2, 4)


def test_sync_checkpointer_keeps_the_commit_hook():
    hook = _Hook()

    checkpointer = builder.make_sync_checkpointer(
        rank_info=RankInfo(0, 1), commit_hook=hook
    )

    assert checkpointer._writer._commit_hook is hook


# --- asynchronous checkpointer --------------------------------------------


def test_async_checkpointer_wires_process_stager_and_reader(fake_process):
    checkpointer = builder.make_async_checkpointer(rank_info=RankInfo(0, 2))
    try:
        process = checkpointer._process
        assert isinstance(checkpointer, AsyncCheckpointer)
        assert isinstance(process, _FakeProcess)
        assert process.rank_info == RankInfo(0, 2)
        assert process.init_fn is builder.default_subprocess_init_fn
        assert process.init_args == ()
        assert process.writer_fn is builder.default_writer_init_fn
        assert isinstance(checkpointer._stager, DefaultStager)
        assert isinstance(checkpointer._reader, CheckpointReader)
    finally:
        checkpointer.close()

    assert process.closed is True


def test_async_writer_arguments_include_the_writer_and_barrier_config(fake_process):
    config = CheckpointerConfig()

    checkpointer = builder.make_async_checkpointer(config, RankInfo(0, 2))
    try:
        writer_args = checkpointer._process.writer_args
        assert writer_args["config"] is config.writer_config
        assert writer_args["barrier_config"] is config.barrier_config
        assert checkpointer._process.config is config.process_config
    finally:
        checkpointer.close()


def test_async_custom_writer_arguments_are_preserved(fake_process):
    config = CheckpointerConfig()
    custom = {"config": CheckpointWriterConfig(write_barrier_timeout_secs=7)}

    checkpointer = builder.make_async_checkpointer(
        config,
        RankInfo(0, 2),
        checkpoint_writer_init_args=custom,
    )
    try:
        writer_args = checkpointer._process.writer_args
        assert writer_args["config"] is custom["config"]
        assert writer_args["barrier_config"] is config.barrier_config
        assert custom == {
            "config": CheckpointWriterConfig(write_barrier_timeout_secs=7)
        }
        assert writer_args is not custom
    finally:
        checkpointer.close()


def test_async_custom_writer_fn_receives_no_defaults(fake_process):
    def writer_fn(*args, **kwargs):
        pass

    checkpointer = builder.make_async_checkpointer(
        rank_info=RankInfo(0, 1), checkpoint_writer_init_fn=writer_fn
    )
    try:
        assert checkpointer._process.writer_fn is writer_fn
        assert checkpointer._process.writer_args == {}
    finally:
        checkpointer.close()


def test_async_subprocess_hooks_are_forwarded(fake_process):
    def init_fn(*args):
        pass

    checkpointer = builder.make_async_checkpointer(
        rank_info=RankInfo(0, 1),
        subprocess_init_fn=init_fn,
        subprocess_init_args=(1, 2),
    )
    try:
        assert checkpointer._process.init_fn is init_fn
        assert checkpointer._process.init_args == (1, 2)
    finally:
        checkpointer.close()
