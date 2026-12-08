"""Checkpoint storage stagers and backend selection.

Staging moves tensors to a stable memory layout before a background write.  The
CPU-only configuration is exercised directly, while the asynchronous variant is
awaited through its future.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint._storage_utils import _storage_setup
from tensorplay.distributed.checkpoint.filesystem import (
    FileSystemReader,
    FileSystemWriter,
)
from tensorplay.distributed.checkpoint.metadata import MetadataIndex
from tensorplay.distributed.checkpoint.staging import (
    AsyncStager,
    BlockingAsyncStager,
    DefaultStager,
    StagingOptions,
)
from tensorplay.distributed.checkpoint.storage import (
    StorageReader,
    StorageWriter,
    WriteResult,
)


def cpu_options(**overrides):
    values = dict(
        use_pinned_memory=False,
        use_shared_memory=False,
        use_async_staging=False,
        use_non_blocking_copy=False,
    )
    values.update(overrides)
    return StagingOptions(**values)


# --- stager options --------------------------------------------------------


def test_staging_defaults_to_the_accelerator_features():
    options = StagingOptions()

    assert options.use_pinned_memory is True
    assert options.use_shared_memory is True
    assert options.use_async_staging is True
    assert options.use_non_blocking_copy is True


def test_the_default_stager_needs_an_accelerator_for_non_blocking_copies():
    if tp.cuda.is_available():
        pytest.skip("requires a CPU-only build")

    with pytest.raises(AssertionError, match="Non-blocking copy"):
        DefaultStager()


# --- synchronous staging ---------------------------------------------------


def test_a_synchronous_stage_returns_plain_tensors():
    stager = DefaultStager(cpu_options())

    staged = stager.stage({"weight": tp.ones(2, 2), "step": 3})

    assert isinstance(staged, dict)
    assert staged is not None
    assert staged["weight"].tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert staged["step"] == 3
    assert stager.should_synchronize_after_execute is True
    assert isinstance(stager, AsyncStager)

    stager.synchronize_staging()
    stager.close()


# --- asynchronous staging --------------------------------------------------


def test_an_asynchronous_stage_returns_a_future():
    stager = DefaultStager(cpu_options(use_async_staging=True))

    future = stager.stage({"weight": tp.zeros(2)})

    assert hasattr(future, "result")
    staged = future.result()
    assert staged["weight"].tolist() == [0.0, 0.0]

    stager.synchronize_staging()
    stager.close()


# --- blocking staging ------------------------------------------------------


def test_a_blocking_stager_never_asks_for_a_synchronisation():
    stager = BlockingAsyncStager()

    assert stager.should_synchronize_after_execute is False
    assert stager.synchronize_staging() is None
    assert stager.close() is None


def test_a_blocking_stager_without_a_cache_stages_each_time():
    stager = BlockingAsyncStager()

    first = stager.stage({"weight": tp.ones(1)})
    second = stager.stage({"weight": tp.ones(2)})

    assert first is not second
    assert stager.state_dict_cache is None


def test_a_blocking_stager_can_cache_the_staged_state():
    stager = BlockingAsyncStager(cache_staged_state_dict=True)

    first = stager.stage({"weight": tp.ones(1)})
    second = stager.stage({"weight": tp.ones(2)})

    assert first is second
    assert stager.state_dict_cache is second
    assert second["weight"].tolist() == [1.0, 1.0]


def test_a_blocking_stager_accepts_an_explicit_configuration():
    stager = BlockingAsyncStager(config=cpu_options())

    assert stager.stage({"value": tp.ones(1)})["value"].tolist() == [1.0]


# --- storage records -------------------------------------------------------


def test_a_write_result_is_a_frozen_record():
    result = WriteResult(MetadataIndex("weight"), 8, None)

    assert result.index.fqn == "weight"
    assert result.size_in_bytes == 8
    assert result.storage_data is None
    with pytest.raises(Exception):
        result.size_in_bytes = 9


def test_the_storage_interfaces_are_abstract():
    with pytest.raises(TypeError, match="abstract"):
        StorageReader()
    with pytest.raises(TypeError, match="abstract"):
        StorageWriter()


# --- backend selection -----------------------------------------------------


def test_an_explicit_storage_is_reset_to_the_checkpoint(tmp_path):
    class RecordingStorage:
        def __init__(self):
            self.ids = []

        def reset(self, checkpoint_id=None):
            self.ids.append(checkpoint_id)

    storage = RecordingStorage()

    selected = _storage_setup(storage, str(tmp_path))

    assert selected is storage
    assert storage.ids == [str(tmp_path)]


def test_an_explicit_storage_without_an_id_is_not_reset(tmp_path):
    class RecordingStorage:
        def __init__(self):
            self.ids = []

        def reset(self, checkpoint_id=None):
            self.ids.append(checkpoint_id)

    storage = RecordingStorage()

    assert _storage_setup(storage, None) is storage
    assert storage.ids == []


def test_a_filesystem_path_selects_the_matching_backend(tmp_path):
    reader = _storage_setup(None, str(tmp_path), reader=True)
    writer = _storage_setup(None, str(tmp_path), reader=False)

    assert isinstance(reader, FileSystemReader)
    assert isinstance(writer, FileSystemWriter)


@pytest.mark.parametrize("checkpoint_id", [None, ""])
def test_an_empty_checkpoint_id_is_rejected(checkpoint_id):
    with pytest.raises(RuntimeError, match="checkpoint_id must be specified"):
        _storage_setup(None, checkpoint_id)


def test_an_unknown_uri_falls_back_to_the_optional_backend(tmp_path):
    selected = _storage_setup(None, "s3://bucket/checkpoint")

    assert type(selected).__name__ in {"FsspecReader", "FsspecWriter"}
