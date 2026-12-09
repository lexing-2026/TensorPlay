"""State-dict staging that offloads tensors before a checkpoint write.

Staging walks containers, keeps one copy per distinct tensor and optionally
pins or shares the storage.  The CPU path is exercised here.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint._state_dict_stager import StateDictStager


def test_the_stager_defaults_to_unpinned_private_copies():
    stager = StateDictStager()

    assert stager.pin_memory is False
    assert stager.share_memory is False
    assert stager.pin_memory_min_bytes == 5

    stager.close()


def test_container_shapes_and_scalars_survive_staging():
    stager = StateDictStager()
    source = tp.ones(2, 2)

    staged = stager.stage(
        {"w": source, "l": [source], "t": (source, 1), "d": {"k": source}, "n": 5}
    )

    assert isinstance(staged, dict)
    assert isinstance(staged["l"], list)
    assert isinstance(staged["t"], tuple)
    assert isinstance(staged["d"], dict)
    assert staged["n"] == 5
    assert staged["w"].tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert staged["t"][1] == 1

    stager.close()


def test_a_repeated_tensor_through_aliases_reuses_the_copy():
    stager = StateDictStager()
    value = tp.ones(2)

    staged = stager.stage({"a": value, "b": value, "c": [value]})

    assert staged["a"] is staged["b"]
    assert staged["a"] is staged["c"][0]

    stager.close()


def test_private_staging_keeps_the_source_storage_address():
    stager = StateDictStager()
    source = tp.zeros(2, 2)

    staged = stager.stage({"w": source})

    # Without shared memory the staged view points at the original storage,
    # so a later in-place update is visible through the staged value.
    assert staged["w"].data_ptr() == source.data_ptr()
    source.fill_(3.0)
    assert staged["w"].tolist() == [[3.0, 3.0], [3.0, 3.0]]

    stager.close()


def test_shared_memory_staging_copies_the_storage():
    stager = StateDictStager(share_memory=True)
    source = tp.ones(2, 2)

    staged = stager.stage({"w": source})

    assert staged["w"].is_shared() is True
    assert staged["w"].data_ptr() != source.data_ptr()
    source.fill_(4.0)
    assert staged["w"].tolist() == [[1.0, 1.0], [1.0, 1.0]]

    stager.close()


def test_pinning_is_only_enabled_with_an_accelerator():
    stager = StateDictStager(pin_memory=True)

    assert stager.pin_memory is tp.cuda.is_available()

    stager.close()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires an accelerator")
def test_a_pinned_stage_pins_the_storage():
    stager = StateDictStager(pin_memory=True, pin_memory_min_bytes=1)

    staged = stager.stage({"w": tp.ones(2)})

    assert staged["w"].is_pinned() is True

    stager.close()


def test_non_blocking_staging_is_accepted_on_the_cpu_path():
    stager = StateDictStager()

    staged = stager.stage({"w": tp.ones(2)}, non_blocking=True)

    assert staged["w"].tolist() == [1.0, 1.0]

    stager.close()


def test_closing_clears_the_caches():
    stager = StateDictStager(share_memory=True)
    stager.stage({"w": tp.ones(2)})

    stager.close()

    assert stager._storage_cache == {}
    assert stager._keep_alive_values == []
    assert stager.stage({"w": tp.ones(1)})["w"].tolist() == [1.0]
    stager.close()
