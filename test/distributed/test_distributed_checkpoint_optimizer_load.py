"""Destination allocation and checkpoint reads for optimizer state."""

from types import SimpleNamespace

import pytest

import tensorplay as tp
import tensorplay.distributed._shard.sharded_tensor as sharded_tensor_module
from tensorplay.distributed.checkpoint import optimizer as optimizer_module
from tensorplay.distributed.checkpoint.default_planner import DefaultLoadPlanner
from tensorplay.distributed.checkpoint.metadata import (
    BytesStorageMetadata,
    ChunkStorageMetadata,
    Metadata,
    TensorProperties,
    TensorStorageMetadata,
)
from tensorplay.distributed.checkpoint.optimizer import (
    _ReaderWithOffset,
    _alloc_tensor,
    _load_checkpoint_values,
)


def _properties(**overrides):
    values = dict(dtype=tp.float32)
    values.update(overrides)
    return TensorProperties(**values)


def _tensor_metadata(size=(2, 3)):
    return TensorStorageMetadata(
        _properties(), size, [ChunkStorageMetadata((0,) * len(size), size)]
    )


def _reader(metadata):
    return SimpleNamespace(read_metadata=lambda: metadata)


# --- tensor allocation ----------------------------------------------------


def test_allocations_carry_their_tensor_properties():
    props = _properties(dtype=tp.float64, requires_grad=True)

    value = _alloc_tensor(props, (2, 3), "cpu")

    assert value.shape == (2, 3)
    assert value.dtype == tp.float64
    assert value.requires_grad is True
    assert value.device.type == "cpu"


def test_missing_devices_fall_back_to_the_cpu():
    value = _alloc_tensor(_properties(), (2,), None)

    assert value.device.type == "cpu"


def test_cpu_strings_stay_on_the_cpu():
    value = _alloc_tensor(_properties(), (2,), "cpu")

    assert value.device.type == "cpu"


def test_device_objects_pass_through():
    value = _alloc_tensor(_properties(), (2,), tp.device("cpu"))

    assert value.device.type == "cpu"


@pytest.mark.parametrize("available", [False, True])
def test_accelerator_availability_selects_the_device(available, monkeypatch):
    recorded = []
    module = SimpleNamespace(
        is_available=lambda: available,
        current_device=lambda: 1,
    )
    monkeypatch.setattr(optimizer_module.tp, "fakeaccel", module, raising=False)
    monkeypatch.setattr(
        optimizer_module,
        "_normalize_device_info",
        lambda kind, index: recorded.append((kind, index)) or "cpu",
    )

    value = _alloc_tensor(_properties(), (2,), "fakeaccel")

    if available:
        assert recorded == [("fakeaccel", 1)]
        assert value.device.type == "cpu"
    else:
        assert recorded == []
        assert value.device.type == "cpu"


def test_accelerators_without_a_current_device_index_use_zero(monkeypatch):
    recorded = []
    module = SimpleNamespace(is_available=lambda: True)
    monkeypatch.setattr(optimizer_module.tp, "fakeaccel", module, raising=False)
    monkeypatch.setattr(
        optimizer_module,
        "_normalize_device_info",
        lambda kind, index: recorded.append((kind, index)) or "cpu",
    )

    _alloc_tensor(_properties(), (2,), "fakeaccel")

    assert recorded == [("fakeaccel", 0)]


def test_sizes_are_coerced_to_integers():
    value = _alloc_tensor(_properties(), (2.0, "3"), "cpu")

    assert value.shape == (2, 3)


# --- checkpoint value loading --------------------------------------------


def test_readers_must_expose_metadata():
    with pytest.raises(TypeError, match="read_metadata"):
        _load_checkpoint_values({}, "optim", object(), None)


def test_metadata_must_be_of_the_expected_type():
    with pytest.raises(TypeError, match="must be a Metadata object"):
        _load_checkpoint_values({}, "optim", _reader(5), None)


def test_missing_optimizer_sections_are_reported():
    metadata = Metadata(
        state_dict_metadata={"model.weight": _tensor_metadata()}
    )

    with pytest.raises(KeyError, match="checkpoint does not contain missing"):
        _load_checkpoint_values({}, "missing", _reader(metadata), None)


def test_selected_entries_are_allocated(monkeypatch):
    metadata = Metadata(
        state_dict_metadata={
            "optim.state.weight": _tensor_metadata((2, 3)),
            "optim.blob": BytesStorageMetadata(),
            "model.weight": _tensor_metadata((4, 5)),
        }
    )
    recorded = []
    monkeypatch.setattr(
        optimizer_module,
        "load_state_dict",
        lambda destination, **kwargs: recorded.append((destination, kwargs)),
    )

    destination, returned = _load_checkpoint_values(
        {"weight": tp.ones(2, 3)}, "optim", _reader(metadata), None
    )

    assert list(destination) == ["optim.state.weight", "optim.blob"]
    assert destination["optim.blob"] is None
    assert destination["optim.state.weight"].shape == (2, 3)
    assert returned is metadata
    assert recorded[0][0] is destination


def test_loading_forwards_the_reader_and_process_group(monkeypatch):
    metadata = Metadata(
        state_dict_metadata={"optim.state.weight": _tensor_metadata()}
    )
    recorded = []
    monkeypatch.setattr(
        optimizer_module,
        "load_state_dict",
        lambda destination, **kwargs: recorded.append(kwargs),
    )
    reader = _reader(metadata)

    _load_checkpoint_values({}, "optim", reader, None)

    options = recorded[0]
    assert options["storage_reader"] is reader
    assert options["process_group"] is None
    assert isinstance(options["planner"], DefaultLoadPlanner)
    assert options["planner"].flatten_state_dict is False


def test_supplied_planners_are_used(monkeypatch):
    metadata = Metadata(
        state_dict_metadata={"optim.state.weight": _tensor_metadata()}
    )
    recorded = []
    monkeypatch.setattr(
        optimizer_module,
        "load_state_dict",
        lambda destination, **kwargs: recorded.append(kwargs["planner"]),
    )

    _load_checkpoint_values({}, "optim", _reader(metadata), "planner")

    assert recorded == ["planner"]


# --- reader offsets -------------------------------------------------------


class _FakeShard:
    def __init__(self, offsets, sizes):
        self.metadata = SimpleNamespace(shard_offsets=offsets, shard_sizes=sizes)


class _FakeShardedTensor:
    def __init__(self, shards, metadata):
        self._shards = shards
        self._metadata = metadata

    def local_shards(self):
        return self._shards

    def metadata(self):
        return self._metadata


@pytest.fixture
def fake_sharded(monkeypatch):
    monkeypatch.setattr(
        sharded_tensor_module, "ShardedTensor", _FakeShardedTensor
    )
    return _FakeShardedTensor


def test_shards_without_offsets_are_read_directly(fake_sharded):
    metadata = Metadata(
        state_dict_metadata={
            "weight": TensorStorageMetadata(
                _properties(),
                (4, 3),
                [
                    ChunkStorageMetadata((0, 0), (2, 3)),
                    ChunkStorageMetadata((2, 0), (2, 3)),
                ],
            )
        }
    )
    value = fake_sharded(
        [_FakeShard((2, 0), (2, 3))], ChunkStorageMetadata((2, 0), (2, 3))
    )
    planner = _ReaderWithOffset({})
    planner.set_up_planner({"weight": value}, metadata, True)

    plan = planner.create_local_plan()

    assert [(item.dest_index.offset, item.lengths) for item in plan.items] == [
        ((2, 0), (2, 3))
    ]
    assert planner.translation == {}


def test_multiple_local_shards_are_rejected(fake_sharded):
    metadata = Metadata(
        state_dict_metadata={
            "weight": TensorStorageMetadata(
                _properties(),
                (4, 3),
                [ChunkStorageMetadata((0, 0), (4, 3))],
            )
        }
    )
    value = fake_sharded(
        [_FakeShard((0, 0), (2, 3)), _FakeShard((2, 0), (2, 3))],
        ChunkStorageMetadata((0, 0), (4, 3)),
    )
    planner = _ReaderWithOffset({"weight": (0, 0)})
    planner.set_up_planner({"weight": value}, metadata, True)

    with pytest.raises(AssertionError, match="one local optimizer shard"):
        planner.create_local_plan()
