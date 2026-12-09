"""Loading logic for distributed checkpoints."""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint import state_dict_loader as loader
from tensorplay.distributed.checkpoint.metadata import Metadata


# --- stateful values -------------------------------------------------------

def test_stateful_values_need_both_methods():
    stateful = SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda value: None)
    partial = SimpleNamespace(state_dict=lambda: {})
    plain = object()

    assert loader._is_stateful(stateful) is True
    assert loader._is_stateful(partial) is False
    assert loader._is_stateful(plain) is False


def test_restoring_a_state_dict_removes_extra_keys():
    state_dict = {"a": 1, "b": 2}

    loader._restore_state_dict(state_dict, {"a": 9, "c": 3})

    assert state_dict == {"a": 9, "c": 3}


# --- in-place filling ------------------------------------------------------

def test_filling_tensors_copies_values():
    state_dict = {"a": tp.zeros(2)}

    loader._fill_in_place(state_dict, {"a": tp.ones(2)})

    assert state_dict["a"].tolist() == [1.0, 1.0]


def test_filling_tensors_rejects_shape_changes():
    with pytest.raises(RuntimeError, match="shape mismatch for a"):
        loader._fill_in_place({"a": tp.zeros(2)}, {"a": tp.ones(3)})


def test_filling_adds_missing_keys():
    state_dict = {}

    loader._fill_in_place(state_dict, {"a": [1, 2]})

    assert state_dict["a"] == [1, 2]


def test_filling_recurses_into_nested_dictionaries():
    state_dict = {"a": {"x": 1, "keep": 0}}

    loader._fill_in_place(state_dict, {"a": {"x": 2, "y": 3}})

    assert state_dict == {"a": {"x": 2, "keep": 0, "y": 3}}


def test_filling_lists_replaces_values_and_tensors():
    state_dict = {"a": [{"x": 1}, tp.zeros(2)]}

    loader._fill_in_place(state_dict, {"a": [{"x": 5}, tp.ones(2)]})

    assert state_dict["a"][0] == {"x": 5}
    assert state_dict["a"][1].tolist() == [1.0, 1.0]


def test_filling_lists_replaces_length_mismatches():
    state_dict = {"a": [1, 2, 3]}

    loader._fill_in_place(state_dict, {"a": [9]})

    assert state_dict["a"] == [9]


def test_filling_lists_rejects_tensor_shape_changes():
    with pytest.raises(RuntimeError, match=r"shape mismatch for a\[0\]"):
        loader._fill_in_place({"a": [tp.zeros(2)]}, {"a": [tp.ones(3)]})


def test_filling_scalars_replaces_the_value():
    state_dict = {"a": 1}

    loader._fill_in_place(state_dict, {"a": 5})

    assert state_dict["a"] == 5


def test_filling_objects_uses_load_state_dict():
    class Target:
        def __init__(self):
            self.loaded = None

        def load_state_dict(self, state):
            self.loaded = state

    target = Target()

    loader._fill_in_place({"a": target}, {"a": {"x": 1}})

    assert target.loaded == {"x": 1}


def test_filling_rejects_non_dictionary_snapshots():
    with pytest.raises(TypeError, match="must be a dictionary"):
        loader._fill_in_place({"a": 1}, 5)


class TensorLike:
    """A minimal tensor-like wrapper exposing a local shard."""

    def __init__(self, local):
        self.local = local
        self.device_mesh = object()

    @property
    def shape(self):
        return self.local.shape

    def to_local(self):
        return self.local


def test_filling_sharded_values_copies_the_local_shard():
    state_dict = {"a": TensorLike(tp.zeros(2))}

    loader._fill_in_place(state_dict, {"a": TensorLike(tp.ones(2))})

    assert state_dict["a"].local.tolist() == [1.0, 1.0]


def test_filling_sharded_values_requires_tensor_payloads():
    with pytest.raises(TypeError, match="not a tensor"):
        loader._fill_in_place(
            {"a": TensorLike(tp.zeros(2))}, {"a": TensorLike(5)}
        )


def test_filling_sharded_values_rejects_shape_changes():
    with pytest.raises(RuntimeError, match="shape mismatch for a"):
        loader._fill_in_place(
            {"a": TensorLike(tp.zeros(2))}, {"a": TensorLike(tp.ones(3))}
        )


# --- load flow -------------------------------------------------------------

class FakeDistWrapper:
    def __init__(self, process_group, use_dist, coordinator_rank):
        self.process_group = process_group
        self.use_dist = use_dist
        self.coordinator_rank = coordinator_rank
        self.rank = 3 if use_dist else 0
        self.is_coordinator = True
        self.calls = []

    def reduce_scatter(self, name, local_step, global_step):
        self.calls.append(("reduce_scatter", name))
        return global_step([local_step()])[0]

    def all_gather(self, name, fn):
        self.calls.append(("all_gather", name))
        fn()

    def barrier(self):
        if self.use_dist:
            self.calls.append("barrier")


class FakePlanner:
    def __init__(self):
        self.calls = []

    def set_up_planner(self, state_dict, metadata, is_coordinator):
        self.calls.append(("setup", metadata, is_coordinator))

    def create_local_plan(self):
        self.calls.append("local")
        return "local-plan"

    def create_global_plan(self, plans):
        self.calls.append(("global", plans))
        return "global-plan"

    def finish_plan(self, plan):
        self.calls.append(("finish", plan))
        return "final-plan"


class FakeReader:
    def __init__(self, metadata):
        self.metadata = metadata
        self.calls = []
        self.fail_read = False

    def read_metadata(self):
        self.calls.append("read-metadata")
        return self.metadata

    def set_up_storage_reader(
        self, metadata, is_coordinator, rank=None, use_collectives=True
    ):
        self.calls.append(
            ("setup", metadata, is_coordinator, rank, use_collectives)
        )

    def prepare_local_plan(self, plan):
        self.calls.append(("prepare-local", plan))
        return "prepared-local"

    def prepare_global_plan(self, plans):
        self.calls.append(("prepare-global", plans))
        return ["prepared-global"]

    def read_data(self, plan, planner):
        self.calls.append(("read", plan))
        if self.fail_read:
            raise RuntimeError("read failed")
        return SimpleNamespace(result=lambda: self.calls.append("result"))


def _install_wrapper(monkeypatch):
    created = []

    def factory(process_group, use_dist, coordinator_rank):
        wrapper = FakeDistWrapper(process_group, use_dist, coordinator_rank)
        created.append(wrapper)
        return wrapper

    monkeypatch.setattr(loader, "_DistWrapper", factory)
    return created


def test_load_without_distributed_uses_local_steps(monkeypatch):
    created = _install_wrapper(monkeypatch)
    metadata = Metadata({})
    reader = FakeReader(metadata)
    planner = FakePlanner()

    loader._load_state_dict({"a": tp.zeros(2)}, reader, no_dist=True, planner=planner)

    assert planner.calls == [
        ("setup", metadata, True),
        "local",
        ("global", ["prepared-local"]),
        ("finish", "prepared-global"),
    ]
    assert reader.calls == [
        "read-metadata",
        ("setup", metadata, True, 0, True),
        ("prepare-local", "local-plan"),
        ("prepare-global", "global-plan"),
        ("read", "final-plan"),
        "result",
    ]
    # Without distributed collectives the barrier is a no-op, but the plan
    # aggregation and data read still run through the wrapper locally.
    assert created[0].use_dist is False
    assert created[0].calls == [
        ("reduce_scatter", "checkpoint plan"),
        ("all_gather", "checkpoint read"),
    ]


def test_load_with_distributed_uses_collectives(monkeypatch):
    created = _install_wrapper(monkeypatch)
    reader = FakeReader(Metadata({}))
    planner = FakePlanner()

    loader._load_state_dict({"a": 1}, reader, no_dist=False, planner=planner)

    assert created[0].use_dist is True
    assert created[0].calls == [
        ("reduce_scatter", "checkpoint plan"),
        ("all_gather", "checkpoint read"),
        "barrier",
    ]


def test_load_accepts_rank_aware_metadata_readers(monkeypatch):
    created = _install_wrapper(monkeypatch)
    metadata = Metadata({})

    class RankedReader(FakeReader):
        def __init__(self):
            super().__init__(metadata)
            self.attempts = 0

        def read_metadata(self, rank=None):
            self.attempts += 1
            self.calls.append(("rank-metadata", rank))
            if rank is None:
                raise RuntimeError("needs a rank")
            return self.metadata

    reader = RankedReader()
    planner = FakePlanner()

    loader._load_state_dict({"a": 1}, reader, no_dist=True, planner=planner)

    assert reader.attempts == 2
    assert reader.calls[:2] == [("rank-metadata", None), ("rank-metadata", 0)]
    assert reader.calls[2][-1] is False
    # Rank-aware metadata readers disable the collective data read.
    assert created[0].use_dist is False
    assert created[0].calls == [("reduce_scatter", "checkpoint plan")]


def test_load_re_raises_unrecoverable_metadata_errors(monkeypatch):
    _install_wrapper(monkeypatch)
    metadata = Metadata({})

    class BrokenReader(FakeReader):
        def read_metadata(self, rank=None):
            raise RuntimeError("always broken")

    with pytest.raises(RuntimeError, match="always broken"):
        loader._load_state_dict(
            {"a": 1}, BrokenReader(metadata), no_dist=True, planner=FakePlanner()
        )


def test_load_re_raises_when_rank_is_unsupported(monkeypatch):
    _install_wrapper(monkeypatch)
    metadata = Metadata({})

    class PlainReader(FakeReader):
        def read_metadata(self):
            raise ValueError("plain failure")

    with pytest.raises(ValueError, match="plain failure"):
        loader._load_state_dict(
            {"a": 1}, PlainReader(metadata), no_dist=True, planner=FakePlanner()
        )


def test_load_requires_structured_metadata(monkeypatch):
    _install_wrapper(monkeypatch)

    with pytest.raises(TypeError, match="must be a Metadata object"):
        loader._load_state_dict(
            {"a": 1}, FakeReader("bad"), no_dist=True, planner=FakePlanner()
        )


def test_load_rolls_back_on_failure(monkeypatch):
    _install_wrapper(monkeypatch)
    metadata = Metadata({})
    reader = FakeReader(metadata)
    reader.fail_read = True
    original = tp.ones(2)
    state_dict = {"a": original.clone()}

    class MutatingPlanner(FakePlanner):
        def set_up_planner(self, state_dict, metadata, is_coordinator):
            state_dict["a"] = tp.full((2,), 9.0)

    with pytest.raises(RuntimeError, match="read failed"):
        loader._load_state_dict(
            state_dict, reader, no_dist=True, planner=MutatingPlanner()
        )

    assert state_dict["a"].tolist() == [1.0, 1.0]


# --- public entry points ---------------------------------------------------

def test_load_rejects_plain_sequences():
    with pytest.raises(TypeError, match="state_dict must be a dictionary"):
        loader.load([], checkpoint_id="checkpoint")


def test_load_converts_stateful_values_and_writes_back(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        loader,
        "_storage_setup",
        lambda storage_reader, checkpoint_id, reader: recorded.append(
            (storage_reader, checkpoint_id, reader)
        )
        or "reader",
    )

    def fake_load(state_dict, reader, **kwargs):
        recorded.append((dict(state_dict), kwargs))
        state_dict["stateful"] = {"restored": True}
        state_dict["plain"] = "restored"

    monkeypatch.setattr(loader, "_load_state_dict", fake_load)

    class Stateful:
        def __init__(self):
            self.loaded = None

        def state_dict(self):
            return {"value": 1}

        def load_state_dict(self, value):
            self.loaded = value

    stateful = Stateful()
    state_dict = {"stateful": stateful, "plain": "original"}

    loader.load(state_dict, checkpoint_id="checkpoint")

    assert recorded[0] == (None, "checkpoint", True)
    assert recorded[1][0] == {"stateful": {"value": 1}, "plain": "original"}
    assert stateful.loaded == {"restored": True}
    assert state_dict["plain"] == "restored"


def test_load_state_dict_resets_the_reader(monkeypatch):
    recorded = []

    class Reader:
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

    reader = Reader()
    monkeypatch.setattr(
        loader, "_load_state_dict", lambda *args, **kwargs: recorded.append(kwargs)
    )

    loader.load_state_dict(
        {"a": 1}, reader, coordinator_rank=2, no_dist=True, planner="planner"
    )

    assert reader.resets == 1
    assert recorded == [
        {
            "process_group": None,
            "coordinator_rank": 2,
            "no_dist": True,
            "planner": "planner",
        }
    ]


def test_load_state_dict_sets_no_dist_without_a_process_group(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        loader, "_load_state_dict", lambda *args, **kwargs: recorded.append(kwargs)
    )

    class Reader:
        def reset(self):
            pass

    loader.load_state_dict({"a": 1}, Reader())

    assert recorded[0]["no_dist"] is True


def test_load_from_keys_accepts_a_single_name(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        loader, "_storage_setup", lambda *args, **kwargs: "reader"
    )
    monkeypatch.setattr(
        loader,
        "_load_state_dict",
        lambda state_dict, reader, **kwargs: recorded.append(kwargs),
    )

    result = loader._load_state_dict_from_keys("weight", checkpoint_id="checkpoint")

    assert result == {}
    assert recorded[0]["planner"].keys == {"weight"}
    assert recorded[0]["no_dist"] is True


def test_load_from_keys_accepts_a_set(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        loader, "_storage_setup", lambda *args, **kwargs: "reader"
    )
    monkeypatch.setattr(
        loader,
        "_load_state_dict",
        lambda state_dict, reader, **kwargs: recorded.append(kwargs),
    )

    loader._load_state_dict_from_keys(keys={"a", "b"})

    assert recorded[0]["planner"].keys == {"a", "b"}
