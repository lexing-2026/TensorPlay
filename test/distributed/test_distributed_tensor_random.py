"""Random-state accounting for distributed tensor execution."""

import warnings

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor import _random as random_state
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor.placement_types import Replicate, Shard


class FakeHandle:
    def __init__(self, available=True):
        self.available = available
        self.state = tp.zeros(16, dtype=tp.uint8)
        self.written = []

    def is_available(self):
        return self.available

    def current_device(self):
        return 0

    def get_rng_state(self):
        return self.state

    def set_rng_state(self, value):
        self.written.append(value)


class Mesh:
    def __init__(self, shape=(2,), coordinate=(1,), device_type="cpu"):
        self.shape = tuple(shape)
        self.coordinate = coordinate
        self.device_type = device_type

    def get_coordinate(self):
        return self.coordinate

    def size(self, dimension):
        return self.shape[dimension]


@pytest.fixture(autouse=True)
def reset_global_tracker(monkeypatch):
    monkeypatch.setattr(random_state, "_rng_tracker", None)


def install_handle(monkeypatch, handle):
    monkeypatch.setattr(random_state, "_get_device_handle", lambda device_type: handle)


def make_tracker(monkeypatch, handle=None, sync=False):
    handle = handle or FakeHandle()
    install_handle(monkeypatch, handle)
    return random_state.OffsetBasedRNGTracker("cpu", run_state_sync=sync)


def spec(shape, placements, coordinate=(1,), mesh_shape=(2,)):
    mesh = Mesh(mesh_shape, coordinate)
    strides = []
    running = 1
    for size in reversed(shape):
        strides.append(running)
        running *= size
    meta = TensorMeta(shape, tuple(reversed(strides)), tp.float32)
    return DTensorSpec(mesh, placements, tensor_meta=meta)


# --- mesh probing ----------------------------------------------------------

def test_a_mesh_with_rng_support_is_reported(monkeypatch):
    install_handle(monkeypatch, FakeHandle())

    assert random_state.is_rng_supported_mesh(Mesh()) is True


def test_an_unsupported_mesh_warns(monkeypatch):
    install_handle(monkeypatch, None)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert random_state.is_rng_supported_mesh(Mesh()) is False

    assert len(caught) == 1
    assert "may be incomplete" in str(caught[0].message)


# --- seeding ---------------------------------------------------------------

def test_seeding_needs_a_device_handle(monkeypatch):
    install_handle(monkeypatch, None)

    with pytest.raises(NotImplementedError, match="RNG support"):
        random_state.manual_seed(1, Mesh())


def test_seeding_is_rejected_outside_the_mesh(monkeypatch):
    install_handle(monkeypatch, FakeHandle())

    with pytest.raises(RuntimeError, match="current rank to belong"):
        random_state.manual_seed(1, Mesh(coordinate=None))


def test_seeding_creates_and_reuses_the_global_tracker(monkeypatch):
    handle = FakeHandle()
    created = []
    install_handle(monkeypatch, handle)

    real_tracker = random_state.OffsetBasedRNGTracker

    def factory(device_type, run_state_sync):
        created.append((device_type, run_state_sync))
        return real_tracker(device_type, run_state_sync=run_state_sync)

    monkeypatch.setattr(random_state, "OffsetBasedRNGTracker", factory)

    random_state.manual_seed(11, Mesh())
    random_state.manual_seed(22, Mesh())

    assert created == [("cpu", False)]
    assert random_state._rng_tracker.get_seed("parallel-rng") == 22


# --- base tracker ----------------------------------------------------------

def test_the_base_tracker_requires_an_available_device(monkeypatch):
    install_handle(monkeypatch, None)
    with pytest.raises(RuntimeError, match="available RNG device"):
        random_state._RNGStateTracker("cpu")

    install_handle(monkeypatch, FakeHandle(available=False))
    with pytest.raises(RuntimeError, match="available RNG device"):
        random_state._RNGStateTracker("cpu")


def test_the_base_tracker_reports_its_abstract_hooks(monkeypatch):
    install_handle(monkeypatch, FakeHandle())
    tracker = random_state._RNGStateTracker("cpu")

    with pytest.raises(NotImplementedError):
        tracker._distribute_region(None)
    with pytest.raises(NotImplementedError):
        tracker._manual_seed(1)


def test_the_base_tracker_starts_with_no_states(monkeypatch):
    install_handle(monkeypatch, FakeHandle())
    tracker = random_state._RNGStateTracker("cpu")

    assert tracker.rng_states == {}
    assert tracker.distribute_region_enabled is True


def test_the_region_switch_is_coerced_to_a_boolean(monkeypatch):
    install_handle(monkeypatch, FakeHandle())
    tracker = random_state._RNGStateTracker("cpu")

    tracker.distribute_region_enabled = 0
    assert tracker.distribute_region_enabled is False

    tracker.distribute_region_enabled = "yes"
    assert tracker.distribute_region_enabled is True


# --- seed and offset accessors --------------------------------------------

def test_a_seed_round_trips_through_the_state(monkeypatch):
    tracker = make_tracker(monkeypatch)

    tracker.set_seed("parallel-rng", 987654321)

    assert tracker.rng_state_is_sync("parallel-rng") is True
    assert tracker.get_seed("parallel-rng") == 987654321


def test_a_new_seed_starts_with_a_zero_offset(monkeypatch):
    tracker = make_tracker(monkeypatch)

    tracker.set_seed("parallel-rng", 5)

    assert tracker.get_offset("parallel-rng") == 0
    assert tracker.rng_states["parallel-rng"].numel() == 16


def test_an_unknown_seed_is_reported(monkeypatch):
    tracker = make_tracker(monkeypatch)

    with pytest.raises(RuntimeError, match="does not have random state missing"):
        tracker.get_seed("missing")


def test_an_offset_round_trips_through_the_state(monkeypatch):
    tracker = make_tracker(monkeypatch)
    tracker.set_seed("parallel-rng", 1)

    tracker.set_offset("parallel-rng", 42)

    assert tracker.get_offset("parallel-rng") == 42
    assert tracker.get_seed("parallel-rng") == 1


def test_an_unknown_offset_is_reported(monkeypatch):
    tracker = make_tracker(monkeypatch)

    with pytest.raises(RuntimeError, match="does not have random state missing"):
        tracker.get_offset("missing")

    with pytest.raises(RuntimeError, match="does not have random state missing"):
        tracker.set_offset("missing", 1)


def test_rng_state_presence_is_reported(monkeypatch):
    tracker = make_tracker(monkeypatch)

    assert tracker.rng_state_is_sync("parallel-rng") is True
    assert tracker.rng_state_is_sync("other") is False


# --- tracker construction --------------------------------------------------

def test_construction_seeds_the_parallel_state(monkeypatch):
    tracker = make_tracker(monkeypatch)

    assert set(tracker.rng_states) == {"parallel-rng"}
    assert tracker.rng_states["parallel-rng"].device.type == "cpu"


def test_construction_can_synchronise_the_state(monkeypatch):
    calls = []
    monkeypatch.setattr(
        random_state.dist,
        "broadcast",
        lambda tensor, source: calls.append((tensor.shape, source)),
    )

    tracker = make_tracker(monkeypatch, sync=True)

    assert len(calls) == 1
    assert calls[0][1] == 0
    assert set(tracker.rng_states) == {"parallel-rng"}


# --- forking and regions ---------------------------------------------------

def test_forking_restores_both_generators(monkeypatch):
    handle = FakeHandle()
    tracker = make_tracker(monkeypatch, handle)
    cpu_state = tp.get_rng_state().clone()

    with tracker._fork_rng():
        tp.manual_seed(1234)

    assert tp.equal(tp.get_rng_state(), cpu_state) is True
    assert handle.written


def test_a_disabled_region_keeps_the_offset(monkeypatch):
    tracker = make_tracker(monkeypatch)
    tracker.set_offset("parallel-rng", 3)
    tracker.distribute_region_enabled = False

    with tracker._distribute_region(spec((8,), (Shard(0),))):
        pass

    assert tracker.get_offset("parallel-rng") == 3


def test_a_region_requires_a_synchronised_state(monkeypatch):
    tracker = make_tracker(monkeypatch)
    tracker.rng_states.pop("parallel-rng")

    with pytest.raises(RuntimeError, match="must be synchronized"):
        with tracker._distribute_region(spec((8,), (Shard(0),))):
            pass


def test_a_region_reserves_and_then_advances_the_offset(monkeypatch):
    tracker = make_tracker(monkeypatch)
    assert tracker.get_offset("parallel-rng") == 0

    with tracker._distribute_region(spec((8,), (Shard(0),))):
        assert tracker.get_offset("parallel-rng") == 4

    assert tracker.get_offset("parallel-rng") == 8


def test_a_replicated_region_does_not_reserve_space_before_running(monkeypatch):
    # Only the post-operation step consumes the input size.
    tracker = make_tracker(monkeypatch)

    with tracker._distribute_region(spec((8,), (Replicate(),))):
        assert tracker.get_offset("parallel-rng") == 0

    assert tracker.get_offset("parallel-rng") == 8


# --- offset arithmetic -----------------------------------------------------

def test_the_linear_shard_index_obeys_row_major_order(monkeypatch):
    tracker = make_tracker(monkeypatch)

    assert tracker._calc_shard_linear_idx([0, 0], [2, 3]) == 0
    assert tracker._calc_shard_linear_idx([1, 0], [2, 3]) == 3
    assert tracker._calc_shard_linear_idx([1, 2], [2, 3]) == 5


def test_the_pre_operation_offset_counts_local_shards(monkeypatch):
    tracker = make_tracker(monkeypatch)
    target = spec((8, 16), (Shard(0), Shard(1)), coordinate=(1, 3), mesh_shape=(2, 4))

    tracker._set_pre_op_offset(target)

    assert tracker.get_offset("parallel-rng") == 112


def test_the_pre_operation_offset_uses_the_first_rank_for_sharding(monkeypatch):
    tracker = make_tracker(monkeypatch)
    target = spec((8,), (Shard(0),), coordinate=(0,))

    tracker._set_pre_op_offset(target)

    assert tracker.get_offset("parallel-rng") == 0


def test_the_pre_operation_offset_for_a_replicated_spec_is_zero(monkeypatch):
    tracker = make_tracker(monkeypatch)
    tracker.set_offset("parallel-rng", 6)
    target = spec((8,), (Replicate(),))

    tracker._set_pre_op_offset(target)

    assert tracker.get_offset("parallel-rng") == 6


def test_the_pre_operation_offset_requires_a_mesh_coordinate(monkeypatch):
    tracker = make_tracker(monkeypatch)
    target = spec((8,), (Shard(0),), coordinate=None)

    with pytest.raises(AssertionError):
        tracker._set_pre_op_offset(target)


def test_the_post_operation_offset_rounds_up_to_a_multiple_of_four(monkeypatch):
    tracker = make_tracker(monkeypatch)
    target = spec((5,), (Replicate(),))

    tracker._set_post_op_offset(target, 10)

    assert tracker.get_offset("parallel-rng") == 18


def test_the_post_operation_offset_handles_a_scalar_shape(monkeypatch):
    tracker = make_tracker(monkeypatch)
    target = spec((), (Replicate(),))

    tracker._set_post_op_offset(target, 1)

    assert tracker.get_offset("parallel-rng") == 5
