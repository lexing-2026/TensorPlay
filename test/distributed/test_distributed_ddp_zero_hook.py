"""DDP communication hooks that overlap a ZeRO optimizer step."""

import weakref

import pytest

import tensorplay as tp
from tensorplay.distributed.algorithms.ddp_comm_hooks import ddp_zero_hook as hooks
from tensorplay.distributed.optim.zero_redundancy_optimizer import (
    _OverlapInfo,
    _OverlapStatus,
)


class FakeFuture:
    def __init__(self, value=None):
        self.value = value
        self.waited = False

    def wait(self):
        self.waited = True
        return self.value

    def then(self, callback):
        return FakeFuture(callback(self))


class Bucket:
    def __init__(self, index, gradients=(), parameters=()):
        self._index = index
        self._gradients = list(gradients)
        self._parameters = list(parameters)

    def index(self):
        return self._index

    def gradients(self):
        return self._gradients

    def parameters(self):
        return self._parameters

    def buffer(self):
        return "buffer"


class Assignment:
    def __init__(self, offset, parameters, tensor="tensor"):
        self.offset = offset
        self.parameters = parameters
        self.tensor = tensor


class Zero:
    def __init__(self, world_size=1, rank=0, local_params=None):
        self._overlap_with_ddp = True
        self._overlap_info = _OverlapInfo(world_size)
        self.global_rank = rank
        self.process_group = object()
        self.optim = type("Optim", (), {})()
        self.optim.param_groups = [{"params": list(local_params or [])}]
        self._bucket_assignments_per_rank = [{} for _ in range(world_size)]
        self.steps = []
        self.initialized = 0

    def _local_step(self, gradients):
        self.steps.append(gradients)

    def _init_zero_for_overlap(self):
        self.initialized += 1


class DDP:
    def __init__(self, rebuilt=True, lazy_init=True):
        self._has_rebuilt_buckets = rebuilt
        self._lazy_init_ran = lazy_init
        self.process_group = object()


@pytest.fixture(autouse=True)
def non_gloo_backend(monkeypatch):
    monkeypatch.setattr(hooks.dist, "get_backend", lambda group: "nccl")


def setup_zero(world_size=1, rank=0, local_params=()):
    zero = Zero(world_size, rank, local_params)
    zero._overlap_info.status = _OverlapStatus.INITIALIZED
    return zero


# --- local step ------------------------------------------------------------

def test_a_local_step_needs_a_single_parameter_group():
    zero = setup_zero()
    zero.optim.param_groups.append({"params": []})

    with pytest.raises(AssertionError, match="single parameter group"):
        hooks._perform_local_step(Bucket(0), zero, 0)


def test_a_local_step_needs_an_assigned_bucket():
    with pytest.raises(AssertionError, match="not assigned"):
        hooks._perform_local_step(Bucket(0), setup_zero(), 0)


def test_a_local_step_passes_only_the_bucket_gradients():
    zero = setup_zero(local_params=[tp.zeros(1), tp.zeros(1)])
    zero._overlap_info.offsets[0] = 1
    zero._bucket_assignments_per_rank[0][0] = Assignment(
        offset=1, parameters=[tp.zeros(1)]
    )
    bucket = Bucket(0, gradients=[tp.full((1,), 1.0), tp.full((1,), 2.0)])

    hooks._perform_local_step(bucket, zero, 0)

    gradients = zero.steps[0]
    assert gradients[0] is None
    assert gradients[1].tolist() == [2.0]


def test_a_local_step_prepends_missing_parameter_slots():
    zero = setup_zero(local_params=[tp.zeros(1), tp.zeros(1)])
    zero._overlap_info.offsets[0] = 0
    zero._bucket_assignments_per_rank[0][0] = Assignment(
        offset=0, parameters=[tp.zeros(1)]
    )

    hooks._perform_local_step(Bucket(0, gradients=[tp.ones(1)]), zero, 0)

    gradients = zero.steps[0]
    assert gradients[0].tolist() == [1.0]
    assert gradients[1] is None


# --- broadcast -------------------------------------------------------------

def test_a_broadcast_needs_the_rank_assignment_table():
    with pytest.raises(AssertionError, match="not fully constructed"):
        hooks._broadcast_bucket(0, setup_zero())


def test_a_broadcast_needs_an_assigned_rank():
    zero = setup_zero()
    zero._overlap_info.assigned_ranks_per_bucket.append(set())

    with pytest.raises(AssertionError, match="at least one rank"):
        hooks._broadcast_bucket(0, zero)


def test_a_broadcast_sends_from_every_assigned_rank(monkeypatch):
    calls = []
    monkeypatch.setattr(
        hooks.dist,
        "broadcast",
        lambda tensor, **kwargs: calls.append((tensor, kwargs)) or f"handle-{tensor}",
    )
    monkeypatch.setattr(hooks.dist, "get_global_rank", lambda group, rank: rank + 10)
    zero = setup_zero(world_size=2)
    zero._overlap_info.assigned_ranks_per_bucket.append({1, 0})
    zero._bucket_assignments_per_rank[0][0] = Assignment(0, [], "first")
    zero._bucket_assignments_per_rank[1][0] = Assignment(0, [], "second")

    hooks._broadcast_bucket(0, zero)

    assert [call[0] for call in calls] == ["first", "second"]
    assert calls[0][1]["src"] == 10
    assert calls[1][1]["src"] == 11
    assert calls[0][1]["async_op"] is True
    assert zero._overlap_info.broadcast_handles == ["handle-first", "handle-second"]


def test_a_broadcast_rejects_an_empty_tensor(monkeypatch):
    monkeypatch.setattr(hooks.dist, "broadcast", lambda *a, **k: "handle")
    zero = setup_zero()
    zero._overlap_info.assigned_ranks_per_bucket.append({0})
    zero._bucket_assignments_per_rank[0][0] = Assignment(0, [], None)

    with pytest.raises(AssertionError):
        hooks._broadcast_bucket(0, zero)


# --- bucket bookkeeping ----------------------------------------------------

def test_saving_bucket_information_rejects_an_empty_bucket():
    with pytest.raises(AssertionError, match="Empty bucket"):
        hooks._save_ddp_bucket_info(Bucket(0), setup_zero())


def test_saving_bucket_information_records_its_parameters():
    zero = setup_zero()
    parameters = [tp.zeros(1), tp.zeros(2)]

    hooks._save_ddp_bucket_info(Bucket(0, parameters=parameters), zero)

    assert zero._overlap_info.params_per_bucket == [parameters]
    assert zero._overlap_info.total_size is None


def test_saving_bucket_information_accumulates_sizes_when_sharding():
    zero = setup_zero()
    zero._overlap_info.shard_buckets = True
    zero._overlap_info.total_size = 0

    hooks._save_ddp_bucket_info(
        Bucket(0, parameters=[tp.zeros(3), tp.zeros(2)]), zero
    )

    assert zero._overlap_info.total_size == 5


def test_sharding_requires_a_size_accumulator():
    zero = setup_zero()
    zero._overlap_info.shard_buckets = True
    zero._overlap_info.total_size = None

    with pytest.raises(AssertionError):
        hooks._save_ddp_bucket_info(Bucket(0, parameters=[tp.zeros(1)]), zero)


# --- shared setup ----------------------------------------------------------

def test_setup_returns_while_the_buckets_are_still_being_built():
    ddp = DDP(rebuilt=False, lazy_init=False)
    zero = Zero()
    zero._overlap_info.status = _OverlapStatus.UNINITIALIZED

    hooks._hook_with_zero_step_setup(weakref.ref(ddp), zero, Bucket(0))

    assert zero._overlap_info.status is _OverlapStatus.UNINITIALIZED


def test_setup_rejects_a_premature_status_change():
    ddp = DDP(rebuilt=False, lazy_init=False)
    zero = Zero()
    zero._overlap_info.status = _OverlapStatus.INITIALIZED

    with pytest.raises(AssertionError):
        hooks._hook_with_zero_step_setup(weakref.ref(ddp), zero, Bucket(0))


def test_setup_marks_rebuilt_buckets_and_saves_the_first_bucket():
    zero = Zero()
    parameters = [tp.zeros(1)]
    ddp = DDP()

    hooks._hook_with_zero_step_setup(
        weakref.ref(ddp), zero, Bucket(1, parameters=parameters)
    )

    assert zero._overlap_info.status is _OverlapStatus.DDP_HAS_REBUILT_BUCKETS
    assert zero._overlap_info.params_per_bucket == [parameters]
    assert zero.initialized == 0


def test_setup_initializes_zero_on_the_first_bucket_after_collection():
    zero = Zero()
    zero._overlap_info.params_per_bucket = [[tp.zeros(1)]]
    ddp = DDP()

    hooks._hook_with_zero_step_setup(
        weakref.ref(ddp), zero, Bucket(0, parameters=[tp.zeros(1)])
    )

    assert zero.initialized == 1


# --- hook construction -----------------------------------------------------

def test_both_hooks_require_overlap_to_be_enabled():
    zero = setup_zero()
    zero._overlap_with_ddp = False

    with pytest.raises(ValueError, match="overlap_with_ddp=True"):
        hooks.hook_with_zero_step(lambda state, bucket: None, DDP(), zero)
    with pytest.raises(ValueError, match="overlap_with_ddp=True"):
        hooks.hook_with_zero_step_interleaved(lambda state, bucket: None, DDP(), zero)


def test_both_hooks_reject_the_gloo_backend(monkeypatch):
    monkeypatch.setattr(hooks.dist, "get_backend", lambda group: hooks.dist.Backend.GLOO)
    zero = setup_zero()

    with pytest.raises(RuntimeError, match="may meet hangs"):
        hooks.hook_with_zero_step(lambda state, bucket: None, DDP(), zero)
    with pytest.raises(RuntimeError, match="may meet hangs"):
        hooks.hook_with_zero_step_interleaved(lambda state, bucket: None, DDP(), zero)


def test_bucket_sharding_is_configured_on_the_overlap_info(monkeypatch):
    monkeypatch.setattr(hooks.dist, "get_backend", lambda group: "nccl")
    zero = setup_zero()

    hooks.hook_with_zero_step(lambda state, bucket: None, DDP(), zero, shard_buckets=True)

    assert zero._overlap_info.shard_buckets is True
    assert zero._overlap_info.total_size == 0


# --- non-interleaved hook --------------------------------------------------

def build_hook(zero, shard_buckets=False):
    ddp = DDP()
    hook = hooks.hook_with_zero_step(
        lambda state, bucket: FakeFuture(state), ddp, zero, shard_buckets
    )
    # The hook only holds a weak reference, so keep the instance alive.
    hook._ddp = ddp
    return hook


def ready_zero(num_buckets=2, rank=0, world_size=1):
    zero = setup_zero(world_size, rank)
    zero._overlap_info.params_per_bucket = [[tp.zeros(1)] for _ in range(num_buckets)]
    zero._overlap_info.assigned_ranks_per_bucket = [{rank} for _ in range(num_buckets)]
    for index in range(num_buckets):
        zero._bucket_assignments_per_rank[rank][index] = Assignment(0, [tp.zeros(1)])
    return zero


def test_the_hook_passes_through_before_zero_is_initialized():
    zero = setup_zero()
    zero._overlap_info.status = _OverlapStatus.DDP_HAS_REBUILT_BUCKETS
    zero._overlap_info.params_per_bucket = [[tp.zeros(1)]]
    hook = build_hook(zero)

    future = hook("state", Bucket(0, parameters=[tp.zeros(1)]))

    assert isinstance(future, FakeFuture)


def test_non_final_buckets_only_record_their_future():
    zero = ready_zero()
    hook = build_hook(zero)

    future = hook("state", Bucket(0, parameters=[tp.zeros(1)]))

    assert future.value == "state"
    assert zero._overlap_info.bucket_index_to_bucket
    assert zero._overlap_info.bucket_index_to_future
    assert zero._overlap_info.bucket_indices_seen == [0]
    assert zero.steps == []


def test_buckets_must_start_at_zero():
    zero = ready_zero()
    hook = build_hook(zero)

    with pytest.raises(AssertionError, match="start from 0"):
        hook("state", Bucket(1, parameters=[tp.zeros(1)]))


def test_buckets_must_arrive_in_incremental_order():
    zero = ready_zero(num_buckets=3)
    hook = build_hook(zero)
    zero._overlap_info.bucket_indices_seen = [0]

    with pytest.raises(AssertionError, match="incremental order"):
        hook("state", Bucket(2, parameters=[tp.zeros(1)]))


def test_the_final_bucket_runs_every_local_step(monkeypatch):
    local_steps = []
    broadcasts = []
    waits = []
    monkeypatch.setattr(
        hooks, "_perform_local_step", lambda bucket, zero, rank: local_steps.append(bucket.index())
    )
    monkeypatch.setattr(
        hooks, "_broadcast_bucket", lambda index, zero: broadcasts.append(index)
    )
    zero = ready_zero()
    zero._overlap_info.wait_for_broadcasts = lambda: waits.append("wait")
    zero._overlap_info.clear_per_iter_info = lambda: waits.append("clear")
    hook = build_hook(zero)

    hook("state", Bucket(0, parameters=[tp.zeros(1)]))
    hook("state", Bucket(1, parameters=[tp.zeros(1)]))

    assert local_steps == [0, 1]
    assert broadcasts == [0, 1]
    assert waits == ["wait", "clear"]
    assert zero._overlap_info.bucket_indices_seen == [0, 1]


def test_the_hook_needs_constructed_rank_assignments():
    zero = ready_zero()
    zero._overlap_info.assigned_ranks_per_bucket = []
    hook = build_hook(zero)

    with pytest.raises(AssertionError, match="not fully constructed"):
        hook("state", Bucket(0, parameters=[tp.zeros(1)]))


# --- interleaved hook ------------------------------------------------------

def build_interleaved(zero):
    ddp = DDP()
    hook = hooks.hook_with_zero_step_interleaved(
        lambda state, bucket: FakeFuture("bucket"), ddp, zero
    )
    hook._ddp = ddp
    return hook


def test_the_interleaved_hook_passes_through_before_initialization():
    zero = setup_zero()
    zero._overlap_info.status = _OverlapStatus.DDP_HAS_REBUILT_BUCKETS
    zero._overlap_info.params_per_bucket = [[tp.zeros(1)]]
    hook = build_interleaved(zero)

    future = hook("state", Bucket(0, parameters=[tp.zeros(1)]))

    assert future.value == "bucket"


def test_the_interleaved_hook_steps_each_bucket(monkeypatch):
    local_steps = []
    broadcasts = []
    waits = []
    monkeypatch.setattr(
        hooks, "_perform_local_step", lambda bucket, zero, rank: local_steps.append(bucket.index())
    )
    monkeypatch.setattr(
        hooks, "_broadcast_bucket", lambda index, zero: broadcasts.append(index)
    )
    zero = ready_zero()
    zero._overlap_info.wait_for_broadcasts = lambda: waits.append("wait")
    zero._overlap_info.clear_per_iter_info = lambda: waits.append("clear")
    hook = build_interleaved(zero)

    first = hook("state", Bucket(0, parameters=[tp.zeros(1)]))
    second = hook("state", Bucket(1, parameters=[tp.zeros(1)]))

    assert first.value == "buffer"
    assert second.value == "buffer"
    assert local_steps == [0, 1]
    assert broadcasts == [0, 1]
    assert waits == ["wait", "clear"]


def test_the_interleaved_hook_only_clears_after_the_final_bucket(monkeypatch):
    waits = []
    monkeypatch.setattr(hooks, "_perform_local_step", lambda *a: None)
    monkeypatch.setattr(hooks, "_broadcast_bucket", lambda *a: None)
    zero = ready_zero(num_buckets=3)
    zero._overlap_info.wait_for_broadcasts = lambda: waits.append("wait")
    zero._overlap_info.clear_per_iter_info = lambda: waits.append("clear")
    hook = build_interleaved(zero)

    hook("state", Bucket(0, parameters=[tp.zeros(1)]))
    assert waits == []

    hook("state", Bucket(1, parameters=[tp.zeros(1)]))
    hook("state", Bucket(2, parameters=[tp.zeros(1)]))

    assert waits == ["wait", "clear"]
