"""Store-based synchronization helpers and elastic data iterators."""

import datetime
import itertools

import pytest

import tensorplay.distributed as dist
from tensorplay.distributed.elastic.utils import store as elastic_store
from tensorplay.distributed.elastic.utils.data.cycling_iterator import CyclingIterator
from tensorplay.distributed.elastic.utils.data.elastic_distributed_sampler import (
    ElasticDistributedSampler,
)


@pytest.fixture
def file_store(tmp_path):
    return dist.FileStore(str(tmp_path / "coordination"))


# --- timeout handling ------------------------------------------------------


def test_a_missing_timeout_defaults_to_ten_minutes():
    assert elastic_store._to_seconds(None) == 600.0


def test_numbers_are_taken_as_seconds():
    assert elastic_store._to_seconds(3) == 3.0
    assert elastic_store._to_seconds(1.5) == 1.5


def test_timedeltas_convert_to_seconds():
    assert elastic_store._to_seconds(datetime.timedelta(seconds=4)) == 4.0
    assert elastic_store._to_seconds(datetime.timedelta(minutes=2)) == 120.0


def test_a_timeout_override_is_temporary(file_store):
    file_store.timeout = 9.0

    with elastic_store.store_timeout(file_store, 2) as current:
        assert current is file_store
        assert file_store.timeout == 2.0

    assert file_store.timeout == 9.0


def test_a_default_override_uses_the_ten_minute_default(file_store):
    with elastic_store.store_timeout(file_store):
        assert file_store.timeout == 600.0


def test_a_store_without_a_previous_timeout_keeps_the_override():
    class _Bare:
        pass

    bare = _Bare()

    with elastic_store.store_timeout(bare, 5):
        assert bare.timeout == 5.0

    # There was nothing to restore, so the override remains visible.
    assert bare.timeout == 5.0


def test_a_body_failure_still_restores_the_timeout(file_store):
    file_store.timeout = 7.0

    with pytest.raises(RuntimeError, match="boom"):
        with elastic_store.store_timeout(file_store, 1):
            raise RuntimeError("boom")

    assert file_store.timeout == 7.0


# --- gather helpers --------------------------------------------------------


def test_every_published_value_can_be_collected(file_store):
    for rank in range(3):
        file_store.set(f"payload{rank}", f"value-{rank}".encode())

    values = elastic_store.get_all(file_store, 0, "payload", 3, timeout=1)

    assert values == [b"value-0", b"value-1", b"value-2"]


def test_an_out_of_range_rank_is_rejected(file_store):
    file_store.set("payload0", b"x")

    with pytest.raises(ValueError, match="out of range"):
        elastic_store.get_all(file_store, 2, "payload", 2)


class _WaitingStore:
    def __init__(self, values):
        self.values = values
        self.waited = None

    def wait(self, keys, timeout=None):
        self.waited = (list(keys), timeout)
        return all(key in self.values for key in keys)

    def get(self, key, timeout=None):
        if key not in self.values:
            raise dist.StoreTimeoutError(f"{key} timed out")
        return self.values[key]


def test_every_key_is_waited_for_with_the_given_timeout():
    store = _WaitingStore({"payload0": b"x"})

    with pytest.raises(dist.StoreTimeoutError, match="payload1 timed out"):
        elastic_store.get_all(store, 0, "payload", 2, timeout=0.25)

    assert store.waited == (["payload0", "payload1"], 0.25)


def test_synchronize_publishes_then_collects(file_store):
    file_store.set("token0", b"peer-0")

    values = elastic_store.synchronize(
        file_store, b"mine", 1, 2, "token", timeout=1
    )

    assert values == [b"peer-0", b"mine"]
    assert file_store.get("token1") == b"mine"


def test_the_sole_member_marks_the_last_member(file_store):
    marker = elastic_store._barrier_nonblocking(file_store, 1, "turnstile")

    assert marker == "turnstile/last_member"
    assert file_store.get("turnstile/last_member") == b"1"


def test_a_nonblocking_barrier_does_not_mark_early_arrivals(file_store):
    elastic_store._barrier_nonblocking(file_store, 2, "gate")

    with pytest.raises(dist.StoreTimeoutError):
        file_store.get("gate/last_member", timeout=0.05)


def test_the_last_arrival_marks_the_member(file_store):
    elastic_store._barrier_nonblocking(file_store, 2, "pair")
    elastic_store._barrier_nonblocking(file_store, 2, "pair")

    assert file_store.get("pair/last_member") == b"1"


# --- blocking barrier ------------------------------------------------------


def test_passing_the_barrier_cleans_up_its_keys(file_store):
    with elastic_store.barrier(file_store, 1, "phase", timeout=1):
        assert file_store.get("phaseDONE") == b"1"

    for key in ("phaseARRIVED", "phaseDONE", "phaseDEPARTED"):
        with pytest.raises(dist.StoreTimeoutError):
            file_store.get(key, timeout=0.05)


def test_a_missing_peer_releases_the_barrier_instead_of_timing_out(file_store):
    # The store's wait distinguishes "ready" from "timed out" only by its
    # return value, which this routine treats as readiness either way. A
    # missing peer therefore delays one probe interval and then lets the
    # barrier through instead of raising.
    file_store.set("solo0", b"arrived")

    with elastic_store.barrier(file_store, 2, "solo", timeout=0.05):
        pass

    # Only one peer arrived, so the completion marker was never written.
    assert file_store.get("soloARRIVED") == b"1"


def test_an_extra_arrival_is_reported(file_store):
    file_store.set("overARRIVED", "5")

    with pytest.raises(RuntimeError, match="counted 6 arrivals for world size 2"):
        with elastic_store.barrier(file_store, 2, "over", timeout=0.1):
            pass


def test_missing_ranks_are_detected_best_effort(file_store):
    file_store.set("checkin0", b"0")
    file_store.set("checkin2", b"2")

    assert elastic_store._try_detecting_missing_ranks(
        file_store, 3, "checkin", 0.05
    ) == [1]


def test_a_complete_round_has_no_missing_ranks(file_store):
    for rank in range(3):
        file_store.set(f"present{rank}", b"x")

    assert elastic_store._try_detecting_missing_ranks(
        file_store, 3, "present", 0.05
    ) == []


# --- cycling iterator ------------------------------------------------------


def test_a_factory_restarts_the_data_each_epoch():
    def factory(epoch):
        return [epoch * 10 + index for index in range(2)]

    iterator = CyclingIterator(factory)

    produced = [next(iterator) for _ in range(5)]

    assert produced == [0, 1, 10, 11, 20]
    assert iterator.epoch == 2


def test_the_epoch_starts_at_the_requested_value():
    def factory(epoch):
        return [epoch]

    iterator = CyclingIterator(factory, start_epoch=4)

    assert next(iterator) == 4
    assert next(iterator) == 5
    assert iterator.epoch == 5


def test_a_bounded_iterator_stops_after_the_requested_epochs():
    def factory(epoch):
        return [epoch]

    iterator = CyclingIterator(2, factory)

    assert [next(iterator), next(iterator)] == [0, 1]
    with pytest.raises(StopIteration):
        next(iterator)


def test_the_positional_form_accepts_a_start_epoch():
    def factory(epoch):
        return [epoch]

    iterator = CyclingIterator(2, factory, 3)

    assert next(iterator) == 3
    assert iterator.epoch == 3


def test_a_factory_is_required():
    with pytest.raises(TypeError, match="iterable factory is required"):
        CyclingIterator()


def test_the_iterator_is_its_own_iterable():
    iterator = CyclingIterator(lambda epoch: [1])

    assert iter(iterator) is iterator
    assert next(iterator) == 1


# --- elastic sampler -------------------------------------------------------


def test_the_length_rounds_up_to_cover_the_dataset(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)

    assert len(ElasticDistributedSampler(range(5))) == 5
    assert len(ElasticDistributedSampler(range(5), start_rank=1)) == 5


def test_the_sampler_covers_every_index(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    produced = list(itertools.islice(iter(ElasticDistributedSampler(range(5))), 15))

    assert produced == [0, 1, 2, 3, 4, 1, 2, 3, 4, 2, 3, 4, 3, 4, 4]


def test_each_rank_shards_the_indices(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    first = list(itertools.islice(iter(ElasticDistributedSampler(range(5))), 6))
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    second = list(itertools.islice(iter(ElasticDistributedSampler(range(5))), 3))

    assert first == [0, 2, 4, 2, 4, 4]
    assert second == [1, 3, 3]


def test_a_start_rank_rotates_the_assignment(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    produced = list(
        itertools.islice(
            iter(ElasticDistributedSampler(range(5), start_rank=1)), 3
        )
    )

    assert produced == [1, 3, 3]


def test_a_zero_world_size_is_rejected(monkeypatch):
    # Both queries share one guarded block, so a reachable rank is needed
    # for the world-size validation to run at all.
    monkeypatch.setattr(dist, "get_world_size", lambda: 0)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    with pytest.raises(ValueError, match="world size must be positive"):
        next(iter(ElasticDistributedSampler(range(3))))


def test_an_uninitialized_process_group_falls_back_to_one_replica(monkeypatch):
    def unavailable():
        raise RuntimeError("no process group")

    monkeypatch.setattr(dist, "get_world_size", unavailable)
    monkeypatch.setattr(dist, "get_rank", unavailable)

    sampler = ElasticDistributedSampler(range(3))

    assert len(sampler) == 3
    assert next(iter(sampler)) == 0
