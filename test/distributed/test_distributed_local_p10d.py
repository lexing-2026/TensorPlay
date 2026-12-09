"""Collective emulation for the local-tensor backend.

The backend runs every rank of a group inside one process and applies the
collective directly to the per-rank shards.  These tests drive those routines on
multi-rank containers so the grouping, spacing and reduction logic is visible.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed import distributed_core
from tensorplay.distributed import _local_tensor as local
from tensorplay.distributed._local_tensor import _p10d as p10d


class Group:
    """Minimal process group carrying explicit ranks."""

    def __init__(self, ranks):
        self.ranks = ranks


@pytest.fixture(autouse=True)
def _groups(monkeypatch, single_rank_group):
    original = dist.get_process_group_ranks

    def ranks(group):
        if isinstance(group, Group):
            return list(group.ranks)
        return original(group)

    monkeypatch.setattr(dist, "get_process_group_ranks", ranks)


def local_tensor(shards):
    return local.LocalTensor(shards)


# --- spacing helpers -------------------------------------------------------


def test_gcd_reduces_the_sequence():
    assert p10d._gcd_list([]) == 0
    assert p10d._gcd_list([6, 9]) == 3


def test_indices_form_a_regular_layout():
    assert p10d._indices_to_layout([0, 2, 4]) == ((3,), (2,))
    assert p10d._indices_to_layout([0, 1, 4, 5]) == ((2, 2), (4, 1))


def test_irregular_indices_are_rejected():
    with pytest.raises(AssertionError, match="regular layout"):
        p10d._indices_to_layout([0, 2, 3])


def test_repeated_indices_are_rejected():
    with pytest.raises(AssertionError, match="sorted and unique"):
        p10d._indices_to_layout([0, 0])


def test_prepare_collective_groups_returns_offsets():
    assert p10d._prepare_collective_groups(Group([0, 2])) == ([0, 2], [0, 1], 0)
    assert p10d._prepare_collective_groups(Group([0, 1, 2, 3])) == (
        [0, 1, 2, 3],
        [0],
        0,
    )


def test_prepare_collective_groups_requires_sorted_ranks():
    with pytest.raises(AssertionError):
        p10d._prepare_collective_groups(Group([2, 0]))


def test_unrecognized_groups_pass_through():
    value = object()

    assert p10d._resolve_pg_or_name(value) is value


# --- reductions ------------------------------------------------------------


def test_sum_reduction_adds_shards():
    first = tp.ones(4)
    second = tp.full((4,), 3.0)

    assert p10d._local_reduce(dist.ReduceOp.SUM, [first, second]).tolist() == [
        4.0,
        4.0,
        4.0,
        4.0,
    ]


def test_average_reduction_means_shards():
    first = tp.ones(2)
    second = tp.full((2,), 3.0)

    assert p10d._local_reduce(dist.ReduceOp.AVG, [first, second]).tolist() == [2.0, 2.0]


def test_product_and_extrema_reductions():
    first = tp.tensor([2.0, 5.0])
    second = tp.tensor([3.0, 4.0])

    assert p10d._local_reduce("product", [first, second]).tolist() == [6.0, 20.0]
    assert p10d._local_reduce("min", [first, second]).tolist() == [2.0, 4.0]
    assert p10d._local_reduce("max", [first, second]).tolist() == [3.0, 5.0]


def test_bitwise_reductions_need_integer_shards():
    first = tp.tensor([1, 2, 3, 4], dtype=tp.int64)
    second = tp.tensor([3, 2, 1, 0], dtype=tp.int64)

    assert p10d._local_reduce("band", [first, second]).tolist() == [1, 2, 1, 0]
    assert p10d._local_reduce("bor", [first, second]).tolist() == [3, 2, 3, 4]
    assert p10d._local_reduce("bxor", [first, second]).tolist() == [2, 0, 2, 4]
    assert p10d._local_reduce("bitwise_and", [first, second]).tolist() == [1, 2, 1, 0]


def test_reduction_accepts_an_object_with_an_op_method():
    class Operation:
        def op(self):
            return dist.ReduceOp.SUM

    assert p10d._local_reduce(Operation(), [tp.ones(2)]).tolist() == [1.0, 1.0]


def test_scaled_partial_sums_are_rejected():
    with pytest.raises(NotImplementedError, match="PREMUL_SUM"):
        p10d._local_reduce("premul_sum", [tp.ones(2)])


def test_empty_reductions_are_rejected():
    with pytest.raises(ValueError, match="empty tensor list"):
        p10d._local_reduce("sum", [])


def test_unknown_reductions_are_rejected():
    with pytest.raises(NotImplementedError, match="not supported"):
        p10d._local_reduce("median", [tp.ones(2)])


# --- collectives -----------------------------------------------------------


def test_all_reduce_rewrites_every_shard():
    value = local_tensor({0: tp.ones(2), 1: tp.full((2,), 3.0)})

    tensors, work = p10d._local_all_reduce_(
        [value], Group([0, 1]), dist.ReduceOp.SUM
    )

    assert tensors[0] is value
    assert work.is_completed() is True
    assert value._local_tensors[0].tolist() == [4.0, 4.0]
    assert value._local_tensors[1].tolist() == [4.0, 4.0]


def test_all_reduce_requires_one_local_tensor():
    with pytest.raises(AssertionError):
        p10d._local_all_reduce_([], dist.group.WORLD, dist.ReduceOp.SUM)
    with pytest.raises(AssertionError, match="input must be a LocalTensor"):
        p10d._local_all_reduce_([tp.ones(2)], dist.group.WORLD, dist.ReduceOp.SUM)


def test_broadcast_copies_the_root_shard():
    value = local_tensor({0: tp.ones(2), 1: tp.full((2,), 3.0)})

    _, work = p10d._local_broadcast_([value], Group([0, 1]), 0, 0)

    assert work.is_completed() is True
    assert value._local_tensors[1].tolist() == [1.0, 1.0]


def test_broadcast_requires_the_root_tensor_argument():
    value = local_tensor({0: tp.ones(2)})

    with pytest.raises(AssertionError):
        p10d._local_broadcast_([value], dist.group.WORLD, 0, 1)


def test_all_gather_concatenates_group_shards():
    value = local_tensor({0: tp.ones((2, 2)), 1: tp.full((2, 2), 3.0)})

    gathered = p10d._local_functional_all_gather_into_tensor(value, 2, Group([0, 1]))

    assert isinstance(gathered, local.LocalTensor)
    assert gathered._local_tensors[0].shape == (4, 2)


def test_all_gather_requires_a_local_tensor():
    with pytest.raises(AssertionError, match="input must be a LocalTensor"):
        p10d._local_functional_all_gather_into_tensor(tp.ones(2), 1, Group([0]))


def test_reduce_scatter_splits_the_reduction():
    value = local_tensor({0: tp.ones(6), 1: tp.ones(6)})

    result = p10d._local_functional_reduce_scatter_tensor(
        value, dist.ReduceOp.SUM, 2, Group([0, 1])
    )

    assert result._local_tensors[0].shape == (3,)
    assert result._local_tensors[1].shape == (3,)


def test_reduce_scatter_requires_a_local_tensor():
    with pytest.raises(AssertionError, match="input must be a LocalTensor"):
        p10d._local_functional_reduce_scatter_tensor(
            tp.ones(4), dist.ReduceOp.SUM, 1, Group([0])
        )


def test_shard_dim_all_to_all_reshards_a_gathered_dimension():
    value = local_tensor({0: tp.ones((2, 4)), 1: tp.ones((2, 4))})

    result = p10d._local_functional_shard_dim_alltoall(value, 0, 1, Group([0, 1]))

    assert result._local_tensors[0].shape == (4, 2)


def test_all_to_all_single_splits_and_joins_shards():
    value = local_tensor({0: tp.arange(4), 1: tp.arange(4)})

    result = p10d._local_functional_all_to_all_single(value, [4], [4], Group([0]))

    assert result._local_tensors[0].tolist() == [0, 1, 2, 3]


def test_coalesced_all_reduce_handles_each_tensor():
    value = local_tensor({0: tp.ones(2), 1: tp.ones(2)})

    work = p10d._local_allreduce_coalesced_(
        [value], Group([0, 1]), dist.ReduceOp.SUM
    )

    assert work.is_completed() is True
    assert value._local_tensors[0].tolist() == [2.0, 2.0]


def test_barrier_requires_a_local_tensor():
    value = local_tensor({0: tp.ones(2)})

    assert (
        p10d._local_barrier(value, dist.group.WORLD, [], True, -1).is_completed()
        is True
    )
    with pytest.raises(AssertionError, match="barrier tensor"):
        p10d._local_barrier(tp.ones(2), dist.group.WORLD, [], True, -1)


def test_monitored_barrier_requires_a_local_tensor():
    value = local_tensor({0: tp.ones(2)})

    assert (
        p10d._local_monitored_barrier_(
            value, dist.group.WORLD, [], 1, True
        )
        is None
    )
    with pytest.raises(AssertionError, match="barrier tensor"):
        p10d._local_monitored_barrier_(
            tp.ones(2), dist.group.WORLD, [], 1, True
        )


# --- point to point --------------------------------------------------------


def test_send_needs_a_running_local_runner():
    value = local_tensor({0: tp.ones(2)})

    with pytest.raises(RuntimeError, match="LocalRunnerMode"):
        p10d._local_send([value], dist.group.WORLD, 0, 0)


def test_receive_needs_a_running_local_runner():
    value = local_tensor({0: tp.ones(2)})

    with pytest.raises(RuntimeError, match="LocalRunnerMode"):
        p10d._local_recv_([value], dist.group.WORLD, 0, 0)


def test_send_and_receive_validate_their_arguments():
    with pytest.raises(AssertionError, match="one LocalTensor"):
        p10d._local_send([tp.ones(2)], dist.group.WORLD, 0, 0)
    with pytest.raises(AssertionError, match="one LocalTensor"):
        p10d._local_recv_([tp.ones(2)], dist.group.WORLD, 0, 0)


def test_receive_any_source_also_needs_a_runner():
    value = local_tensor({0: tp.ones(2)})

    with pytest.raises(RuntimeError, match="LocalRunnerMode"):
        p10d._local_recv_any_source_([value], dist.group.WORLD, 0)


def test_attach_rank_records_the_source():
    value = local_tensor({0: tp.ones(2)})

    assert p10d._attach_rank(value, 3) is value
    assert value.__src_rank__ == 3


def test_attach_rank_unwraps_a_local_tensor_attribute():
    value = local_tensor({0: tp.ones(2)})
    wrapper = SimpleNamespace(_local_tensor=value)

    result = p10d._attach_rank(wrapper, 1)

    assert result is value
    assert value.__src_rank__ == 1


def test_p2p_op_runs_once_per_source_rank(monkeypatch):
    value = local_tensor({0: tp.ones(2), 1: tp.full((2,), 2.0)})
    destination = local.LocalIntNode({0: 7, 1: 8})

    def send(tensor, dst):
        return (dst, tensor.__src_rank__)

    monkeypatch.setattr(distributed_core, "isend", send)

    assert p10d.local_p2p_op(destination, value, distributed_core.isend) == [
        (7, 0),
        (8, 1),
    ]


def test_p2p_op_requires_a_local_integer_node():
    value = local_tensor({0: tp.ones(2)})

    with pytest.raises(AssertionError, match="one value per source rank"):
        p10d.local_p2p_op(5, value, distributed_core.isend)


def test_p2p_op_rejects_other_operations():
    value = local_tensor({0: tp.ones(2)})
    destination = local.LocalIntNode({0: 7})

    with pytest.raises(ValueError, match="Invalid ``op``"):
        p10d.local_p2p_op(destination, value, lambda tensor, dst: dst)


def test_wait_all_accepts_none_lists_and_handles():
    calls = []

    class Work:
        def wait(self):
            calls.append("wait")

    assert p10d.wait_all(None) is None
    assert p10d.wait_all([None, Work()]) is None
    assert calls == ["wait"]


# --- work handles ----------------------------------------------------------


def test_work_starts_completed_without_a_callback():
    work = p10d._P10dWork()

    assert work.is_completed() is True
    assert work.wait() is True


def test_work_runs_its_callback_once():
    calls = []
    work = p10d._P10dWork(done=lambda: calls.append("done"))

    assert work.is_completed() is False
    assert work.wait() is True
    assert work.wait() is True
    assert work.is_completed() is True
    assert calls == ["done"]


def test_work_records_its_callback_error():
    work = p10d._P10dWork(done=lambda: (_ for _ in ()).throw(RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        work.wait()
    assert work.is_completed() is True
    with pytest.raises(RuntimeError, match="boom"):
        work.wait()


def test_work_reports_tensors_and_source():
    work = p10d._P10dWork(tensors=[1, 2], source_rank=3)

    assert work._result_tensors() == [1, 2]
    assert work._source_rank() == 3


def test_work_future_resolves_the_tensors():
    work = p10d._P10dWork(tensors=[1, 2])

    future = work.get_future()

    assert future.done() is False
    future.wait()
    assert future.value() == [1, 2]


def test_work_future_propagates_failures():
    work = p10d._P10dWork(done=lambda: (_ for _ in ()).throw(RuntimeError("boom")))

    future = work.get_future()

    with pytest.raises(RuntimeError, match="boom"):
        future.wait()


def test_aborting_incomplete_work_completes_it():
    work = p10d._P10dWork(done=lambda: None)

    work.abort()

    assert work.is_completed() is True
    assert work._done is None
