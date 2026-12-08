"""Every collective entry point executed over a one-rank process group.

A reduction over a single rank is the identity, which makes it possible to
check the shape, dtype and argument conventions of each entry point on a CPU
without coordinating a second process.
"""

import pytest

import tensorplay as tp
import tensorplay.distributed as dist


@pytest.mark.parametrize(
    "op, expected",
    [
        ("SUM", [6.0, 6.0]),
        ("AVG", [6.0, 6.0]),
        ("PRODUCT", [6.0, 6.0]),
        ("MIN", [6.0, 6.0]),
        ("MAX", [6.0, 6.0]),
    ],
)
def test_float_reductions_are_the_identity_for_one_rank(
    single_rank_group, op, expected
):
    value = tp.tensor([6.0, 6.0])

    single_rank_group.all_reduce(value, op=getattr(dist.ReduceOp, op))

    assert value.tolist() == expected


@pytest.mark.parametrize("op", ["BAND", "BOR", "BXOR"])
def test_bitwise_reductions_accept_integers(single_rank_group, op):
    value = tp.tensor([12, 10], dtype=tp.int64)

    single_rank_group.all_reduce(value, op=getattr(dist.ReduceOp, op))

    assert value.tolist() == [12, 10]


def test_additive_reductions_accept_complex_values(single_rank_group):
    value = tp.tensor([1.0 + 2.0j, 3.0 - 1.0j])

    single_rank_group.all_reduce(value, op=dist.ReduceOp.SUM)

    assert value.tolist() == [1.0 + 2.0j, 3.0 - 1.0j]


def test_complex_values_reject_non_additive_reductions(single_rank_group):
    with pytest.raises(RuntimeError, match="does not support complex"):
        single_rank_group.all_reduce(
            tp.tensor([1.0 + 2.0j]), op=dist.ReduceOp.PRODUCT
        )


def test_broadcast_keeps_the_payload(single_rank_group):
    value = tp.tensor([1.0, 2.0, 3.0])

    single_rank_group.broadcast(value, src=0)

    assert value.tolist() == [1.0, 2.0, 3.0]


def test_broadcast_rejects_a_root_outside_the_group(single_rank_group):
    with pytest.raises(ValueError):
        single_rank_group.broadcast(tp.zeros(2), src=5)


def test_reduce_addresses_the_root(single_rank_group):
    value = tp.tensor([2.0, 4.0])

    single_rank_group.reduce(value, dst=0, op=dist.ReduceOp.SUM)

    assert value.tolist() == [2.0, 4.0]


def test_reduce_rejects_a_root_outside_the_group(single_rank_group):
    with pytest.raises(ValueError):
        single_rank_group.reduce(tp.zeros(2), dst=5)


def test_all_gather_fills_one_output_per_rank(single_rank_group):
    outputs = [tp.zeros(2)]

    single_rank_group.all_gather(outputs, tp.tensor([1.0, 2.0]))

    assert outputs[0].tolist() == [1.0, 2.0]


def test_all_gather_checks_the_output_count(single_rank_group):
    with pytest.raises(RuntimeError, match="does not match"):
        single_rank_group.all_gather([tp.zeros(2), tp.zeros(2)], tp.ones(2))


def test_all_gather_into_tensor_writes_a_flat_buffer(single_rank_group):
    output = tp.zeros(2)

    single_rank_group.all_gather_into_tensor(output, tp.tensor([1.0, 2.0]))

    assert output.tolist() == [1.0, 2.0]


def test_all_gather_single_is_the_named_alias(single_rank_group):
    output = tp.zeros(2)

    single_rank_group.all_gather_single(output, tp.tensor([3.0, 4.0]))

    assert output.tolist() == [3.0, 4.0]


def test_all_gather_into_tensor_checks_the_output_size(single_rank_group):
    with pytest.raises(RuntimeError, match="expected"):
        single_rank_group.all_gather_into_tensor(tp.zeros(3), tp.ones(2))


def test_gather_sends_to_the_root_list(single_rank_group):
    outputs = [tp.zeros(2)]

    single_rank_group.gather(tp.tensor([5.0, 6.0]), gather_list=outputs, dst=0)

    assert outputs[0].tolist() == [5.0, 6.0]


def test_gather_checks_the_list_length(single_rank_group):
    with pytest.raises(ValueError, match="one tensor per"):
        single_rank_group.gather(
            tp.ones(2), gather_list=[tp.zeros(2), tp.zeros(2)], dst=0
        )


def test_gather_single_and_gather_into_tensor(single_rank_group):
    single = tp.zeros(2)
    flat = tp.zeros(2)

    single_rank_group.gather_single(tp.tensor([7.0, 8.0]), single, dst=0)
    single_rank_group.gather_into_tensor(tp.tensor([9.0, 10.0]), flat, dst=0)

    assert single.tolist() == [7.0, 8.0]
    assert flat.tolist() == [9.0, 10.0]


def test_scatter_reads_from_the_root_list(single_rank_group):
    output = tp.zeros(2)

    single_rank_group.scatter(
        output, scatter_list=[tp.tensor([11.0, 12.0])], src=0
    )

    assert output.tolist() == [11.0, 12.0]


def test_scatter_checks_the_list_length(single_rank_group):
    with pytest.raises(ValueError, match="one tensor per"):
        single_rank_group.scatter(
            tp.zeros(2), scatter_list=[tp.zeros(2), tp.zeros(2)], src=0
        )


def test_reduce_scatter_sums_the_shards(single_rank_group):
    output = tp.zeros(2)

    single_rank_group.reduce_scatter(output, [tp.tensor([13.0, 14.0])])

    assert output.tolist() == [13.0, 14.0]


def test_reduce_scatter_tensor_and_single(single_rank_group):
    first = tp.zeros(2)
    second = tp.zeros(2)

    single_rank_group.reduce_scatter_tensor(first, tp.tensor([15.0, 16.0]))
    single_rank_group.reduce_scatter_single(second, tp.tensor([17.0, 18.0]))

    assert first.tolist() == [15.0, 16.0]
    assert second.tolist() == [17.0, 18.0]


def test_reduce_scatter_single_checks_the_input_size(single_rank_group):
    with pytest.raises(RuntimeError, match="expected"):
        single_rank_group.reduce_scatter_single(tp.zeros(2), tp.zeros(3))


def test_all_to_all_single_round_trips(single_rank_group):
    output = tp.zeros(3)

    single_rank_group.all_to_all_single(output, tp.tensor([19.0, 20.0, 21.0]))

    assert output.tolist() == [19.0, 20.0, 21.0]


def test_all_to_all_tensor_list_form(single_rank_group):
    outputs = [tp.zeros(2)]

    single_rank_group.all_to_all(outputs, [tp.tensor([22.0, 23.0])])

    assert outputs[0].tolist() == [22.0, 23.0]


def test_all_reduce_coalesced_updates_each_tensor(single_rank_group):
    tensors = [tp.tensor([1.0, 2.0]), tp.tensor([3.0])]

    single_rank_group.all_reduce_coalesced(tensors, op=dist.ReduceOp.SUM)

    assert [t.tolist() for t in tensors] == [[1.0, 2.0], [3.0]]


def test_all_reduce_coalesced_requires_a_non_empty_list(single_rank_group):
    with pytest.raises(ValueError, match="non-empty"):
        single_rank_group.all_reduce_coalesced([])


def test_all_gather_coalesced_keeps_the_grouping(single_rank_group):
    outputs = [[tp.zeros(2)], [tp.zeros(1)]]

    single_rank_group.all_gather_coalesced(
        outputs, [tp.tensor([1.0, 2.0]), tp.tensor([3.0])]
    )

    assert outputs[0][0].tolist() == [1.0, 2.0]
    assert outputs[1][0].tolist() == [3.0]


def test_reduce_scatter_coalesced_matches_the_shards(single_rank_group):
    outputs = [tp.zeros(2)]

    single_rank_group.reduce_scatter_coalesced(outputs, [[tp.tensor([4.0, 5.0])]])

    assert outputs[0].tolist() == [4.0, 5.0]


def test_barrier_returns_none_and_can_be_async(single_rank_group):
    assert single_rank_group.barrier() is None

    work = single_rank_group.barrier(async_op=True)
    assert work.wait() is True


def test_monitored_barrier_variants(single_rank_group):
    assert single_rank_group.monitored_barrier(timeout=5) is None
    assert single_rank_group.monitored_barrier(timeout=5, wait_all_ranks=True) is None


def test_object_collectives(single_rank_group):
    group = single_rank_group

    assert group.broadcast_object_list([{"a": 1}], src=0) == [{"a": 1}]

    gathered = [None]
    group.all_gather_object(gathered, {"me": 0})
    assert gathered == [{"me": 0}]

    target = [None]
    group.gather_object({"mine": 0}, target, dst=0)
    assert target == [{"mine": 0}]

    scattered = [None]
    group.scatter_object_list(scattered, [{"to": 0}], src=0)
    assert scattered == [{"to": 0}]


def test_synchronous_send_to_the_current_rank_is_rejected(single_rank_group):
    with pytest.raises(ValueError, match="current rank"):
        single_rank_group.send(tp.ones(2), dst=0)


def test_synchronous_recv_from_the_current_rank_is_rejected(single_rank_group):
    with pytest.raises(RuntimeError):
        single_rank_group.recv(tp.zeros(2), src=0)


def test_send_object_list_to_the_current_rank_is_rejected(single_rank_group):
    with pytest.raises(ValueError, match="current rank"):
        single_rank_group.send_object_list([1, 2], dst=0)


def test_async_collectives_return_work_objects(single_rank_group):
    broadcast_work = single_rank_group.broadcast(
        tp.ones(2), src=0, async_op=True
    )
    reduce_work = single_rank_group.all_reduce(tp.ones(2), async_op=True)

    assert hasattr(broadcast_work, "wait")
    assert hasattr(reduce_work, "wait")
    assert broadcast_work.wait() is True
    assert reduce_work.wait() is True


def test_work_can_be_waited_more_than_once(single_rank_group):
    value = tp.ones(2)
    work = single_rank_group.all_reduce(value, async_op=True)

    assert work.wait() is True
    assert work.wait() is True
    assert value.tolist() == [1.0, 1.0]


def test_work_exposes_completion_state(single_rank_group):
    work = single_rank_group.all_reduce(tp.ones(2), async_op=True)

    assert isinstance(work.is_completed(), bool)
    work.wait()
    assert work.is_completed() is True


def test_work_future_resolves_to_the_output_tensors(single_rank_group):
    value = tp.tensor([2.0, 3.0])
    future = single_rank_group.all_reduce(value, async_op=True).get_future()

    future.wait()

    assert future.done() is True
    produced = future.value()
    assert len(produced) == 1
    assert produced[0].tolist() == [2.0, 3.0]


def test_synchronous_collectives_return_none(single_rank_group):
    assert single_rank_group.all_reduce(tp.ones(2), async_op=False) is None
    assert (
        single_rank_group.broadcast(tp.ones(2), src=0, async_op=False) is None
    )


def test_collectives_fail_after_the_group_is_destroyed(single_rank_group):
    group = single_rank_group
    group.destroy_process_group()

    with pytest.raises(RuntimeError, match="not been initialized"):
        group.all_reduce(tp.ones(2))
