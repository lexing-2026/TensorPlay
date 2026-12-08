"""Functional collective helpers evaluated on a one-rank group.

A single rank makes every collective an identity, which keeps the tests
focused on argument handling, result shapes and the asynchronous wrapper.
"""

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed import _functional_collectives as fc


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


def value():
    return tp.arange(4, dtype=tp.float32)


# --- reduction operation handling -----------------------------------------


def test_the_operation_name_is_recovered_from_a_function():
    assert fc._op_name(fc.all_reduce) == "all_reduce"
    assert fc._op_name(3) == ""


def test_string_reductions_map_to_their_operation():
    assert fc._normalize_reduce_op("sum") == ("sum", dist.ReduceOp.SUM)
    assert fc._normalize_reduce_op("avg") == ("avg", dist.ReduceOp.AVG)
    assert fc._normalize_reduce_op(dist.ReduceOp.SUM) == ("sum", dist.ReduceOp.SUM)


@pytest.mark.parametrize("operation", [None, "nope"])
def test_unknown_reductions_are_rejected(operation):
    with pytest.raises(ValueError, match="Unsupported reduction operation"):
        fc._normalize_reduce_op(operation)


# --- group resolution ------------------------------------------------------


def test_a_missing_group_resolves_to_the_default():
    assert fc._resolve_group(None) is dist.group.WORLD


def test_a_group_can_be_named_by_its_ranks():
    group = fc._group_from_ranks([dist.get_rank()])

    assert group is dist.group.WORLD


def test_rank_groups_must_be_non_empty_and_unique():
    with pytest.raises(ValueError, match="must not be empty"):
        fc._group_from_ranks([])
    with pytest.raises(ValueError, match="must be unique"):
        fc._group_from_ranks([0, 0])


def test_an_unknown_named_group_is_rejected():
    with pytest.raises(ValueError, match="Invalid process group"):
        fc._resolve_group("not-a-group")


def test_an_unsupported_group_type_is_rejected():
    with pytest.raises(ValueError, match="Unsupported group type"):
        fc._resolve_group(5)


def test_a_rank_list_names_a_group():
    assert fc._resolve_group([dist.get_rank()]) is dist.group.WORLD


# --- gather shape helpers --------------------------------------------------


def test_the_gather_shape_multiplies_the_first_dimension():
    assert fc._gather_output_shape_from_shape((2, 3), 1) == [2, 3]
    assert tuple(fc._gather_output_shape(tp.ones(2, 3), 1)) == (2, 3)


def test_the_gathered_output_is_viewed_per_rank():
    views = fc._gather_views(tp.zeros(6, 3), tp.ones(2, 3), 1)

    assert [tuple(view.shape) for view in views] == [(2, 3)]


def test_the_split_output_keeps_each_rank_slice():
    pieces = fc._split_gather_output(tp.zeros(6, 3), (2, 3), 1)

    assert [tuple(piece.shape) for piece in pieces] == [(2, 3)]


# --- collectives -----------------------------------------------------------


def test_all_reduce_returns_an_async_wrapper():
    result = fc.all_reduce(value(), "sum")

    assert isinstance(result, fc.AsyncCollectiveTensor)
    assert result.tolist() == [0.0, 1.0, 2.0, 3.0]
    # Reading the value completes the pending work.
    assert isinstance(result, tp.Tensor)


def test_the_synchronous_all_reduce_returns_a_plain_tensor():
    result = fc.all_reduce_sync(value(), "sum")

    assert not isinstance(result, fc.AsyncCollectiveTensor)
    assert result.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_a_broadcast_keeps_the_source_values():
    assert fc.broadcast(value(), 0).tolist() == [0.0, 1.0, 2.0, 3.0]


def test_waiting_on_a_plain_tensor_is_a_no_op():
    tensor = value()

    assert fc.wait_tensor(tensor) is tensor
    assert fc.wait_tensors([tensor])[0] is tensor


def test_waiting_requires_at_least_one_tensor():
    with pytest.raises(ValueError, match="at least one tensor"):
        fc.wait_tensors([])


def test_all_gather_single_returns_the_full_value():
    assert fc.all_gather_single(value(), 0).tolist() == [0.0, 1.0, 2.0, 3.0]
    assert fc.all_gather_tensor(value(), 0).tolist() == [0.0, 1.0, 2.0, 3.0]


def test_reduce_scatter_returns_one_slice():
    assert fc.reduce_scatter_single(value(), "sum", 0).tolist() == [
        0.0,
        1.0,
        2.0,
        3.0,
    ]
    assert fc.reduce_scatter_tensor(value(), "sum", 0).tolist() == [
        0.0,
        1.0,
        2.0,
        3.0,
    ]


def test_all_to_all_keeps_the_single_rank_value():
    assert fc.all_to_all_single(value()).tolist() == [0.0, 1.0, 2.0, 3.0]


def test_a_permutation_of_one_rank_is_the_identity():
    assert fc.permute_tensor(value(), [0]).tolist() == [0.0, 1.0, 2.0, 3.0]


def test_a_permutation_must_match_the_group_size():
    with pytest.raises(ValueError, match="one destination"):
        fc.permute_tensor(value(), [])


def test_a_permutation_must_use_every_rank():
    with pytest.raises(ValueError, match="permutation of group ranks"):
        fc.permute_tensor(value(), [1])


def test_coalesced_collectives_return_one_tensor_per_input():
    reduced = fc.all_reduce_coalesced([value(), value()], "sum")
    gathered = fc.all_gather_single_coalesced([value()])

    assert [tensor.tolist() for tensor in reduced] == [
        [0.0, 1.0, 2.0, 3.0],
        [0.0, 1.0, 2.0, 3.0],
    ]
    assert [tensor.tolist() for tensor in gathered] == [[0.0, 1.0, 2.0, 3.0]]


def test_inplace_all_reduce_copies_the_result_back():
    tensor = value()

    result = fc.all_reduce_inplace(tensor, "sum")

    assert result is tensor
    assert tensor.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_inplace_all_gather_fills_every_output_slot():
    target = tp.zeros(4)

    result = fc.all_gather_inplace([target], value())

    assert result == [target]
    assert target.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_inplace_all_gather_rejects_a_shape_mismatch():
    with pytest.raises(ValueError, match="equal shapes"):
        fc.all_gather_inplace([tp.zeros(5)], value())


def test_inplace_collectives_reject_async_requests():
    with pytest.raises(AssertionError, match="asynchronous"):
        fc._require_sync(True)


# --- asynchronous wrapper --------------------------------------------------


def test_the_async_wrapper_requires_a_tensor():
    with pytest.raises(TypeError, match="must be a Tensor"):
        fc.AsyncCollectiveTensor(5)


def test_an_async_collective_completes_on_wait():
    result = fc.all_reduce(value(), "sum")

    completed = fc.wait_tensor(result)

    assert isinstance(completed, tp.Tensor)
    assert completed.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_inflight_collectives_can_be_allowed_for_capture():
    context = fc.allow_inflight_collective_as_graph_input_ctx(True)

    assert hasattr(context, "__enter__")
    with context:
        assert True


# --- point-to-point --------------------------------------------------------


def test_a_tag_is_normalised_to_an_integer():
    assert fc._tag_to_int(0) == 0
    assert fc._tag_to_int("42") == 42


@pytest.mark.parametrize("tag", [True, "text"])
def test_a_non_integer_tag_is_rejected(tag):
    with pytest.raises(ValueError, match="tag must be an integer"):
        fc._tag_to_int(tag)


def test_a_point_to_point_operation_needs_a_peer():
    with pytest.raises(ValueError, match="either dst or group_dst"):
        fc.isend_inplace(value())
    with pytest.raises(ValueError, match="either src or group_src"):
        fc.irecv_inplace(value())


def test_a_peer_cannot_be_given_twice():
    with pytest.raises(ValueError, match="cannot both be specified"):
        fc.isend_inplace(value(), dst=0, group_dst=0)


def test_an_empty_batch_returns_no_operations():
    assert fc.batch_p2p_ops_inplace([], [], [], [], None) == []


def test_a_batch_requires_matching_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        fc.batch_p2p_ops_inplace(["isend"], [], [], [], None)
