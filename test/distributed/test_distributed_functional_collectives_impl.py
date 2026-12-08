"""Low-level functional collective building blocks.

Shape derivation, view splitting and operation-name mapping are pure helpers;
the wrapper functions are then checked on a one-rank group where each
collective is an identity.
"""

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed import _functional_collectives_impl as impl


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


def vector():
    return tp.tensor([1.0, 2.0], dtype=tp.float32)


# --- reduction names -------------------------------------------------------


@pytest.mark.parametrize(
    "operation,name",
    [
        ("sum", "sum"),
        ("SUM", "sum"),
        ("avg", "avg"),
        ("product", "product"),
        ("min", "min"),
        ("max", "max"),
        (dist.ReduceOp.SUM, "sum"),
        (dist.ReduceOp.MAX, "max"),
        (int(dist.ReduceOp.MIN), "min"),
    ],
)
def test_reduction_operations_map_to_names(operation, name):
    assert impl._reduce_op_name(operation) == name


def test_a_reduction_object_can_report_its_operation():
    class _Custom:
        def op(self):
            return "product"

    assert impl._reduce_op_name(_Custom()) == "product"


@pytest.mark.parametrize("operation", [None, "bogus", 99])
def test_unknown_reductions_are_rejected(operation):
    with pytest.raises(ValueError, match="Unsupported reduction operation"):
        impl._reduce_op_name(operation)


def test_a_reduction_name_maps_to_its_numeric_value():
    assert impl._reduce_op_value("sum") == int(dist.ReduceOp.SUM)
    assert impl._reduce_op_value(dist.ReduceOp.MAX) == int(dist.ReduceOp.MAX)


# --- shape helpers ---------------------------------------------------------


def test_the_gather_output_multiplies_the_leading_dimension():
    output = impl._all_gather_output(tp.ones(2, 3), 3)

    assert tuple(output.shape) == (6, 3)
    assert output.dtype == tp.float32


def test_a_scalar_gather_gains_a_leading_dimension():
    output = impl._all_gather_output(tp.tensor(1.0), 3)

    assert tuple(output.shape) == (3,)


def test_the_reduce_scatter_output_divides_the_leading_dimension():
    output = impl._reduce_scatter_output(tp.ones(6, 3), 3)

    assert tuple(output.shape) == (2, 3)


def test_a_scalar_reduce_scatter_is_rejected():
    with pytest.raises(ValueError, match="leading dimension"):
        impl._reduce_scatter_output(tp.tensor(1.0), 1)


def test_an_uneven_reduce_scatter_is_rejected():
    with pytest.raises(ValueError, match="divide evenly"):
        impl._reduce_scatter_output(tp.ones(4, 3), 3)


def test_a_contiguous_tensor_is_returned_unchanged():
    tensor = tp.ones(2, 3)

    assert impl._contiguous(tensor) is tensor


def test_a_transposed_tensor_is_copied_into_a_contiguous_buffer():
    tensor = tp.ones(2, 3).t()

    copied = impl._contiguous(tensor)

    assert copied.is_contiguous() is True
    assert copied.tolist() == tensor.tolist()


# --- view splitting --------------------------------------------------------


def test_gather_views_are_split_by_the_leading_dimension():
    output = tp.arange(12, dtype=tp.float32).reshape(4, 3)

    views = impl._all_gather_views(output, tp.ones(2, 3), 2)

    assert [tuple(view.shape) for view in views] == [(2, 3), (2, 3)]
    assert [view.tolist() for view in views] == [
        [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]],
        [[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]],
    ]


def test_scalar_gather_views_select_one_element_each():
    output = tp.tensor([1.0, 2.0, 3.0])

    views = impl._all_gather_views(output, tp.tensor(0.0), 3)

    assert [view.tolist() for view in views] == [1.0, 2.0, 3.0]


def test_reduce_scatter_views_are_split_by_the_leading_dimension():
    tensor = tp.arange(8, dtype=tp.float32).reshape(4, 2)

    views = impl._reduce_scatter_views(tensor, 2)

    assert [tuple(view.shape) for view in views] == [(2, 2), (2, 2)]
    assert [view.tolist() for view in views] == [
        [[0.0, 1.0], [2.0, 3.0]],
        [[4.0, 5.0], [6.0, 7.0]],
    ]


def test_a_scalar_reduce_scatter_view_is_rejected():
    with pytest.raises(ValueError, match="leading dimension"):
        impl._reduce_scatter_views(tp.tensor(1.0), 1)


# --- group and tag helpers -------------------------------------------------


def test_the_default_ranks_resolve_to_the_default_group():
    assert impl._group_from_ranks([0], "tag") is dist.group.WORLD
    assert impl._p2p_group(None) is dist.group.WORLD


def test_a_rank_list_is_validated():
    with pytest.raises(ValueError, match="must not be empty"):
        impl._group_from_ranks([], "tag")
    with pytest.raises(ValueError, match="must be unique"):
        impl._group_from_ranks([0, 0], "tag")


def test_the_group_size_must_match():
    with pytest.raises(ValueError, match="does not match process group size"):
        impl._collective_group([0], "tag", 2)


def test_a_tag_is_normalised_to_an_integer():
    assert impl._tag_value(0) == 0
    assert impl._tag_value("42") == 42


@pytest.mark.parametrize("tag", [True, "text"])
def test_a_non_integer_tag_is_rejected(tag):
    with pytest.raises(ValueError, match="tag must be an integer"):
        impl._tag_value(tag)


def test_an_empty_point_to_point_batch_does_nothing():
    assert impl._batch_p2p_ops([], [], [], [], None) == []


def test_a_point_to_point_batch_needs_matching_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        impl._batch_p2p_ops(["isend"], [], [], [], None)


# --- wrapper collectives ---------------------------------------------------


def test_broadcast_returns_the_local_value():
    assert impl._broadcast(vector(), 0, "tag", [0], 1).tolist() == [1.0, 2.0]


def test_all_reduce_returns_the_local_value():
    assert impl._all_reduce(vector(), "sum", "tag", [0], 1).tolist() == [1.0, 2.0]
    assert impl._all_reduce(
        vector(), dist.ReduceOp.MAX, "tag", [0], 1
    ).tolist() == [1.0, 2.0]


def test_coalesced_all_reduce_returns_one_value_per_input():
    results = impl._all_reduce_coalesced(
        [vector(), vector()], "sum", "tag", [0], 1
    )

    assert [result.tolist() for result in results] == [
        [1.0, 2.0],
        [1.0, 2.0],
    ]


def test_all_gather_into_tensor_returns_the_local_value():
    assert impl._all_gather_into_tensor(
        vector(), "tag", [0], 1
    ).tolist() == [1.0, 2.0]


def test_coalesced_all_gather_into_tensor_returns_one_value_per_input():
    results = impl._all_gather_into_tensor_coalesced([vector()], "tag", [0], 1)

    assert [result.tolist() for result in results] == [[1.0, 2.0]]


def test_reduce_scatter_tensor_returns_the_local_value():
    assert impl._reduce_scatter_tensor(
        vector(), "sum", "tag", [0], 1
    ).tolist() == [1.0, 2.0]


def test_coalesced_reduce_scatter_tensor_returns_one_value_per_input():
    results = impl._reduce_scatter_tensor_coalesced(
        [vector()], "sum", "tag", [0], 1
    )

    assert [result.tolist() for result in results] == [[1.0, 2.0]]


def test_all_to_all_single_returns_the_local_value():
    result = impl._all_to_all_single(vector(), None, None, "tag", [0], 1)

    assert result.tolist() == [1.0, 2.0]


def test_wait_tensor_returns_the_value():
    assert impl._wait_tensor(vector()).tolist() == [1.0, 2.0]
