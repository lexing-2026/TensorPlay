"""Indexing, gathering, scattering and selection operators.

Two families are covered here:

* read-only selection (``index_select``, ``gather``, ``take``, ``masked_select``,
  ``nonzero``, ``where``, ``take_along_dim``), each compared to a NumPy
  reference on the same operands;
* in-place and out-of-place updates (``scatter``, ``scatter_add``,
  ``index_add``, ``index_copy``, ``index_fill``, ``put_``), where the point is
  both the resulting value and the gradient that flows back to the source.
"""

import numpy as np
import pytest

import tensorplay as tp


def _numpy(tensor):
    return tensor.cpu().numpy()


def test_index_select_rows_and_columns():
    source = tp.arange(12).reshape(3, 4)
    rows = tp.index_select(source, 0, tp.tensor([2, 0, 1]))
    np.testing.assert_array_equal(_numpy(rows), _numpy(source)[[2, 0, 1]])

    columns = tp.index_select(source, 1, tp.tensor([3, 1]))
    np.testing.assert_array_equal(_numpy(columns), _numpy(source)[:, [3, 1]])


def test_index_select_repeated_indices():
    source = tp.arange(5)
    result = tp.index_select(source, 0, tp.tensor([1, 1, 4]))
    assert result.tolist() == [1, 1, 4]


def test_index_select_out_of_range_raises():
    with pytest.raises(IndexError):
        tp.index_select(tp.arange(3), 0, tp.tensor([3]))
    with pytest.raises(IndexError):
        tp.index_select(tp.arange(3), 0, tp.tensor([-1]))


def test_gather_2d():
    source = tp.arange(12).reshape(3, 4)
    index = tp.tensor([[0, 2, 3], [1, 1, 0], [2, 0, 2]])
    result = tp.gather(source, 1, index)
    expected = np.take_along_axis(_numpy(source), _numpy(index), axis=1)
    np.testing.assert_array_equal(_numpy(result), expected)


def test_gather_dim0():
    source = tp.arange(12).reshape(3, 4)
    index = tp.tensor([[2, 1, 0, 2]])
    result = tp.gather(source, 0, index)
    expected = np.take_along_axis(_numpy(source), _numpy(index), axis=0)
    np.testing.assert_array_equal(_numpy(result), expected)


def test_gather_index_shape_must_match_dimension():
    with pytest.raises(IndexError):
        tp.gather(tp.arange(6).reshape(2, 3), 1, tp.tensor([[0, 1, 2], [0, 1, 2], [0, 1, 2]]))


def test_take_flattens_like_numpy():
    source = tp.arange(12).reshape(3, 4)
    index = tp.tensor([0, 5, 11, 5])
    np.testing.assert_array_equal(_numpy(tp.take(source, index)), _numpy(source).ravel()[_numpy(index)])


def test_take_negative_index_wraps():
    # Negative positions count from the end of the flattened input.
    assert tp.take(tp.arange(5), tp.tensor([-1, -2])).tolist() == [4, 3]


def test_masked_select_1d_and_2d():
    values = tp.arange(6)
    mask = tp.tensor([True, False, True, False, True, False])
    np.testing.assert_array_equal(
        _numpy(tp.masked_select(values, mask)), _numpy(values)[_numpy(mask)]
    )

    matrix = tp.arange(12).reshape(3, 4)
    mask2d = matrix % 2 == 0
    np.testing.assert_array_equal(
        _numpy(tp.masked_select(matrix, mask2d)), _numpy(matrix)[_numpy(mask2d)]
    )


def test_nonzero_matches_numpy():
    matrix = tp.tensor([[1, 0, 2], [0, 0, 3]])
    result = tp.nonzero(matrix)
    # The result packs one row per nonzero element.
    expected = np.stack(np.nonzero(_numpy(matrix)), axis=1)
    assert tuple(result.shape) == expected.shape
    np.testing.assert_array_equal(_numpy(result), expected)


def test_where_selects_elementwise():
    condition = tp.tensor([True, False, True, False])
    left = tp.tensor([1.0, 2.0, 3.0, 4.0])
    right = tp.tensor([10.0, 20.0, 30.0, 40.0])
    np.testing.assert_array_equal(
        _numpy(tp.where(condition, left, right)),
        np.where(_numpy(condition), _numpy(left), _numpy(right)),
    )


def test_where_broadcasts():
    condition = tp.tensor([[True], [False]])
    left = tp.tensor([[1.0, 2.0, 3.0]])
    right = tp.tensor([[9.0, 9.0, 9.0]])
    expected = np.where(_numpy(condition), _numpy(left), _numpy(right))
    np.testing.assert_array_equal(_numpy(tp.where(condition, left, right)), expected)


def test_where_single_argument_returns_indices():
    condition = tp.tensor([[0, 1], [2, 0]]) > 0
    result = tp.where(condition)
    assert isinstance(result, tuple)
    assert len(result) == 2
    expected = np.nonzero(_numpy(condition))
    for got, want in zip(result, expected):
        np.testing.assert_array_equal(_numpy(got), want)


def test_take_along_dim():
    source = tp.arange(6).reshape(2, 3)
    index = tp.tensor([[0, 2], [1, 0]])
    result = tp.take_along_dim(source, index, 1)
    expected = np.take_along_axis(_numpy(source), _numpy(index), axis=1)
    np.testing.assert_array_equal(_numpy(result), expected)


def test_scatter_out_of_place():
    source = tp.zeros(3, 3)
    index = tp.tensor([[1], [0], [2]])
    value = tp.tensor([[5.0], [6.0], [7.0]])
    result = tp.scatter(source, 1, index, value)
    expected = np.zeros((3, 3))
    np.put_along_axis(expected, _numpy(index), _numpy(value), axis=1)
    np.testing.assert_array_equal(_numpy(result), expected)
    # The source is untouched by the functional form.
    assert source.tolist() == [[0.0] * 3] * 3


def test_scatter_in_place():
    source = tp.zeros(4)
    returned = source.scatter_(0, tp.tensor([1, 3]), tp.tensor([5.0, 7.0]))
    assert returned is source
    assert source.tolist() == [0.0, 5.0, 0.0, 7.0]


def test_scatter_add_accumulates_duplicates():
    source = tp.zeros(4)
    result = tp.scatter_add(
        source, 0, tp.tensor([0, 0, 2]), tp.tensor([1.0, 2.0, 3.0])
    )
    assert result.tolist() == [3.0, 0.0, 3.0, 0.0]


def test_index_add_and_copy():
    added = tp.index_add(tp.zeros(4), 0, tp.tensor([0, 2]), tp.tensor([1.0, 2.0]))
    assert added.tolist() == [1.0, 0.0, 2.0, 0.0]

    copied = tp.index_copy(tp.zeros(4), 0, tp.tensor([0, 2]), tp.tensor([1.0, 2.0]))
    assert copied.tolist() == [1.0, 0.0, 2.0, 0.0]


def test_index_add_accumulates_duplicate_indices():
    result = tp.index_add(tp.zeros(3), 0, tp.tensor([1, 1]), tp.tensor([2.0, 3.0]))
    assert result.tolist() == [0.0, 5.0, 0.0]


def test_index_copy_last_write_wins():
    result = tp.index_copy(tp.zeros(3), 0, tp.tensor([1, 1]), tp.tensor([2.0, 3.0]))
    assert result.tolist() == [0.0, 3.0, 0.0]


def test_index_add_along_dimension():
    source = tp.zeros(3, 4)
    index = tp.tensor([0, 2])
    value = tp.ones(3, 2)
    result = tp.index_add(source, 1, index, value)
    expected = np.zeros((3, 4))
    expected[:, [0, 2]] += 1.0
    np.testing.assert_array_equal(_numpy(result), expected)


def test_index_fill():
    result = tp.index_fill(tp.zeros(4), 0, tp.tensor([1, 3]), 9.0)
    assert result.tolist() == [0.0, 9.0, 0.0, 9.0]


def test_put():
    result = tp.zeros(4).put_(tp.tensor([0, 2]), tp.tensor([1.0, 3.0]))
    assert result.tolist() == [1.0, 0.0, 3.0, 0.0]


def test_flip_and_roll():
    matrix = tp.arange(12).reshape(3, 4)
    np.testing.assert_array_equal(_numpy(matrix.flip(0)), np.flip(_numpy(matrix), 0))
    np.testing.assert_array_equal(_numpy(matrix.flip(1)), np.flip(_numpy(matrix), 1))
    np.testing.assert_array_equal(_numpy(matrix.roll(1, 0)), np.roll(_numpy(matrix), 1, 0))
    np.testing.assert_array_equal(_numpy(matrix.roll(-1, 1)), np.roll(_numpy(matrix), -1, 1))


def test_index_select_gradient_accumulates():
    source = tp.arange(6).reshape(2, 3).to(tp.float32).requires_grad_(True)
    tp.index_select(source, 0, tp.tensor([1, 0])).sum().backward()
    assert source.grad.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]


def test_gather_gradient_is_scattered_back():
    source = tp.arange(6).reshape(2, 3).to(tp.float32).requires_grad_(True)
    tp.gather(source, 1, tp.tensor([[0, 2], [1, 0]])).sum().backward()
    assert source.grad.tolist() == [[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]


def test_take_gradient_counts_repeats():
    source = tp.arange(6).reshape(2, 3).to(tp.float32).requires_grad_(True)
    tp.take(source, tp.tensor([0, 0, 5])).sum().backward()
    assert source.grad.tolist() == [[2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]


def test_masked_select_gradient_is_masked():
    source = (tp.arange(6).reshape(2, 3).to(tp.float32) * 2).requires_grad_(True)
    tp.masked_select(source, tp.arange(6).reshape(2, 3) > 2).sum().backward()
    assert source.grad.tolist() == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]


def test_scatter_add_gradient_passes_through_source():
    source = tp.arange(6).reshape(2, 3).to(tp.float32).requires_grad_(True)
    tp.scatter_add(
        tp.zeros(6), 0, tp.tensor([0, 1, 1, 4]), source.reshape(6)[:4]
    ).sum().backward()
    assert source.grad.tolist() == [[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]]


def test_where_gradient_selects_branch():
    source = tp.tensor([1.0, 2.0]).requires_grad_(True)
    tp.where(tp.tensor([True, False]), source, source * 10).sum().backward()
    assert source.grad.tolist() == [1.0, 10.0]
