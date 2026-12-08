"""Selection semantics for the numpy-compatible array type.

Slices, masks and integer arrays answer with the same elements real numpy
selects, so every check compares the selected values, not only the shapes.
"""

import numpy as real_np
import pytest

import tensorplay._numpy as np


def _array(tensor):
    return real_np.asarray(tensor.tolist() if hasattr(tensor, "tolist") else tensor)


def _check(got, want):
    got = _array(got)
    want = real_np.asarray(want)
    assert got.shape == want.shape, (got.shape, want.shape)
    assert real_np.array_equal(got, want), (got, want)


MATRIX = real_np.arange(12.0).reshape(3, 4)
CUBE = real_np.arange(24.0).reshape(2, 3, 4)


def test_a_scalar_index_returns_a_zero_dimensional_array():
    a = np.array(MATRIX)

    out = a[1, 2]

    assert tuple(out.shape) == ()
    assert float(out) == 6.0


def test_slices_with_steps():
    values = CUBE
    a = np.array(values)

    _check(a[0, 1:, ::2], values[0, 1:, ::2])
    _check(a[:, ::2, 1:3], values[:, ::2, 1:3])


def test_negative_steps_reverse_the_selection():
    a = np.array(MATRIX)

    _check(a[::-1, ::-1], MATRIX[::-1, ::-1])


def test_ellipsis_leaves_leading_axes_implicit():
    a = np.array(CUBE)

    _check(a[..., 1], CUBE[..., 1])
    _check(a[0, ...], CUBE[0, ...])


def test_newaxis_inserts_a_dimension():
    a = np.array(MATRIX)

    _check(a[:, None, :], MATRIX[:, None, :])
    _check(a[None], MATRIX[None])


def test_too_many_indices_are_rejected_like_numpy():
    a = np.array(MATRIX)

    with pytest.raises(IndexError):
        a[:, None, :, :]


def test_boolean_mask_selects_matching_elements():
    a = np.array(MATRIX)

    mask = a > 6.0
    _check(a[mask], MATRIX[MATRIX > 6.0])


def test_boolean_mask_in_a_leading_position():
    a = np.array(real_np.array([[0.0, 1.0], [2.0, 0.0]]))

    mask = a > 0.5
    _check(a[mask], real_np.array([1.0, 2.0]))


def test_integer_arrays_index_each_axis():
    a = np.array(CUBE)

    _check(a[[0, 1], [0, 1], [0, 1]], CUBE[[0, 1], [0, 1], [0, 1]])


def test_assignment_through_a_slice():
    a = np.array(MATRIX.copy())

    a[0, 1:] = 99.0

    expected = MATRIX.copy()
    expected[0, 1:] = 99.0
    _check(a, expected)


def test_assignment_through_a_boolean_mask():
    a = np.array(MATRIX.copy())

    a[a > 6.0] = -1.0

    expected = MATRIX.copy()
    expected[expected > 6.0] = -1.0
    _check(a, expected)


def test_take_uses_the_flattened_array_by_default():
    a = np.array(CUBE)

    _check(np.take(a, [0, 4, 23]), real_np.take(CUBE, [0, 4, 23]))


def test_take_along_an_axis():
    a = np.array(CUBE)

    _check(np.take(a, [0, 2], axis=1), real_np.take(CUBE, [0, 2], axis=1))
    _check(np.take(a, [0, 1], axis=2), real_np.take(CUBE, [0, 1], axis=2))


def test_take_rejects_the_mode_argument():
    a = np.array(MATRIX)

    with pytest.raises(NotImplementedError, match="mode"):
        np.take(a, [0, 100], mode="clip")


def test_take_along_axis():
    indices = real_np.array([[2, 0], [1, 1]])
    values = real_np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])

    got = np.take_along_axis(np.array(values), np.array(indices), axis=1)

    _check(got, real_np.take_along_axis(values, indices, axis=1))


def test_put_writes_at_flat_positions():
    a = np.array(MATRIX.copy())

    np.put(a, [0, 5], [-1.0, -2.0])

    expected = MATRIX.copy()
    real_np.put(expected, [0, 5], [-1.0, -2.0])
    _check(a, expected)


def test_put_along_axis_writes_one_element_per_position():
    a = np.array(MATRIX.copy())
    indices = real_np.array([[1], [2], [3]])

    np.put_along_axis(a, np.array(indices), 7.0, axis=1)

    expected = MATRIX.copy()
    real_np.put_along_axis(expected, indices, 7.0, axis=1)
    _check(a, expected)


def test_choose_selects_from_a_list_of_arrays():
    selector = real_np.array([0, 1, 0])
    choices = [real_np.array([1.0, 2.0, 3.0]), real_np.array([4.0, 5.0, 6.0])]

    got = np.choose(np.array(selector), [np.array(c) for c in choices])

    _check(got, real_np.choose(selector, choices))


def test_nonzero_returns_one_index_array_per_axis():
    values = real_np.array([[0.0, 3.0], [4.0, 0.0]])
    a = np.array(values)

    got = np.nonzero(a)
    want = real_np.nonzero(values)

    assert len(got) == len(want)
    for axis_got, axis_want in zip(got, want):
        _check(axis_got, axis_want)


def test_argwhere_returns_index_pairs():
    values = real_np.array([[0.0, 3.0], [4.0, 0.0]])

    _check(np.argwhere(np.array(values)), real_np.argwhere(values))


def test_flatnonzero_matches_nonzero_on_the_flat_view():
    values = real_np.array([0.0, 3.0, 0.0, 4.0])

    _check(np.flatnonzero(np.array(values)), real_np.flatnonzero(values))


def test_searchsorted_left_and_right():
    values = real_np.array([1.0, 2.0, 2.0, 3.0])

    _check(
        np.searchsorted(np.array(values), 2.0),
        real_np.searchsorted(values, 2.0),
    )
    _check(
        np.searchsorted(np.array(values), 2.0, side="right"),
        real_np.searchsorted(values, 2.0, side="right"),
    )


def test_searchsorted_with_an_explicit_sorter():
    values = real_np.array([4.0, 2.0, 1.0, 3.0])
    sorter = real_np.array([2, 1, 3, 0])

    got = np.searchsorted(np.array(values), 2.5, sorter=np.array(sorter))
    _check(got, real_np.searchsorted(values, 2.5, sorter=sorter))


def test_unique_sorts_and_deduplicates():
    values = real_np.array([3.0, 1.0, 3.0, 2.0, 1.0])

    _check(np.unique(np.array(values)), real_np.unique(values))


def test_unique_with_counts():
    values = real_np.array([3.0, 1.0, 3.0, 2.0, 1.0])

    got_values, got_counts = np.unique(np.array(values), return_counts=True)
    want_values, want_counts = real_np.unique(values, return_counts=True)

    _check(got_values, want_values)
    _check(got_counts, want_counts)


def test_unique_rejects_the_return_index_argument():
    with pytest.raises(NotImplementedError, match="return_index"):
        np.unique(np.array(real_np.array([1.0, 2.0])), return_index=True)


def test_where_with_a_condition():
    condition = real_np.array([True, False, True])
    first = real_np.array([1.0, 2.0, 3.0])
    second = real_np.array([4.0, 5.0, 6.0])

    got = np.where(np.array(condition), np.array(first), np.array(second))
    _check(got, real_np.where(condition, first, second))


def test_where_without_alternatives_returns_indices():
    values = real_np.array([0.0, 3.0, 0.0])

    got = np.where(np.array(values))
    want = real_np.where(values)

    assert len(got) == len(want)
    for axis_got, axis_want in zip(got, want):
        _check(axis_got, axis_want)


def test_diag_indices():
    got = np.diag_indices(3)
    want = real_np.diag_indices(3)

    assert len(got) == len(want)
    for axis_got, axis_want in zip(got, want):
        _check(axis_got, axis_want)


def test_diag_indices_from_uses_the_matrix_shape():
    matrix = real_np.eye(3)

    got = np.diag_indices_from(np.array(matrix))
    want = real_np.diag_indices_from(matrix)

    for axis_got, axis_want in zip(got, want):
        _check(axis_got, axis_want)


def test_triangular_indices():
    _check(np.tril_indices(4, k=-1), real_np.array(real_np.tril_indices(4, k=-1)))
    _check(np.triu_indices(4, k=1), real_np.array(real_np.triu_indices(4, k=1)))


def test_indices_builds_a_grid_of_coordinate_arrays():
    _check(np.indices((2, 3)), real_np.indices((2, 3)))
    _check(
        np.indices((2, 3), dtype=float),
        real_np.indices((2, 3), dtype=float),
    )


def test_indices_can_be_sparse():
    got = np.indices((2, 3), sparse=True)
    want = real_np.indices((2, 3), sparse=True)

    assert len(got) == len(want)
    for axis_got, axis_want in zip(got, want):
        _check(axis_got, axis_want)


def test_slice_helpers_can_index_directly():
    a = np.array(MATRIX)

    _check(a[np.s_[1:3, ::2]], MATRIX[1:3, ::2])
    _check(a[np.index_exp[1:3, ::2]], MATRIX[1:3, ::2])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
