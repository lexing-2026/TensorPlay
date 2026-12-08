"""The dim-wise unique entry points.

``unique_dim`` groups equal slices along one axis and always sorts them;
``unique_dim_consecutive`` only collapses neighbouring equal slices, so the
original order survives.  Both return the value tensor plus the optional
inverse map and occurrence counts, and both report the third output as an
undefined tensor when it was not asked for.
"""

import numpy as np
import pytest

import tensorplay as tp


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _unique_slices(array, dim):
    """Reference for ``unique_dim``: lexicographic sort of the moved rows."""
    moved = np.moveaxis(array, dim, 0)
    rows = moved.reshape(moved.shape[0], -1)
    values, inverse, counts = np.unique(rows, axis=0,
                                        return_inverse=True,
                                        return_counts=True)
    values = np.moveaxis(values.reshape((values.shape[0],) + moved.shape[1:]),
                         0, dim)
    return values, inverse, counts


def _unique_consecutive_slices(array, dim):
    """Reference for the consecutive form: collapse adjacent equal rows."""
    moved = np.moveaxis(array, dim, 0)
    rows = moved.reshape(moved.shape[0], -1)
    kept, inverse, counts = [], np.empty(len(rows), dtype=np.int64), []
    for index, row in enumerate(rows):
        if kept and np.array_equal(row, rows[kept[-1]]):
            inverse[index] = len(kept) - 1
            counts[-1] += 1
        else:
            kept.append(index)
            inverse[index] = len(kept) - 1
            counts.append(1)
    values = np.moveaxis(rows[kept].reshape((len(kept),) + moved.shape[1:]),
                         0, dim)
    return values, inverse, np.asarray(counts, dtype=np.int64)


CASES = [
    (np.array([[3, 1], [1, 2], [3, 1], [2, 1]]), 0),
    (np.array([[3, 1], [1, 2], [3, 1], [2, 1]]), 1),
    (np.array([[3, 1], [1, 2], [3, 1], [2, 1]]), -1),
    (np.array([3, 1, 3, 2, 1]), 0),
    (np.array([3, 1, 3, 2, 1]), -1),
    (np.arange(24).reshape(2, 3, 4) % 5, 1),
    (np.arange(24).reshape(2, 3, 4) % 5, -2),
    (np.arange(24).reshape(2, 3, 4) % 7, 2),
]


@pytest.mark.parametrize("array,dim", CASES)
def test_unique_dim_matches_the_sorted_rows(array, dim):
    values, inverse, counts = _unique_slices(array, dim)

    got_values, got_inverse, got_counts = tp.unique_dim(
        tp.tensor(array), dim, True, True, True)

    np.testing.assert_array_equal(_numpy(got_values), values)
    np.testing.assert_array_equal(_numpy(got_inverse), inverse)
    np.testing.assert_array_equal(_numpy(got_counts), counts)


@pytest.mark.parametrize("array,dim", CASES)
def test_unique_dim_inverse_rebuilds_the_input(array, dim):
    original = tp.tensor(array)

    values, inverse, _ = tp.unique_dim(original, dim, True, True, False)

    moved = np.moveaxis(_numpy(original), dim, 0)
    gathered = np.moveaxis(_numpy(values), dim, 0)[_numpy(inverse)]
    np.testing.assert_array_equal(gathered.reshape(moved.shape), moved)


@pytest.mark.parametrize("array,dim", CASES)
def test_unique_dim_consecutive_keeps_the_original_order(array, dim):
    values, inverse, counts = _unique_consecutive_slices(array, dim)

    got_values, got_inverse, got_counts = tp.unique_dim_consecutive(
        tp.tensor(array), dim, True, True)

    np.testing.assert_array_equal(_numpy(got_values), values)
    np.testing.assert_array_equal(_numpy(got_inverse), inverse)
    np.testing.assert_array_equal(_numpy(got_counts), counts)


def test_unique_dim_and_the_consecutive_form_differ_on_scattered_duplicates():
    array = np.array([[1, 1], [2, 2], [1, 1], [1, 1]])

    sorted_values, _, sorted_counts = tp.unique_dim(tp.tensor(array), 0,
                                                    True, True, True)
    ordered_values, _, ordered_counts = tp.unique_dim_consecutive(
        tp.tensor(array), 0, True, True)

    np.testing.assert_array_equal(_numpy(sorted_values),
                                  np.array([[1, 1], [2, 2]]))
    np.testing.assert_array_equal(_numpy(sorted_counts), np.array([3, 1]))
    np.testing.assert_array_equal(_numpy(ordered_values),
                                  np.array([[1, 1], [2, 2], [1, 1]]))
    np.testing.assert_array_equal(_numpy(ordered_counts), np.array([1, 1, 2]))


def test_unique_dim_ignores_the_sorted_flag():
    array = tp.tensor([[3, 1], [1, 2], [3, 1], [2, 1]])

    ordered = tp.unique_dim(array, 0, True, True, True)
    unordered = tp.unique_dim(array, 0, False, True, True)

    for left, right in zip(ordered, unordered):
        np.testing.assert_array_equal(_numpy(left), _numpy(right))


def test_unique_dim_leaves_unused_outputs_undefined():
    values, inverse, counts = tp.unique_dim(tp.tensor([[1, 2], [1, 2]]), 0)

    assert values.dtype == tp.int64
    assert inverse.dtype == tp.int64
    assert counts.dtype == tp.undefined
    assert counts.numel() == 0


def test_unique_dim_returns_three_outputs_even_for_a_bare_request():
    values, inverse, counts = tp.unique_dim(tp.tensor([[1, 2], [1, 2]]), 0)

    assert values.shape == (1, 2)
    assert inverse.dtype == tp.int64
    assert counts.dtype == tp.undefined


def test_unique_dim_can_request_only_the_counts():
    values, _, counts = tp.unique_dim(tp.tensor([[1, 2], [1, 2]]), 0,
                                      True, False, True)

    assert values.shape == (1, 2)
    assert _numpy(counts).tolist() == [2]


@pytest.mark.parametrize("dtype", [tp.int32, tp.int64, tp.float32,
                                   tp.float64])
def test_unique_dim_preserves_the_value_dtype(dtype):
    array = tp.tensor([[1, 2], [1, 2], [3, 4]], dtype=dtype)

    values, inverse, counts = tp.unique_dim(array, 0, True, True, True)

    assert values.dtype == dtype
    assert inverse.dtype == tp.int64
    assert counts.dtype == tp.int64


def test_unique_dim_accepts_a_bool_input():
    array = tp.tensor([[True, False], [True, False], [False, False]])

    values, inverse, counts = tp.unique_dim(array, 0, True, True, True)

    np.testing.assert_array_equal(_numpy(values),
                                  np.array([[False, False], [True, False]]))
    np.testing.assert_array_equal(_numpy(inverse), np.array([1, 1, 0]))
    np.testing.assert_array_equal(_numpy(counts), np.array([1, 2]))


def test_unique_dim_passes_an_empty_selected_axis_through():
    values, inverse, counts = tp.unique_dim(tp.zeros(0, 3), 0)

    assert values.shape == (0, 3)
    assert inverse.shape == (0,)
    assert counts.shape == (0,)


def test_unique_dim_understands_a_negative_axis():
    array = np.random.default_rng(0).integers(0, 3, (5, 4, 3))

    positive = tp.unique_dim(tp.tensor(array), 2, True, True, True)
    negative = tp.unique_dim(tp.tensor(array), -1, True, True, True)

    for left, right in zip(positive, negative):
        np.testing.assert_array_equal(_numpy(left), _numpy(right))


def test_unique_dim_rejects_an_out_of_range_axis():
    with pytest.raises(IndexError, match=r"\[-2, 1\], but got 2"):
        tp.unique_dim(tp.zeros(2, 3), 2)
    with pytest.raises(IndexError, match=r"\[-2, 1\], but got -3"):
        tp.unique_dim(tp.zeros(2, 3), -3)


def test_unique_dim_rejects_several_empty_axes():
    with pytest.raises(RuntimeError):
        tp.unique_dim(tp.zeros(0, 0, 2), 0)


def test_unique_dim_rejects_an_empty_axis_it_was_not_asked_to_group():
    with pytest.raises(RuntimeError):
        tp.unique_dim(tp.zeros(0, 2, 2), 2)


def test_unique_dim_requires_the_axis():
    with pytest.raises(TypeError):
        tp.unique_dim(tp.zeros(2, 3))


def test_unique_dim_consecutive_requires_the_axis():
    with pytest.raises(TypeError):
        tp.unique_dim_consecutive(tp.zeros(2, 3))


def test_unique_dim_consecutive_rejects_an_out_of_range_axis():
    with pytest.raises(IndexError, match=r"\[-2, 1\], but got 2"):
        tp.unique_dim_consecutive(tp.zeros(2, 3), 2)
    with pytest.raises(IndexError, match=r"\[-2, 1\], but got 3"):
        tp.unique_consecutive(tp.zeros(2, 3), dim=3)


def test_unique_dim_consecutive_leaves_unused_outputs_undefined():
    values, inverse, counts = tp.unique_dim_consecutive(
        tp.tensor([[1, 2], [1, 2], [3, 4]]), 0)

    assert values.dtype == tp.int64
    assert values.shape == (2, 2)
    assert inverse.dtype == tp.int64
    assert counts.dtype == tp.undefined
