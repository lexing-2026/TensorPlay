"""topk: the k largest (or smallest) entries of every row along one axis.

The values are the answer; the indices say where they came from.  When two
entries compare equal the pair may be swapped, so the tests pin the value
multiset exactly and check the indices against the input rather than against
one particular tie order.
"""

import numpy as np
import pytest

import tensorplay as tp


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _ranked(row, largest):
    """The row's positions in ranking order; NaNs rank at the same end."""
    nan_slots = [index for index, value in enumerate(row) if np.isnan(value)]
    finite_slots = [index for index, value in enumerate(row)
                    if not np.isnan(value)]
    finite_slots.sort(key=lambda index: row[index], reverse=largest)
    return nan_slots + finite_slots if largest else finite_slots + nan_slots


def _expected_values(array, k, dim, largest):
    axis = dim % np.ndim(array)
    moved = np.moveaxis(np.asarray(array), axis, -1)
    flat = moved.reshape(-1, moved.shape[-1])
    picked = np.empty((flat.shape[0], k), dtype=flat.dtype)
    for row_index, row in enumerate(flat):
        order = _ranked(row.tolist(), largest)
        picked[row_index] = row[order[:k]]
    return np.moveaxis(picked.reshape(moved.shape[:-1] + (k,)), -1, axis)


def _assert_values(array, k, dim, largest, sorted_result=True):
    values, indices = tp.topk(tp.tensor(array), k, dim, largest, sorted_result)

    np.testing.assert_array_equal(_numpy(values),
                                  _expected_values(array, k, dim, largest))
    assert values.shape == indices.shape
    assert _numpy(indices).dtype == np.int64
    if k == 0:
        return values, indices

    moved_values = np.moveaxis(_numpy(values), dim, -1)
    moved_indices = np.moveaxis(_numpy(indices), dim, -1)
    rows = np.moveaxis(np.asarray(array), dim, -1).reshape(
        -1, np.asarray(array).shape[dim])
    # every index names the entry it reports, and no entry is named twice
    for row, row_values, row_indices in zip(rows, moved_values.reshape(-1, k),
                                            moved_indices.reshape(-1, k)):
        np.testing.assert_array_equal(row[row_indices], row_values)
        assert len(set(row_indices.tolist())) == k
    if sorted_result:
        # descending when asking for the largest, ascending for the smallest
        sign = -1.0 if largest else 1.0
        differences = np.diff(moved_values.astype(np.float64), axis=-1) * sign
        assert np.all(differences[~np.isnan(differences)] >= 0)
    return values, indices


# ---- values and indices ---------------------------------------------------

@pytest.mark.parametrize("largest", [True, False])
def test_a_distinct_row_picks_the_extreme_entries(largest):
    array = np.array([[3, 1, 4, 1, 5]], dtype=np.int64)

    values, _ = _assert_values(array, 3, 1, largest)

    expected = [[5, 4, 3]] if largest else [[1, 1, 3]]
    assert _numpy(values).tolist() == expected


@pytest.mark.parametrize("largest", [True, False])
def test_every_row_is_answered_independently(largest):
    array = np.array([[9, 2, 7], [4, 8, 1], [6, 0, 5]], dtype=np.int64)

    _assert_values(array, 2, 1, largest)


@pytest.mark.parametrize("largest", [True, False])
def test_the_chosen_axis_is_reduced_and_the_rest_kept(largest):
    array = np.arange(24, dtype=np.int64).reshape(2, 3, 4)

    for dim in (0, 1, 2, -1, -2, -3):
        values, indices = _assert_values(array, 2, dim, largest)
        expected_shape = list(array.shape)
        expected_shape[dim] = 2
        assert list(values.shape) == expected_shape
        assert list(indices.shape) == expected_shape


def test_one_entry_per_row_is_the_single_extreme():
    array = np.array([[5, 9, 9, 1, 9], [4, 4, 4, 4, 4]], dtype=np.int64)

    for largest in (True, False):
        values, indices = _assert_values(array, 1, 1, largest)
        assert _numpy(values).tolist() == ([[9], [4]] if largest else [[1], [4]])
        assert _numpy(indices).shape == (2, 1)


def test_the_whole_axis_is_a_full_sort():
    array = np.array([3, 1, 2], dtype=np.int64)

    values, indices = _assert_values(array, 3, 0, True)

    assert _numpy(values).tolist() == [3, 2, 1]
    assert _numpy(indices).tolist() == [0, 2, 1]


# ---- ties -----------------------------------------------------------------

def test_a_row_of_equal_entries_answers_k_of_them():
    array = np.array([[7, 7, 7, 7]], dtype=np.int64)

    values, indices = _assert_values(array, 2, 1, True)

    assert _numpy(values).tolist() == [[7, 7]]
    assert len(set(_numpy(indices)[0].tolist())) == 2


def test_a_tie_group_is_filled_before_the_next_value_is_read():
    array = np.array([2, 1, 2, 1], dtype=np.int64)

    values, indices = _assert_values(array, 3, 0, True)

    assert _numpy(values).tolist() == [2, 2, 1]
    # the two 2s are both present, the remaining slot holds either 1
    assert 0 in _numpy(indices).tolist()
    assert 2 in _numpy(indices).tolist()


def test_the_smallest_form_breaks_ties_the_same_way():
    array = np.array([2, 1, 2, 1], dtype=np.int64)

    values, indices = _assert_values(array, 3, 0, False)

    assert _numpy(values).tolist() == [1, 1, 2]
    assert 1 in _numpy(indices).tolist()
    assert 3 in _numpy(indices).tolist()


def test_an_unsorted_answer_holds_the_same_entries():
    array = np.array([[8, 1, 7, 3, 6], [2, 9, 4, 5, 0]], dtype=np.int64)

    for largest in (True, False):
        ordered = tp.topk(tp.tensor(array), 3, 1, largest, True)
        loose = tp.topk(tp.tensor(array), 3, 1, largest, False)

        np.testing.assert_array_equal(np.sort(_numpy(loose[0]), axis=-1),
                                      np.sort(_numpy(ordered[0]), axis=-1))
        for row, row_values, row_indices in zip(
                array, _numpy(loose[0]), _numpy(loose[1])):
            np.testing.assert_array_equal(row[row_indices], row_values)


# ---- degenerate sizes -----------------------------------------------------

def test_asking_for_nothing_answers_empty_outputs():
    array = np.array([[3, 1], [2, 4]], dtype=np.int64)

    values, indices = tp.topk(tp.tensor(array), 0, 1)

    assert values.shape == (2, 0)
    assert indices.shape == (2, 0)
    assert values.dtype == tp.int64
    assert indices.dtype == tp.int64


def test_an_empty_axis_answers_an_empty_result():
    values, indices = tp.topk(tp.zeros(2, 0), 0, 1)

    assert values.shape == (2, 0)
    assert indices.shape == (2, 0)


def test_a_scalar_is_its_own_extreme():
    values, indices = tp.topk(tp.tensor(5), 1)

    assert values.shape == ()
    assert indices.shape == ()
    assert values.item() == 5
    assert indices.item() == 0

    for dim in (-1, 0):
        assert tp.topk(tp.tensor(5), 1, dim)[0].item() == 5


# ---- dtypes ---------------------------------------------------------------

@pytest.mark.parametrize("dtype", [tp.int8, tp.int16, tp.int32, tp.int64,
                                   tp.uint8, tp.float16, tp.float32,
                                   tp.float64])
def test_the_values_keep_the_input_dtype(dtype):
    array = np.array([3, 1, 2], dtype=np.int64)

    values, indices = tp.topk(tp.tensor(array, dtype=dtype), 2)

    assert values.dtype == dtype
    assert indices.dtype == tp.int64
    assert _numpy(values).astype(np.int64).tolist() == [3, 2]


def test_bfloat16_values_survive_the_round_trip():
    source = tp.tensor([1.5, 2.5, 0.5], dtype=tp.float32).to(tp.bfloat16)

    values, indices = tp.topk(source, 2)

    assert values.dtype == tp.bfloat16
    assert _numpy(values).astype(np.float32).tolist() == [2.5, 1.5]


def test_a_boolean_input_is_refused():
    with pytest.raises(NotImplementedError, match="unsupported dtype"):
        tp.topk(tp.tensor([True, False]), 1)


# ---- floating point edges --------------------------------------------------

@pytest.mark.parametrize("largest", [True, False])
def test_nan_ranks_at_the_far_end_of_the_order(largest):
    array = np.array([[np.nan, 4.0, 2.0, np.nan], [3.0, np.nan, -1.0, 5.0]],
                     dtype=np.float64)

    values, _ = _assert_values(array, 3, 1, largest)

    got = _numpy(values)
    if largest:
        # NaNs are the largest entries, so both appear first
        assert np.isnan(got[0, :2]).all() and got[0, 2] == 4.0
        assert np.isnan(got[1, 0]) and got[1, 1] == 5.0
    else:
        assert got[0, 0] == 2.0 and np.isnan(got[0, -1])
        assert list(got[1, :2]) == [-1.0, 3.0]


def test_infinities_take_part_in_the_comparison():
    array = np.array([np.inf, -np.inf, 0.0], dtype=np.float64)

    values, indices = tp.topk(tp.tensor(array), 2)

    assert _numpy(values).tolist() == [np.inf, 0.0]
    assert _numpy(indices).tolist() == [0, 2]


# ---- layout and destinations ---------------------------------------------

def test_a_strided_input_is_read_through_its_layout():
    packed = np.array([[3, 1], [2, 4]], dtype=np.int64)

    strided = tp.tensor(packed).t()
    dense = tp.tensor(np.ascontiguousarray(packed.T))

    got = tp.topk(strided, 1, 0, True, True)
    expected = tp.topk(dense, 1, 0, True, True)

    for got_part, expected_part in zip(got, expected):
        np.testing.assert_array_equal(_numpy(got_part), _numpy(expected_part))
    assert not strided.is_contiguous()


def test_the_out_form_fills_and_returns_the_given_tensors():
    array = tp.tensor([[3.0, 1.0, 2.0], [0.5, 4.5, 3.5]])
    values = tp.empty(2, 2)
    indices = tp.empty(2, 2, dtype=tp.int64)

    returned_values, returned_indices = tp.topk(
        array, 2, 1, True, True, 0, out=(values, indices))

    assert returned_values is values
    assert returned_indices is indices
    np.testing.assert_array_equal(_numpy(values), [[3.0, 2.0], [4.5, 3.5]])
    assert _numpy(indices).tolist() == [[0, 2], [1, 2]]


def test_the_input_is_left_alone():
    array = tp.tensor([[3, 1, 2]])

    tp.topk(array, 2)

    assert _numpy(array).tolist() == [[3, 1, 2]]


# ---- error paths -----------------------------------------------------------

@pytest.mark.parametrize("k", [-1, 3, 4])
def test_a_count_outside_the_axis_is_refused(k):
    with pytest.raises(RuntimeError, match="k must be in"):
        tp.topk(tp.tensor([1, 2]), k)


@pytest.mark.parametrize("shape, dim", [((3,), 1), ((3,), -2), ((2, 3), 2),
                                       ((2, 3), -3)])
def test_an_axis_that_does_not_exist_is_refused(shape, dim):
    with pytest.raises(RuntimeError, match="dimension out of range"):
        tp.topk(tp.zeros(shape), 1, dim)


def test_a_scalar_has_only_its_own_axis():
    with pytest.raises(RuntimeError, match="dimension out of range"):
        tp.topk(tp.tensor(5), 1, 1)
