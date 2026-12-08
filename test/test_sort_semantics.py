"""sort and argsort: ordering one axis, with the positions that produced it.

The values are fully determined; the positions are not, unless the sort is
asked to be stable.  The stable form keeps entries that compare equal in
their original relative order, which makes the positions reproducible and is
what the tie cases below pin.
"""

import numpy as np
import pytest

import tensorplay as tp


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _stable_indices(row, descending):
    """Positions of the row in order, ties left in their original order."""
    return sorted(range(len(row)), key=lambda index: row[index],
                  reverse=descending)


def _expected(array, dim, descending):
    axis = dim % np.ndim(array)
    moved = np.moveaxis(np.asarray(array), axis, -1)
    flat = moved.reshape(-1, moved.shape[-1])
    indices = np.array([_stable_indices(row.tolist(), descending)
                        for row in flat], dtype=np.int64)
    values = np.take_along_axis(flat, indices, axis=-1)
    return (np.moveaxis(values.reshape(moved.shape), -1, axis),
            np.moveaxis(indices.reshape(moved.shape), -1, axis))


def _sort(array, dim=-1, descending=False, stable=True):
    return tp.sort(tp.tensor(array), dim, descending, stable=stable)


# ---- values and positions -------------------------------------------------

@pytest.mark.parametrize("descending", [False, True])
def test_the_answer_is_the_row_in_order_with_its_positions(descending):
    array = np.array([[3, 1, 4, 1, 5]], dtype=np.int64)

    values, indices = _sort(array, 1, descending)

    expected_values, expected_indices = _expected(array, 1, descending)
    np.testing.assert_array_equal(_numpy(values), expected_values)
    np.testing.assert_array_equal(_numpy(indices), expected_indices)
    assert indices.dtype == tp.int64


@pytest.mark.parametrize("dim", [0, 1, 2, -1, -2, -3])
@pytest.mark.parametrize("descending", [False, True])
def test_every_axis_can_be_ordered(dim, descending):
    rng = np.random.default_rng(5)
    array = rng.integers(-20, 20, size=(3, 4, 5)).astype(np.int64)

    values, indices = _sort(array, dim, descending)

    expected_values, expected_indices = _expected(array, dim, descending)
    np.testing.assert_array_equal(_numpy(values), expected_values)
    np.testing.assert_array_equal(_numpy(indices), expected_indices)


def test_the_default_axis_is_the_last_one():
    array = np.array([[3, 1, 2], [6, 5, 4]], dtype=np.int64)

    default = _sort(array)
    explicit = _sort(array, -1)

    for got, expected in zip(default, explicit):
        np.testing.assert_array_equal(_numpy(got), _numpy(expected))


def test_descending_is_the_ascending_answer_reversed():
    array = np.array([[3, 1, 2, 1], [2, 2, 1, 1]], dtype=np.int64)

    ascending, _ = _sort(array, 1, False, stable=False)
    descending, _ = _sort(array, 1, True, stable=False)

    np.testing.assert_array_equal(_numpy(descending),
                                  _numpy(ascending)[:, ::-1])


def test_a_vector_is_ordered_along_its_only_axis():
    array = np.array([3, 1, 2], dtype=np.int64)

    values, indices = _sort(array, 0)

    assert _numpy(values).tolist() == [1, 2, 3]
    assert _numpy(indices).tolist() == [1, 2, 0]


def test_argsort_answers_the_positions_alone():
    array = np.array([[3, 1, 2, 1], [2, 2, 1, 1]], dtype=np.int64)

    for descending in (False, True):
        indices = tp.argsort(tp.tensor(array), 1, descending, stable=True)

        assert indices.dtype == tp.int64
        moved_input = array
        moved_indices = _numpy(indices)
        for row, row_indices in zip(moved_input, moved_indices):
            expected = _stable_indices(row.tolist(), descending)
            np.testing.assert_array_equal(row_indices, expected)


# ---- ties and stability ----------------------------------------------------

@pytest.mark.parametrize("descending", [False, True])
def test_a_stable_sort_keeps_equal_entries_in_their_original_order(descending):
    array = np.array([[2, 1, 2, 1, 2]], dtype=np.int64)

    values, indices = _sort(array, 1, descending)

    assert _numpy(indices).tolist() == [_stable_indices(
        array[0].tolist(), descending)]
    assert _numpy(values).tolist() == [[array[0, index]
                                        for index in _stable_indices(
                                            array[0].tolist(), descending)]]


def test_a_row_of_equal_entries_keeps_its_own_order():
    array = np.array([7, 7, 7, 7], dtype=np.int64)

    values, indices = _sort(array, 0)

    assert _numpy(values).tolist() == [7, 7, 7, 7]
    assert _numpy(indices).tolist() == [0, 1, 2, 3]


# ---- shapes and dtypes -----------------------------------------------------

@pytest.mark.parametrize("dtype", [tp.bool, tp.uint8, tp.int8, tp.int16,
                                   tp.int32, tp.int64, tp.float16,
                                   tp.float32, tp.float64])
def test_the_values_keep_the_input_dtype(dtype):
    array = np.array([3, 1, 2], dtype=np.int64)

    values, indices = tp.sort(tp.tensor(array, dtype=dtype), 0)

    assert values.dtype == dtype
    assert indices.dtype == tp.int64
    expected = [True, True, True] if dtype is tp.bool else [1, 2, 3]
    assert _numpy(values).tolist() == expected


def test_false_sorts_before_true():
    array = np.array([True, False, True, False])

    values, indices = tp.sort(tp.tensor(array), 0)

    assert _numpy(values).tolist() == [False, False, True, True]
    assert _numpy(indices).tolist() == [1, 3, 0, 2]


def test_a_single_entry_per_row_is_already_ordered():
    array = np.array([[5], [6]], dtype=np.int64)

    values, indices = _sort(array, 1)

    assert _numpy(values).tolist() == [[5], [6]]
    assert _numpy(indices).tolist() == [[0], [0]]


def test_an_empty_axis_answers_empty_outputs():
    values, indices = tp.sort(tp.zeros(2, 0), 1)

    assert values.shape == (2, 0)
    assert indices.shape == (2, 0)
    assert indices.dtype == tp.int64


def test_a_strided_input_is_read_through_its_layout():
    packed = np.array([[3, 1], [2, 4]], dtype=np.int64)

    strided = tp.tensor(packed).t()
    dense = tp.tensor(np.ascontiguousarray(packed.T))

    got = tp.sort(strided, 0)
    expected = tp.sort(dense, 0)

    for got_part, expected_part in zip(got, expected):
        np.testing.assert_array_equal(_numpy(got_part), _numpy(expected_part))
    assert not strided.is_contiguous()


def test_the_input_is_left_alone():
    array = tp.tensor([[3, 1, 2]])

    tp.sort(array, 1)

    assert _numpy(array).tolist() == [[3, 1, 2]]


def test_msort_orders_the_first_axis():
    array = np.arange(24, dtype=np.int64).reshape(2, 3, 4)[::-1]

    got = tp.msort(tp.tensor(array))
    expected_values, _ = _sort(array, 0)

    np.testing.assert_array_equal(_numpy(got), _numpy(expected_values))


def test_msort_accepts_a_vector():
    values = tp.msort(tp.tensor([3, 1, 2]))

    assert _numpy(values).tolist() == [1, 2, 3]


# ---- error paths -----------------------------------------------------------

def test_an_axis_that_does_not_exist_is_refused():
    with pytest.raises(IndexError, match=r"\[-2, 1\], but got 2"):
        tp.sort(tp.zeros(2, 3), 2)
    with pytest.raises(IndexError, match=r"\[-2, 1\], but got -3"):
        tp.sort(tp.zeros(2, 3), -3)


def test_a_scalar_has_no_axis_to_order():
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tp.sort(tp.tensor(5))


def test_a_complex_input_is_refused():
    with pytest.raises(TypeError, match="unsupported dtype"):
        tp.sort(tp.tensor(np.array([1 + 2j, 0 + 5j])))
