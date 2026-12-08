"""The unique family: deduplicated values with the inverse and the counts.

``unique`` answers the distinct elements of a flattened input in ascending
order, ``unique(dim=...)`` groups whole slices along one axis, and
``unique_consecutive`` only merges neighbours.  Every form can also report,
per input position, which answer slot it belongs to, and how large each group
is; those two reports are what make the output usable for reconstruction.
"""

import numpy as np
import pytest

import tensorplay as tp


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _reconstruct(values, inverse, source, dim=None):
    if dim is None:
        return _numpy(values)[_numpy(inverse)]
    return np.take(_numpy(values), _numpy(inverse), axis=dim)


def _assert_rebuilds(values, inverse, source, dim=None):
    np.testing.assert_array_equal(_reconstruct(values, inverse, source, dim),
                                  _numpy(source))


def _as_floats(*rows):
    return np.array(rows, dtype=np.float64)


# ---- flat values ----------------------------------------------------------

def test_values_are_sorted_and_deduplicated():
    values = tp.unique(tp.tensor([3, 1, 2, 1, 3, 1]))

    assert _numpy(values).tolist() == [1, 2, 3]
    assert values.dtype == tp.int64


def test_all_equal_input_collapses_to_one_value():
    values, inverse, counts = tp.unique(
        tp.tensor([7, 7, 7, 7]), return_inverse=True, return_counts=True)

    assert _numpy(values).tolist() == [7]
    assert _numpy(inverse).tolist() == [0, 0, 0, 0]
    assert _numpy(counts).tolist() == [4]


def test_all_distinct_input_is_already_the_answer():
    source = tp.tensor([4, 1, 3, 2])

    values, inverse, counts = tp.unique(
        source, return_inverse=True, return_counts=True)

    assert _numpy(values).tolist() == [1, 2, 3, 4]
    assert sorted(_numpy(inverse).tolist()) == [0, 1, 2, 3]
    assert _numpy(counts).tolist() == [1, 1, 1, 1]


def test_wide_whole_numbers_survive_the_order_key():
    # The sort key must compare the full 64-bit value, not a narrowed copy.
    big = 2 ** 60
    source = tp.tensor([big, 1, big])

    values, counts = tp.unique(source, return_counts=True)

    assert _numpy(values).tolist() == [1, big]
    assert _numpy(counts).tolist() == [1, 2]


def test_inverse_and_counts_are_aligned_with_the_values():
    source = tp.tensor([3, 1, 2, 1, 3, 1])

    values, inverse, counts = tp.unique(
        source, return_inverse=True, return_counts=True)

    assert _numpy(inverse).dtype == np.int64
    assert _numpy(counts).dtype == np.int64
    assert len(_numpy(values)) == len(_numpy(counts))
    _assert_rebuilds(values, inverse, source)
    counts_by_slot = np.bincount(_numpy(inverse), minlength=len(_numpy(values)))
    np.testing.assert_array_equal(_numpy(counts), counts_by_slot)


def test_the_inverse_carries_the_input_shape():
    source = tp.tensor([[3, 1, 2], [1, 3, 1]])

    values, inverse = tp.unique(source, return_inverse=True)

    assert inverse.shape == source.shape
    assert _numpy(inverse).tolist() == [[2, 0, 1], [0, 2, 0]]
    _assert_rebuilds(values, inverse, source)


def test_each_output_is_returned_only_when_requested():
    source = tp.tensor([3, 1, 3])

    assert not isinstance(tp.unique(source), tuple)
    two = tp.unique(source, return_inverse=True)
    assert isinstance(two, tuple) and len(two) == 2
    three = tp.unique(source, return_inverse=True, return_counts=True)
    assert isinstance(three, tuple) and len(three) == 3
    only_counts = tp.unique(source, return_counts=True)
    assert isinstance(only_counts, tuple) and len(only_counts) == 2
    assert _numpy(only_counts[0]).tolist() == [1, 3]
    assert _numpy(only_counts[1]).tolist() == [1, 2]


def test_the_sorted_flag_does_not_change_the_flat_answer():
    source = tp.tensor([3, 1, 2, 1, 3, 1])

    ordered = tp.unique(source, sorted=True, return_inverse=True,
                        return_counts=True)
    unordered = tp.unique(source, sorted=False, return_inverse=True,
                          return_counts=True)

    for got, expected in zip(unordered, ordered):
        np.testing.assert_array_equal(_numpy(got), _numpy(expected))


# ---- shapes and dtypes ----------------------------------------------------

def test_scalar_input_answers_one_slot():
    values, inverse, counts = tp.unique(
        tp.tensor(5), return_inverse=True, return_counts=True)

    assert values.shape == (1,)
    assert _numpy(values).tolist() == [5]
    assert inverse.shape == ()
    assert inverse.item() == 0
    assert _numpy(counts).tolist() == [1]


def test_empty_input_answers_three_empty_outputs():
    values, inverse, counts = tp.unique(
        tp.empty(0, dtype=tp.int64), return_inverse=True, return_counts=True)

    for output in (values, inverse, counts):
        assert output.shape == (0,)
    assert values.dtype == tp.int64


@pytest.mark.parametrize("dtype", [tp.uint8, tp.int8, tp.int16, tp.int32,
                                   tp.int64, tp.uint16, tp.uint32, tp.uint64,
                                   tp.bool, tp.float16, tp.bfloat16,
                                   tp.float32, tp.float64])
def test_the_answer_keeps_the_input_dtype(dtype):
    source = tp.tensor([2, 1, 2] if dtype is not tp.bool else [True, False],
                       dtype=dtype)

    values, inverse = tp.unique(source, return_inverse=True)

    assert values.dtype == dtype
    assert inverse.dtype == tp.int64
    _assert_rebuilds(values, inverse, source)


def test_boolean_input_keeps_both_values():
    source = tp.tensor([True, False, True])

    values, inverse, counts = tp.unique(
        source, return_inverse=True, return_counts=True)

    assert values.dtype == tp.bool
    assert _numpy(values).tolist() == [False, True]
    assert _numpy(inverse).tolist() == [1, 0, 1]
    assert _numpy(counts).tolist() == [1, 2]


def test_a_second_zero_sized_axis_is_refused():
    with pytest.raises(RuntimeError, match="more than one"):
        tp.unique(tp.zeros(2, 0, 0), dim=1)


def test_an_unselected_zero_sized_axis_is_refused():
    with pytest.raises(RuntimeError, match="aren't selected"):
        tp.unique(tp.zeros(2, 0, 2), dim=0)


def test_the_selected_zero_sized_axis_passes_through():
    got = tp.unique(tp.zeros(2, 0, 2), dim=1)

    assert got.shape == (2, 0, 2)


def test_a_non_contiguous_input_is_read_correctly():
    source = tp.tensor([[3, 1], [2, 1]]).t()

    values, inverse, counts = tp.unique(
        source, return_inverse=True, return_counts=True)

    assert _numpy(values).tolist() == [1, 2, 3]
    _assert_rebuilds(values, inverse, source)
    assert _numpy(counts).tolist() == [2, 1, 1]


def test_outputs_do_not_carry_a_gradient():
    source = tp.tensor([1.5, 2.5, 1.5], dtype=tp.float64,
                       requires_grad=True)

    values, inverse, counts = tp.unique(
        source, return_inverse=True, return_counts=True)

    assert not values.requires_grad
    assert not inverse.requires_grad
    assert not counts.requires_grad


# ---- floating point edges ------------------------------------------------

def test_each_nan_is_kept_as_its_own_slot():
    source = tp.tensor([3.0, 1.0, np.nan, np.nan, 1.0], dtype=tp.float64)

    values, inverse, counts = tp.unique(
        source, return_inverse=True, return_counts=True)

    got_values = _numpy(values)
    got_inverse = _numpy(inverse)
    # both NaNs sit after every finite value, each in a slot of its own
    assert np.isnan(got_values[-2:]).all()
    np.testing.assert_array_equal(got_values[:2], [1.0, 3.0])
    assert got_inverse[2] != got_inverse[3]
    assert got_inverse[0] == 1 and got_inverse[4] == 0
    assert _numpy(counts).tolist() == [2, 1, 1, 1]


def test_signed_zeros_collapse_into_one_slot():
    source = tp.tensor([0.0, -0.0, 1.0], dtype=tp.float64)

    values, inverse, counts = tp.unique(
        source, return_inverse=True, return_counts=True)

    got_values = _numpy(values)
    assert len(got_values) == 2
    assert got_values[0] == 0.0 and got_values[1] == 1.0
    assert _numpy(inverse).tolist() == [0, 0, 1]
    assert _numpy(counts).tolist() == [2, 1]


# ---- grouping along one axis --------------------------------------------

def test_dim_groups_equal_rows():
    source = tp.tensor([[3, 4], [1, 2], [1, 2]])

    values, inverse, counts = tp.unique(
        source, dim=0, return_inverse=True, return_counts=True)

    assert values.shape == (2, 2)
    assert _numpy(values).tolist() == [[1, 2], [3, 4]]
    assert _numpy(inverse).tolist() == [1, 0, 0]
    assert _numpy(counts).tolist() == [2, 1]
    _assert_rebuilds(values, inverse, source, dim=0)


def test_dim_groups_equal_columns():
    source = tp.tensor([[1, 1, 2], [1, 1, 3]])

    values, inverse, counts = tp.unique(
        source, dim=1, return_inverse=True, return_counts=True)

    assert values.shape == (2, 2)
    assert _numpy(values).tolist() == [[1, 2], [1, 3]]
    assert _numpy(inverse).tolist() == [0, 0, 1]
    assert _numpy(counts).tolist() == [2, 1]
    _assert_rebuilds(values, inverse, source, dim=1)


def test_dim_middle_axis_of_a_three_dimensional_input():
    source = tp.tensor([[[1, 2], [1, 2]], [[3, 4], [3, 4]]])

    values, inverse, counts = tp.unique(
        source, dim=1, return_inverse=True, return_counts=True)

    assert values.shape == (2, 1, 2)
    assert _numpy(values).tolist() == [[[1, 2]], [[3, 4]]]
    assert _numpy(inverse).tolist() == [0, 0]
    assert _numpy(counts).tolist() == [2]
    _assert_rebuilds(values, inverse, source, dim=1)


def test_a_negative_axis_names_the_same_slices():
    source = tp.tensor([[3, 4], [1, 2], [1, 2]])

    positive = tp.unique(source, dim=1, return_inverse=True,
                         return_counts=True)
    negative = tp.unique(source, dim=-1, return_inverse=True,
                         return_counts=True)

    for got, expected in zip(negative, positive):
        np.testing.assert_array_equal(_numpy(got), _numpy(expected))


def test_dim_zero_on_a_vector_matches_the_flat_answer():
    source = tp.tensor([3, 1, 2, 1])

    flat = tp.unique(source, return_inverse=True, return_counts=True)
    along = tp.unique(source, dim=0, return_inverse=True, return_counts=True)

    for got, expected in zip(along, flat):
        np.testing.assert_array_equal(_numpy(got), _numpy(expected))


def test_the_sorted_flag_does_not_change_the_grouped_answer():
    source = tp.tensor([[3, 4], [1, 2], [1, 2]])

    ordered = tp.unique(source, dim=0, sorted=True, return_inverse=True,
                        return_counts=True)
    unordered = tp.unique(source, dim=0, sorted=False, return_inverse=True,
                          return_counts=True)

    for got, expected in zip(unordered, ordered):
        np.testing.assert_array_equal(_numpy(got), _numpy(expected))


def test_an_empty_grouped_axis_answers_empty_outputs():
    source = tp.empty(0, 3, dtype=tp.int64)

    values, inverse, counts = tp.unique(
        source, dim=0, return_inverse=True, return_counts=True)

    assert values.shape == (0, 3)
    assert values.dtype == tp.int64
    assert inverse.shape == (0,)
    assert counts.shape == (0,)


def test_grouping_along_an_axis_that_does_not_exist_is_an_index_error():
    source = tp.tensor([[1, 2]])

    with pytest.raises(IndexError, match=r"\[-2, 1\], but got 2"):
        tp.unique(source, dim=2)
    with pytest.raises(IndexError, match=r"\[-2, 1\], but got -3"):
        tp.unique(source, dim=-3)


# ---- consecutive form ----------------------------------------------------

def test_consecutive_only_merges_neighbours():
    source = tp.tensor([1, 1, 2, 2, 1])

    values, inverse, counts = tp.unique_consecutive(
        source, return_inverse=True, return_counts=True)

    assert _numpy(values).tolist() == [1, 2, 1]
    assert _numpy(inverse).tolist() == [0, 0, 1, 1, 2]
    assert _numpy(counts).tolist() == [2, 2, 1]
    _assert_rebuilds(values, inverse, source)


def test_consecutive_keeps_the_first_occurrence_order():
    source = tp.tensor([4, 4, 9, 1, 1, 9])

    values = tp.unique_consecutive(source)

    assert _numpy(values).tolist() == [4, 9, 1, 9]


def test_consecutive_on_a_sorted_input_matches_the_flat_answer():
    source = tp.tensor([1, 1, 2, 3, 3, 3])

    consecutive = tp.unique_consecutive(source)
    flat = tp.unique(source)

    np.testing.assert_array_equal(_numpy(consecutive), _numpy(flat))


def test_consecutive_empty_input_answers_three_empty_outputs():
    values, inverse, counts = tp.unique_consecutive(
        tp.empty(0, dtype=tp.int64), return_inverse=True, return_counts=True)

    for output in (values, inverse, counts):
        assert output.shape == (0,)
    assert values.dtype == tp.int64


def test_consecutive_keeps_adjacent_nans_apart():
    source = tp.tensor([np.nan, np.nan, 1.0], dtype=tp.float64)

    values, inverse, counts = tp.unique_consecutive(
        source, return_inverse=True, return_counts=True)

    got = _numpy(values)
    assert np.isnan(got[:2]).all()
    assert got[2] == 1.0
    assert _numpy(inverse).tolist() == [0, 1, 2]
    assert _numpy(counts).tolist() == [1, 1, 1]


def test_consecutive_merges_neighbours_along_an_axis():
    source = tp.tensor([[1, 2], [1, 2], [3, 4]])

    values, inverse, counts = tp.unique_consecutive(
        source, dim=0, return_inverse=True, return_counts=True)

    assert _numpy(values).tolist() == [[1, 2], [3, 4]]
    assert _numpy(inverse).tolist() == [0, 0, 1]
    assert _numpy(counts).tolist() == [2, 1]
    _assert_rebuilds(values, inverse, source, dim=0)


def test_consecutive_merges_neighbours_along_the_last_axis():
    source = tp.tensor([[1, 1, 2], [3, 3, 3]])

    values, inverse, counts = tp.unique_consecutive(
        source, dim=1, return_inverse=True, return_counts=True)

    assert _numpy(values).tolist() == [[1, 2], [3, 3]]
    assert _numpy(inverse).tolist() == [0, 0, 1]
    assert _numpy(counts).tolist() == [2, 1]
    _assert_rebuilds(values, inverse, source, dim=1)


def test_consecutive_along_an_axis_that_does_not_exist_is_an_index_error():
    source = tp.tensor([[1, 2]])

    with pytest.raises(IndexError, match=r"\[-2, 1\], but got 3"):
        tp.unique_consecutive(source, dim=3)


# ---- private entry points ------------------------------------------------

def test_the_two_output_alias_answers_what_the_public_form_does():
    source = tp.tensor([3, 1, 2, 1, 3, 1])

    values, inverse = tp._C._unique(source, False, True)
    expected_values, expected_inverse = tp.unique(
        source, return_inverse=True)

    np.testing.assert_array_equal(_numpy(values), _numpy(expected_values))
    np.testing.assert_array_equal(_numpy(inverse), _numpy(expected_inverse))


def test_the_three_output_alias_answers_what_the_public_form_does():
    source = tp.tensor([3, 1, 2, 1, 3, 1])

    values, inverse, counts = tp._C._unique2(source, False, True, True)
    expected = tp.unique(source, return_inverse=True, return_counts=True)

    for got, wanted in zip((values, inverse, counts), expected):
        np.testing.assert_array_equal(_numpy(got), _numpy(wanted))


def test_the_three_output_alias_leaves_unrequested_outputs_empty():
    source = tp.tensor([3, 1, 2, 1, 3, 1])

    values, inverse, counts = tp._C._unique2(source, True, False, False)

    assert _numpy(values).tolist() == [1, 2, 3]
    assert inverse.shape == (0,)
    assert counts.shape == (0,)
