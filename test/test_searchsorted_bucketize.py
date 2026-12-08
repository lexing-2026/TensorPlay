"""searchsorted and bucketize: where values fall in an ordered sequence.

``searchsorted`` answers, for each probe, the slot it would occupy in an
already ordered sequence.  ``bucketize`` is the same question asked the other
way round: the sequence holds the boundaries and the input holds the probes.
Both report a slot per probe, and the left/right choice decides which side of
an exact match takes the slot.
"""

import numpy as np
import pytest

import tensorplay as tp


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _sides(right):
    return "right" if right else "left"


def _expected_slots(sequence, probes, right):
    """Slot per probe, row by row when the sequence has leading axes."""
    sequence = np.asarray(sequence)
    probes = np.asarray(probes)
    if sequence.ndim == 1:
        return np.searchsorted(sequence, probes, side=_sides(right))
    flat_sequence = sequence.reshape(-1, sequence.shape[-1])
    flat_probes = probes.reshape(-1, probes.shape[-1])
    rows = [np.searchsorted(row_sequence, row_probes, side=_sides(right))
            for row_sequence, row_probes in zip(flat_sequence, flat_probes)]
    return np.stack(rows).reshape(probes.shape)


# ---- searchsorted ---------------------------------------------------------

@pytest.mark.parametrize("right", [False, True])
def test_a_one_dimensional_sequence_answers_one_slot_per_probe(right):
    sequence = np.array([1, 3, 5, 7, 7, 9], dtype=np.int64)
    probes = np.array([0, 1, 2, 7, 8, 9, 10], dtype=np.int64)

    slots = tp.searchsorted(tp.tensor(sequence), tp.tensor(probes), right=right)

    assert slots.dtype == tp.int64
    np.testing.assert_array_equal(_numpy(slots),
                                  _expected_slots(sequence, probes, right))


@pytest.mark.parametrize("right", [False, True])
def test_an_exact_match_sits_on_the_named_side(right):
    sequence = np.array([1, 3, 5], dtype=np.int64)

    slots = tp.searchsorted(tp.tensor(sequence), tp.tensor([3]), right=right)

    assert slots.item() == (2 if right else 1)


def test_the_side_keyword_agrees_with_the_right_flag():
    sequence = np.array([1, 3, 5, 7], dtype=np.int64)
    probes = np.array([0, 3, 4, 7, 8], dtype=np.int64)

    for side, right in (("left", False), ("right", True)):
        by_side = tp.searchsorted(tp.tensor(sequence), tp.tensor(probes),
                                  side=side)
        by_flag = tp.searchsorted(tp.tensor(sequence), tp.tensor(probes),
                                  right=right)
        np.testing.assert_array_equal(_numpy(by_side), _numpy(by_flag))


def test_a_scalar_probe_answers_a_zero_dimensional_slot():
    slots = tp.searchsorted(tp.tensor([1, 3, 5]), tp.tensor(4))

    assert slots.shape == ()
    assert slots.item() == 2


def test_a_multi_dimensional_probe_keeps_its_shape():
    sequence = np.array([1, 3, 5, 9], dtype=np.int64)
    probes = np.array([[0, 5], [9, 10]], dtype=np.int64)

    slots = tp.searchsorted(tp.tensor(sequence), tp.tensor(probes))

    assert slots.shape == (2, 2)
    np.testing.assert_array_equal(_numpy(slots),
                                  _expected_slots(sequence, probes, False))


def test_a_batched_sequence_is_searched_row_by_row():
    sequence = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    probes = np.array([[0, 9], [5, 1]], dtype=np.int64)

    slots = tp.searchsorted(tp.tensor(sequence), tp.tensor(probes))

    assert slots.shape == (2, 2)
    np.testing.assert_array_equal(_numpy(slots),
                                  _expected_slots(sequence, probes, False))


def test_a_sorter_reorders_the_sequence_before_searching():
    sequence = np.array([7, 1, 9, 3], dtype=np.int64)
    sorter = np.array([1, 3, 0, 2], dtype=np.int64)
    probes = np.array([0, 3, 8], dtype=np.int64)

    slots = tp.searchsorted(tp.tensor(sequence), tp.tensor(probes),
                            sorter=tp.tensor(sorter))

    ordered = sequence[sorter]
    np.testing.assert_array_equal(_numpy(slots),
                                  np.searchsorted(ordered, probes))


def test_an_empty_sequence_puts_every_probe_first():
    slots = tp.searchsorted(tp.empty(0, dtype=tp.int64),
                            tp.tensor([1, 2, 3]))

    assert _numpy(slots).tolist() == [0, 0, 0]


def test_an_empty_probe_set_answers_no_slots():
    slots = tp.searchsorted(tp.tensor([1, 2, 3]),
                            tp.empty(0, dtype=tp.int64))

    assert slots.shape == (0,)


def test_int32_slots_can_be_requested():
    slots = tp.searchsorted(tp.tensor([1, 3, 5]), tp.tensor([0, 3, 9]),
                            out_int32=True)

    assert slots.dtype == tp.int32
    assert _numpy(slots).tolist() == [0, 1, 3]


def test_the_out_form_fills_and_returns_the_given_tensor():
    sequence = np.array([1, 3, 5], dtype=np.int64)
    probes = np.array([0, 3, 9], dtype=np.int64)
    destination = tp.empty(3, dtype=tp.int64)

    returned = tp.searchsorted(tp.tensor(sequence), tp.tensor(probes),
                               out=destination)

    assert returned is destination
    np.testing.assert_array_equal(_numpy(destination),
                                  _expected_slots(sequence, probes, False))


def test_a_strided_destination_is_written_through():
    sequence = np.array([1, 3, 5, 7], dtype=np.int64)
    probes = np.array([2, 5], dtype=np.int64)
    buffer = tp.zeros([2, 2], dtype=tp.int64)
    destination = buffer[:, 1]

    tp.searchsorted(tp.tensor(sequence), tp.tensor(probes), out=destination)

    assert not destination.is_contiguous()
    np.testing.assert_array_equal(_numpy(buffer),
                                  np.array([[0, 1], [0, 2]], dtype=np.int64))
    np.testing.assert_array_equal(_numpy(destination),
                                  _expected_slots(sequence, probes, False))


def test_a_probe_dtype_that_differs_from_the_sequence_is_accepted():
    float_sequence = np.array([1.0, 2.5, 4.0])

    int_probe = tp.searchsorted(tp.tensor(float_sequence), tp.tensor([1, 3]))
    assert _numpy(int_probe).tolist() == [0, 2]

    float_probe = tp.searchsorted(tp.tensor([1, 2, 4]), tp.tensor([1.5, 3.5]))
    assert _numpy(float_probe).tolist() == [1, 2]


def test_a_nan_probe_lands_past_every_ordered_value():
    sequence = tp.tensor([1.0, 2.0, np.nan], dtype=tp.float64)

    slots = tp.searchsorted(sequence, tp.tensor([1.5, np.nan, 3.0],
                                                dtype=tp.float64))

    # NaN is ordered past every finite value, so both it and larger probes
    # land at the end of the sequence.
    assert _numpy(slots).tolist() == [1, 3, 3]


def test_the_probe_input_is_left_alone():
    probes = tp.tensor([0, 3, 9])

    tp.searchsorted(tp.tensor([1, 3, 5]), probes)

    assert _numpy(probes).tolist() == [0, 3, 9]


# ---- bucketize ------------------------------------------------------------

@pytest.mark.parametrize("right", [False, True])
def test_buckets_count_the_boundaries_below_the_value(right):
    boundaries = np.array([1, 3, 5, 7, 9], dtype=np.int64)
    values = np.array([0, 1, 3, 6, 10], dtype=np.int64)

    buckets = tp.bucketize(tp.tensor(values), tp.tensor(boundaries),
                           right=right)

    assert buckets.dtype == tp.int64
    np.testing.assert_array_equal(
        _numpy(buckets), np.searchsorted(boundaries, values, side=_sides(right)))


def test_bucketize_asks_what_searchsorted_asks_the_other_way_round():
    boundaries = np.array([1, 3, 5, 7], dtype=np.int64)
    values = np.array([0, 2, 3, 8], dtype=np.int64)

    for right in (False, True):
        buckets = tp.bucketize(tp.tensor(values), tp.tensor(boundaries),
                               right=right)
        slots = tp.searchsorted(tp.tensor(boundaries), tp.tensor(values),
                                right=right)
        np.testing.assert_array_equal(_numpy(buckets), _numpy(slots))


def test_a_multi_dimensional_value_tensor_keeps_its_shape():
    boundaries = np.array([1, 3, 5, 7, 9], dtype=np.int64)
    values = np.array([[0, 3], [6, 10]], dtype=np.int64)

    buckets = tp.bucketize(tp.tensor(values), tp.tensor(boundaries))

    assert buckets.shape == (2, 2)
    np.testing.assert_array_equal(
        _numpy(buckets), np.searchsorted(boundaries, values))


def test_a_scalar_value_answers_a_zero_dimensional_bucket():
    buckets = tp.bucketize(tp.tensor(3), tp.tensor([1, 5]))

    assert buckets.shape == ()
    assert buckets.item() == 1


def test_no_boundaries_puts_every_value_in_the_first_bucket():
    buckets = tp.bucketize(tp.tensor([1, 2]), tp.empty(0, dtype=tp.int64))

    assert _numpy(buckets).tolist() == [0, 0]


def test_duplicate_boundaries_form_empty_buckets():
    boundaries = np.array([1, 1, 1, 5], dtype=np.int64)
    values = np.array([1, 2, 5, 6], dtype=np.int64)

    for right in (False, True):
        buckets = tp.bucketize(tp.tensor(values), tp.tensor(boundaries),
                               right=right)
        np.testing.assert_array_equal(
            _numpy(buckets),
            np.searchsorted(boundaries, values, side=_sides(right)))


def test_int32_buckets_can_be_requested():
    buckets = tp.bucketize(tp.tensor([0, 3, 6]), tp.tensor([1, 3, 5]),
                           out_int32=True)

    assert buckets.dtype == tp.int32
    assert _numpy(buckets).tolist() == [0, 1, 3]


def test_the_out_form_fills_and_returns_the_given_buckets():
    boundaries = np.array([1, 3, 5], dtype=np.int64)
    values = np.array([0, 3, 6], dtype=np.int64)
    destination = tp.empty(3, dtype=tp.int32)

    returned = tp.bucketize(tp.tensor(values), tp.tensor(boundaries),
                            out_int32=True, out=destination)

    assert returned is destination
    np.testing.assert_array_equal(_numpy(destination),
                                  np.searchsorted(boundaries, values,
                                                  side="left"))


# ---- error paths ----------------------------------------------------------

def test_a_sorter_of_the_wrong_length_is_refused():
    with pytest.raises(RuntimeError, match="sorter"):
        tp.searchsorted(tp.tensor([7, 1, 9, 3]), tp.tensor([3]),
                        sorter=tp.tensor([1, 3, 0]))


def test_a_batched_sequence_with_unmatched_probe_rows_is_refused():
    with pytest.raises(RuntimeError, match="boundaries"):
        tp.searchsorted(tp.tensor([[1, 3], [5, 7]]), tp.tensor([[2, 6]]))


def test_a_zero_dimensional_sequence_is_refused():
    with pytest.raises(RuntimeError, match="boundaries"):
        tp.searchsorted(tp.tensor(3), tp.tensor([1]))


def test_a_second_sequence_axis_is_refused_by_bucketize():
    with pytest.raises(RuntimeError, match="1 dimension"):
        tp.bucketize(tp.tensor([1, 2]), tp.tensor([[1], [2]]))


def test_an_out_dtype_that_contradicts_out_int32_is_refused():
    with pytest.raises(RuntimeError, match="out_dtype"):
        tp.searchsorted(tp.tensor([1, 2]), tp.tensor([0, 1]),
                        out=tp.empty(2, dtype=tp.int32))


def test_an_unknown_side_is_refused():
    with pytest.raises(RuntimeError, match="side"):
        tp.searchsorted(tp.tensor([1, 2]), tp.tensor([1]), side="middle")


def test_side_and_right_cannot_be_opposites():
    with pytest.raises(RuntimeError, match="opposites"):
        tp.searchsorted(tp.tensor([1, 3, 5]), tp.tensor([2]),
                        side="left", right=True)


def test_a_sorter_entry_out_of_range_is_refused():
    with pytest.raises(RuntimeError, match="out of range"):
        tp.searchsorted(tp.tensor([1, 3, 5]), tp.tensor([2]),
                        sorter=tp.tensor([0, 5, 1]))


def test_a_destination_of_the_wrong_dtype_is_refused():
    with pytest.raises(RuntimeError, match="out_dtype"):
        tp.searchsorted(tp.tensor([1, 3, 5]), tp.tensor([2]),
                        out=tp.empty(1, dtype=tp.float32))


def test_a_side_that_contradicts_the_right_flag_is_refused():
    with pytest.raises(RuntimeError, match="side"):
        tp.searchsorted(tp.tensor([1, 2]), tp.tensor([1]), right=True,
                        side="left")
