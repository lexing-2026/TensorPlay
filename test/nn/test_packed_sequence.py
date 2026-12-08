"""Packing, padding and unpacking variable-length sequences.

The :mod:`tensorplay.nn.utils.rnn` helpers convert between a list of sequences
of different lengths and the two dense representations: a padded tensor and a
:class:`PackedSequence`.  Packing sorts the batch by decreasing length, stores
the rows of every time step contiguously, and records the permutation so the
original order can be restored.

These tests cover the padding sides and values, the round trips between the
three representations, the sorting contract, the error cases, and the
differentiability of the padded result.
"""

import pytest

import tensorplay as tp
from tensorplay.nn.utils import rnn as rnn_utils


def _reference_pad(sequences, batch_first, padding_value, padding_side):
    """Independent padding reference built by slicing a filled buffer."""
    max_len = max(seq.size(0) for seq in sequences)
    trailing = list(sequences[0].shape)[1:]
    out = tp.full(
        [max_len, len(sequences), *trailing],
        padding_value,
        dtype=sequences[0].dtype,
        device=sequences[0].device,
    )
    for index, seq in enumerate(sequences):
        length = seq.size(0)
        start = max_len - length if padding_side == "left" else 0
        out.slice(0, start, start + length).select(1, index).copy_(seq)
    return out.transpose(0, 1) if batch_first else out


def _three_sequences():
    return [tp.tensor([1, 2, 3]), tp.tensor([4, 5]), tp.tensor([6])]


# ---------------------------------------------------------------------------
# pad_sequence
# ---------------------------------------------------------------------------


def test_pad_sequence_batch_first():
    a, b, c = tp.tensor([1, 2, 3]), tp.tensor([4, 5]), tp.tensor([6])

    padded = rnn_utils.pad_sequence([b, a, c], batch_first=True)

    assert padded.tolist() == [[4, 5, 0], [1, 2, 3], [6, 0, 0]]


def test_pad_sequence_time_first():
    a, b, c = tp.tensor([1, 2, 3]), tp.tensor([4, 5]), tp.tensor([6])

    padded = rnn_utils.pad_sequence([b, a, c])

    assert padded.tolist() == [[4, 1, 6], [5, 2, 0], [0, 3, 0]]


@pytest.mark.parametrize("batch_first", [True, False], ids=["batch_first", "time_first"])
def test_pad_sequence_left_padding(batch_first):
    a, b, c = tp.tensor([1, 2, 3]), tp.tensor([4, 5]), tp.tensor([6])
    expected = tp.tensor([[0, 4, 5], [1, 2, 3], [0, 0, 6]])
    if not batch_first:
        expected = expected.transpose(0, 1)

    padded = rnn_utils.pad_sequence(
        [b, a, c], batch_first=batch_first, padding_side="left"
    )

    assert bool((padded == expected).all())


def test_pad_sequence_custom_padding_value():
    a, b, c = tp.tensor([1, 2, 3]), tp.tensor([4, 5]), tp.tensor([6])

    padded = rnn_utils.pad_sequence([b, a, c], batch_first=True, padding_value=1)

    assert padded.tolist() == [[4, 5, 1], [1, 2, 3], [6, 1, 1]]


def test_pad_sequence_keeps_the_given_order():
    a, b, c = tp.tensor([1, 2, 3]), tp.tensor([4, 5]), tp.tensor([6])

    padded = rnn_utils.pad_sequence([a, b, c], batch_first=True)

    assert padded.tolist() == [[1, 2, 3], [4, 5, 0], [6, 0, 0]]


@pytest.mark.parametrize("num_dim", [0, 1, 2, 3])
@pytest.mark.parametrize("batch_first", [True, False], ids=["batch_first", "time_first"])
@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_pad_sequence_multi_dimensional(num_dim, batch_first, padding_side):
    trailing = [4] * num_dim
    sequences = [
        tp.randn(length, 5, *trailing) for length in (9, 4, 1)
    ]

    padded = rnn_utils.pad_sequence(
        sequences, batch_first=batch_first, padding_side=padding_side
    )
    expected = _reference_pad(sequences, batch_first, 0.0, padding_side)

    assert bool((padded == expected).all())


def test_pad_sequence_accepts_a_tuple_of_sequences():
    sequences = (tp.tensor([[7, 6]]), tp.tensor([[-7, -1]]))

    from_tuple = rnn_utils.pad_sequence(sequences)
    from_tensor = rnn_utils.pad_sequence(tp.tensor([[[7, 6]], [[-7, -1]]]))

    assert bool((from_tuple == from_tensor).all())
    assert tuple(from_tuple.shape) == (1, 2, 2)


def test_pad_sequence_rejects_a_non_iterable():
    with pytest.raises(RuntimeError, match="Expected iterable for input sequences"):
        rnn_utils.pad_sequence(5)


def test_pad_sequence_rejects_an_empty_list():
    with pytest.raises(RuntimeError, match="received an empty list of sequences"):
        rnn_utils.pad_sequence([])


def test_pad_sequence_rejects_an_unknown_padding_side():
    with pytest.raises(RuntimeError, match="Expected padding_side to be one of left or right"):
        rnn_utils.pad_sequence([tp.ones(2)], padding_side="middle")


def test_pad_sequence_is_differentiable():
    first = tp.randn(3, 2, requires_grad=True)
    second = tp.randn(2, 2, requires_grad=True)

    padded = rnn_utils.pad_sequence([first, second], batch_first=True)
    padded.sum().backward()

    assert padded.requires_grad
    assert bool((first.grad == 1).all())
    assert bool((second.grad == 1).all())


def test_pad_sequence_preserves_the_dtype():
    sequences = [tp.ones(3, dtype=tp.float64), tp.ones(2, dtype=tp.float64)]

    assert rnn_utils.pad_sequence(sequences).dtype == tp.float64


# ---------------------------------------------------------------------------
# unpad_sequence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_first", [True, False], ids=["batch_first", "time_first"])
@pytest.mark.parametrize("num_dim", [0, 1, 2])
def test_unpad_sequence_round_trip(batch_first, num_dim):
    trailing = [4] * num_dim
    sequences = [tp.randn(length, *trailing) for length in (3, 2, 1)]
    padded = rnn_utils.pad_sequence(sequences, batch_first=batch_first)
    lengths = tp.as_tensor([3, 2, 1])

    restored = rnn_utils.unpad_sequence(padded, lengths, batch_first=batch_first)

    assert len(restored) == len(sequences)
    for original, result in zip(sequences, restored):
        assert bool((original == result).all())


def test_unpad_sequence_accepts_a_list_of_lengths():
    sequences = [tp.randn(3), tp.randn(2)]

    padded = rnn_utils.pad_sequence(sequences)

    restored = rnn_utils.unpad_sequence(padded, [3, 2])

    assert bool((restored[0] == sequences[0]).all())
    assert bool((restored[1] == sequences[1]).all())


# ---------------------------------------------------------------------------
# pack_padded_sequence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_first", [True, False], ids=["batch_first", "time_first"])
def test_pack_padded_sequence_round_trip(batch_first):
    sequences = [tp.randn(3, 2), tp.randn(2, 2), tp.randn(1, 2)]
    padded = rnn_utils.pad_sequence(sequences, batch_first=batch_first)
    lengths = [3, 2, 1]

    packed = rnn_utils.pack_padded_sequence(
        padded,
        lengths,
        batch_first=batch_first,
    )
    restored, restored_lengths = rnn_utils.pad_packed_sequence(
        packed, batch_first=batch_first
    )

    assert bool((restored == padded).all())
    assert restored_lengths.tolist() == lengths


def test_pack_padded_sequence_rejects_unsorted_lengths():
    with pytest.raises(RuntimeError, match="must be sorted in decreasing order"):
        rnn_utils.pack_padded_sequence(tp.randn(3, 3), [1, 3, 2])


def test_pack_padded_sequence_rejects_empty_input():
    with pytest.raises(RuntimeError, match="Cannot pack empty tensors"):
        rnn_utils.pack_padded_sequence(tp.randn(0, 0), [])


def test_pack_padded_sequence_requires_one_length_per_batch_element():
    with pytest.raises(RuntimeError, match="Expected `len\\(lengths\\)` to be equal to batch_size"):
        rnn_utils.pack_padded_sequence(tp.randn(3, 2, 4), [3])


def test_pack_padded_sequence_rejects_non_positive_lengths():
    with pytest.raises(RuntimeError, match="has to be greater than 0"):
        rnn_utils.pack_padded_sequence(tp.randn(3, 3, 4), [3, 1, 0])


def test_pack_padded_sequence_requires_a_one_dimensional_length_tensor():
    with pytest.raises(RuntimeError, match="should be a 1D CPU int64 tensor"):
        rnn_utils.pack_padded_sequence(
            tp.randn(3, 2, 4), tp.tensor([[1], [2]], dtype=tp.int64)
        )


def test_pack_padded_sequence_truncates_rows_beyond_the_length():
    padded = tp.arange(24, dtype=tp.float32).reshape(4, 3, 2)

    packed = rnn_utils.pack_padded_sequence(
        padded, [2, 1, 1], enforce_sorted=False
    )

    assert packed.batch_sizes.tolist() == [3, 1]
    assert tuple(packed.data.shape) == (4, 2)


def test_pack_padded_sequence_builds_the_expected_layout():
    a, b, c = tp.tensor([1, 2, 3]), tp.tensor([4, 5]), tp.tensor([6])
    padded = rnn_utils.pad_sequence([a, b, c])

    packed = rnn_utils.pack_padded_sequence(padded, [3, 2, 1])

    # One row per (time step, active sequence), shortest sequences dropped first.
    assert packed.data.tolist() == [1, 4, 6, 2, 5, 3]
    assert packed.batch_sizes.tolist() == [3, 2, 1]
    assert packed.sorted_indices is None
    assert packed.unsorted_indices is None


def test_pack_padded_sequence_is_differentiable():
    padded = tp.randn(4, 3, 2, requires_grad=True)
    lengths = [4, 2, 1]

    packed = rnn_utils.pack_padded_sequence(padded, lengths)
    restored, _ = rnn_utils.pad_packed_sequence(packed)
    restored.sum().backward()

    assert restored.requires_grad
    for index, length in enumerate(lengths):
        assert float(padded.grad[:length, index].sum()) == float(length * 2)
        assert float(padded.grad[length:, index].abs().sum()) == 0.0


def test_pack_padded_sequence_records_the_permutation_of_unsorted_input():
    sequences = [tp.randn(1, 2), tp.randn(3, 2), tp.randn(2, 2)]
    padded = rnn_utils.pad_sequence(sequences)

    packed = rnn_utils.pack_padded_sequence(
        padded, [1, 3, 2], enforce_sorted=False
    )

    assert packed.sorted_indices.tolist() == [1, 2, 0]
    assert packed.unsorted_indices.tolist() == [2, 0, 1]
    assert packed.batch_sizes.tolist() == [3, 2, 1]


# ---------------------------------------------------------------------------
# pad_packed_sequence
# ---------------------------------------------------------------------------


def test_pad_packed_sequence_restores_the_unsorted_order():
    sequences = [tp.randn(1, 2), tp.randn(3, 2), tp.randn(2, 2)]
    padded = rnn_utils.pad_sequence(sequences)
    packed = rnn_utils.pack_padded_sequence(
        padded, [1, 3, 2], enforce_sorted=False
    )

    restored, lengths = rnn_utils.pad_packed_sequence(packed)

    assert bool((restored == padded).all())
    assert lengths.tolist() == [1, 3, 2]


@pytest.mark.parametrize("batch_first", [True, False], ids=["batch_first", "time_first"])
@pytest.mark.parametrize("delta", [0, 1, 8])
def test_pad_packed_sequence_total_length(batch_first, delta):
    sequences = [tp.randn(3, 2), tp.randn(2, 2), tp.randn(1, 2)]
    padded = rnn_utils.pad_sequence(sequences, batch_first=batch_first)
    packed = rnn_utils.pack_padded_sequence(
        padded, [3, 2, 1], batch_first=batch_first
    )
    total_length = 3 + delta

    restored, lengths = rnn_utils.pad_packed_sequence(
        packed, batch_first=batch_first, total_length=total_length
    )

    assert lengths.tolist() == [3, 2, 1]
    assert restored.size(1 if batch_first else 0) == total_length
    if delta == 0:
        assert bool((restored == padded).all())
    else:
        core = restored[:, :3] if batch_first else restored[:3]
        assert bool((core == padded).all())
        tail = restored[:, 3:] if batch_first else restored[3:]
        assert float(tail.abs().sum()) == 0.0


def test_pad_packed_sequence_rejects_a_total_length_below_the_maximum():
    packed = rnn_utils.pack_padded_sequence(tp.randn(3, 2), [3, 2])

    with pytest.raises(ValueError, match="Expected total_length to be at least"):
        rnn_utils.pad_packed_sequence(packed, total_length=2)


def test_pad_packed_sequence_rejects_empty_batch_sizes():
    empty = rnn_utils.PackedSequence(
        tp.randn(0, 5), tp.tensor([], dtype=tp.int64), None, None
    )

    with pytest.raises(RuntimeError, match="batch_sizes can not be empty"):
        rnn_utils.pad_packed_sequence(empty, batch_first=True)


def test_pad_packed_sequence_uses_the_requested_padding_value():
    padded = rnn_utils.pad_sequence(
        [tp.ones(3), tp.ones(2), tp.ones(1)]
    )
    packed = rnn_utils.pack_padded_sequence(padded, [3, 2, 1])

    restored, _ = rnn_utils.pad_packed_sequence(packed, padding_value=7.0)

    assert bool((restored[1:, 2] == 7.0).all())
    assert bool((restored[2:, 1] == 7.0).all())
    assert float(restored[0].sum()) == 3.0


# ---------------------------------------------------------------------------
# pack_sequence / unpack_sequence
# ---------------------------------------------------------------------------


def test_pack_sequence_layout():
    a, b, c = tp.tensor([1, 2, 3]), tp.tensor([4, 5]), tp.tensor([6])

    packed = rnn_utils.pack_sequence([a, b, c], enforce_sorted=False)

    assert packed.batch_sizes.tolist() == [3, 2, 1]
    assert packed.data.tolist() == [1, 4, 6, 2, 5, 3]
    assert packed.sorted_indices.tolist() == [0, 1, 2]
    assert packed.unsorted_indices.tolist() == [0, 1, 2]


def test_pack_sequence_reports_the_permutation():
    a, b, c = tp.tensor([1, 2, 3]), tp.tensor([4, 5]), tp.tensor([6])

    packed = rnn_utils.pack_sequence([b, c, a], enforce_sorted=False)

    assert packed.batch_sizes.tolist() == [3, 2, 1]
    assert packed.data.tolist() == [1, 4, 6, 2, 5, 3]
    assert packed.sorted_indices.tolist() == [2, 0, 1]
    assert packed.unsorted_indices.tolist() == [1, 2, 0]


def test_pack_sequence_enforce_sorted_checks_the_order():
    a, b, c = tp.tensor([1, 2, 3]), tp.tensor([4, 5]), tp.tensor([6])

    with pytest.raises(RuntimeError, match="must be sorted in decreasing order"):
        rnn_utils.pack_sequence([b, c, a], enforce_sorted=True)
    with pytest.raises(RuntimeError, match="You can pass `enforce_sorted=False`"):
        rnn_utils.pack_sequence([b, c, a], enforce_sorted=True)


def test_pack_sequence_enforce_sorted_drops_the_permutations():
    a, b, c = tp.tensor([1, 2, 3]), tp.tensor([4, 5]), tp.tensor([6])

    packed = rnn_utils.pack_sequence([a, b, c], enforce_sorted=True)

    assert packed.sorted_indices is None
    assert packed.unsorted_indices is None


@pytest.mark.parametrize("num_dim", [0, 1, 2, 3])
def test_pack_sequence_multi_dimensional(num_dim):
    trailing = [4] * num_dim
    sequences = [tp.randn(length, 5, *trailing) for length in (9, 4, 1)]
    padded = rnn_utils.pad_sequence(sequences)

    packed = rnn_utils.pack_sequence(sequences, enforce_sorted=True)
    restored, lengths = rnn_utils.pad_packed_sequence(packed)

    assert bool((restored == padded).all())
    assert lengths.tolist() == [9, 4, 1]


@pytest.mark.parametrize("num_dim", [0, 1, 2, 3])
def test_unpack_sequence_round_trip(num_dim):
    trailing = [4] * num_dim
    sequences = [tp.randn(length, *trailing) for length in (3, 2, 1)]

    packed = rnn_utils.pack_sequence(sequences, enforce_sorted=False)
    restored = rnn_utils.unpack_sequence(packed)

    assert len(restored) == len(sequences)
    for original, result in zip(sequences, restored):
        assert bool((original == result).all())


def test_unpack_sequence_rejects_an_empty_packed_sequence():
    empty = rnn_utils.PackedSequence(tp.tensor([]), tp.tensor([], dtype=tp.int64))

    with pytest.raises(RuntimeError, match="batch_sizes can not be empty"):
        rnn_utils.unpack_sequence(empty)


# ---------------------------------------------------------------------------
# PackedSequence container
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cast,dtype",
    [
        ("double", tp.float64),
        ("float", tp.float32),
        ("half", tp.float16),
        ("bfloat16", tp.bfloat16),
        ("long", tp.int64),
        ("int", tp.int32),
        ("short", tp.int16),
        ("char", tp.int8),
        ("byte", tp.uint8),
    ],
)
def test_packed_sequence_dtype_casts(cast, dtype):
    padded = rnn_utils.pad_sequence([tp.randn(3, 2), tp.randn(2, 2), tp.randn(1, 2)])
    packed = rnn_utils.pack_padded_sequence(padded, [3, 2, 1])

    casted = getattr(packed, cast)()

    assert casted.data.dtype == dtype
    assert casted.batch_sizes.tolist() == packed.batch_sizes.tolist()
    assert tuple(casted.data.shape) == tuple(packed.data.shape)


def test_packed_sequence_to_returns_self_when_nothing_changes():
    padded = rnn_utils.pad_sequence([tp.ones(3, 2), tp.ones(2, 2), tp.ones(1, 2)])
    packed = rnn_utils.pack_padded_sequence(padded, [3, 2, 1])

    assert packed.to("cpu") is packed
    assert packed.to(dtype=tp.float32) is packed
    assert packed.cpu() is packed


def test_packed_sequence_to_converts_the_dtype_and_the_permutations():
    padded = rnn_utils.pad_sequence([tp.ones(3, 2), tp.ones(2, 2), tp.ones(1, 2)])
    packed = rnn_utils.pack_padded_sequence(padded, [3, 2, 1], enforce_sorted=False)

    converted = packed.to(dtype=tp.float64)

    assert converted is not packed
    assert converted.data.dtype == tp.float64
    assert converted.sorted_indices.tolist() == packed.sorted_indices.tolist()
    assert converted.unsorted_indices.tolist() == packed.unsorted_indices.tolist()


def test_invert_permutation():
    permutation = tp.tensor([2, 0, 1])

    assert rnn_utils.invert_permutation(permutation).tolist() == [1, 2, 0]
    assert rnn_utils.invert_permutation(None) is None
