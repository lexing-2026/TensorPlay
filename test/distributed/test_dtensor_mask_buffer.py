"""Reference-counted masks for partial and uneven shard operations."""

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._ops import _mask_buffer


def mask_2d():
    return tp.tensor([[True, False], [False, True]])


def test_a_new_buffer_is_empty():
    buffer = _mask_buffer.MaskBuffer()

    assert buffer.data is None
    assert buffer.refcount == 0


def test_materialising_stores_the_mask_once():
    buffer = _mask_buffer.MaskBuffer()

    buffer.materialize_mask(mask_2d())

    assert buffer.refcount == 1
    assert buffer.data.tolist() == [[True, False], [False, True]]


def test_the_same_mask_is_shared_by_reference_counting():
    buffer = _mask_buffer.MaskBuffer()
    buffer.materialize_mask(mask_2d())

    buffer.materialize_mask(mask_2d())

    assert buffer.refcount == 2


def test_a_conflicting_mask_is_rejected():
    buffer = _mask_buffer.MaskBuffer()
    buffer.materialize_mask(mask_2d())

    with pytest.raises(RuntimeError, match="conflicting data"):
        buffer.materialize_mask(tp.zeros(2, 2, dtype=tp.bool))


def test_a_missing_mask_cannot_be_reused():
    buffer = _mask_buffer.MaskBuffer(refcount=1)

    with pytest.raises(AssertionError, match="data is missing"):
        buffer.materialize_mask(mask_2d())


def test_releasing_drops_the_mask_at_zero():
    buffer = _mask_buffer.MaskBuffer()
    buffer.materialize_mask(mask_2d())
    buffer.materialize_mask(mask_2d())

    buffer.release_mask()
    assert buffer.refcount == 1
    assert buffer.data is not None

    buffer.release_mask()
    assert buffer.refcount == 0
    assert buffer.data is None


def test_releasing_an_unmaterialised_buffer_is_rejected():
    with pytest.raises(RuntimeError, match="has not been materialized"):
        _mask_buffer.MaskBuffer().release_mask()


def test_a_full_rank_mask_zeroes_selected_entries():
    buffer = _mask_buffer.MaskBuffer(data=mask_2d(), refcount=1)
    value = tp.ones(2, 2)

    buffer.apply_mask(value)

    assert value.tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_a_row_mask_zeroes_selected_rows():
    buffer = _mask_buffer.MaskBuffer(data=tp.tensor([True, False]), refcount=1)
    value = tp.ones(2, 3)

    buffer.apply_mask(value)

    assert value.tolist() == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]


def test_applying_an_unmaterialised_mask_is_rejected():
    with pytest.raises(RuntimeError, match="has not been materialized"):
        _mask_buffer.MaskBuffer().apply_mask(tp.ones(2, 2))
