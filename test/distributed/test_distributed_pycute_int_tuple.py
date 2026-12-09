"""Integer-tuple arithmetic: shapes, strides and coordinate conversion."""

import numpy as np
import pytest

from tensorplay.distributed._pycute import int_tuple as it


# --- classification --------------------------------------------------------

def test_python_integers_are_integers():
    assert it.is_int(3) is True
    assert it.is_int(-3) is True


def test_booleans_floats_and_numpy_integers_are_not():
    assert it.is_int(True) is False
    assert it.is_int(1.0) is False
    assert it.is_int(np.int64(3)) is False


def test_tuples_are_tuples():
    assert it.is_tuple(()) is True
    assert it.is_tuple((1, 2)) is True
    assert it.is_tuple([1, 2]) is False
    assert it.is_tuple(1) is False


def test_a_scalar_becomes_a_singleton_tuple():
    assert it.as_tuple(3) == (3,)
    assert it.as_tuple(()) == ()


def test_structures_match_elementwise():
    assert it.match_structure((2, (3, 4)), (5, (6, 7))) is True
    assert it.match_structure(3, 4) is True
    assert it.match_structure((2, 3), (2, (3,))) is False
    assert it.match_structure(3, (3,)) is False


# --- flattening and products ----------------------------------------------

def test_flattening_removes_all_nesting():
    assert it.flatten((2, (3, (4, 5)))) == (2, 3, 4, 5)
    assert it.flatten(7) == (7,)


def test_the_product_of_an_empty_tuple_is_one():
    assert it.product(()) == 1
    assert it.product((2, (3, 4))) == 24
    assert it.product(5) == 5


def test_inner_products_multiply_matching_structures():
    assert it.inner_product(2, 3) == 6
    assert it.inner_product((2, 3), (4, 5)) == 23
    assert it.inner_product((2, (3, 4)), (5, (6, 7))) == 56


def test_mismatched_inner_products_are_rejected():
    with pytest.raises(AssertionError):
        it.inner_product((2, 3), (4,))
    with pytest.raises(AssertionError):
        it.inner_product((2, 3), 4)


def test_structures_can_be_scaled():
    assert it.elem_scale(2, (3, 4)) == 24
    assert it.elem_scale((2, 3), (4, 5)) == (8, 15)
    assert it.elem_scale(2, 3) == 6


def test_mismatched_scales_are_rejected():
    with pytest.raises(AssertionError):
        it.elem_scale((2, 3), (4,))


def test_the_largest_element_is_found():
    assert it.tuple_max((1, (5, 2))) == 5
    assert it.tuple_max(4) == 4


def test_an_empty_structure_has_no_maximum():
    with pytest.raises(ValueError):
        it.tuple_max(())


def test_the_sign_of_a_value():
    assert it.signum(-4) == -1
    assert it.signum(0) == 0
    assert it.signum(9) == 1


# --- suffix products -------------------------------------------------------

def test_suffix_products_are_strides():
    assert it.suffix_product(3) == 1
    assert it.suffix_product((2, 3)) == (3, 1)
    assert it.suffix_product((2, 3, 4)) == (12, 4, 1)


def test_suffix_products_accept_a_seed():
    assert it.suffix_product((2, 3), 2) == (6, 2)


def test_mismatched_suffix_initials_are_rejected():
    with pytest.raises(AssertionError):
        it.suffix_product(3, (1,))
    with pytest.raises(AssertionError):
        it.suffix_product((2, 3), (1,))


# --- shape division --------------------------------------------------------

def test_shapes_are_divided_elementwise():
    assert it.shape_div((6, 4), (2, 2)) == (3, 2)
    assert it.shape_div(12, 6) == 2


def test_division_carries_the_remaining_divisor():
    assert it.shape_div((2, 3), 2) == (1, 3)
    assert it.shape_div(12, (2, 3)) == 2


def test_indivisible_shapes_are_rejected():
    with pytest.raises(AssertionError):
        it.shape_div(5, 2)
    with pytest.raises(AssertionError):
        it.shape_div((2, 3), (4,))


# --- coordinates -----------------------------------------------------------

def test_an_index_is_converted_to_coordinates():
    assert it.idx2crd(5, (2, 3)) == (1, 2)
    assert it.idx2crd((5, 0), ((2, 3), 4)) == ((0, 1), 0)


def test_explicit_strides_are_honoured():
    assert it.idx2crd(5, (2, 3), (3, 1)) == (1, 2)


def test_coordinates_are_converted_to_an_index():
    assert it.crd2idx((1, 2), (2, 3)) == 5
    assert it.crd2idx(None, (2, 3)) == 0
    assert it.crd2idx((1, 2), (2, 3), (3, 1)) == 5


def test_a_stride_of_the_wrong_length_is_ignored_for_tuples():
    # Only the zipped prefix of the stride is used.
    assert it.crd2idx((1, 2), (2, 3), (3,)) == 3


def test_mismatched_index_shapes_are_rejected():
    with pytest.raises(AssertionError):
        it.idx2crd((1, 2), 6)
    with pytest.raises(AssertionError):
        it.idx2crd((1, 2), (2,))


def test_a_coordinate_is_mapped_into_a_new_shape():
    assert it.crd2crd((1, 2), (2, 3)) == (1, 2)


def test_a_flat_index_is_decomposed_into_a_new_shape():
    assert it.crd2crd(5, (2, 3)) == (1, 2)


def test_a_flat_coordinate_is_recombined_for_a_new_flat_shape():
    assert it.crd2crd((1, 2), 7, (2, 3)) == 5
    assert it.crd2crd(4, 9) == 4


def test_an_out_of_range_flat_coordinate_is_rejected():
    with pytest.raises(AssertionError):
        it.crd2crd(3, 3)


def test_a_missing_coordinate_cannot_be_decomposed():
    with pytest.raises(AssertionError):
        it.crd2crd((1, 2), 7)


# --- slicing ---------------------------------------------------------------

def test_unspecified_coordinates_are_kept():
    assert it.slice_((None, None), (2, 3)) == (2, 3)
    assert it.slice_(None, 3) == (3,)


def test_specified_coordinates_are_dropped():
    assert it.slice_((0, None), (2, 3)) == (3,)
    assert it.slice_((None, 0), (2, 3)) == (2,)
    assert it.slice_((0, 0), (2, 3)) == ()
    assert it.slice_(0, 3) == ()


def test_mismatched_slices_are_rejected():
    with pytest.raises(AssertionError):
        it.slice_((None,), (2, 3))
    with pytest.raises(AssertionError):
        it.slice_((None,), 3)


def test_none_detection_is_recursive():
    assert it.has_none((1, (2, None))) is True
    assert it.has_none((1, (2, 3))) is False
    assert it.has_none(None) is True
