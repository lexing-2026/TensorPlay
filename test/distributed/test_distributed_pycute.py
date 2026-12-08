"""Integer-tuple and layout algebra used by mesh layouts.

Both modules are pure functions over nested integers, so their behaviour is
checked directly with literal values.
"""

import pytest

from tensorplay.distributed._pycute import (
    Layout,
    LayoutBase,
    as_tuple,
    coalesce,
    complement,
    composition,
    cosize,
    crd2crd,
    crd2idx,
    elem_scale,
    filter,
    flatten,
    has_none,
    idx2crd,
    inner_product,
    is_int,
    is_layout,
    is_tuple,
    left_inverse,
    logical_divide,
    logical_product,
    make_layout,
    match_structure,
    product,
    right_inverse,
    shape_div,
    signum,
    size,
    slice_,
    slice_and_offset,
    suffix_product,
    tiled_divide,
    tiled_product,
    tuple_max,
    zipped_divide,
    zipped_product,
)


# --- integer tuples --------------------------------------------------------


def test_integers_are_distinguished_from_other_values():
    assert is_int(3) is True
    assert is_int(True) is False
    assert is_int(3.0) is False


def test_only_tuples_count_as_nested_values():
    assert is_tuple((1, 2)) is True
    assert is_tuple([1, 2]) is False


def test_an_integer_is_wrapped_in_a_tuple():
    assert as_tuple(3) == (3,)
    assert as_tuple((3, 4)) == (3, 4)
    assert as_tuple(()) == ()


def test_structures_match_recursively():
    assert match_structure((2, (3, 4)), (5, (6, 7))) is True
    assert match_structure((2, 3), (4, 5, 6)) is False
    assert match_structure(3, 4) is True


def test_flattening_removes_every_nesting_level():
    assert flatten((2, (3, 4))) == (2, 3, 4)
    assert flatten(3) == (3,)


def test_signum_reports_the_sign():
    assert signum(-2) == -1
    assert signum(0) == 0
    assert signum(5) == 1


def test_product_multiplies_every_leaf():
    assert product((2, (3, 4))) == 24
    assert product(5) == 5


def test_inner_product_sums_leaf_products():
    assert inner_product((1, 2, 3), (4, 5, 6)) == 32
    assert inner_product(2, 3) == 6


def test_inner_product_requires_matching_structures():
    with pytest.raises(AssertionError):
        inner_product((1, 2), (3, 4, 5))
    with pytest.raises(AssertionError):
        inner_product(2, (3, 4))


def test_tuple_max_finds_the_largest_leaf():
    assert tuple_max((1, (5, 2))) == 5
    assert tuple_max(7) == 7


def test_element_scale_multiplies_pairwise():
    assert elem_scale((1, 2), (3, 4)) == (3, 8)
    assert elem_scale(2, 3) == 6
    assert elem_scale(2, (3, 4)) == 24


def test_shape_div_rounds_up_when_dimensions_divide():
    assert shape_div((6, 8), (2, 4)) == (3, 2)
    assert shape_div(6, 2) == 3


def test_shape_div_rejects_incommensurate_dimensions():
    with pytest.raises(AssertionError):
        shape_div(3, 2)


def test_suffix_product_supplies_trailing_strides():
    assert suffix_product((2, 3)) == (3, 1)
    assert suffix_product((2, 3), init=10) == (30, 10)
    assert suffix_product(4) == 1


def test_indices_convert_to_coordinates():
    assert idx2crd(5, (2, 3)) == (1, 2)
    assert idx2crd((1, 2), (2, 3)) == (0, 2)
    assert idx2crd(5, (2, 3), (3, 1)) == (1, 2)


def test_coordinates_convert_to_indices():
    assert crd2idx((1, 1), (2, 3)) == 4
    assert crd2idx((1, 1), (2, 3), (3, 1)) == 4
    assert crd2idx(None, (2, 3)) == 0


def test_a_coordinate_can_be_reinterpreted_in_another_shape():
    assert crd2crd((1, 1), (3, 2), (2, 3)) == (1, 1)
    assert crd2crd(5, (2, 3)) == (1, 2)
    assert crd2crd((1, 2), (2, 3)) == (1, 2)


def test_slicing_keeps_coordinates_for_unselected_leaves():
    assert slice_(1, (2, 3)) == ()
    assert slice_(None, (2, 3)) == ((2, 3),)
    assert slice_((1, None), (2, 3)) == (3,)


def test_none_is_detected_recursively():
    assert has_none(None) is True
    assert has_none((1, None)) is True
    assert has_none(3) is False


# --- layouts ---------------------------------------------------------------


def test_a_layout_records_its_shape_and_stride():
    layout = Layout((2, 3), (3, 1))

    assert layout.shape == (2, 3)
    assert layout.stride == (3, 1)
    assert size(layout) == 6
    assert cosize(layout) == 6
    assert layout.size() == 6
    assert layout.cosize() == 6


def test_layout_equality_compares_shape_and_stride():
    assert Layout((2, 3), (3, 1)) == Layout((2, 3), (3, 1))
    assert Layout((2,), (1,)) != 5


def test_layout_predicates():
    assert is_layout(Layout((2,), (1,))) is True
    assert is_layout(LayoutBase()) is True
    assert is_layout(5) is False


def test_make_layout_concatenates_modes():
    combined = make_layout(Layout((2, 3), (3, 1)), Layout((2,), (6,)))

    assert combined.shape == ((2, 3), (2,))
    assert combined.stride == ((3, 1), (6,))


def test_coalescing_merges_contiguous_modes():
    assert coalesce(Layout((2, 2), (2, 1))) == Layout(4, 1)


def test_filtering_returns_a_compact_layout():
    assert filter(Layout((2, 2), (2, 1))) == Layout(4, 1)


def test_composition_applies_a_layout_to_another():
    assert composition(Layout((4,), (1,)), Layout((3,), (1,))) == Layout((3,), (1,))


def test_complement_covers_the_remaining_index_space():
    assert complement(Layout((2,), (1,)), 8) == Layout(4, 2)
    assert complement(Layout((2, 3), (3, 1))) == Layout(1, 0)


def test_inverses_swap_shape_and_stride():
    assert right_inverse(Layout((2,), (1,))) == Layout(2, 1)
    assert left_inverse(Layout((2,), (1,))) == Layout(2, 1)
    assert right_inverse(None) is None
    assert left_inverse(None) is None


def test_dividing_and_restacking_a_layout():
    layout = Layout((2, 3), (3, 1))
    divisor = Layout((2,), (1,))

    assert logical_divide(layout, divisor) == Layout(((2,), 3), ((1,), 2))
    assert zipped_divide(layout, divisor) == Layout(((2,), 3), ((1,), 2))
    assert tiled_divide(layout, divisor) == Layout(((2,), 3), ((1,), 2))


def test_products_stack_a_layout_on_another():
    layout = Layout((2, 3), (3, 1))
    other = Layout((2,), (1,))

    assert logical_product(layout, other) == Layout(((2, 3), (2,)), ((3, 1), (6,)))
    assert zipped_product(layout, other) == Layout(((2, 3), (2,)), ((3, 1), (6,)))
    assert tiled_product(layout, other) == Layout(((2, 3), 2), ((3, 1), 6))


def test_slicing_extracts_a_sublayout_and_offset():
    layout, offset = slice_and_offset((1, None), Layout((2, 3), (3, 1)))

    assert layout == Layout((3,), (1,))
    assert offset == 3
    assert slice_and_offset(1, Layout((2, 3), (3, 1))) == (Layout((), ()), 1)
