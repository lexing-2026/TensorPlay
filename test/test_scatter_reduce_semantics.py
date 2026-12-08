"""Scatter-reduce: gather source values onto index targets and combine them.

Each entry of ``index`` names a position along one axis; the matching entry of
``src`` is folded into that target with one of sum, product, mean, maximum or
minimum.  Several source entries may name the same target, and the target's
own value takes part unless ``include_self`` is turned off, which is what makes
this differ from a plain scatter.
"""

import numpy as np
import pytest

import tensorplay as tp


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _reference(base, dim, index, src, reduce, include_self=True):
    base = np.asarray(base)
    index = np.asarray(index)
    src = np.asarray(src)
    axis = dim % base.ndim

    totals = np.zeros(base.shape, dtype=np.float64)
    counts = np.zeros(base.shape, dtype=np.int64)
    if include_self:
        totals[...] = base
        counts[...] = 1

    for position in np.ndindex(index.shape):
        target = list(position)
        target[axis] = int(index[position])
        target = tuple(target)
        value = float(src[position])
        if reduce == "prod":
            totals[target] = totals[target] * value if counts[target] else value
        elif reduce == "amax":
            totals[target] = value if counts[target] == 0 else max(totals[target], value)
        elif reduce == "amin":
            totals[target] = value if counts[target] == 0 else min(totals[target], value)
        else:
            totals[target] += value
        counts[target] += 1

    if reduce == "mean":
        folded = totals / np.maximum(counts, 1)
    else:
        folded = totals
    return np.where(counts > 0, folded, base)


BASE = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
INDEX = np.array([[0, 1, 0], [1, 0, 1]])
SRC = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])


def _scatter(base, dim, index, src, reduce, include_self=True):
    return tp.scatter_reduce(tp.tensor(base), dim, tp.tensor(index),
                             tp.tensor(src), reduce,
                             include_self=include_self)


# ---- the reduce modes -----------------------------------------------------

@pytest.mark.parametrize("reduce", ["sum", "prod", "mean", "amax", "amin"])
@pytest.mark.parametrize("include_self", [True, False])
def test_each_reduce_mode_folds_the_self_value_as_asked(reduce, include_self):
    got = _numpy(_scatter(BASE, 1, INDEX, SRC, reduce, include_self))

    np.testing.assert_allclose(
        got, _reference(BASE, 1, INDEX, SRC, reduce, include_self),
        rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("reduce", ["sum", "prod", "amax", "amin"])
def test_grouping_along_the_first_axis(reduce):
    base = np.array([[1, 2], [3, 4]])
    index = np.array([[0], [1]])
    src = np.array([[10], [20]])

    got = _numpy(_scatter(base, 0, index, src, reduce))

    np.testing.assert_array_equal(
        got, _reference(base, 0, index, src, reduce).astype(np.int64))


def test_a_negative_axis_names_the_same_axis():
    positive = _scatter(BASE, 1, INDEX, SRC, "sum")
    negative = _scatter(BASE, -1, INDEX, SRC, "sum")

    np.testing.assert_array_equal(_numpy(negative), _numpy(positive))


def test_a_vector_scatter_reduces_along_its_only_axis():
    base = np.array([1, 2, 3])
    index = np.array([0, 0, 2])
    src = np.array([10, 20, 30])

    got = tp.scatter_reduce(tp.tensor(base), 0, tp.tensor(index),
                            tp.tensor(src), "sum")

    assert _numpy(got).tolist() == [31, 2, 33]


# ---- repeated targets ----------------------------------------------------

def test_repeated_targets_fold_together():
    base = np.array([[0.0, 0.0, 0.0]])
    index = np.array([[0, 0, 1]])
    src = np.array([[1.0, 2.0, 3.0]])

    got = _numpy(_scatter(base, 1, index, src, "sum"))

    assert got.tolist() == [[3.0, 3.0, 0.0]]


def test_the_product_of_a_zero_contribution_stays_zero():
    base = np.array([[2.0, 3.0]])
    index = np.array([[0, 0]])
    src = np.array([[0.0, 5.0]])

    got = _numpy(_scatter(base, 1, index, src, "prod"))

    assert got.tolist() == [[0.0, 3.0]]


def test_the_mean_divides_by_every_contribution():
    base = np.array([[1.0, 2.0]])
    index = np.array([[0, 0, 0]])
    src = np.array([[4.0, 7.0, 10.0]])

    got = _numpy(_scatter(base, 1, index, src, "mean"))

    assert got.tolist() == [[5.5, 2.0]]


def test_without_the_self_value_a_mean_counts_only_the_contributions():
    base = np.array([[100.0, 2.0]])
    index = np.array([[0, 0]])
    src = np.array([[4.0, 6.0]])

    got = _numpy(_scatter(base, 1, index, src, "mean", include_self=False))

    assert got.tolist() == [[5.0, 2.0]]


def test_an_untouched_target_keeps_its_value_without_the_self_value():
    base = np.array([[1.0, 2.0]])
    index = np.array([[0]])
    src = np.array([[5.0]])

    got = _numpy(_scatter(base, 1, index, src, "mean", include_self=False))

    assert got.tolist() == [[5.0, 2.0]]


@pytest.mark.parametrize("reduce", ["amax", "amin"])
def test_extremes_keep_the_self_value_when_it_wins(reduce):
    base = np.array([[100.0, -100.0]])
    index = np.array([[0, 1]])
    src = np.array([[1.0, 1.0]])

    got = _numpy(_scatter(base, 1, index, src, reduce))

    expected = [[100.0, 1.0]] if reduce == "amax" else [[1.0, -100.0]]
    assert got.tolist() == expected


def test_extremes_propagate_a_nan_contribution():
    base = np.array([[1.0, 2.0]])
    index = np.array([[0]])
    src = np.array([[np.nan]])

    got = _numpy(_scatter(base, 1, index, src, "amax"))

    assert np.isnan(got[0, 0])
    assert got[0, 1] == 2.0


# ---- dtypes and shapes ----------------------------------------------------

def test_an_integral_input_keeps_its_dtype():
    base = np.array([[1, 2, 3]], dtype=np.int64)
    index = np.array([[0, 0, 2]])
    src = np.array([[10, 20, 30]], dtype=np.int64)

    got = _scatter(base, 1, index, src, "sum")

    assert got.dtype == tp.int64
    assert _numpy(got).tolist() == [[31, 2, 33]]


def test_an_integral_mean_truncates_to_the_input_dtype():
    base = np.array([[1, 2]], dtype=np.int64)
    index = np.array([[0]])
    src = np.array([[4]], dtype=np.int64)

    got = _scatter(base, 1, index, src, "mean")

    assert got.dtype == tp.int64
    assert _numpy(got).tolist() == [[2, 2]]


def test_an_int32_index_is_accepted():
    got = tp.scatter_reduce(tp.tensor(BASE), 1,
                            tp.tensor(INDEX, dtype=tp.int32),
                            tp.tensor(SRC), "sum")

    np.testing.assert_array_equal(_numpy(got), _numpy(
        _scatter(BASE, 1, INDEX, SRC, "sum")))


def test_a_strided_input_reads_the_same_way_as_a_packed_one():
    base = BASE.T
    index = np.array([[0, 1], [1, 0], [0, 0]])
    src = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    got = _scatter(base, 0, index, src, "sum")

    np.testing.assert_array_equal(
        _numpy(got),
        _numpy(_scatter(np.ascontiguousarray(base), 0, index, src, "sum")))


def test_the_source_only_has_to_match_the_index():
    base = np.array([[1.0, 2.0], [3.0, 4.0]])
    index = np.array([[0], [1]])
    src = np.array([[10.0], [20.0]])

    got = _numpy(_scatter(base, 0, index, src, "sum"))

    assert got.tolist() == [[11.0, 2.0], [23.0, 4.0]]


def test_an_empty_index_leaves_the_input_alone():
    base = np.array([[1.0, 2.0], [3.0, 4.0]])

    got = tp.scatter_reduce(tp.tensor(base), 1,
                            tp.empty(2, 0, dtype=tp.int64),
                            tp.empty(2, 0, dtype=tp.float64), "sum")

    np.testing.assert_array_equal(_numpy(got), base)


# ---- out-of-place and in-place forms -------------------------------------

def test_the_forward_form_does_not_touch_its_input():
    base = tp.tensor(BASE)

    tp.scatter_reduce(base, 1, tp.tensor(INDEX), tp.tensor(SRC), "sum")

    np.testing.assert_array_equal(_numpy(base), BASE)


def test_the_out_form_fills_the_destination_and_leaves_the_input_alone():
    source = tp.tensor(BASE.copy())
    destination = tp.empty(2, 3, dtype=tp.float64)

    returned = tp.scatter_reduce(source, 1, tp.tensor(INDEX), tp.tensor(SRC),
                                 "sum", out=destination)

    assert returned is destination
    np.testing.assert_array_equal(_numpy(destination), _numpy(
        _scatter(BASE.copy(), 1, INDEX, SRC, "sum")))
    np.testing.assert_array_equal(_numpy(source), BASE)


def test_the_in_place_form_writes_back_and_returns_the_same_tensor():
    expected = _numpy(_scatter(BASE.copy(), 1, INDEX, SRC, "sum"))
    base = tp.tensor(BASE.copy())

    returned = tp.scatter_reduce_(base, 1, tp.tensor(INDEX), tp.tensor(SRC),
                                  "sum")

    assert returned is base
    np.testing.assert_array_equal(_numpy(base), expected)


# ---- error paths ---------------------------------------------------------

def test_an_unknown_reduce_name_is_a_value_error():
    with pytest.raises(ValueError, match="reduce argument"):
        _scatter(BASE, 1, INDEX, SRC, "bogus")


def test_reduce_names_are_case_sensitive():
    with pytest.raises(ValueError, match="reduce argument"):
        _scatter(BASE, 1, INDEX, SRC, "SUM")


def test_an_out_of_bounds_index_is_an_index_error_naming_the_axis():
    base = tp.tensor([[1.0]])
    index = tp.tensor([[2]])
    src = tp.tensor([[5.0]])

    with pytest.raises(IndexError, match=r"dimension 0|dim 0"):
        tp.scatter_reduce(base, 0, index, src, "sum")

    with pytest.raises(IndexError):
        tp.scatter_reduce(base, 0, tp.tensor([[-1]]), src, "sum")


def test_a_floating_index_is_a_type_error():
    with pytest.raises(TypeError, match="Expected dtype int"):
        tp.scatter_reduce(tp.tensor([[1.0]]), 0, tp.tensor([[0.0]]),
                          tp.tensor([[2.0]]), "sum")


def test_a_source_whose_rank_differs_from_the_index_is_refused():
    with pytest.raises(RuntimeError, match="shape"):
        tp.scatter_reduce(tp.tensor([[1.0, 2.0]]), 0, tp.tensor([[0]]),
                          tp.tensor(7.0), "sum")
