"""NaN-aware reductions: fold what is there and report what is missing.

The five entry points here share one rule: a NaN is not an operand.  The sum
and the mean skip it, the median and the quantile read only the entries that
remain, and nan_to_num rewrites it.  A slice left with nothing answers the
identity of its reduction (zero for the sum, NaN for the others), which is the
case that separates these helpers from their plain counterparts.
"""

import numpy as np
import pytest

import tensorplay as tp


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _float(array):
    return np.asarray(array, dtype=np.float64)


def _rows(array, dim):
    """The reduced axis last, one row per answer slot, plus how to put it back."""
    if dim is None:
        return _float(array).reshape(1, -1), None
    axis = dim % np.ndim(array)
    moved = _float(array)
    moved = np.moveaxis(moved, axis, -1)
    return moved.reshape(-1, moved.shape[-1]), (moved.shape, axis)


def _restore(values, where, keepdim):
    """Undo the moves of :func:`_rows` for a per-row answer vector."""
    if where is None:
        return np.asarray(values[0])
    shape, axis = where
    answer = np.asarray(values).reshape(shape[:-1])
    answer = np.expand_dims(answer, axis)
    if not keepdim:
        answer = np.squeeze(answer, axis)
    return answer


def _valid(row):
    return [value for value in row.tolist() if not np.isnan(value)]


def _reference_sum(array, dim, keepdim):
    rows, where = _rows(array, dim)
    totals = [sum(_valid(row)) for row in rows]
    return _restore(totals, where, keepdim)


def _reference_mean(array, dim, keepdim):
    rows, where = _rows(array, dim)
    means = []
    for row in rows:
        valid = _valid(row)
        means.append(sum(valid) / len(valid) if valid else np.nan)
    return _restore(means, where, keepdim)


def _reference_median(array, dim, keepdim):
    rows, where = _rows(array, dim)
    values, indices = [], []
    for row in rows:
        valid = sorted((value, index) for index, value in enumerate(row.tolist())
                       if not np.isnan(value))
        if not valid:
            values.append(np.nan)
            indices.append(0)
            continue
        value, index = valid[(len(valid) - 1) // 2]
        values.append(value)
        indices.append(index)
    return (_restore(values, where, keepdim),
            np.asarray(_restore(indices, where, keepdim), dtype=np.int64))


def _reference_quantile(array, dim, keepdim, quantiles, method):
    quantiles = np.asarray(quantiles, dtype=np.float64).reshape(-1)
    rows, where = _rows(array, dim)
    answers = np.array([
        [np.quantile(_valid(row), q, method=method) if _valid(row) else np.nan
         for row in rows]
        for q in quantiles
    ])
    if where is None:
        return answers.reshape(-1)
    shape, axis = where
    # the probability axis leads, then a single kept slot where the reduced
    # axis used to be
    answers = answers.reshape((len(quantiles),) + shape[:-1])
    answers = np.expand_dims(answers, axis + 1)
    if not keepdim:
        answers = np.squeeze(answers, axis + 1)
    return answers


NAN = float("nan")


# ---- nansum ---------------------------------------------------------------

def test_the_sum_ignores_missing_entries():
    source = tp.tensor(np.array([[1.0, NAN, 3.0], [NAN, NAN, NAN],
                                 [0.0, -0.0, 2.0]], dtype=np.float64))

    total = tp.nansum(source)

    assert total.item() == pytest.approx(6.0)


def test_a_slice_of_missing_entries_sums_to_zero():
    source = tp.tensor(np.array([NAN, NAN], dtype=np.float64))

    assert tp.nansum(source).item() == 0.0


@pytest.mark.parametrize("dim, keepdim", [(0, False), (1, False), (1, True),
                                          (-1, False)])
def test_the_sum_reduces_one_axis(dim, keepdim):
    array = np.array([[1.0, NAN, 3.0], [4.0, 5.0, NAN]], dtype=np.float64)

    total = tp.nansum(tp.tensor(array), dim, keepdim)

    expected = _reference_sum(array, dim, keepdim)
    assert tuple(total.shape) == expected.shape
    np.testing.assert_allclose(_numpy(total), expected, rtol=1e-12)


def test_the_sum_can_reduce_several_axes_at_once():
    array = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    array[0, 0, 0] = np.nan

    total = tp.nansum(tp.tensor(array), (0, 2))

    assert tuple(total.shape) == (3,)
    np.testing.assert_allclose(_numpy(total), np.nansum(array, axis=(0, 2)))


@pytest.mark.parametrize("dtype", [tp.uint8, tp.int8, tp.int32, tp.int64,
                                   tp.bool])
def test_an_integral_sum_answers_in_whole_numbers(dtype):
    source = tp.tensor([3, 1, 2] if dtype is not tp.bool else [True, True, False],
                       dtype=dtype)

    total = tp.nansum(source)

    assert total.dtype == tp.int64
    assert total.item() == (6 if dtype is not tp.bool else 2)


@pytest.mark.parametrize("dtype", [tp.float16, tp.float32, tp.float64])
def test_a_floating_sum_keeps_its_width(dtype):
    np_dtype = {tp.float16: np.float16, tp.float32: np.float32,
                tp.float64: np.float64}[dtype]
    source = tp.tensor(np.array([1.5, NAN, 2.5], dtype=np_dtype))

    total = tp.nansum(source)

    assert total.dtype == dtype
    assert float(_numpy(total)) == pytest.approx(4.0)


def test_an_empty_sum_is_zero():
    total = tp.nansum(tp.empty(0))

    assert total.item() == 0.0
    assert total.dtype == tp.float32


def test_infinities_take_part_in_the_sum():
    assert tp.nansum(tp.tensor([np.inf, NAN, 1.0])).item() == np.inf
    assert np.isnan(tp.nansum(tp.tensor([np.inf, -np.inf, NAN])).item())


def test_the_sum_out_form_fills_and_returns_the_destination():
    source = tp.tensor(np.array([[1.0, NAN], [2.0, 3.0]], dtype=np.float64))
    destination = tp.empty(2, dtype=tp.float64)

    returned = tp.nansum(source, 1, out=destination)

    assert returned is destination
    assert _numpy(destination).tolist() == [1.0, 5.0]


def test_a_strided_sum_reads_through_the_layout():
    array = np.array([[1.0, NAN], [2.0, 4.0]], dtype=np.float64)

    strided = tp.tensor(array).t()
    total = tp.nansum(strided, 0)

    assert not strided.is_contiguous()
    np.testing.assert_allclose(_numpy(total),
                               _reference_sum(array.T, 0, False))


# ---- nanmean --------------------------------------------------------------

def test_the_mean_divides_by_the_entries_that_remain():
    source = tp.tensor(np.array([1.0, NAN, 3.0, 5.0], dtype=np.float64))

    assert tp.nanmean(source).item() == pytest.approx(3.0)


def test_a_slice_of_missing_entries_means_nan():
    source = tp.tensor(np.array([[1.0, NAN], [NAN, NAN]], dtype=np.float64))

    result = tp.nanmean(source, 1)

    assert _numpy(result)[0] == 1.0
    assert np.isnan(_numpy(result)[1])


@pytest.mark.parametrize("dim, keepdim", [(0, False), (1, False), (1, True),
                                          (-2, False)])
def test_the_mean_reduces_one_axis(dim, keepdim):
    array = np.array([[1.0, NAN, 3.0], [4.0, 5.0, NAN]], dtype=np.float64)

    result = tp.nanmean(tp.tensor(array), dim, keepdim)

    expected = _reference_mean(array, dim, keepdim)
    assert tuple(result.shape) == expected.shape
    np.testing.assert_allclose(_numpy(result), expected, rtol=1e-12)


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16, tp.float32,
                                   tp.float64])
def test_the_mean_answers_in_the_operand_width(dtype):
    source = tp.tensor([1.0, 2.0], dtype=tp.float32).to(dtype)

    result = tp.nanmean(source)

    assert result.dtype == dtype
    assert float(_numpy(result)) == pytest.approx(1.5, abs=1e-3)


def test_an_explicit_accumulation_width_is_honoured():
    source = tp.tensor(np.array([1.0, NAN, 3.0], dtype=np.float32))

    result = tp.nanmean(source, dtype=tp.float64)

    assert result.dtype == tp.float64
    assert result.item() == pytest.approx(2.0)


def test_an_empty_mean_is_nan():
    result = tp.nanmean(tp.empty(0))

    assert np.isnan(result.item())


def test_infinities_can_cancel_in_the_mean():
    assert tp.nanmean(tp.tensor([np.inf, NAN, 1.0])).item() == np.inf
    assert np.isnan(tp.nanmean(tp.tensor([np.inf, -np.inf, NAN])).item())


def test_a_boolean_or_integral_mean_is_refused():
    with pytest.raises(TypeError, match="floating point"):
        tp.nanmean(tp.tensor([1, 2, 3]))
    with pytest.raises(TypeError, match="floating point"):
        tp.nanmean(tp.tensor([True, False]))


def test_a_complex_mean_is_refused():
    with pytest.raises(RuntimeError, match="complex"):
        tp.nanmean(tp.tensor(np.array([1 + 1j, 2 + 2j])))


# ---- nanmedian ------------------------------------------------------------

def test_the_median_of_an_even_count_takes_the_lower_middle():
    source = tp.tensor(np.array([1.0, 3.0, 5.0, 4.0], dtype=np.float64))

    assert tp.nanmedian(source).item() == pytest.approx(3.0)


def test_the_median_reads_only_the_entries_that_remain():
    source = tp.tensor(np.array([NAN, 5.0, 1.0, NAN, 3.0], dtype=np.float64))

    assert tp.nanmedian(source).item() == pytest.approx(3.0)


def test_a_flat_median_of_only_missing_entries_is_nan():
    assert np.isnan(tp.nanmedian(tp.tensor([NAN, NAN])).item())


@pytest.mark.parametrize("dtype", [tp.uint8, tp.int8, tp.int16, tp.int32,
                                   tp.int64])
def test_a_flat_integral_median_reads_every_element(dtype):
    source = tp.tensor([3, 1, 2], dtype=dtype)

    result = tp.nanmedian(source)

    assert result.dtype == tp.int64
    assert result.item() == 2


def test_a_flat_boolean_median_is_the_whole_number_median():
    result = tp.nanmedian(tp.tensor([True, False, True]))

    assert result.dtype == tp.int64
    assert result.item() == 1


def test_a_flat_median_of_an_empty_operand_is_the_whole_number_floor():
    result = tp.nanmedian(tp.empty(0, dtype=tp.int32))

    assert result.dtype == tp.int64
    assert result.item() == np.iinfo(np.int64).min


@pytest.mark.parametrize("dim, keepdim", [(0, False), (1, False), (1, True),
                                          (-1, False)])
def test_the_median_answers_the_value_and_where_it_sat(dim, keepdim):
    array = np.array([[1.0, NAN, 3.0], [NAN, 5.0, 4.0]], dtype=np.float64)

    values, indices = tp.nanmedian(tp.tensor(array), dim, keepdim)

    expected_values, expected_indices = _reference_median(array, dim, keepdim)
    np.testing.assert_allclose(_numpy(values), expected_values)
    np.testing.assert_array_equal(_numpy(indices), expected_indices)
    assert indices.dtype == tp.int64
    # the reported position holds the reported value
    axis = dim % array.ndim
    length = array.shape[axis]
    moved_input = np.moveaxis(array, axis, -1).reshape(-1, length)
    for input_row, index, value in zip(moved_input,
                                       _numpy(indices).reshape(-1),
                                       _numpy(values).reshape(-1)):
        if np.isnan(value):
            continue
        assert input_row[index] == value


def test_a_slice_of_missing_entries_answers_nan_and_the_first_slot():
    values, indices = tp.nanmedian(
        tp.tensor(np.array([[NAN, NAN], [1.0, 2.0]], dtype=np.float64)), 1)

    assert np.isnan(_numpy(values)[0]) and _numpy(values)[1] == 1.0
    assert _numpy(indices).tolist() == [0, 0]


def test_the_median_can_reduce_a_middle_axis():
    array = np.array([[[1.0, NAN], [3.0, 4.0]]], dtype=np.float64)

    values, indices = tp.nanmedian(tp.tensor(array), 1)

    assert tuple(values.shape) == (1, 2)
    np.testing.assert_allclose(_numpy(values), _reference_median(array, 1, False)[0])
    np.testing.assert_array_equal(_numpy(indices),
                                  _reference_median(array, 1, False)[1])


def test_a_strided_median_reads_through_the_layout():
    array = np.array([[1.0, NAN], [3.0, 4.0]], dtype=np.float64)

    strided = tp.tensor(array).t()
    values, indices = tp.nanmedian(strided, 0)

    assert not strided.is_contiguous()
    np.testing.assert_allclose(_numpy(values), [1.0, 3.0])
    assert _numpy(indices).tolist() == [0, 0]


def test_the_narrow_floats_have_no_sliced_median():
    for dtype in (tp.float16, tp.bfloat16):
        with pytest.raises(TypeError, match="unsupported dtype"):
            tp.nanmedian(tp.zeros(2, 3, dtype=dtype), 1)


def test_a_sliced_integral_median_is_refused():
    with pytest.raises(RuntimeError, match="floating point"):
        tp.nanmedian(tp.tensor([[1, 2], [3, 4]]), 1)


def test_a_sliced_median_needs_a_non_empty_axis():
    with pytest.raises(RuntimeError, match="non-zero size"):
        tp.nanmedian(tp.empty(0), 0)


def test_a_scalar_has_no_axis_to_reduce():
    with pytest.raises(RuntimeError, match="at least one dimension"):
        tp.nanmedian(tp.tensor(5), 0)


def test_an_axis_that_does_not_exist_is_refused():
    with pytest.raises(IndexError, match=r"\[-2, 1\], but got 2"):
        tp.nanmedian(tp.zeros(2, 3), 2)


# ---- nanquantile ----------------------------------------------------------

@pytest.mark.parametrize("method", ["linear", "lower", "higher", "midpoint",
                                    "nearest"])
def test_a_probe_quantile_agrees_with_the_interpolation(method):
    array = np.array([1.0, 2.0, NAN, 3.0, 4.0], dtype=np.float64)

    result = tp.nanquantile(
        tp.tensor(array), tp.tensor(0.4, dtype=tp.float64), interpolation=method)

    expected = np.quantile([1.0, 2.0, 3.0, 4.0], 0.4, method=method)
    assert result.item() == pytest.approx(float(expected))


def test_the_quantile_endpoints_are_the_extremes():
    source = tp.tensor(np.array([1.0, NAN, 4.0, 2.0], dtype=np.float64))

    result = tp.nanquantile(source, tp.tensor([0.0, 1.0], dtype=tp.float64))

    assert _numpy(result).tolist() == [1.0, 4.0]


def test_a_slice_of_missing_entries_answers_nan():
    result = tp.nanquantile(tp.tensor(np.array([NAN, NAN], dtype=np.float64)),
                            tp.tensor(0.5, dtype=tp.float64))

    assert np.isnan(result.item())


def test_several_quantiles_lead_the_answer():
    array = np.array([1.0, 2.0, NAN, 4.0], dtype=np.float64)

    result = tp.nanquantile(tp.tensor(array),
                            tp.tensor([0.25, 0.5, 0.75], dtype=tp.float64), 0)

    assert tuple(result.shape) == (3,)
    expected = [np.quantile([1.0, 2.0, 4.0], q) for q in (0.25, 0.5, 0.75)]
    np.testing.assert_allclose(_numpy(result), expected)


def test_a_quantile_over_an_axis_keeps_the_leading_axes():
    array = np.array([[1.0, NAN, 3.0], [4.0, 5.0, NAN]], dtype=np.float64)

    result = tp.nanquantile(tp.tensor(array),
                            tp.tensor(np.array([0.25, 0.75], dtype=np.float64)), 1)

    expected = _reference_quantile(array, 1, False, [0.25, 0.75], "linear")
    assert tuple(result.shape) == expected.shape
    np.testing.assert_allclose(_numpy(result), expected)


def test_a_quantile_with_a_kept_axis():
    array = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)

    result = tp.nanquantile(tp.tensor(array),
                            tp.tensor([0.5], dtype=tp.float64), 1, True)

    assert tuple(result.shape) == (1, 2, 1)
    np.testing.assert_allclose(_numpy(result), [[[1.5], [3.5]]])


def test_a_half_precision_input_cannot_be_quantiled():
    with pytest.raises(ValueError, match="float or double"):
        tp.nanquantile(tp.tensor([1.0, 2.0], dtype=tp.float32).to(tp.float16),
                       tp.tensor(0.5, dtype=tp.float16))


def test_an_integral_input_cannot_be_quantiled():
    with pytest.raises(ValueError, match="float or double"):
        tp.nanquantile(tp.tensor([1, 2, 3]), tp.tensor(0.5))


def test_a_quantile_outside_the_unit_interval_is_refused():
    source = tp.tensor(np.array([1.0, 2.0], dtype=np.float64))
    for q in (-0.1, 1.1):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            tp.nanquantile(source, tp.tensor(q, dtype=tp.float64))


def test_a_two_dimensional_probability_is_refused():
    with pytest.raises(ValueError, match="scalar or 1D"):
        tp.nanquantile(tp.tensor(np.array([1.0, 2.0], dtype=np.float64)),
                       tp.tensor(np.array([[0.5]], dtype=np.float64)))


def test_a_probability_of_a_different_width_is_refused():
    with pytest.raises(ValueError, match="same dtype"):
        tp.nanquantile(tp.tensor(np.array([1.0, 2.0], dtype=np.float64)),
                       tp.tensor(0.5))


# ---- nan_to_num -----------------------------------------------------------

def test_the_defaults_replace_nan_and_the_infinities():
    source = tp.tensor(np.array([NAN, np.inf, -np.inf, 1.5], dtype=np.float64))

    result = tp.nan_to_num(source)

    got = _numpy(result)
    assert got[0] == 0.0
    assert got[1] == np.finfo(np.float64).max
    assert got[2] == np.finfo(np.float64).min
    assert got[3] == 1.5


@pytest.mark.parametrize("dtype", [tp.float16, tp.float32])
def test_the_limits_follow_the_width(dtype):
    np_dtype = np.float16 if dtype is tp.float16 else np.float32
    source = tp.tensor(np.array([np.inf, -np.inf], dtype=np_dtype))

    got = _numpy(tp.nan_to_num(source))

    assert got.tolist() == [np.finfo(np_dtype).max, np.finfo(np_dtype).min]


def test_each_replacement_can_be_chosen():
    source = tp.tensor(np.array([NAN, np.inf, -np.inf], dtype=np.float32))

    got = _numpy(tp.nan_to_num(source, nan=9.0, posinf=100.0, neginf=-100.0))

    assert got.tolist() == [9.0, 100.0, -100.0]


def test_an_omitted_replacement_keeps_its_default():
    source = tp.tensor(np.array([np.inf, -np.inf, NAN], dtype=np.float64))

    got = _numpy(tp.nan_to_num(source, posinf=5.0))

    assert got[0] == 5.0
    assert got[1] == np.finfo(np.float64).min
    assert got[2] == 0.0


def test_whole_numbers_pass_through_unchanged():
    source = tp.tensor([3, 1, 2])

    result = tp.nan_to_num(source)

    assert result.dtype == tp.int64
    assert _numpy(result).tolist() == [3, 1, 2]


def test_the_out_form_fills_and_returns_the_destination():
    source = tp.tensor(np.array([NAN, 1.0], dtype=np.float64))
    destination = tp.empty(2, dtype=tp.float64)

    returned = tp.nan_to_num(source, out=destination)

    assert returned is destination
    assert _numpy(destination).tolist() == [0.0, 1.0]


def test_the_source_is_left_alone():
    source = tp.tensor(np.array([NAN, np.inf], dtype=np.float64))

    tp.nan_to_num(source)

    got = _numpy(source)
    assert np.isnan(got[0]) and got[1] == np.inf
