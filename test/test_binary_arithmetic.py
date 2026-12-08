"""Binary arithmetic: the two remainders, the divisions, and the pairwise maps.

These operations all take two operands of the same broadcast shape and answer
one value per slot, but they disagree on the corners: the two remainders split
on the sign of a negative quotient, the divisions split on how the quotient is
rounded, and the floating maps split on how a missing value is treated.  The
suite pins each of those corners against numpy's same-named function, plus the
whole-number contract that has no numpy counterpart.
"""

import numpy as np
import pytest

import tensorplay as tp

NAN = float("nan")


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _t(array, dtype=None):
    return tp.tensor(np.array(array, dtype=dtype))


def _numpy_dtype(dtype):
    return {tp.float16: np.float16, tp.bfloat16: np.float16,
            tp.float32: np.float32, tp.float64: np.float64}[dtype]


# ---- the two remainders ----------------------------------------------------

@pytest.mark.parametrize("dividend, divisor", [
    ([-7, 7, -7, 7, -1, 1], [3, 3, -3, -3, 3, -3]),
    ([10, 10, -10, -10], [4, -4, 4, -4]),
    ([0, 0, 1, -1], [5, -5, 5, -5]),
])
def test_remainder_follows_the_divisor_sign(dividend, divisor):
    got = tp.remainder(tp.tensor(dividend), tp.tensor(divisor))

    expected = np.remainder(np.array(dividend), np.array(divisor))
    np.testing.assert_array_equal(_numpy(got), expected)
    assert got.dtype == tp.int64


@pytest.mark.parametrize("dividend, divisor", [
    ([-7, 7, -7, 7, -1, 1], [3, 3, -3, -3, 3, -3]),
    ([10, 10, -10, -10], [4, -4, 4, -4]),
    ([0, 0, 1, -1], [5, -5, 5, -5]),
])
def test_fmod_follows_the_dividend_sign(dividend, divisor):
    got = tp.fmod(tp.tensor(dividend), tp.tensor(divisor))

    np.testing.assert_array_equal(_numpy(got),
                                  np.fmod(np.array(dividend), np.array(divisor)))


def test_the_remainders_split_only_on_a_negative_quotient():
    dividend = [-5.5, 5.5, -6.5, 6.5]
    divisor = [2.0, 2.0, -2.0, -2.0]

    remainder = _numpy(tp.remainder(tp.tensor(dividend), tp.tensor(divisor)))
    fmod = _numpy(tp.fmod(tp.tensor(dividend), tp.tensor(divisor)))

    np.testing.assert_allclose(remainder,
                               np.remainder(np.array(dividend), np.array(divisor)))
    np.testing.assert_allclose(fmod,
                               np.fmod(np.array(dividend), np.array(divisor)))
    assert remainder.tolist() == [0.5, 1.5, -0.5, -1.5]
    assert fmod.tolist() == [-1.5, 1.5, -0.5, 0.5]


@pytest.mark.parametrize("name", ["remainder", "fmod"])
def test_the_remainders_broadcast(name):
    left = _t([[5], [6], [-5]])
    right = _t([3, -3, 2])

    got = getattr(tp, name)(left, right)

    expected = getattr(np, name)(np.array([[5], [6], [-5]]),
                                 np.array([3, -3, 2]))
    np.testing.assert_array_equal(_numpy(got), expected)


@pytest.mark.parametrize("name", ["remainder", "fmod"])
def test_the_remainders_take_a_number_on_either_side(name):
    function = getattr(tp, name)

    tensor_other = function(tp.tensor([5, -5]), 3)
    number_other = function(5, tp.tensor([3, -3]))

    np.testing.assert_array_equal(_numpy(tensor_other),
                                  getattr(np, name)(np.array([5, -5]),
                                                    np.array(3)))
    np.testing.assert_array_equal(_numpy(number_other),
                                  getattr(np, name)(np.array(5),
                                                    np.array([3, -3])))


@pytest.mark.parametrize("name", ["remainder", "fmod"])
def test_the_remainders_promote_a_mixed_pair(name):
    function = getattr(tp, name)

    wide = function(_t([5.0], np.float32), _t([2.0], np.float64))
    narrow = function(_t([5.0], np.float32), _t([2.0], np.float16))
    integral = function(_t([7]), _t([2.0], np.float32))

    assert wide.dtype == tp.float64
    assert narrow.dtype == tp.float32
    assert integral.dtype == tp.float32
    assert _numpy(wide).tolist() == [1.0]
    assert _numpy(narrow).tolist() == [1.0]
    assert _numpy(integral).tolist() == [1.0]


@pytest.mark.parametrize("name", ["remainder", "fmod"])
def test_a_zero_divisor_is_a_missing_value_for_floats(name):
    got = getattr(tp, name)(_t([5.0, -5.0], np.float32),
                            _t([0.0, 0.0], np.float32))

    assert _numpy(got).dtype == np.float32
    assert np.isnan(_numpy(got)).all()


@pytest.mark.parametrize("name", ["remainder", "fmod"])
@pytest.mark.parametrize("tensor_first", [True, False])
def test_a_zero_divisor_is_an_error_for_whole_numbers(name, tensor_first):
    function = getattr(tp, name)
    divisor = tp.tensor([0, 2])

    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        if tensor_first:
            function(tp.tensor([5, 6]), divisor)
        else:
            function(tp.tensor([5, 6]), divisor)


def test_a_zero_divisor_error_reaches_a_scalar_spelling():
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        tp.remainder(tp.tensor([5]), 0)
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        tp.fmod(tp.tensor([5]), 0)


def test_the_remainder_writes_into_a_destination():
    destination = tp.empty(3, dtype=tp.float64)

    returned = tp.remainder(_t([5.0, 6.0, 7.0]), _t([2.0, 2.0, 2.0]),
                            out=destination)

    assert returned is destination
    assert _numpy(destination).tolist() == [1.0, 0.0, 1.0]


def test_a_strided_remainder_reads_through_the_layout():
    layout = _t([[5.0, 6.0], [7.0, 8.0]]).t()
    divisor = _t([[2.0, 3.0], [2.0, 3.0]])

    got = tp.remainder(layout, divisor)

    assert not layout.is_contiguous()
    np.testing.assert_allclose(_numpy(got),
                               np.remainder(_numpy(layout), _numpy(divisor)))


def test_the_remainders_reject_a_pair_that_cannot_broadcast():
    with pytest.raises(RuntimeError, match="must match"):
        tp.remainder(_t([[1, 2]]), _t([1, 2, 3]))


# ---- division --------------------------------------------------------------

def test_true_division_of_whole_numbers_answers_fractions():
    got = tp.true_divide(tp.tensor([1, 2]), tp.tensor([2, 4]))

    assert got.dtype == tp.float32
    assert _numpy(got).tolist() == [0.5, 0.5]


def test_floor_division_rounds_toward_negative_infinity():
    whole = tp.floor_divide(tp.tensor([-7, 7, -1, 1]), tp.tensor([3, 3, 3, -3]))
    fractional = tp.floor_divide(_t([-3.5, -3.0, 3.5]),
                                 _t([2.0, 2.0, 2.0]))

    np.testing.assert_array_equal(_numpy(whole),
                                  np.array([-3, 2, -1, -1]))
    np.testing.assert_array_equal(_numpy(fractional),
                                  np.floor_divide(np.array([-3.5, -3.0, 3.5]),
                                                  np.array([2.0, 2.0, 2.0])))


@pytest.mark.parametrize("mode, expected", [
    ("trunc", [-2, 2, 0, 0]),
    ("floor", [-3, 2, -1, -1]),
])
def test_a_whole_number_quotient_can_be_rounded_either_way(mode, expected):
    got = tp.div(tp.tensor([-7, 7, -1, 1]), tp.tensor([3, 3, 3, -3]),
                 rounding_mode=mode)

    assert got.dtype == tp.int64
    assert _numpy(got).tolist() == expected


def test_a_fractional_quotient_can_be_rounded_either_way():
    dividend = _t([-3.5, 3.5, -4.0, 4.0])
    divisor = _t([2.0, 2.0, 2.0, 2.0])

    trunc = tp.div(dividend, divisor, rounding_mode="trunc")
    floor = tp.div(dividend, divisor, rounding_mode="floor")

    assert _numpy(trunc).tolist() == [-1.0, 1.0, -2.0, 2.0]
    assert _numpy(floor).tolist() == [-2.0, 1.0, -2.0, 2.0]


def test_a_plain_quotient_keeps_the_fraction():
    got = tp.div(tp.tensor([1, 2]), tp.tensor([2, 4]))

    assert got.dtype == tp.float32
    assert _numpy(got).tolist() == [0.5, 0.5]


def test_an_unknown_rounding_mode_is_refused():
    with pytest.raises(RuntimeError, match="rounding_mode"):
        tp.div(tp.tensor([1]), tp.tensor([2]), rounding_mode="nearest")


@pytest.mark.parametrize("mode", ["trunc", "floor"])
def test_a_zero_divisor_is_an_error_in_a_rounded_whole_number_quotient(mode):
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        tp.div(tp.tensor([5]), tp.tensor([0]), rounding_mode=mode)


def test_a_zero_divisor_in_a_fractional_quotient_is_infinite():
    got = tp.true_divide(_t([5.0, -5.0]), _t([0.0, 0.0]))

    assert _numpy(got).tolist() == [np.inf, -np.inf]


def test_the_quotient_promotes_a_mixed_pair():
    wide = tp.true_divide(_t([1.0], np.float32), _t([2.0], np.float64))
    narrow = tp.true_divide(_t([1.0], np.float32), _t([2.0], np.float16))

    assert wide.dtype == tp.float64
    assert narrow.dtype == tp.float32


def test_a_narrow_operand_with_a_number_keeps_its_width():
    source = _t([1.0, 2.0], np.float16)

    assert tp.true_divide(source, 2).dtype == tp.float16
    assert tp.divide(source, 2).dtype == tp.float16
    assert tp.div(source, 2).dtype == tp.float16


def test_division_writes_into_a_destination():
    destination = tp.empty(3, dtype=tp.float64)

    returned = tp.div(_t([1.0, 2.0, 3.0]), _t([2.0, 2.0, 2.0]),
                      out=destination)

    assert returned is destination
    assert _numpy(destination).tolist() == [0.5, 1.0, 1.5]


# ---- the floating extrema --------------------------------------------------

def test_the_extrema_take_the_larger_and_smaller_value():
    left = _t([1.0, 4.0, -2.0])
    right = _t([3.0, 2.0, -5.0])

    assert _numpy(tp.fmax(left, right)).tolist() == [3.0, 4.0, -2.0]
    assert _numpy(tp.fmin(left, right)).tolist() == [1.0, 2.0, -5.0]


@pytest.mark.parametrize("name, expected", [
    ("fmax", [1.5, 2.0, 2.0]),
    ("fmin", [1.5, 2.0, -2.5]),
])
def test_a_single_missing_value_loses_to_the_present_one(name, expected):
    got = getattr(tp, name)(_t([1.5, NAN, -2.5]), _t([NAN, 2.0, 2.0]))

    assert _numpy(got).tolist() == expected


@pytest.mark.parametrize("name", ["fmax", "fmin"])
def test_two_missing_values_stay_missing(name):
    got = getattr(tp, name)(_t([NAN]), _t([NAN]))

    assert np.isnan(_numpy(got)).all()


@pytest.mark.parametrize("name", ["fmax", "fmin"])
def test_the_extrema_work_on_whole_numbers(name):
    got = getattr(tp, name)(tp.tensor([1, 3]), tp.tensor([2, 2]))

    assert got.dtype == tp.int64


def test_the_extrema_broadcast_and_accept_a_scalar_operand():
    broadcast = tp.fmax(_t([[1.0], [4.0]]), _t([2.0, 3.0]))
    scalar = tp.fmin(tp.tensor(5.0), _t([1.0, 9.0]))

    assert _numpy(broadcast).tolist() == [[2.0, 3.0], [4.0, 4.0]]
    assert _numpy(scalar).tolist() == [1.0, 5.0]


def test_an_extremum_writes_into_a_destination():
    destination = tp.empty(3, dtype=tp.float64)

    returned = tp.fmax(_t([1.0, 2.0, 3.0]), _t([3.0, 2.0, 1.0]),
                       out=destination)

    assert returned is destination
    assert _numpy(destination).tolist() == [3.0, 2.0, 3.0]


# ---- nextafter and copysign ------------------------------------------------

def test_nextafter_takes_one_representable_step():
    upward = tp.nextafter(_t([1.0], np.float32), _t([2.0], np.float32))
    downward = tp.nextafter(_t([1.0], np.float32), _t([0.0], np.float32))

    assert _numpy(upward).tolist() == [np.nextafter(np.float32(1.0),
                                                    np.float32(2.0))]
    assert _numpy(downward).tolist() == [np.nextafter(np.float32(1.0),
                                                      np.float32(0.0))]
    assert _numpy(upward)[0] > 1.0
    assert _numpy(downward)[0] < 1.0


def test_nextafter_leaves_equal_operands_alone():
    got = tp.nextafter(_t([1.0, 0.0], np.float32), _t([1.0, 0.0], np.float32))

    assert _numpy(got).tolist() == [1.0, 0.0]


def test_nextafter_stops_at_the_representable_bounds():
    at_max = tp.nextafter(_t([np.inf], np.float32), _t([0.0], np.float32))
    from_max = tp.nextafter(_t([np.finfo(np.float32).max], np.float32),
                            _t([np.inf], np.float32))

    assert _numpy(at_max).tolist() == [np.finfo(np.float32).max]
    assert _numpy(from_max).tolist() == [np.inf]


def test_nextafter_keeps_a_missing_value_missing():
    got = tp.nextafter(_t([NAN], np.float32), _t([1.0], np.float32))

    assert np.isnan(_numpy(got)).all()


def test_nextafter_keeps_the_operand_width():
    wide = tp.nextafter(_t([1.0], np.float64), _t([2.0], np.float64))
    narrow = tp.nextafter(_t([1.0], np.float16), _t([2.0], np.float16))

    assert wide.dtype == tp.float64
    assert narrow.dtype == tp.float16
    assert _numpy(wide).tolist() == [np.nextafter(np.float64(1.0),
                                                  np.float64(2.0))]
    assert _numpy(narrow).tolist() == [np.nextafter(np.float16(1.0),
                                                    np.float16(2.0))]


def test_nextafter_writes_into_a_destination():
    destination = tp.empty(2, dtype=tp.float32)

    returned = tp.nextafter(_t([1.0, 2.0], np.float32),
                            _t([2.0, 1.0], np.float32), out=destination)

    assert returned is destination
    assert _numpy(destination)[0] > 1.0
    assert _numpy(destination)[1] < 2.0


def test_copysign_takes_the_magnitude_and_the_other_sign():
    got = tp.copysign(_t([1.0, -2.0, 3.0, -4.0]),
                      _t([-0.0, 0.0, -1.0, 1.0]))

    np.testing.assert_array_equal(_numpy(got), [-1.0, 2.0, -3.0, 4.0])


def test_copysign_reads_even_the_sign_of_a_missing_value():
    # every NaN keeps a sign bit, and that bit is what is copied
    positive = tp.copysign(_t([1.0]), _t([NAN]))
    negative = tp.copysign(_t([1.0]), _t([-NAN]))

    assert _numpy(positive).tolist() == [1.0]
    assert _numpy(negative).tolist() == [-1.0]


def test_copysign_takes_a_number_as_the_sign():
    got = tp.copysign(_t([1.0, -2.0]), -3.0)

    assert _numpy(got).tolist() == [-1.0, -2.0]


def test_copysign_widens_whole_numbers_to_a_float():
    got = tp.copysign(tp.tensor([1, -2]), tp.tensor([-1, 1]))

    assert got.dtype == tp.float32
    assert _numpy(got).tolist() == [-1.0, 2.0]


def test_copysign_writes_into_a_destination():
    destination = tp.empty(2, dtype=tp.float32)

    returned = tp.copysign(_t([1.0, 2.0]), _t([-1.0, 1.0]), out=destination)

    assert returned is destination
    assert _numpy(destination).tolist() == [-1.0, 2.0]


# ---- clipping --------------------------------------------------------------

def test_clip_narrows_both_ends():
    got = tp.clip(_t([-1.0, 0.5, 2.0, NAN]), 0.0, 1.0)

    result = _numpy(got)
    assert result[:3].tolist() == [0.0, 0.5, 1.0]
    assert np.isnan(result[3])


def test_either_end_can_be_left_open():
    source = _t([-1.0, 0.5, 2.0])

    assert _numpy(tp.clip(source, min=0.0)).tolist() == [0.0, 0.5, 2.0]
    assert _numpy(tp.clip(source, max=1.0)).tolist() == [-1.0, 0.5, 1.0]


def test_a_reversed_range_takes_the_upper_bound():
    assert _numpy(tp.clip(_t([1.0]), 3.0, 2.0)).tolist() == [2.0]


def test_clip_accepts_tensor_bounds_that_broadcast():
    got = tp.clip(_t([[1.0, 2.0, 3.0]]), _t([2.0, 2.0, 2.0]), _t([2.5]))

    assert _numpy(got).tolist() == [[2.0, 2.0, 2.5]]


def test_clip_keeps_whole_numbers_whole():
    got = tp.clip(tp.tensor([1, 2, 3]), 2, 3)

    assert got.dtype == tp.int64
    assert _numpy(got).tolist() == [2, 2, 3]


def test_clamp_is_the_same_clip():
    source = _t([-1.0, 0.5, 2.0])

    np.testing.assert_array_equal(_numpy(tp.clamp(source, 0.0, 1.0)),
                                  _numpy(tp.clip(source, 0.0, 1.0)))


def test_clip_writes_into_a_destination():
    destination = tp.empty(3, dtype=tp.float64)

    returned = tp.clip(_t([-1.0, 0.5, 2.0]), 0.0, 1.0, out=destination)

    assert returned is destination
    assert _numpy(destination).tolist() == [0.0, 0.5, 1.0]


# ---- interpolation and scaled accumulation ---------------------------------

def test_lerp_reaches_both_ends():
    start = _t([1.0, 1.0])
    end = _t([3.0, 3.0])

    none = tp.lerp(start, end, 0.0)
    half = tp.lerp(start, end, 0.5)
    whole = tp.lerp(start, end, 1.0)

    assert _numpy(none).tolist() == [1.0, 1.0]
    assert _numpy(half).tolist() == [2.0, 2.0]
    assert _numpy(whole).tolist() == [3.0, 3.0]


def test_lerp_takes_a_weight_per_slot():
    got = tp.lerp(_t([1.0, 2.0]), _t([3.0, 4.0]), _t([0.25, 0.75]))

    np.testing.assert_allclose(_numpy(got),
                               np.array([1.0, 2.0]) + np.array([0.25, 0.75])
                               * (np.array([3.0, 4.0]) - np.array([1.0, 2.0])))


def test_lerp_broadcasts_the_operands():
    got = tp.lerp(_t([[1.0], [2.0]]), _t([4.0, 5.0]), 0.5)

    assert _numpy(got).tolist() == [[2.5, 3.0], [3.0, 3.5]]


def test_lerp_keeps_the_operand_width():
    got = tp.lerp(_t([1.0], np.float64), _t([3.0], np.float64), 0.25)

    assert got.dtype == tp.float64
    assert _numpy(got).tolist() == [1.5]


def test_lerp_writes_into_a_destination():
    destination = tp.empty(2, dtype=tp.float32)

    returned = tp.lerp(_t([1.0, 2.0]), _t([3.0, 4.0]), 0.5, out=destination)

    assert returned is destination
    assert _numpy(destination).tolist() == [2.0, 3.0]


def test_addcmul_scales_the_product():
    got = tp.addcmul(_t([1.0, 2.0]), _t([3.0, 4.0]), _t([5.0, 6.0]),
                     value=0.5)

    np.testing.assert_allclose(
        _numpy(got),
        np.array([1.0, 2.0]) + 0.5 * np.array([3.0, 4.0]) * np.array([5.0, 6.0]))


def test_addcmul_defaults_to_a_unit_scale():
    assert _numpy(tp.addcmul(_t([1.0]), _t([2.0]), _t([3.0]))).tolist() == [7.0]


def test_addcmul_keeps_whole_numbers_whole():
    got = tp.addcmul(tp.tensor([4]), tp.tensor([2]), tp.tensor([3]), value=2)

    assert got.dtype == tp.int64
    assert _numpy(got).tolist() == [16]


def test_addcmul_broadcasts_the_operands():
    got = tp.addcmul(_t([[1.0], [2.0]]), _t([3.0, 4.0]), _t([1.0, 2.0]),
                     value=0.5)

    assert _numpy(got).tolist() == [[2.5, 5.0], [3.5, 6.0]]


def test_addcdiv_scales_the_quotient():
    got = tp.addcdiv(_t([1.0, 2.0]), _t([3.0, 4.0]), _t([2.0, 8.0]),
                     value=2.0)

    np.testing.assert_allclose(
        _numpy(got),
        np.array([1.0, 2.0]) + 2.0 * np.array([3.0, 4.0]) / np.array([2.0, 8.0]))


def test_addcdiv_defaults_to_a_unit_scale():
    assert _numpy(tp.addcdiv(_t([1.0]), _t([3.0]), _t([2.0]))).tolist() == [2.5]


def test_addcdiv_refuses_whole_numbers():
    with pytest.raises(RuntimeError, match="Integer division"):
        tp.addcdiv(tp.tensor([1]), tp.tensor([3]), tp.tensor([2]))


def test_addcdiv_stretches_a_zero_divisor_to_infinity():
    got = tp.addcdiv(_t([1.0]), _t([1.0]), _t([0.0]))

    assert _numpy(got).tolist() == [np.inf]


def test_addcdiv_writes_into_a_destination():
    destination = tp.empty(1, dtype=tp.float32)

    returned = tp.addcmul(_t([1.0]), _t([2.0]), _t([3.0]), value=2.0,
                          out=destination)

    assert returned is destination
    assert _numpy(destination).tolist() == [13.0]


# ---- heaviside -------------------------------------------------------------

def test_heaviside_steps_at_zero():
    got = tp.heaviside(_t([-1.5, 0.0, 2.0]), _t([0.5, 0.5, 0.5]))

    assert _numpy(got).tolist() == [0.0, 0.5, 1.0]


def test_heaviside_takes_the_value_per_slot_at_zero():
    got = tp.heaviside(_t([0.0, 0.0, 1.0]), _t([1.2, -2.0, 3.5]))

    assert _numpy(got).tolist() == [1.2, -2.0, 1.0]


def test_heaviside_treats_a_missing_value_as_not_positive():
    # a value that compares with neither zero nor a positive number answers
    # the same as a negative one
    assert _numpy(tp.heaviside(_t([NAN]), _t([0.5]))).tolist() == [0.0]


def test_heaviside_keeps_whole_numbers_whole():
    got = tp.heaviside(tp.tensor([-2, 0, 2]), tp.tensor([7, 7, 7]))

    assert got.dtype == tp.int64
    assert _numpy(got).tolist() == [0, 7, 1]


def test_heaviside_broadcasts_the_values():
    got = tp.heaviside(_t([[0.0], [1.0]]), _t([0.5, 0.7]))

    np.testing.assert_allclose(_numpy(got), [[0.5, 0.7], [1.0, 1.0]])


def test_heaviside_writes_into_a_destination():
    destination = tp.empty(2, dtype=tp.float32)

    returned = tp.heaviside(_t([-1.0, 0.0]), _t([0.5, 0.5]), out=destination)

    assert returned is destination
    assert _numpy(destination).tolist() == [0.0, 0.5]


# ---- the reversed subtraction ----------------------------------------------

def test_rsub_subtracts_the_receiver_from_the_other_operand():
    got = tp.rsub(_t([1.0, 2.0]), _t([10.0, 10.0]))

    assert _numpy(got).tolist() == [9.0, 8.0]


def test_rsub_scales_the_subtrahend():
    got = tp.rsub(_t([1.0, 2.0]), _t([10.0, 10.0]), alpha=3.0)

    assert _numpy(got).tolist() == [7.0, 4.0]
