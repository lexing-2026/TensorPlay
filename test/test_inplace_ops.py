"""In-place elementwise operators.

Every ``name_`` variant must agree with its out-of-place spelling on the same
operands, return the tensor it wrote into, and preserve that tensor's dtype.
The suite also pins the storage contract: writing through a transposed or
strided view updates the view's storage instead of replacing the view with a
fresh allocation.
"""

import math

import numpy as np
import pytest

import tensorplay as tp

# (in-place name, out-of-place name, operand values, positional args)
UNARY_CASES = [
    ("abs_", "abs", [-2.5, 0.0, 3.5], ()),
    ("absolute_", "absolute", [-2.5, 0.0, 3.5], ()),
    ("neg_", "neg", [-2.5, 0.0, 3.5], ()),
    ("negative_", "negative", [-2.5, 0.0, 3.5], ()),
    ("reciprocal_", "reciprocal", [0.5, 1.0, 4.0], ()),
    ("square_", "square", [-2.5, 0.0, 3.5], ()),
    ("sqrt_", "sqrt", [0.25, 1.0, 4.0], ()),
    ("rsqrt_", "rsqrt", [0.25, 1.0, 4.0], ()),
    ("exp_", "exp", [-1.0, 0.0, 1.0], ()),
    ("exp2_", "exp2", [-1.0, 0.0, 2.0], ()),
    ("expm1_", "expm1", [-1.0, 0.0, 1.0], ()),
    ("log_", "log", [0.5, 1.0, 4.0], ()),
    ("log2_", "log2", [0.5, 1.0, 4.0], ()),
    ("log10_", "log10", [0.5, 1.0, 4.0], ()),
    ("log1p_", "log1p", [-0.5, 0.0, 1.0], ()),
    ("ceil_", "ceil", [-2.5, 0.5, 2.5], ()),
    ("floor_", "floor", [-2.5, 0.5, 2.5], ()),
    ("round_", "round", [-2.5, 0.5, 2.5], ()),
    ("trunc_", "trunc", [-2.5, 0.5, 2.5], ()),
    ("fix_", "fix", [-2.5, 0.5, 2.5], ()),
    ("frac_", "frac", [-2.5, 0.5, 2.5], ()),
    ("sign_", "sign", [-2.5, 0.0, 3.5], ()),
    ("sgn_", "sgn", [-2.5, 0.0, 3.5], ()),
    ("conj_physical_", "conj_physical", [-2.5, 0.0, 3.5], ()),
    ("sin_", "sin", [-1.0, 0.0, 1.0], ()),
    ("cos_", "cos", [-1.0, 0.0, 1.0], ()),
    ("tan_", "tan", [-1.0, 0.0, 1.0], ()),
    ("asin_", "asin", [-0.5, 0.0, 0.5], ()),
    ("arcsin_", "arcsin", [-0.5, 0.0, 0.5], ()),
    ("acos_", "acos", [-0.5, 0.0, 0.5], ()),
    ("arccos_", "arccos", [-0.5, 0.0, 0.5], ()),
    ("atan_", "atan", [-2.0, 0.0, 2.0], ()),
    ("arctan_", "arctan", [-2.0, 0.0, 2.0], ()),
    ("sinh_", "sinh", [-1.0, 0.0, 1.0], ()),
    ("cosh_", "cosh", [-1.0, 0.0, 1.0], ()),
    ("tanh_", "tanh", [-1.0, 0.0, 1.0], ()),
    ("asinh_", "asinh", [-1.0, 0.0, 1.0], ()),
    ("arcsinh_", "arcsinh", [-1.0, 0.0, 1.0], ()),
    ("acosh_", "acosh", [1.5, 2.0, 3.0], ()),
    ("arccosh_", "arccosh", [1.5, 2.0, 3.0], ()),
    ("atanh_", "atanh", [-0.5, 0.0, 0.5], ()),
    ("arctanh_", "arctanh", [-0.5, 0.0, 0.5], ()),
    ("erf_", "erf", [-1.0, 0.0, 1.0], ()),
    ("erfc_", "erfc", [-1.0, 0.0, 1.0], ()),
    ("erfinv_", "erfinv", [-0.5, 0.0, 0.5], ()),
    ("lgamma_", "lgamma", [0.5, 1.0, 4.0], ()),
    ("digamma_", "digamma", [0.5, 1.0, 4.0], ()),
    ("i0_", "i0", [-2.0, 0.0, 2.0], ()),
    ("sigmoid_", "sigmoid", [-2.0, 0.0, 2.0], ()),
    ("relu_", "relu", [-2.0, 0.0, 2.0], ()),
    ("relu6_", "relu6", [-2.0, 3.0, 9.0], ()),
    ("leaky_relu_", "leaky_relu", [-2.0, 0.0, 2.0], ()),
    ("elu_", "elu", [-2.0, 0.0, 2.0], ()),
    ("selu_", "selu", [-2.0, 0.0, 2.0], ()),
    ("celu_", "celu", [-2.0, 0.0, 2.0], ()),
    ("gelu_", "gelu", [-2.0, 0.0, 2.0], ()),
    ("silu_", "silu", [-2.0, 0.0, 2.0], ()),
    ("mish_", "mish", [-2.0, 0.0, 2.0], ()),
    ("hardsigmoid_", "hardsigmoid", [-2.0, 0.0, 2.0], ()),
    ("hardswish_", "hardswish", [-2.0, 0.0, 2.0], ()),
    ("hardtanh_", "hardtanh", [-3.0, 0.0, 3.0], ()),
    ("threshold_", "threshold", [-2.0, 0.0, 2.0], (0.0, 5.0)),
    ("logit_", "logit", [0.2, 0.5, 0.8], ()),
    ("deg2rad_", "deg2rad", [0.0, 90.0, 180.0], ()),
    ("rad2deg_", "rad2deg", [0.0, math.pi / 2, math.pi], ()),
    ("nan_to_num_", "nan_to_num", [float("nan"), float("inf"), 1.0], ()),
    ("clamp_", "clamp", [-2.0, 0.0, 2.0], (-1.0, 1.0)),
    ("clamp_min_", "clamp_min", [-2.0, 0.0, 2.0], (0.0,)),
    ("clamp_max_", "clamp_max", [-2.0, 0.0, 2.0], (0.0,)),
    ("clip_", "clip", [-2.0, 0.0, 2.0], (-1.0, 1.0)),
]

# (in-place name, out-of-place name, lhs, rhs, keyword arguments)
BINARY_CASES = [
    ("add_", "add", [1.5, -2.0, 0.0], [2.0, 0.5, -3.0], {}),
    ("sub_", "sub", [1.5, -2.0, 0.0], [2.0, 0.5, -3.0], {}),
    ("subtract_", "subtract", [1.5, -2.0, 0.0], [2.0, 0.5, -3.0], {}),
    ("mul_", "mul", [1.5, -2.0, 0.0], [2.0, 0.5, -3.0], {}),
    ("multiply_", "multiply", [1.5, -2.0, 0.0], [2.0, 0.5, -3.0], {}),
    ("div_", "div", [1.5, -2.0, 0.0], [2.0, 0.5, -3.0], {}),
    ("divide_", "divide", [1.5, -2.0, 0.0], [2.0, 0.5, -3.0], {}),
    ("true_divide_", "true_divide", [1.5, -2.0, 0.0], [2.0, 0.5, -3.0], {}),
    ("pow_", "pow", [2.0, 3.0, 4.0], [2.0, 0.5, 2.0], {}),
    ("remainder_", "remainder", [-1.5, 2.5, 0.0], [2.0, -2.0, 3.0], {}),
    ("fmod_", "fmod", [-1.5, 2.5, 0.0], [2.0, -2.0, 3.0], {}),
    ("hypot_", "hypot", [3.0, 5.0, 8.0], [4.0, 12.0, 15.0], {}),
    ("copysign_", "copysign", [3.0, -5.0, 0.0], [-4.0, 12.0, -1.0], {}),
    ("nextafter_", "nextafter", [1.0, -2.0, 0.0], [2.0, -3.0, 1.0], {}),
    ("atan2_", "atan2", [1.0, -2.0, 0.0], [3.0, 4.0, -1.0], {}),
    ("arctan2_", "arctan2", [1.0, -2.0, 0.0], [3.0, 4.0, -1.0], {}),
    ("heaviside_", "heaviside", [-1.0, 0.0, 1.0], [5.0, 5.0, 5.0], {}),
    ("xlogy_", "xlogy", [1.0, 2.0, 3.0], [3.0, 1.0, 0.0], {}),
    ("xlog1py_", "xlog1py", [1.0, 2.0, 3.0], [3.0, 0.0, 1.0], {}),
    ("ldexp_", "ldexp", [1.0, 2.0, 3.0], [1, 2, 3], {}),
    ("lerp_", "lerp", [0.0, 1.0, 2.0], [2.0, 3.0, 4.0], {"weight": 0.25}),
]

UNARY_NAMES = [case[0] for case in UNARY_CASES]
BINARY_NAMES = [case[0] for case in BINARY_CASES]


def _tensor(values, dtype=tp.float32):
    return tp.tensor(values, dtype=dtype)


def _numpy(value):
    return value.detach().numpy()


def _assert_matches(actual, expected, name):
    assert actual.shape == expected.shape, name
    np.testing.assert_allclose(
        _numpy(actual),
        _numpy(expected),
        rtol=1e-5,
        atol=1e-6,
        equal_nan=True,
        err_msg=name,
    )


@pytest.mark.parametrize("name", UNARY_NAMES)
def test_unary_in_place_matches_the_out_of_place_spelling(name):
    in_place, out_of_place, values, args = next(case for case in UNARY_CASES if case[0] == name)
    operand = _tensor(values)
    expected = getattr(tp, out_of_place)(operand.clone(), *args)

    returned = getattr(operand, in_place)(*args)

    assert returned is operand
    _assert_matches(returned, expected, name)
    assert returned.dtype == operand.dtype


@pytest.mark.parametrize("name", BINARY_NAMES)
def test_binary_in_place_matches_the_out_of_place_spelling(name):
    in_place, out_of_place, lhs, rhs, kwargs = next(case for case in BINARY_CASES if case[0] == name)
    left = _tensor(lhs)
    right = _tensor(rhs)
    expected = getattr(tp, out_of_place)(left.clone(), right.clone(), **kwargs)

    returned = getattr(left, in_place)(right, **kwargs)

    assert returned is left
    _assert_matches(returned, expected, name)
    assert returned.dtype == left.dtype


@pytest.mark.parametrize("name", ["addcmul_", "addcdiv_"])
def test_scaled_ternary_in_place_matches_the_out_of_place_spelling(name):
    left = tp.tensor([1.0, 2.0, 3.0])
    first = tp.tensor([2.0, 2.0, 2.0])
    second = tp.tensor([4.0, 4.0, 4.0])
    out_of_place = name[:-1]
    expected = getattr(tp, out_of_place)(left.clone(), first, second, value=0.5)

    returned = getattr(left, name)(first, second, value=0.5)

    assert returned is left
    _assert_matches(returned, expected, name)


@pytest.mark.parametrize(
    "name,out_of_place,arguments",
    [
        ("bitwise_and_", "bitwise_and", {}),
        ("bitwise_or_", "bitwise_or", {}),
        ("bitwise_xor_", "bitwise_xor", {}),
        ("bitwise_left_shift_", "bitwise_left_shift", {}),
        ("bitwise_right_shift_", "bitwise_right_shift", {}),
        ("gcd_", "gcd", {}),
        ("lcm_", "lcm", {}),
    ],
)
def test_integer_in_place_operators_keep_the_operand_dtype(name, out_of_place, arguments):
    left = tp.tensor([12, 18, 24], dtype=tp.int64)
    right = tp.tensor([4, 6, 8], dtype=tp.int64)
    expected = getattr(tp, out_of_place)(left.clone(), right.clone(), **arguments)

    returned = getattr(left, name)(right, **arguments)

    assert returned is left
    assert returned.dtype == tp.int64
    np.testing.assert_array_equal(_numpy(returned), _numpy(expected))


def test_logical_in_place_operators_write_into_a_bool_operand():
    left = tp.tensor([True, True, False])
    right = tp.tensor([True, False, False])

    assert left.logical_and_(right) is left
    np.testing.assert_array_equal(_numpy(left), [True, False, False])

    left = tp.tensor([True, True, False])
    assert left.logical_or_(right) is left
    np.testing.assert_array_equal(_numpy(left), [True, True, False])

    left = tp.tensor([True, True, False])
    assert left.logical_xor_(right) is left
    np.testing.assert_array_equal(_numpy(left), [False, True, False])


def test_writing_through_a_transposed_view_updates_the_base_storage():
    base = tp.tensor([[-1.0, 2.0], [-3.0, 4.0], [5.0, -6.0]])
    view = base.t()
    assert not view.is_contiguous()

    view.abs_()

    np.testing.assert_array_equal(_numpy(base), np.abs(_numpy(tp.tensor([[-1.0, 2.0], [-3.0, 4.0], [5.0, -6.0]]))))
    np.testing.assert_array_equal(_numpy(view), np.abs(_numpy(tp.tensor([[-1.0, -3.0, 5.0], [2.0, 4.0, -6.0]]))))


def test_writing_through_a_strided_view_updates_only_its_positions():
    base = tp.tensor([-4.0, 5.0, -16.0, 7.0])
    view = base[::2]
    assert not view.is_contiguous()

    view.abs_()

    np.testing.assert_array_equal(_numpy(base), [4.0, 5.0, 16.0, 7.0])


def test_in_place_operator_preserves_a_wide_float_dtype():
    base = tp.tensor([-1.5, 2.5], dtype=tp.float64)
    base.add_(1.5)
    assert base.dtype == tp.float64
    np.testing.assert_allclose(_numpy(base), [0.0, 4.0])


def test_in_place_operator_rejects_a_result_the_target_cannot_hold():
    # sqrt of an integer tensor lands in a fractional dtype, which cannot be
    # written back into an int64 destination.
    with pytest.raises((TypeError, RuntimeError)):
        tp.tensor([4, 9], dtype=tp.int64).sqrt_()


def test_in_place_calls_on_separate_tensors_do_not_alias():
    first = tp.tensor([-1.0, -2.0])
    second = tp.tensor([-3.0, -4.0])

    first.abs_()
    second.neg_()

    np.testing.assert_array_equal(_numpy(first), [1.0, 2.0])
    np.testing.assert_array_equal(_numpy(second), [3.0, 4.0])
