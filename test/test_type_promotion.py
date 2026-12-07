"""Dtype promotion and casting.

Promotion is the rule that decides the dtype of a result when two operands
differ.  The suite pins down the ladder (bool -> integral -> floating ->
complex), the symmetric behaviour of ``promote_types``, the special treatment
of Python scalars in ``result_type``, and the conversions ``to`` performs.
"""

import numpy as np
import pytest

import tensorplay as tp


def test_promote_types_is_idempotent():
    for dtype in (tp.bool, tp.int8, tp.int32, tp.float16, tp.float64, tp.complex64):
        assert tp.promote_types(dtype, dtype) == dtype


def test_promote_types_is_symmetric():
    dtypes = (
        tp.bool,
        tp.uint8,
        tp.int8,
        tp.int16,
        tp.int32,
        tp.int64,
        tp.float16,
        tp.float32,
        tp.float64,
        tp.complex64,
        tp.complex128,
    )
    for left in dtypes:
        for right in dtypes:
            assert tp.promote_types(left, right) == tp.promote_types(right, left)


@pytest.mark.parametrize(
    "left,right,expected",
    [
        # bool behaves as the smallest unsigned integer.
        (tp.bool, tp.bool, tp.bool),
        (tp.bool, tp.int32, tp.int32),
        (tp.bool, tp.float32, tp.float32),
        # Mixing signed and unsigned widens to a signed type that holds both.
        (tp.uint8, tp.int8, tp.int16),
        (tp.uint8, tp.int16, tp.int16),
        (tp.uint8, tp.int32, tp.int32),
        # Same-kind promotion keeps the wider type.
        (tp.int8, tp.int16, tp.int16),
        (tp.int32, tp.int64, tp.int64),
        (tp.float16, tp.float32, tp.float32),
        (tp.float32, tp.float64, tp.float64),
        # Crossing a category moves down the ladder.
        (tp.int32, tp.float32, tp.float32),
        (tp.int64, tp.float64, tp.float64),
        (tp.float32, tp.complex64, tp.complex64),
        (tp.float64, tp.complex128, tp.complex128),
        (tp.complex64, tp.complex128, tp.complex128),
        (tp.int32, tp.complex64, tp.complex64),
    ],
)
def test_promote_types_table(left, right, expected):
    assert tp.promote_types(left, right) == expected


def test_result_type_of_tensors():
    ints = tp.ones(2, dtype=tp.int32)
    floats = tp.ones(2, dtype=tp.float32)
    assert tp.result_type(ints, floats) == tp.float32
    assert tp.result_type(floats, ints) == tp.float32
    assert tp.result_type(ints, ints) == tp.int32


def test_result_type_with_python_scalars():
    # A Python scalar adopts the smallest dtype that holds it without loss,
    # then promotes with the tensor dtype.
    int_tensor = tp.ones(2, dtype=tp.int32)
    float_tensor = tp.ones(2, dtype=tp.float32)
    double_tensor = tp.ones(2, dtype=tp.float64)

    assert tp.result_type(int_tensor, 2) == tp.int32
    assert tp.result_type(int_tensor, 2.0) == tp.float32
    assert tp.result_type(int_tensor, 1.5) == tp.float32
    assert tp.result_type(float_tensor, 2) == tp.float32
    assert tp.result_type(float_tensor, 1.5) == tp.float32
    assert tp.result_type(double_tensor, 2) == tp.float64


def test_can_cast_reports_safety():
    assert tp.can_cast(tp.int32, tp.int64)
    assert tp.can_cast(tp.int32, tp.float64)
    assert tp.can_cast(tp.bool, tp.int32)
    assert tp.can_cast(tp.float32, tp.complex64)

    assert not tp.can_cast(tp.int64, tp.int32)
    assert not tp.can_cast(tp.float64, tp.int32)
    assert not tp.can_cast(tp.int32, tp.bool)
    assert not tp.can_cast(tp.complex64, tp.float32)


def test_to_truncates_toward_zero():
    values = tp.tensor([1.9, 1.1, -1.1, -1.9])
    assert values.to(tp.int64).tolist() == [1, 1, -1, -1]


def test_to_bool_uses_nonzero_truth():
    assert tp.tensor([0.0, 1.0, -2.0]).to(tp.bool).tolist() == [False, True, True]
    assert tp.tensor([True, False]).to(tp.int64).tolist() == [1, 0]
    assert tp.tensor([True, False]).to(tp.float32).tolist() == [1.0, 0.0]


def test_to_returns_self_without_copy():
    tensor = tp.ones(2, dtype=tp.float32)
    assert tensor.to(tp.float32) is tensor
    assert tensor.to(tp.float64) is not tensor


def test_type_as_matches_other_tensor():
    source = tp.ones(2, dtype=tp.int16)
    other = tp.ones(2, dtype=tp.float64)
    assert source.type_as(other).dtype == tp.float64


@pytest.mark.parametrize(
    "left_dtype,right_dtype,expected",
    [
        (tp.int32, tp.float32, tp.float32),
        (tp.int32, tp.int64, tp.int64),
        (tp.float16, tp.float32, tp.float32),
        (tp.uint8, tp.int8, tp.int16),
    ],
)
def test_binary_arithmetic_uses_promoted_dtype(left_dtype, right_dtype, expected):
    left = tp.ones(2, dtype=left_dtype)
    right = tp.ones(2, dtype=right_dtype)
    assert (left + right).dtype == expected
    assert tp.add(left, right).dtype == expected


def test_python_scalar_arithmetic_dtype():
    int_tensor = tp.ones(2, dtype=tp.int32)
    float_tensor = tp.ones(2, dtype=tp.float32)

    assert (int_tensor + 2).dtype == tp.int32
    assert (int_tensor + 1.5).dtype == tp.float32
    assert (float_tensor + 2).dtype == tp.float32


def test_comparisons_produce_bool():
    for dtype in (tp.int32, tp.float32, tp.float64):
        left = tp.ones(3, dtype=dtype)
        right = tp.zeros(3, dtype=dtype)
        assert (left < right).dtype == tp.bool
        assert (left <= right).dtype == tp.bool
        assert (left == right).dtype == tp.bool
        assert tp.eq(left, right).dtype == tp.bool


def test_matmul_requires_matching_dtypes():
    with pytest.raises(RuntimeError):
        tp.ones(2, 2, dtype=tp.int32) @ tp.ones(2, 2, dtype=tp.float32)

    assert (tp.ones(2, 2, dtype=tp.int32) @ tp.ones(2, 2, dtype=tp.int32)).dtype == tp.int32


def test_reduction_result_dtypes():
    # Small integer sums widen to the default integer type.
    assert tp.ones(3, dtype=tp.int8).sum().dtype == tp.int64
    assert tp.ones(3, dtype=tp.int32).sum().dtype == tp.int64
    assert tp.ones(3, dtype=tp.float32).sum().dtype == tp.float32
    # Mean and true division always produce a floating result.
    assert tp.ones(3, dtype=tp.int32).mean().dtype == tp.float32
    assert (tp.ones(3, dtype=tp.int32) / tp.ones(3, dtype=tp.int32)).dtype == tp.float32


def test_creation_like_preserves_dtype():
    source = tp.ones((2, 3), dtype=tp.int16)
    assert tp.zeros_like(source).dtype == tp.int16
    assert tp.ones_like(source).dtype == tp.int16
    assert tp.empty_like(source).dtype == tp.int16
    assert source.clone().dtype == tp.int16
    assert source.detach().dtype == tp.int16


def test_dtype_itemsize_and_is_floating_point():
    assert tp.float16.itemsize == 2
    assert tp.float32.itemsize == 4
    assert tp.float64.itemsize == 8
    assert tp.int8.itemsize == 1
    assert tp.int64.itemsize == 8

    assert tp.ones(1, dtype=tp.float32).is_floating_point()
    assert tp.ones(1, dtype=tp.complex64).is_complex()
    assert not tp.ones(1, dtype=tp.int32).is_floating_point()


def test_numpy_roundtrip_preserves_dtype():
    for name in ("bool", "int8", "int16", "int32", "int64",
                 "float16", "float32", "float64", "complex64", "complex128"):
        numpy_dtype = np.dtype(name)
        tensor = tp.from_numpy(np.zeros((2,), dtype=numpy_dtype))
        assert str(tensor.dtype) == f"tensorplay.{name}"
        assert tensor.numpy().dtype == numpy_dtype
