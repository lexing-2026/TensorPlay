"""Quantized operators and their lowering paths.

Quantization is observed at the point the compiler sees the operators: the
conversions and the packed-weight matrix multiplies carry real kernels, so
they lower through the framework fallback and must reproduce what the weights
they were handed stand for.
"""

import numpy as np
import pytest
import tensorplay as tp

from tensorplay.functional import (
    _dyn_quant_matmul_4bit,
    _dyn_quant_pack_4bit_weight,
    _weight_int4pack_mm_for_cpu,
    _weight_int8pack_mm,
)


def _compile_and_call(fn, *args):
    return tp.compile(fn, strict_native=True)(*args)


def _group_quantize_symmetric(weight, block_size, bits=4):
    """Weight ``[K, N]`` as nibble codes ``[N, K/2]`` and scales ``[N, K/block]``.

    Quantization runs on the transposed weight, one block of a row at a time,
    so every block carries the largest magnitude it holds.  The offset is a
    half step above the code count because the codes are stored unsigned and
    read back as ``code - 8``; truncating rather than rounding is what keeps
    the largest magnitude in a block inside the top code.
    """

    transposed = np.ascontiguousarray(weight.T, dtype=np.float32)
    out_features, in_features = transposed.shape
    blocks = transposed.reshape(out_features, in_features // block_size, block_size)
    max_abs = np.abs(blocks).max(axis=2, keepdims=True)
    largest = 2 ** (bits - 1) - 1
    scales = np.maximum(max_abs, np.finfo(np.float32).eps) / largest
    codes = np.clip(np.trunc(blocks / scales + 8.5), 0, 2**bits - 1)
    codes = codes.astype(np.int8).reshape(out_features, in_features)
    packed = (codes[:, 1::2] << 4 | codes[:, ::2]).astype(np.uint8)
    return packed, scales.reshape(out_features, in_features // block_size).astype(
        np.float32
    )


def test_quantize_then_dequantize_matches_eager():
    tp.manual_seed(0)

    def fn(x, scale, zero_point):
        quantized = tp.quantize_per_tensor(x, scale, zero_point, tp.qint8)
        return tp.dequantize(quantized)

    x = tp.randn(4, 8)
    scale, zero_point = 0.05, 3
    expected = fn(x, scale, zero_point)
    result = _compile_and_call(fn, x, scale, zero_point)

    assert result.shape == expected.shape
    assert tp.allclose(result, expected, atol=1e-6)


def test_int4_weight_only_cpu_matmul_matches_eager():
    tp.manual_seed(0)
    from tensorplay.ao.quantization.int4_weight_only import _pack_int4_weight

    groupsize = 32
    # The packing requires output channels divisible by sixteen and an even
    # feature count.
    weight = tp.randn(16, 64)
    packed, scale_zero = _pack_int4_weight(weight, groupsize)
    x = tp.randn(2, 64)

    def fn(x, packed, scale_zero):
        return _weight_int4pack_mm_for_cpu(x, packed, groupsize, scale_zero)

    expected = fn(x, packed, scale_zero)
    result = _compile_and_call(fn, x, packed, scale_zero)

    assert result.shape == (2, 16)
    assert tp.allclose(result, expected, atol=1e-6)


def test_int8_weight_pack_matmul_matches_dequantized_reference():
    weight_codes = tp.tensor([[1.0, -2.0], [3.0, 4.0]])
    weight = tp.quantize_per_tensor(weight_codes, 1.0, 0, tp.qint8)
    # One row more than there are scales, so a scale applied down the columns
    # and a scale applied across them cannot be mistaken for each other.
    x = tp.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    scales = tp.tensor([1.0, 2.0])

    expected = tp.matmul(x, tp.dequantize(weight).transpose(0, 1)) * scales
    result = _weight_int8pack_mm(x, weight, scales)
    assert result.shape == (3, 2)
    assert tp.allclose(result, expected)


def test_dynamic_quant_matmul_4bit_matches_the_dense_product():
    block_size, in_features, out_features, rows = 32, 64, 256, 2
    rng = np.random.RandomState(1)
    activation = rng.rand(rows, in_features).astype(np.float32)
    dense = rng.rand(in_features, out_features).astype(np.float32)
    codes, scales = _group_quantize_symmetric(dense, block_size)
    packed = _dyn_quant_pack_4bit_weight(
        tp.tensor(codes), tp.tensor(scales), None, block_size, in_features, out_features
    )

    result = _compile_and_call(
        lambda inp, weights: _dyn_quant_matmul_4bit(
            inp, weights, block_size, in_features, out_features
        ),
        tp.tensor(activation),
        packed,
    )

    reference = activation @ dense
    relative = np.abs(result.numpy() - reference) / np.abs(reference)
    # Four-bit codes are asked to reproduce the product, not the weight: what
    # is asserted is the error a block of sixteen levels allows.
    assert relative.mean() < 0.05
    assert relative.max() < 0.06


def test_dynamic_quant_pack_4bit_weight_lays_out_codes_scales_and_bias():
    block_size, in_features, out_features = 32, 64, 24
    rng = np.random.RandomState(2)
    activation = rng.rand(2, in_features).astype(np.float32)
    dense = rng.rand(in_features, out_features).astype(np.float32)
    bias = rng.rand(out_features).astype(np.float32)
    codes, scales = _group_quantize_symmetric(dense, block_size)
    groups = in_features // block_size

    weights_only = _dyn_quant_pack_4bit_weight(
        tp.tensor(codes), tp.tensor(scales), None, block_size, in_features, out_features
    )
    with_bias = _dyn_quant_pack_4bit_weight(
        tp.tensor(codes),
        tp.tensor(scales),
        tp.tensor(bias),
        block_size,
        in_features,
        out_features,
    )

    assert weights_only.numel() == out_features * in_features // 2 + out_features * groups
    assert with_bias.numel() == weights_only.numel() + out_features
    assert weights_only.dtype == tp.float32

    fn = lambda inp, weights: _dyn_quant_matmul_4bit(
        inp, weights, block_size, in_features, out_features
    )
    without = _compile_and_call(fn, tp.tensor(activation), weights_only)
    shifted = _compile_and_call(fn, tp.tensor(activation), with_bias)
    assert tp.allclose(shifted, without + tp.tensor(bias), atol=1e-4)
