"""Quantized collectives used by communication hooks.

On a one-rank group the quantized collective still converts to half precision
and back, so the round trip exposes the clamping and loss scaling.
"""

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed.algorithms._quantization import quantization as quant


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


# --- quantisation types ----------------------------------------------------


def test_the_quantisation_types_are_fp16_and_bfp16():
    assert [kind.value for kind in quant.DQuantType] == ["fp16", "bfp16"]
    assert str(quant.DQuantType.FP16) == "fp16"
    assert str(quant.DQuantType.BFP16) == "bfp16"


# --- single tensors --------------------------------------------------------


def test_fp16_quantisation_clamps_to_the_half_range():
    value = tp.tensor([1.0, 70000.0, -70000.0], dtype=tp.float32)

    quantized = quant._quantize_tensor(value, quant.DQuantType.FP16)

    assert quantized.dtype == tp.float16
    assert quantized.tolist() == [1.0, 65504.0, -65504.0]


def test_bfp16_quantisation_keeps_the_exponent_range():
    value = tp.tensor([1.0, 65536.0], dtype=tp.float32)

    quantized = quant._quantize_tensor(value, quant.DQuantType.BFP16)

    assert quantized.dtype == tp.bfloat16
    assert quantized.tolist() == [1.0, 65536.0]


def test_quantisation_requires_a_tensor():
    with pytest.raises(TypeError, match="expects a tensor"):
        quant._quantize_tensor(3, quant.DQuantType.FP16)


def test_an_unknown_quantisation_type_is_rejected():
    with pytest.raises(ValueError, match="unsupported quantization type"):
        quant._quantize_tensor(tp.ones(2), "int8")


# --- tensor lists ----------------------------------------------------------


def test_every_tensor_in_a_list_is_quantised():
    values = [tp.tensor([1.0, 2.0]), tp.tensor([3.0, 4.0])]

    quantized = quant._quantize_tensor_list(values, quant.DQuantType.FP16)

    assert [value.dtype for value in quantized] == [tp.float16, tp.float16]


def test_a_plain_sequence_is_not_a_tensor_list():
    with pytest.raises(TypeError, match="list of tensors"):
        quant._quantize_tensor_list((tp.ones(2),), quant.DQuantType.FP16)


# --- dequantisation --------------------------------------------------------


def test_dequantisation_returns_float32():
    value = tp.tensor([1.0, 2.0], dtype=tp.float16)

    restored = quant._dequantize_tensor(value, quant.DQuantType.FP16)

    assert restored.dtype == tp.float32
    assert restored.tolist() == [1.0, 2.0]


def test_a_quantisation_loss_divides_the_restored_value():
    value = tp.tensor([1.0], dtype=tp.float16)

    assert quant._dequantize_tensor(value, quant.DQuantType.FP16, 0.5).tolist() == [2.0]


def test_dequantisation_requires_a_tensor():
    with pytest.raises(TypeError, match="expects a tensor"):
        quant._dequantize_tensor(3, quant.DQuantType.FP16)


# --- wrapped collectives ---------------------------------------------------


def test_a_wrapped_gather_restores_the_source_value():
    output = [tp.zeros(2)]
    source = tp.tensor([1.0, 2.0])

    wrapped = quant.auto_quantize(dist.all_gather, quant.DQuantType.FP16)
    result = wrapped(output, source)

    assert result is None
    assert output[0].tolist() == [1.0, 2.0]


def test_a_wrapped_all_to_all_restores_the_source_value():
    output = [tp.zeros(2)]
    source = [tp.tensor([1.0, 2.0])]

    wrapped = quant.auto_quantize(dist.all_to_all, quant.DQuantType.FP16)
    wrapped(output, source)

    assert output[0].tolist() == [1.0, 2.0]


def test_a_wrapped_collective_keeps_its_name():
    wrapped = quant.auto_quantize(dist.all_gather, quant.DQuantType.FP16)

    assert wrapped.__name__ == dist.all_gather.__name__


def test_async_quantised_communication_is_rejected():
    wrapped = quant.auto_quantize(dist.all_gather, quant.DQuantType.FP16)

    with pytest.raises(RuntimeError, match="does not support async"):
        wrapped([tp.zeros(2)], tp.ones(2), async_op=True)


def test_an_unwrapped_collective_is_rejected():
    wrapped = quant.auto_quantize(dist.all_reduce, quant.DQuantType.FP16)

    with pytest.raises(RuntimeError, match="does not support"):
        wrapped(tp.ones(2))
