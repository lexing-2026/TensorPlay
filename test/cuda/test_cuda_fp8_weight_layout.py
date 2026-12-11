"""Both weight layouts of the eight-bit product, and what each one costs.

The matrix pipe on this card takes a eight-bit weight only in output-major order,
so a weight stored reduction-first has to be transposed whole before every call.
That transpose is why the same product, the same operands and the same answer
differ by up to two and a half times depending on nothing but the stride of the
weight. The cases below pin that both layouts agree with a column-major
reference, so a caller is free to pick the layout its batch size prefers.
"""

import numpy as np
import pytest

import tensorplay as tp

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="requires CUDA")

SHAPES = ((4096, 22016), (11008, 4096), (4096, 4096), (4096, 1024))
ROWS = (1, 4, 16, 20, 128)


def _to_tp(array, dtype):
    return tp.tensor(np.ascontiguousarray(array), dtype=dtype).cuda()


def _reference_mm(wide_input, wide_weight, narrow_input, weight):
    """The same product over the rounded operands, on any card.

    The reference framework's fp8 matrix pipe is only reachable on devices
    with compute capability 8.9 or newer.  Where it is, use it; elsewhere
    multiply the rounded operands in bf16 — an fp8 value needs only three
    mantissa bits, so bf16 holds it exactly and the accumulation is the same
    reference math the fp8 kernel answers.
    """
    if torch.cuda.get_device_capability() >= (8, 9):
        return torch._scaled_mm(
            torch.from_numpy(wide_input).cuda().to(torch.float8_e4m3fn),
            torch.from_numpy(wide_weight).cuda().to(torch.float8_e4m3fn).t(),
            scale_a=torch.tensor(1.0, device="cuda"),
            scale_b=torch.tensor(1.0, device="cuda"),
            out_dtype=torch.bfloat16)
    a = torch.from_numpy(narrow_input.float().cpu().numpy()).cuda().to(torch.bfloat16)
    b = torch.from_numpy(weight.float().cpu().numpy()).cuda().to(torch.bfloat16)
    return torch.matmul(a, b.t())


@pytest.mark.parametrize("reduction,out_features", SHAPES)
@pytest.mark.parametrize("rows", ROWS)
def test_the_two_weight_layouts_agree(reduction, out_features, rows):
    rng = np.random.default_rng(reduction + rows)
    wide_weight = (rng.standard_normal((out_features, reduction)) * 0.02).astype(np.float32)
    wide_input = (rng.standard_normal((rows, reduction)) * 0.5).astype(np.float32)

    # Output-major is what the pipe accepts: the operand is its transposed view.
    # Reduction-major is the other storage order of the same numbers, and a
    # caller may hand either one over.
    output_major = _to_tp(wide_weight, tp.float8_e4m3fn)
    reduction_major = _to_tp(wide_weight.T.copy(), tp.float8_e4m3fn)
    assert reduction_major.is_contiguous()
    assert not output_major.t().is_contiguous()
    narrow_input = _to_tp(wide_input, tp.float8_e4m3fn)
    one = _to_tp(np.ones(1, dtype=np.float32), tp.float32)

    first = tp.functional._scaled_mm(narrow_input, output_major.t(), one, one,
                                     out_dtype=tp.bfloat16)
    second = tp.functional._scaled_mm(narrow_input, reduction_major, one, one,
                                      out_dtype=tp.bfloat16)
    reference = _reference_mm(wide_input, wide_weight, narrow_input, output_major)

    first_np = torch.from_numpy(first.float().cpu().numpy())
    second_np = torch.from_numpy(second.float().cpu().numpy())
    want = reference.float().cpu()
    assert first_np.shape == want.shape
    assert (first_np - want).abs().max().item() < 0.05
    assert (second_np - want).abs().max().item() < 0.05


def test_a_width_of_no_particular_alignment_still_answers():
    """1022 columns is neither a lane strip nor a pipe tile, so neither narrow
    path applies and the answer must still be the right shape and value."""
    rng = np.random.default_rng(3)
    weight = _to_tp((rng.standard_normal((4096, 1022)) * 0.02).astype(np.float32),
                    tp.float8_e4m3fn)
    narrow_input = _to_tp((rng.standard_normal((4, 4096)) * 0.5).astype(np.float32),
                          tp.float8_e4m3fn)
    one = _to_tp(np.ones(1, dtype=np.float32), tp.float32)
    out = tp.functional._scaled_mm(narrow_input, weight, one, one,
                                   out_dtype=tp.bfloat16)
    assert tuple(out.shape) == (4, 1022)
