"""Nearest-neighbour upsampling, including the integer-scale fast paths.

A whole-number scale lets the kernel repeat one input value into a contiguous
run of outputs instead of looking the source index up per output element.  The
sizes below cover every scale the fast path accepts, a width whose run does not
divide the vector width (so the generic path answers), a scale that is not a
whole number, and each floating dtype.
"""

import pytest

import tensorplay as tp

torch = pytest.importorskip("torch")
import torch.nn.functional as torch_F  # noqa: E402

from tensorplay.testing._internal.reference import (  # noqa: E402
    assert_reference_close,
)

pytestmark = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="requires CUDA")

DTYPE = {
    torch.float32: tp.float32,
    torch.float16: tp.float16,
    torch.bfloat16: tp.bfloat16,
    torch.float64: tp.float64,
}

DTYPE_PARAMS = [
    pytest.param(torch.float32, id="f32"),
    pytest.param(torch.float16, id="f16"),
    pytest.param(torch.bfloat16, id="bf16"),
    pytest.param(torch.float64, id="f64"),
]


def to_tp(reference):
    data = reference.detach().to(torch.float32).cpu().numpy()
    return tp.tensor(data, dtype=DTYPE[reference.dtype], device="cuda")


def check_close(got, want, msg):
    """Compare through float32: numpy has no bfloat16 to convert the reference."""
    assert_reference_close(got.float(), want.float(), rtol=0, atol=0, msg=msg)


SIZES = (
    ((2, 3, 8, 8), (16, 16)),
    ((2, 3, 8, 8), (24, 24)),
    ((2, 3, 8, 8), (32, 32)),
    ((1, 2, 8, 8), (16, 24)),
    ((1, 2, 8, 8), (24, 16)),
    ((1, 1, 5, 7), (10, 21)),
    ((1, 1, 7, 9), (13, 11)),
    ((3, 1, 16, 16), (8, 8)),
)


@pytest.mark.parametrize("dtype", DTYPE_PARAMS)
@pytest.mark.parametrize("shape,size", SIZES)
def test_interpolate_nearest_matches_reference(shape, size, dtype):
    reference = torch.randn(*shape, dtype=torch.float32).to(dtype)
    got = tp.nn.functional.interpolate(to_tp(reference), size=size,
                                       mode="nearest")
    want = torch_F.interpolate(reference, size=size, mode="nearest")
    check_close(got, want, f"{shape}->{size} {dtype}")


@pytest.mark.parametrize("dtype", DTYPE_PARAMS)
def test_interpolate_nearest_exact_halves(dtype):
    reference = torch.randn(1, 2, 6, 10, dtype=torch.float32).to(dtype)
    got = tp.nn.functional.interpolate(to_tp(reference), size=(13, 17),
                                       mode="nearest")
    want = torch_F.interpolate(reference, size=(13, 17), mode="nearest")
    check_close(got, want, f"ragged size {dtype}")

    got = tp.nn.functional.interpolate(to_tp(reference), size=(3, 5),
                                       mode="nearest")
    want = torch_F.interpolate(reference, size=(3, 5), mode="nearest")
    check_close(got, want, f"downsample {dtype}")


def test_interpolate_nearest_reads_a_non_contiguous_plane():
    full = torch.randn(1, 2, 8, 8, 2, dtype=torch.float32)
    got = tp.nn.functional.interpolate(to_tp(full)[..., 0].contiguous(),
                                       size=(16, 16), mode="nearest")
    want = torch_F.interpolate(full[..., 0], size=(16, 16), mode="nearest")
    check_close(got, want, "non-contiguous")


@pytest.mark.parametrize("dtype", DTYPE_PARAMS)
@pytest.mark.parametrize("scale", (2, 3, 4, 1.5, 2.5))
def test_interpolate_nearest_with_an_explicit_scale_factor(scale, dtype):
    """A scale factor must sample the same source pixels as a target size.

    A whole-number factor selects the repeated-run kernels, which only hold
    when the factor is exactly output/input; a fractional one has to stay on
    the general path, where the factor is inverted for the source index.
    """
    reference = torch.randn(1, 2, 8, 8, dtype=torch.float32).to(dtype)
    got = tp.nn.functional.interpolate(to_tp(reference), scale_factor=scale,
                                       mode="nearest")
    want = torch_F.interpolate(reference, scale_factor=scale, mode="nearest")
    check_close(got, want, f"scale_factor={scale} {dtype}")

    source = reference.detach().clone().requires_grad_(True)
    upstream = torch.randn(want.shape, dtype=torch.float32).to(dtype)
    torch_F.interpolate(source, scale_factor=scale,
                        mode="nearest").backward(upstream)
    ours = to_tp(reference)
    ours.requires_grad_(True)
    tp.nn.functional.interpolate(ours, scale_factor=scale,
                                 mode="nearest").backward(to_tp(upstream))
    check_close(ours.grad, source.grad, f"scale_factor={scale} gradient {dtype}")
