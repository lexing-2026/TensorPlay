"""Shape coverage for the plane-wide pool and the reduced squared loss.

Both operators turn a whole plane into one number, and the CUDA kernel gives
that reduction to a block: a block owns a stretch of the plane and the
stretches are folded afterwards once the plane is long enough to need them.
The cases below pin the value along every path that choice creates -- one
block per plane, a plane split across blocks, a last stretch whose length is
not a whole number of wide loads, a plane shorter than one wide load, and
operands that arrive non-contiguous.
"""

import warnings

import numpy as np
import pytest

import tensorplay as tp

torch = pytest.importorskip("torch")
import torch.nn.functional as torch_F  # noqa: E402

from tensorplay.testing._internal.reference import (  # noqa: E402
    assert_reference_close,
    to_numpy,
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
    """Hand a reference tensor to the native runtime at the same width."""
    data = reference.detach().to(torch.float32).cpu().numpy()
    return tp.tensor(data, dtype=DTYPE[reference.dtype], device="cuda")


def check_close(got, want, msg):
    """Compare through float32: numpy has no bfloat16 to convert the reference."""
    assert_reference_close(got.float(), want.float(), rtol=2e-2, atol=2e-3,
                           msg=msg)


POOL_CASES = (
    ((16, 128, 56, 56), (1, 1)),    # a short plane, one block each
    ((1, 3, 1024, 1024), (1, 1)),   # few long planes, split across blocks
    ((1, 1, 2048, 2048), (1, 1)),   # a single plane, split across blocks
    ((1, 2, 300, 301), (1, 1)),     # a split whose last stretch is ragged
    ((2, 5, 7, 7), (1, 1)),         # an odd plane length
    ((3, 2, 1, 1), (1, 1)),         # a plane shorter than one wide load
    ((2, 3, 33, 17), (1, 1)),       # an unsplit plane of an awkward size
    ((2, 3, 56, 56), (7, 5)),       # a window smaller than the plane
    ((1, 2, 12, 12), (5, 1)),       # a ragged window
)


@pytest.mark.parametrize("dtype", DTYPE_PARAMS)
@pytest.mark.parametrize("shape,out_size", POOL_CASES)
def test_adaptive_avg_pool2d_matches_reference(shape, out_size, dtype):
    reference = torch.randn(*shape, dtype=torch.float32).to(dtype)
    got = tp.nn.functional.adaptive_avg_pool2d(to_tp(reference), out_size)
    want = torch_F.adaptive_avg_pool2d(reference, out_size)
    check_close(got, want, f"{shape}->{out_size} {dtype}")


def test_adaptive_avg_pool2d_reads_a_non_contiguous_plane():
    full = torch.randn(16, 64, 64, 2, dtype=torch.float32)
    got = tp.nn.functional.adaptive_avg_pool2d(to_tp(full)[..., 0], (1, 1))
    want = torch_F.adaptive_avg_pool2d(full[..., 0], (1, 1))
    assert_reference_close(got, want, rtol=1e-2, atol=1e-4)


def test_adaptive_avg_pool2d_accepts_a_three_dimensional_input():
    reference = torch.randn(2, 96, 96, dtype=torch.float32)
    got = tp.nn.functional.adaptive_avg_pool2d(to_tp(reference), (1, 1))
    want = torch_F.adaptive_avg_pool2d(reference, (1, 1))
    assert_reference_close(got, want, rtol=1e-2, atol=1e-4)


MSE_CASES = (
    ((4096, 4096), "mean"),      # wide loads over a plane that fits in cache
    ((1000003,), "sum"),         # a ragged tail after the wide loads
    ((3, 5), "mean"),            # shorter than one wide load
    ((1,), "mean"),              # a single element
    ((0, 7), "mean"),            # nothing to average
    ((0, 7), "sum"),             # nothing to add
    ((8192, 33), "sum"),
)


@pytest.mark.parametrize("dtype", DTYPE_PARAMS)
@pytest.mark.parametrize("shape,reduction", MSE_CASES)
def test_mse_loss_matches_reference(shape, reduction, dtype):
    left = torch.randn(*shape, dtype=torch.float32).to(dtype)
    right = torch.randn(*shape, dtype=torch.float32).to(dtype)
    got = tp.nn.functional.mse_loss(to_tp(left), to_tp(right), reduction)
    want = torch_F.mse_loss(left, right, reduction=reduction)
    if want.numel() and bool(torch.isnan(want).all()):
        # An average over no elements has no answer; both sides say so.
        assert np.isnan(to_numpy(got)).all()
        return
    check_close(got, want, f"{shape} {reduction} {dtype}")


def test_mse_loss_broadcasts_when_the_operands_differ_in_shape():
    left = torch.randn(64, 128, dtype=torch.float32)
    right = torch.randn(1, 128, dtype=torch.float32)
    got = tp.nn.functional.mse_loss(to_tp(left), to_tp(right), "mean")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        want = torch_F.mse_loss(left, right, reduction="mean")
    check_close(got, want, "broadcast")


def test_mse_loss_reads_a_non_contiguous_operand():
    left = torch.randn(128, 64, dtype=torch.float32)
    right = torch.randn(64, 128, dtype=torch.float32)
    got = tp.nn.functional.mse_loss(to_tp(left).t(), to_tp(right), "sum")
    want = torch_F.mse_loss(left.t(), right, reduction="sum")
    check_close(got, want, "transposed")
