"""Shape coverage for the two narrow weight-only products.

Both paths keep the weight in its stored width and decode it where it is used,
because at a small batch the call is bound by weight bytes rather than by
arithmetic.  That puts assumptions in the kernels that a square benchmark never
exercises:

* the strip of columns a lane owns is four wide, so an output width that is not
  a multiple of four, or whose last strip is partial, walks off the end of a row
  unless the lane is told to sit out;
* the partial sums meet in a shared buffer that the whole block helps clear, so
  a lane that leaves the block early can leave another lane's columns uncleared.

The cases below pin both on widths that are whole, ragged by four, and ragged
inside a strip, with batch sizes on either side of the point where the narrow
path declines and the library call underneath takes over.

The four-bit path fixes its packed row stride to sixteen bytes, so its reduction
has to be a multiple of thirty-two; a reduction that only satisfies the scale
block size has to be refused at packing time rather than accepted and read at a
shifted address.
"""

import numpy as np
import pytest

import tensorplay as tp

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="requires CUDA")

EIGHT_BIT = {
    "e4m3": (torch.float8_e4m3fn, tp.float8_e4m3fn),
    "e5m2": (torch.float8_e5m2, tp.float8_e5m2),
}

OUT_WIDTHS = (128, 130, 132, 256, 512, 1000, 4096)
BATCHES = (1, 2, 3, 5, 8, 9, 16, 17, 31)


def to_tp(reference, dtype):
    """Hand a reference tensor to the native runtime at the same width."""
    return tp.tensor(reference.detach().float().cpu().numpy(), dtype=dtype,
                     device="cuda")


def to_float(t):
    """Read a result back as float32, whichever framework produced it."""
    return t.detach().cpu().float().numpy()


def exact_product(activation, weight):
    """The decoded product in fp32, which is the value the kernel approximates."""
    return to_float(activation.float() @ weight.float().t())


def relative_l2(got, want):
    got = np.asarray(got, dtype=np.float64).reshape(-1)
    want = np.asarray(want, dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


def eight_bit_product(activation, weight, activation_format, weight_format,
                      out_dtype=tp.bfloat16):
    """One narrow-batch product: activation is ``[batch, k]``, weight ``[n, k]``."""
    scale = tp.ones(1, dtype=tp.float32, device="cuda")
    return tp.functional._scaled_mm(
        to_tp(activation, EIGHT_BIT[activation_format][1]),
        to_tp(weight.t().contiguous(), EIGHT_BIT[weight_format][1]),
        scale, scale, out_dtype=out_dtype)


@pytest.mark.parametrize("out_dtype", [tp.bfloat16, tp.float16],
                         ids=["bf16", "f16"])
@pytest.mark.parametrize("weight_format", ["e4m3", "e5m2"])
@pytest.mark.parametrize("activation_format", ["e4m3", "e5m2"])
@pytest.mark.parametrize("out_features", OUT_WIDTHS)
@pytest.mark.parametrize("batch", BATCHES)
def test_eight_bit_weight_product(batch, out_features, activation_format,
                                  weight_format, out_dtype):
    if activation_format == "e5m2" and weight_format == "e5m2":
        pytest.skip("one operand at most may be e5m2")
    reduction = 300 if out_features == 1000 else 4096
    activation = (torch.randn(batch, reduction, device="cuda") * 0.5).to(
        EIGHT_BIT[activation_format][0])
    weight = (torch.randn(out_features, reduction, device="cuda") * 0.5).to(
        EIGHT_BIT[weight_format][0])
    got = to_float(eight_bit_product(activation, weight, activation_format,
                                     weight_format, out_dtype))
    error = relative_l2(got, exact_product(activation, weight))
    assert error < 0.01, (
        f"{batch}x{reduction} by {reduction}x{out_features} "
        f"{activation_format}/{weight_format}: relative error {error:.4f}")


@pytest.mark.parametrize("out_features", [130, 132, 1000])
@pytest.mark.parametrize("batch", [1, 8])
def test_eight_bit_partial_strip_matches_a_whole_one(batch, out_features):
    """A ragged width must not disturb the columns that fit a whole strip.

    The last strip of the output is partial and the lanes covering the part past
    the width leave the walk.  Every column before them has to come out as it
    does on a width that ends on a strip boundary, which is the property that
    failed while such a lane left the block before the shared sum was cleared.
    """
    reduction = 4096
    whole_width = (out_features // 128) * 128
    activation = (torch.randn(batch, reduction, device="cuda") * 0.5).to(
        torch.float8_e4m3fn)
    weight = (torch.randn(out_features, reduction, device="cuda") * 0.5).to(
        torch.float8_e4m3fn)
    ragged = to_float(eight_bit_product(activation, weight, "e4m3", "e4m3"))
    whole = to_float(eight_bit_product(activation, weight[:whole_width], "e4m3",
                                       "e4m3"))
    error = relative_l2(ragged[:, :whole_width], whole)
    assert error < 0.01, f"{whole_width} of {out_features}: {error:.4f}"


def test_eight_bit_width_that_is_not_a_multiple_of_four():
    """The per-lane weight read is four bytes wide, so it must not run one past
    a row whose width is not a multiple of four."""
    activation = (torch.randn(1, 300, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    weight = (torch.randn(130, 300, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    got = to_float(eight_bit_product(activation, weight, "e4m3", "e4m3"))
    error = relative_l2(got, exact_product(activation, weight))
    assert error < 0.01


def test_eight_bit_rejects_two_e5m2_operands():
    activation = (torch.randn(1, 4096, device="cuda") * 0.5).to(
        torch.float8_e5m2)
    weight = (torch.randn(128, 4096, device="cuda") * 0.5).to(torch.float8_e5m2)
    with pytest.raises(Exception):
        eight_bit_product(activation, weight, "e5m2", "e5m2")


FOUR_BIT_CASES = (
    (1, 256, 128),     # the narrowest shape the path accepts
    (2, 4096, 130),    # a width that ends inside a strip
    (4, 11008, 1000),  # the intermediate width of a decoder block
    (8, 4096, 4096),
    (12, 11008, 128),
    (16, 4096, 1000),  # the widest batch the path accepts
)


@pytest.mark.parametrize("batch,reduction,out_features", FOUR_BIT_CASES)
def test_four_bit_weight_product(batch, reduction, out_features):
    from tensorplay import nvfp4

    weight = torch.randn(out_features, reduction, device="cuda") * 0.3
    activation = torch.randn(batch, reduction, device="cuda") * 0.5
    packed, block_scales, global_scale = nvfp4.pack_weight(weight)
    got = to_float(nvfp4.gemv(to_tp(activation, tp.bfloat16), packed,
                               block_scales, global_scale))
    decoded = np.asarray(nvfp4.unpack_weight(packed, block_scales, global_scale),
                         dtype=np.float32)
    want = (activation.cpu().numpy().astype(np.float64)
            @ decoded.T.astype(np.float64))
    error = relative_l2(got, want)
    assert error < 0.01, f"{batch}x{reduction} by {reduction}x{out_features}"


def test_four_bit_packing_refuses_a_reduction_it_cannot_align():
    """The packer has to agree with the kernel about the row stride: a reduction
    of 1040 satisfies the scale block but not the sixteen-byte span."""
    from tensorplay import nvfp4

    with pytest.raises(ValueError):
        nvfp4.pack_weight(torch.randn(64, 1040))


def test_four_bit_product_refuses_more_rows_than_it_holds():
    from tensorplay import nvfp4

    weight = torch.randn(128, 4096, device="cuda") * 0.3
    packed, block_scales, global_scale = nvfp4.pack_weight(weight)
    activation = tp.tensor(np.zeros((17, 4096), dtype=np.float32),
                           dtype=tp.bfloat16, device="cuda")
    with pytest.raises(Exception):
        nvfp4.gemv(activation, packed, block_scales, global_scale)
