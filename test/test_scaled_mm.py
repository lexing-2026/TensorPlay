import numpy as np
import pytest

import tensorplay as tp
import tensorplay.nn.functional as F


def _make_fp8_pair(M, K, N, seed=0, dtype_a=tp.float8_e4m3fn, dtype_b=tp.float8_e4m3fn,
                   col_major_b=True, device="cpu"):
    rng = np.random.RandomState(seed)
    a_np = (rng.randn(M, K) * 0.5).astype(np.float32)
    b_np = (rng.randn(K, N) * 0.5).astype(np.float32)
    a = tp.tensor(a_np, device=device).to(dtype_a)
    b_raw = tp.tensor(b_np, device=device).to(dtype_b)
    b = b_raw.t().contiguous().t() if col_major_b else b_raw.contiguous()
    return a, b


def _ref_mm(a, b, scale_a, scale_b, bias=None, scale_result=None, out_dtype=None):
    a_f = a.to(tp.float32)
    b_f = b.to(tp.float32)
    sa = scale_a.to(tp.float32)
    sb = scale_b.to(tp.float32)
    if sa.numel() == 1:
        a_f = a_f * sa.reshape(())
    else:
        a_f = a_f * sa
    if sb.numel() == 1:
        b_f = b_f * sb.reshape(())
    else:
        b_f = b_f * sb
    res = a_f @ b_f
    if bias is not None:
        res = res + bias.to(tp.float32)
    target_dtype = out_dtype if out_dtype is not None else a.dtype
    if target_dtype in (tp.float8_e4m3fn, tp.float8_e5m2) and scale_result is not None:
        res = res * scale_result.to(tp.float32).reshape(())
    return res.to(target_dtype)


@pytest.mark.parametrize("out_dtype", [tp.float32, tp.bfloat16, tp.float16, tp.float8_e4m3fn])
def test_scaled_mm_cpu_tensorwise(out_dtype):
    a, b = _make_fp8_pair(16, 32, 16, seed=1, device="cpu")
    scale_a = tp.tensor([1.5], dtype=tp.float32)
    scale_b = tp.tensor([0.75], dtype=tp.float32)
    got = tp._scaled_mm(a, b, scale_a, scale_b, out_dtype=out_dtype)
    expected = _ref_mm(a, b, scale_a, scale_b, out_dtype=out_dtype)
    assert got.dtype == out_dtype
    assert got.shape == (16, 16)
    np.testing.assert_allclose(
        got.to(tp.float32).numpy(),
        expected.to(tp.float32).numpy(),
        rtol=1e-2,
        atol=1e-2,
    )


def test_scaled_mm_cpu_rowwise_and_out_variant():
    M, K, N = 12, 32, 20
    a, b = _make_fp8_pair(M, K, N, seed=2, dtype_b=tp.float8_e5m2, device="cpu")
    rng = np.random.RandomState(20)
    scale_a = tp.tensor((rng.rand(M, 1) + 0.5).astype(np.float32))
    scale_b = tp.tensor((rng.rand(1, N) + 0.5).astype(np.float32))
    bias = tp.tensor(rng.randn(N).astype(np.float32)).to(tp.bfloat16)

    out = tp.empty((1,), dtype=tp.bfloat16)
    ret = tp._scaled_mm(a, b, scale_a, scale_b, bias=bias, out_dtype=tp.bfloat16, out=out)
    expected = _ref_mm(a, b, scale_a, scale_b, bias=bias, out_dtype=tp.bfloat16)
    assert ret.shape == (M, N)
    assert out.shape == (M, N)
    np.testing.assert_allclose(
        out.to(tp.float32).numpy(),
        expected.to(tp.float32).numpy(),
        rtol=2e-2,
        atol=2e-2,
    )


def test_scaled_mm_cpu_scale_result_and_zero_dims():
    a, b = _make_fp8_pair(16, 16, 16, seed=3, device="cpu")
    one = tp.tensor([1.0], dtype=tp.float32)
    scale_res = tp.tensor([0.5], dtype=tp.float32)

    fp8_out = tp._scaled_mm(a, b, one, one, scale_result=scale_res, out_dtype=tp.float8_e4m3fn)
    expected_fp8 = _ref_mm(a, b, one, one, scale_result=scale_res, out_dtype=tp.float8_e4m3fn)
    np.testing.assert_allclose(
        fp8_out.to(tp.float32).numpy(),
        expected_fp8.to(tp.float32).numpy(),
        rtol=1e-2,
        atol=1e-2,
    )

    # scale_result is ignored for high-precision outputs
    bf16_scaled = tp._scaled_mm(a, b, one, one, scale_result=scale_res, out_dtype=tp.bfloat16)
    bf16_unscaled = tp._scaled_mm(a, b, one, one, out_dtype=tp.bfloat16)
    np.testing.assert_array_equal(
        bf16_scaled.to(tp.float32).numpy(),
        bf16_unscaled.to(tp.float32).numpy(),
    )

    # Zero contraction dimension produces zeros
    a0 = tp.empty((4, 0), dtype=tp.float8_e4m3fn)
    b0 = tp.empty((0, 8), dtype=tp.float8_e4m3fn)
    z = tp._scaled_mm(a0, b0, one, one, out_dtype=tp.float32)
    assert z.shape == (4, 8)
    np.testing.assert_array_equal(z.numpy(), np.zeros((4, 8), dtype=np.float32))


def test_scaled_mm_cpu_validation_errors():
    a, b = _make_fp8_pair(8, 16, 8, seed=4, device="cpu")
    one = tp.tensor([1.0], dtype=tp.float32)

    with pytest.raises((RuntimeError, ValueError)):
        tp._scaled_mm(a.to(tp.float32), b, one, one, out_dtype=tp.float32)
    with pytest.raises((RuntimeError, ValueError)):
        tp._scaled_mm(a, b, one.to(tp.float16), one, out_dtype=tp.float32)
    with pytest.raises((RuntimeError, ValueError)):
        out = tp.empty((8, 8), dtype=tp.float16)
        tp._scaled_mm(a, b, one, one, out_dtype=tp.float32, out=out)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("out_dtype", [tp.float32, tp.bfloat16, tp.float16, tp.float8_e4m3fn])
@pytest.mark.parametrize("col_major_b", [True, False])
def test_scaled_mm_cuda_tensorwise(out_dtype, col_major_b):
    a, b = _make_fp8_pair(32, 64, 48, seed=10, col_major_b=col_major_b, device="cuda")
    scale_a = tp.tensor([1.25], dtype=tp.float32, device="cuda")
    scale_b = tp.tensor([0.5], dtype=tp.float32, device="cuda")

    got = tp._scaled_mm(a, b, scale_a, scale_b, out_dtype=out_dtype, use_fast_accum=True)
    expected = _ref_mm(a, b, scale_a, scale_b, out_dtype=out_dtype)
    assert got.device.type == "cuda"
    assert got.dtype == out_dtype
    assert got.shape == (32, 48)
    np.testing.assert_allclose(
        got.to(tp.float32).cpu().numpy(),
        expected.to(tp.float32).cpu().numpy(),
        rtol=5e-2,
        atol=5e-2,
    )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_scaled_mm_cuda_rowwise_bias_scale_result_and_out():
    M, K, N = 32, 64, 32
    a, b = _make_fp8_pair(M, K, N, seed=11, dtype_b=tp.float8_e5m2, device="cuda")
    rng = np.random.RandomState(11)
    scale_a = tp.tensor((rng.rand(M, 1) + 0.5).astype(np.float32), device="cuda")
    scale_b = tp.tensor((rng.rand(1, N) + 0.5).astype(np.float32), device="cuda")
    bias = tp.tensor(rng.randn(N).astype(np.float32), device="cuda").to(tp.bfloat16)

    out = tp.empty((1,), dtype=tp.bfloat16, device="cuda")
    tp._scaled_mm(a, b, scale_a, scale_b, bias=bias, out_dtype=tp.bfloat16, out=out)
    expected = _ref_mm(a, b, scale_a, scale_b, bias=bias, out_dtype=tp.bfloat16)
    assert out.shape == (M, N)
    np.testing.assert_allclose(
        out.to(tp.float32).cpu().numpy(),
        expected.to(tp.float32).cpu().numpy(),
        rtol=5e-2,
        atol=5e-2,
    )

    # scale_result applies to FP8 output and is ignored for bfloat16 output
    one = tp.tensor([1.0], dtype=tp.float32, device="cuda")
    scale_res = tp.tensor([0.5], dtype=tp.float32, device="cuda")
    fp8_got = tp._scaled_mm(a, b, one, one, scale_result=scale_res, out_dtype=tp.float8_e4m3fn)
    fp8_exp = _ref_mm(a, b, one, one, scale_result=scale_res, out_dtype=tp.float8_e4m3fn)
    np.testing.assert_allclose(
        fp8_got.to(tp.float32).cpu().numpy(),
        fp8_exp.to(tp.float32).cpu().numpy(),
        rtol=5e-2,
        atol=5e-2,
    )

    bf16_scaled = tp._scaled_mm(a, b, one, one, scale_result=scale_res, out_dtype=tp.bfloat16)
    bf16_unscaled = tp._scaled_mm(a, b, one, one, out_dtype=tp.bfloat16)
    np.testing.assert_array_equal(
        bf16_scaled.to(tp.float32).cpu().numpy(),
        bf16_unscaled.to(tp.float32).cpu().numpy(),
    )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_scaled_mm_cuda_blockwise_and_errors():
    M, K, N = 128, 256, 128
    a, b = _make_fp8_pair(M, K, N, seed=12, device="cuda")
    rng = np.random.RandomState(12)
    scale_a = tp.tensor((rng.rand(M, K // 128) + 0.5).astype(np.float32), device="cuda")
    scale_b = tp.tensor((rng.rand(K // 128, N // 128) + 0.5).astype(np.float32), device="cuda")

    got = tp._scaled_mm(a, b, scale_a, scale_b, out_dtype=tp.bfloat16)
    assert got.shape == (M, N)
    assert got.dtype == tp.bfloat16

    # Reject e5m2 x e5m2 on CUDA
    a5, b5 = _make_fp8_pair(16, 16, 16, seed=13, dtype_a=tp.float8_e5m2,
                            dtype_b=tp.float8_e5m2, device="cuda")
    one = tp.tensor([1.0], dtype=tp.float32, device="cuda")
    with pytest.raises((RuntimeError, ValueError)):
        tp._scaled_mm(a5, b5, one, one, out_dtype=tp.bfloat16)

    # Reject bias with float32 output on CUDA
    bias_bf16 = tp.zeros((16,), dtype=tp.bfloat16, device="cuda")
    a4, b4 = _make_fp8_pair(16, 16, 16, seed=14, device="cuda")
    with pytest.raises(RuntimeError):
        tp._scaled_mm(a4, b4, one, one, bias=bias_bf16, out_dtype=tp.float32)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_functional_scaled_mm_cuda_fast_path():
    M, K, N = 32, 64, 32
    a, b = _make_fp8_pair(M, K, N, seed=15, device="cuda")
    sa = tp.tensor([2.0], dtype=tp.float32, device="cuda")
    sb = tp.tensor([0.25], dtype=tp.float32, device="cuda")
    bias = tp.tensor(np.linspace(-0.5, 0.5, N, dtype=np.float32), device="cuda").to(tp.bfloat16)

    got = F.scaled_mm(
        a, b, sa, F.ScalingType.TensorWise, sb, F.ScalingType.TensorWise,
        bias=bias, output_dtype=tp.bfloat16, use_fast_accum=True,
    )
    expected = _ref_mm(a, b, sa, sb, bias=bias, out_dtype=tp.bfloat16)
    assert got.device.type == "cuda"
    assert got.dtype == tp.bfloat16
    np.testing.assert_allclose(
        got.to(tp.float32).cpu().numpy(),
        expected.to(tp.float32).cpu().numpy(),
        rtol=5e-2,
        atol=5e-2,
    )
