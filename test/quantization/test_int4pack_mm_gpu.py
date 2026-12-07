import numpy as np
import pytest

import tensorplay as tp


pytestmark = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="CUDA required"
)


def _ref_int4_mm(x_np, w_codes_np, qsz_np, group_size):
    """Exact float32 reference: x @ ((codes - 8) * scale + zero).T."""
    n, k = w_codes_np.shape
    groups = k // group_size
    w_f = np.empty((n, k), dtype=np.float32)
    for g in range(groups):
        c0 = g * group_size
        c1 = c0 + group_size
        scale = qsz_np[g, :, 0:1]
        zero = qsz_np[g, :, 1:2]
        w_f[:, c0:c1] = (w_codes_np[:, c0:c1].astype(np.float32) - 8.0) * scale + zero
    return x_np.astype(np.float32) @ w_f.T


@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("inner", [2, 4, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
def test_weight_int4pack_mm_fused_tinygemm_matrix(dtype, inner, group_size):
    rng = np.random.RandomState(inner * 100 + group_size)
    m, n, k = 17, 64, max(256, inner * 16 * 2)
    x_np = (rng.randn(m, k) * 0.25).astype(np.float32)
    w_codes = rng.randint(0, 16, size=(n, k), dtype=np.int32)
    qsz_np = (rng.randn(k // group_size, n, 2) * 0.05).astype(np.float32)

    x = tp.tensor(x_np, device="cuda").to(dtype)
    packed = tp._C._convert_weight_to_int4pack(
        tp.tensor(w_codes, dtype=tp.int32, device="cuda"), inner
    )
    qsz = tp.tensor(qsz_np, device="cuda").to(dtype)

    out = tp._C._weight_int4pack_mm(x, packed, group_size, qsz)
    ref = _ref_int4_mm(
        x.to(tp.float32).cpu().numpy(),
        w_codes,
        qsz.to(tp.float32).cpu().numpy(),
        group_size,
    )
    assert out.dtype == dtype
    assert out.shape == (m, n)
    tol = 5e-2 if dtype == tp.bfloat16 else 2e-2
    np.testing.assert_allclose(
        out.to(tp.float32).cpu().numpy(), ref, rtol=tol, atol=tol
    )


@pytest.mark.parametrize("m", [1, 3, 15, 16, 64, 65, 130])
@pytest.mark.parametrize("inner", [2, 4, 8])
def test_weight_int4pack_mm_small_and_large_m_crossover(m, inner):
    rng = np.random.RandomState(m * 13 + inner)
    n, k, group_size = 64, 256, 64
    x_np = (rng.randn(m, k) * 0.25).astype(np.float32)
    w_codes = rng.randint(0, 16, size=(n, k), dtype=np.int32)
    qsz_np = (rng.randn(k // group_size, n, 2) * 0.05).astype(np.float32)

    x = tp.tensor(x_np, device="cuda").to(tp.bfloat16)
    packed = tp._C._convert_weight_to_int4pack(
        tp.tensor(w_codes, dtype=tp.int32, device="cuda"), inner
    )
    qsz = tp.tensor(qsz_np, device="cuda").to(tp.bfloat16)

    out = tp._C._weight_int4pack_mm(x, packed, group_size, qsz)
    ref = _ref_int4_mm(
        x.to(tp.float32).cpu().numpy(),
        w_codes,
        qsz.to(tp.float32).cpu().numpy(),
        group_size,
    )
    assert out.shape == (m, n)
    np.testing.assert_allclose(
        out.to(tp.float32).cpu().numpy(), ref, rtol=5e-2, atol=5e-2
    )


def test_weight_int4pack_mm_tinygemm_non_multiple_of_128_k_and_fp32_fallback():
    rng = np.random.RandomState(77)
    # K=192 exercises tinygemm main loop (128) + warp remainder (64)
    m, n, k, group_size, inner = 7, 32, 192, 64, 2
    x_np = (rng.randn(m, k) * 0.25).astype(np.float32)
    w_codes = rng.randint(0, 16, size=(n, k), dtype=np.int32)
    qsz_np = (rng.randn(k // group_size, n, 2) * 0.05).astype(np.float32)

    packed = tp._C._convert_weight_to_int4pack(
        tp.tensor(w_codes, dtype=tp.int32, device="cuda"), inner
    )
    for dtype, tol in [(tp.bfloat16, 5e-2), (tp.float16, 2e-2), (tp.float32, 1e-4)]:
        x = tp.tensor(x_np, device="cuda").to(dtype)
        qsz = tp.tensor(qsz_np, device="cuda").to(dtype)
        out = tp._C._weight_int4pack_mm(x, packed, group_size, qsz)
        ref = _ref_int4_mm(
            x.to(tp.float32).cpu().numpy(),
            w_codes,
            qsz.to(tp.float32).cpu().numpy(),
            group_size,
        )
        np.testing.assert_allclose(
            out.to(tp.float32).cpu().numpy(), ref, rtol=tol, atol=tol
        )


def test_weight_int4pack_mm_decode_does_not_materialize_dense_weight():
    # For M=1, N=4096, K=4096 a materialized BF16 weight would allocate 32 MiB;
    # the fused tinygemm path allocates only the [1, 4096] output (~8 KiB).
    n, k, group_size = 4096, 4096, 128
    w_int = tp.randint(0, 16, (n, k), dtype=tp.int32, device="cuda")
    packed = tp._C._convert_weight_to_int4pack(w_int, 2)
    qsz = tp.randn((k // group_size, n, 2), dtype=tp.bfloat16, device="cuda") * 0.01
    x = tp.randn((1, k), dtype=tp.bfloat16, device="cuda")

    tp.cuda.synchronize()
    tp.cuda.reset_peak_memory_stats()
    base_alloc = tp.cuda.memory_allocated()

    out = tp._C._weight_int4pack_mm(x, packed, group_size, qsz)
    tp.cuda.synchronize()
    extra_bytes = tp.cuda.max_memory_allocated() - base_alloc

    assert out.shape == (1, n)
    assert extra_bytes < 2 * 1024 * 1024, (
        f"Expected fused tinygemm path without dense weight materialization, "
        f"but extra allocated bytes = {extra_bytes}"
    )
