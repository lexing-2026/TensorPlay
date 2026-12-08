"""Tests for the native cuDNN 9 graph SDPA forward/backward backend and routing."""

import math
import pytest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.nn.attention import (
    SDPBackend,
    SDPAParams,
    can_use_cudnn_attention,
    sdpa_kernel,
)

pytestmark = pytest.mark.skipif(not tp.cuda.is_available(), reason="needs CUDA")


def _ref_sdpa_fp64(q, k, v, *, attn_mask=None, is_causal=False, scale=None, enable_gqa=False):
    q64 = q.detach().double().requires_grad_(True)
    k64 = k.detach().double().requires_grad_(True)
    v64 = v.detach().double().requires_grad_(True)
    k_use = k64
    v_use = v64
    if enable_gqa and q64.size(1) != k64.size(1):
        rep = q64.size(1) // k64.size(1)
        k_use = k64.repeat_interleave(rep, dim=1)
        v_use = v64.repeat_interleave(rep, dim=1)
    s = 1.0 / math.sqrt(q64.size(-1)) if scale is None else float(scale)
    scores = tp.matmul(q64 * s, k_use.transpose(-2, -1))
    if is_causal:
        sq, sk = q64.size(-2), k64.size(-2)
        q_idx = tp.arange(sq, device=q64.device).unsqueeze(-1)
        k_idx = tp.arange(sk, device=q64.device).unsqueeze(-2)
        keep = q_idx >= k_idx
        scores = scores.masked_fill(~keep, float("-inf"))
    if attn_mask is not None:
        if attn_mask.dtype == tp.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask.double()
    probs = scores.softmax(-1)
    probs = tp.where(tp.isfinite(scores).sum(-1, keepdim=True) > 0, probs, tp.zeros_like(probs))
    out = tp.matmul(probs, v_use)
    return out, (q64, k64, v64)


def _rel_err(got, want):
    return ((got.double() - want.double()).abs().max() / (want.double().abs().max() + 1e-6)).item()


TOL = {tp.float16: 2e-2, tp.bfloat16: 5e-2}


def test_can_use_cudnn_attention_and_fused_sdp_choice():
    q = tp.randn(2, 4, 32, 64, device="cuda", dtype=tp.float16)
    k = tp.randn(2, 4, 32, 64, device="cuda", dtype=tp.float16)
    v = tp.randn(2, 4, 32, 64, device="cuda", dtype=tp.float16)

    params = SDPAParams(q, k, v, None, 0.0, False, False)
    assert can_use_cudnn_attention(params)

    # Unsupported dtypes / dropout resolutions / mask-requires-grad must be rejected.
    q_f32 = q.float()
    assert not can_use_cudnn_attention(SDPAParams(q_f32, k.float(), v.float(), None, 0.0, False, False))
    assert not can_use_cudnn_attention(SDPAParams(q, k, v, None, 0.1, False, False))
    assert can_use_cudnn_attention(SDPAParams(q, k, v, None, 0.25, False, False))

    grad_mask = tp.zeros(1, 1, 32, 32, device="cuda", dtype=tp.float16, requires_grad=True)
    assert not can_use_cudnn_attention(SDPAParams(q, k, v, grad_mask, 0.0, False, False))

    # Additive float mask is supported by cuDNN and should be selected over math.
    bias = tp.randn(2, 4, 32, 32, device="cuda", dtype=tp.float16)
    choice = tp.ops.tp._fused_sdp_choice(q, k, v, bias, 0.0, False, scale=None, enable_gqa=False)
    assert choice == int(SDPBackend.CUDNN_ATTENTION)

    # sdpa_kernel(CUDNN_ATTENTION) forces _fused_sdp_choice to CUDNN_ATTENTION.
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        assert can_use_cudnn_attention(params)
        choice_forced = tp.ops.tp._fused_sdp_choice(q, k, v, None, 0.0, True, scale=None, enable_gqa=False)
        assert choice_forced == int(SDPBackend.CUDNN_ATTENTION)

    # Disabling cuDNN makes can_use_cudnn_attention return False.
    with sdpa_kernel(SDPBackend.MATH):
        assert not can_use_cudnn_attention(params)


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("shape", [
    (2, 4, 64, 64),
    (2, 4, 33, 64),
    (1, 4, 64, 128),
    (2, 2, 48, 96),
])
def test_cudnn_sdpa_fwd_bwd_self_attention(dtype, is_causal, shape):
    tp.manual_seed(0)
    q = tp.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)
    k = tp.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)
    v = tp.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)
    grad_out = tp.randn(*shape, device="cuda", dtype=dtype)

    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    dq, dk, dv = tp.autograd.grad(out, (q, k, v), grad_out)

    ref_out, (q64, k64, v64) = _ref_sdpa_fp64(q, k, v, is_causal=is_causal)
    ref_dq, ref_dk, ref_dv = tp.autograd.grad(ref_out, (q64, k64, v64), grad_out.double())

    tol = TOL[dtype]
    assert _rel_err(out, ref_out) < tol
    assert _rel_err(dq, ref_dq) < tol
    assert _rel_err(dk, ref_dk) < tol
    assert _rel_err(dv, ref_dv) < tol


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("sq,sk", [(32, 64), (64, 32)])
def test_cudnn_sdpa_cross_attention_and_gqa(dtype, sq, sk):
    tp.manual_seed(1)
    q = tp.randn(2, 8, sq, 64, device="cuda", dtype=dtype, requires_grad=True)
    k = tp.randn(2, 2, sk, 64, device="cuda", dtype=dtype, requires_grad=True)
    v = tp.randn(2, 2, sk, 64, device="cuda", dtype=dtype, requires_grad=True)
    grad_out = tp.randn(2, 8, sq, 64, device="cuda", dtype=dtype)

    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        out = F.scaled_dot_product_attention(q, k, v, scale=0.25, enable_gqa=True)
    dq, dk, dv = tp.autograd.grad(out, (q, k, v), grad_out)

    ref_out, (q64, k64, v64) = _ref_sdpa_fp64(q, k, v, scale=0.25, enable_gqa=True)
    ref_dq, ref_dk, ref_dv = tp.autograd.grad(ref_out, (q64, k64, v64), grad_out.double())

    tol = TOL[dtype]
    assert _rel_err(out, ref_out) < tol
    assert _rel_err(dq, ref_dq) < tol
    assert _rel_err(dk, ref_dk) < tol
    assert _rel_err(dv, ref_dv) < tol


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("mask_kind", ["float_4d", "float_2d", "bool_2d"])
def test_cudnn_sdpa_attn_mask_fwd_bwd(dtype, mask_kind):
    tp.manual_seed(2)
    b, h, sq, sk, d = 2, 4, 48, 64, 64
    q = tp.randn(b, h, sq, d, device="cuda", dtype=dtype, requires_grad=True)
    k = tp.randn(b, h, sk, d, device="cuda", dtype=dtype, requires_grad=True)
    v = tp.randn(b, h, sk, d, device="cuda", dtype=dtype, requires_grad=True)
    grad_out = tp.randn(b, h, sq, d, device="cuda", dtype=dtype)

    if mask_kind == "float_4d":
        mask = tp.randn(b, h, sq, sk, device="cuda", dtype=dtype) * 0.5
    elif mask_kind == "float_2d":
        mask = tp.randn(sq, sk, device="cuda", dtype=dtype) * 0.5
    else:
        # Ensure every query row attends to at least one key.
        mask = tp.rand(sq, sk, device="cuda") > 0.3
        mask[:, 0] = True

    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    dq, dk, dv = tp.autograd.grad(out, (q, k, v), grad_out)

    ref_out, (q64, k64, v64) = _ref_sdpa_fp64(q, k, v, attn_mask=mask)
    ref_dq, ref_dk, ref_dv = tp.autograd.grad(ref_out, (q64, k64, v64), grad_out.double())

    tol = TOL[dtype]
    assert _rel_err(out, ref_out) < tol
    assert _rel_err(dq, ref_dq) < tol
    assert _rel_err(dk, ref_dk) < tol
    assert _rel_err(dv, ref_dv) < tol


def test_cudnn_sdpa_different_qk_v_head_dim_and_interleaved_layout():
    tp.manual_seed(3)
    b, h, s = 2, 4, 64
    q = tp.randn(b, s, h, 64, device="cuda", dtype=tp.float16).transpose(1, 2).detach().requires_grad_(True)
    k = tp.randn(b, s, h, 64, device="cuda", dtype=tp.float16).transpose(1, 2).detach().requires_grad_(True)
    v = tp.randn(b, s, h, 128, device="cuda", dtype=tp.float16).transpose(1, 2).detach().requires_grad_(True)
    grad_out = tp.randn(b, h, s, 128, device="cuda", dtype=tp.float16)

    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, backend="cudnn")
    dq, dk, dv = tp.autograd.grad(out, (q, k, v), grad_out)

    ref_out, (q64, k64, v64) = _ref_sdpa_fp64(q, k, v, is_causal=True)
    ref_dq, ref_dk, ref_dv = tp.autograd.grad(ref_out, (q64, k64, v64), grad_out.double())

    assert out.shape == (b, h, s, 128)
    assert _rel_err(out, ref_out) < TOL[tp.float16]
    assert _rel_err(dq, ref_dq) < TOL[tp.float16]
    assert _rel_err(dk, ref_dk) < TOL[tp.float16]
    assert _rel_err(dv, ref_dv) < TOL[tp.float16]


def test_cudnn_sdpa_dropout_fwd_bwd_reproducible():
    b, h, s, d = 2, 4, 64, 64
    tp.manual_seed(4)
    q = tp.randn(b, h, s, d, device="cuda", dtype=tp.float16, requires_grad=True)
    k = tp.randn(b, h, s, d, device="cuda", dtype=tp.float16, requires_grad=True)
    v = tp.randn(b, h, s, d, device="cuda", dtype=tp.float16, requires_grad=True)
    grad_out = tp.randn(b, h, s, d, device="cuda", dtype=tp.float16)

    tp.cuda.init()
    tp.cuda.manual_seed(1234)
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        out1 = F.scaled_dot_product_attention(q, k, v, dropout_p=0.25, is_causal=True)
    dq1, dk1, dv1 = tp.autograd.grad(out1, (q, k, v), grad_out)

    tp.cuda.manual_seed(1234)
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        out2 = F.scaled_dot_product_attention(q, k, v, dropout_p=0.25, is_causal=True)
    dq2, dk2, dv2 = tp.autograd.grad(out2, (q, k, v), grad_out)

    assert tp.isfinite(out1).all().item()
    assert tp.isfinite(dq1).all().item() and tp.isfinite(dk1).all().item() and tp.isfinite(dv1).all().item()
    assert tp.allclose(out1, out2)
    assert tp.allclose(dq1, dq2) and tp.allclose(dk1, dk2) and tp.allclose(dv1, dv2)
