"""
PROTOTYPE!
Flash Attention 3 implementation.
For fp8: only supports forward pass right now.
For fp16/bf16: supports forward and backward pass.
"""
# mypy: allow-untyped-defs

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

from dataclasses import dataclass
from functools import cache
from typing_extensions import TypeVarTuple, Unpack

import tensorplay
from tensorplay.library import Library

from . import _registry


__all__ = [
    "register_flash_attention_fa3",
]


# fp8 dtypes are optional in this build; the guards below compare against
# ``None`` when they are absent, which no real dtype ever equals.
float8_e4m3fn = getattr(tensorplay, "float8_e4m3fn", None)

_FA3_CUDA_FWD: Callable | None = None  # Raw FA3 forward entry
_FA3_CUDA_BWD: Callable | None = None  # Raw FA3 backward entry


def _fa3_reset_kernels() -> None:
    """Forget the kernels a failed or restored activation had resolved."""

    global _FA3_CUDA_FWD, _FA3_CUDA_BWD
    _FA3_CUDA_FWD = None
    _FA3_CUDA_BWD = None


@dataclass
class _FA3Handle:
    library: Library | None

    def remove(self) -> None:
        self.library = None
        # Clear the backend flag
        tensorplay._C._set_sdp_use_fa3(False)
        _fa3_reset_kernels()


@cache
def _get_device_major(device: tensorplay.device) -> int:
    major, _ = tensorplay.cuda.get_device_capability(device)
    return major


def register_flash_attention_fa3(
    module_path: str = "flash_attn_interface",
) -> _FA3Handle:
    """
    Register FA3 flash attention kernels with the dispatcher.

    Args:
        module_path: Python module path to the FA3 implementation.
    """
    _fa3_import_module(module_path)

    try:
        library = _fa3_register_kernels()
    except RuntimeError as exc:
        _fa3_reset_kernels()
        translated = _registry._native_override_error(exc)
        if translated is not None:
            raise translated from exc
        raise

    # Expose FA3 registration status to the backend selection state
    tensorplay._C._set_sdp_use_fa3(True)

    return _FA3Handle(library)


def _fa3_import_module(module_path: str) -> None:
    module = importlib.import_module(module_path)
    fwd, bwd = _fa3_resolve_kernels(module, module_path)
    global _FA3_CUDA_FWD, _FA3_CUDA_BWD
    _FA3_CUDA_FWD = fwd
    _FA3_CUDA_BWD = bwd


def _fa3_resolve_kernels(module, module_path: str):
    """Find the raw forward/backward entries the FA3 schedule calls.

    Two shapes are accepted, because a provider may either register this
    tree's own operators or carry the kernels on the module it exposes:

    * ``tensorplay.ops.flash_attn_3.fwd`` / ``.bwd`` -- registered with
      ``tensorplay.library.custom_op("flash_attn_3::fwd")``.
    * an attribute on the imported module: the raw names the FA3 Python
      package uses (``_flash_attn_forward`` / ``_flash_attn_backward``) or
      the short pair (``fwd`` / ``bwd``).

    Resolving in one place keeps the error a provider sees in terms of every
    form that would have worked, rather than the first one that did not.
    """

    namespace = getattr(tensorplay.ops, "flash_attn_3", None)
    fwd = getattr(namespace, "fwd", None) if namespace is not None else None
    bwd = getattr(namespace, "bwd", None) if namespace is not None else None
    if fwd is None or bwd is None:
        fwd = getattr(module, "_flash_attn_forward", None)
        bwd = getattr(module, "_flash_attn_backward", None)
    if fwd is None or bwd is None:
        fwd = getattr(module, "fwd", None)
        bwd = getattr(module, "bwd", None)
    if fwd is None or bwd is None:
        missing = "forward" if fwd is None else "backward"
        raise RuntimeError(
            f"Module '{module_path}' does not expose the FA3 {missing} kernel; "
            "expected tensorplay.ops.flash_attn_3.fwd/bwd registered with "
            'tensorplay.library.custom_op("flash_attn_3::fwd"), or module '
            "attributes _flash_attn_forward/_flash_attn_backward (or fwd/bwd)"
        )
    return fwd, bwd


def _fa3_register_kernels() -> Library:
    lib = Library("tp", "IMPL")
    lib.impl(
        "_flash_attention_forward.quantized", _fa3_flash_attention_forward_impl,
        dispatch_key="CUDA",
    )
    lib.impl(
        "_scaled_dot_product_flash_attention.quantized",
        _fa3_scaled_dot_product_flash_attention_forward_impl,
        dispatch_key="CUDA",
    )
    lib.impl(
        "_flash_attention_forward", _fa3_flash_attention_forward_impl_default,
        dispatch_key="CUDA",
    )
    lib.impl(
        "_flash_attention_forward_no_dropout_inplace",
        _fa3_flash_attention_forward_no_dropout_inplace_impl,
        dispatch_key="CUDA",
    )
    lib.impl(
        "_scaled_dot_product_flash_attention",
        _fa3_scaled_dot_product_flash_attention_forward_impl_default,
        dispatch_key="CUDA",
    )

    lib.impl("_flash_attention_backward", _fa3_flash_attention_backward_impl,
             dispatch_key="CUDA")
    lib.impl(
        "_scaled_dot_product_flash_attention_backward",
        _fa3_scaled_dot_product_flash_attention_backward_impl,
        dispatch_key="CUDA",
    )
    return lib


def _fa3_common_support_error(
    query: tensorplay.Tensor,
    tensors: tuple[tensorplay.Tensor, ...],
    dropout_p: float,
    cum_seq_q: tensorplay.Tensor | None,
    q_descale: tensorplay.Tensor | None,
    k_descale: tensorplay.Tensor | None,
    v_descale: tensorplay.Tensor | None,
) -> str | None:
    if dropout_p != 0.0:
        return "dropout_p must be 0"

    if not all(t.is_cuda for t in tensors):
        return "inputs must be CUDA tensors"
    if len({t.device for t in tensors}) != 1:
        return "inputs must share device"
    if query.dtype == float8_e4m3fn and (
        q_descale is None or k_descale is None or v_descale is None
    ):
        warnings.warn(
            "When using SDPA with fp8, descale tensor should always be used"
            " for accurate dequantization. Please use "
            "_scaled_dot_product_attention_quantized and "
            "provide the descale tensors.",
            UserWarning,
        )
    if cum_seq_q is None and query.dim() != 4:
        return "dense query must be 4D"
    if cum_seq_q is not None and query.dim() != 3:
        return "ragged query must be 3D"
    if not tensorplay.cuda.is_available():
        return "CUDA not available"
    if _get_device_major(query.device) != 9:
        return "FA3 requires compute capability 9.0"
    return None


def _fa3_forward_support_error(
    query: tensorplay.Tensor,
    key: tensorplay.Tensor,
    value: tensorplay.Tensor,
    dropout_p: float,
    return_debug_mask: bool,
    alibi_slopes: tensorplay.Tensor | None,
    seqused_k: tensorplay.Tensor | None,
    cum_seq_q: tensorplay.Tensor | None,
    q_descale: tensorplay.Tensor | None,
    k_descale: tensorplay.Tensor | None,
    v_descale: tensorplay.Tensor | None,
) -> str | None:
    if return_debug_mask:
        return "return_debug_mask must be False"
    if alibi_slopes is not None:
        return "alibi_slopes not supported"
    if seqused_k is not None:
        if seqused_k.dtype != tensorplay.int32:
            return "seqused_k must be int32"
        if not seqused_k.is_cuda:
            return "seqused_k must be CUDA"
    supported_dtypes = (float8_e4m3fn, tensorplay.float16, tensorplay.bfloat16)
    if not all(t.dtype in supported_dtypes for t in {query, key, value}):
        return f"inputs must be one of {supported_dtypes}"
    if len({t.dtype for t in {query, key, value}}) != 1:
        return "all inputs must have the same dtype"
    error = _fa3_common_support_error(
        query,
        (query, key, value),
        dropout_p,
        cum_seq_q,
        q_descale,
        k_descale,
        v_descale,
    )
    if error is not None:
        if error == "inputs must share device":
            return "query, key, value must be on same device"
        return error
    return None


def _fa3_backward_support_error(
    grad_out: tensorplay.Tensor,
    query: tensorplay.Tensor,
    key: tensorplay.Tensor,
    value: tensorplay.Tensor,
    out: tensorplay.Tensor,
    logsumexp: tensorplay.Tensor,
    dropout_p: float,
    cum_seq_q: tensorplay.Tensor | None,
    window_size_left: int | None,
    window_size_right: int | None,
) -> str | None:
    # FA3 backward ONLY supports fp16/bf16, NOT fp8
    if query.dtype == float8_e4m3fn:
        return (
            "FA3 backward does not support fp8 - use inference only (tensorplay.no_grad())"
        )
    if logsumexp.dtype != tensorplay.float32:
        return "logsumexp dtype must be float32"
    supported_dtypes = (tensorplay.float16, tensorplay.bfloat16)
    if not all(t.dtype in supported_dtypes for t in {grad_out, query, key, value, out}):
        return f"inputs must be one of {supported_dtypes}"
    if len({t.dtype for t in {grad_out, query, key, value, out}}) != 1:
        return "all inputs must have the same dtype"
    error = _fa3_common_support_error(
        query,
        (grad_out, query, key, value, out, logsumexp),
        dropout_p,
        cum_seq_q,
        None,
        None,
        None,
    )
    if error is not None:
        return error
    return None


Ts = TypeVarTuple("Ts")


def _transpose_dense(*tensors: Unpack[Ts]) -> tuple[Unpack[Ts]]:
    return tuple(t.transpose(1, 2) for t in tensors)  # type: ignore[attr-defined]


def _maybe_contiguous(x: tensorplay.Tensor | None) -> tensorplay.Tensor | None:
    """Ensure tensor is contiguous in the last dimension."""
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def _fa3_run_forward(
    query: tensorplay.Tensor,
    key: tensorplay.Tensor,
    value: tensorplay.Tensor,
    cu_seq_q: tensorplay.Tensor | None,
    cu_seq_k: tensorplay.Tensor | None,
    max_q: int,
    max_k: int,
    scale: float | None,
    is_causal: bool,
    window_size_left: int | None,
    window_size_right: int | None,
    seqused_k: tensorplay.Tensor | None,
    out: tensorplay.Tensor | None = None,
    q_descale: tensorplay.Tensor | None = None,
    k_descale: tensorplay.Tensor | None = None,
    v_descale: tensorplay.Tensor | None = None,
    block_table: tensorplay.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
    """
    Run the FA3 forward pass by calling the kernel entry point directly.
    """
    if _FA3_CUDA_FWD is None:
        raise RuntimeError("FA3 not registered")
    # Ensure contiguous in the last dimension
    q = _maybe_contiguous(query)
    k = _maybe_contiguous(key)
    v = (
        value.contiguous()
        if value.dtype == float8_e4m3fn
        and value.stride(-1) != 1
        and value.stride(-3) != 1
        else _maybe_contiguous(value)
    )

    cu_seqlens_q = _maybe_contiguous(cu_seq_q)
    cu_seqlens_k = _maybe_contiguous(cu_seq_k)
    seqused_k = _maybe_contiguous(seqused_k)
    block_table = _maybe_contiguous(block_table)

    out, softmax_lse, out_accum, softmax_lse_accum = _FA3_CUDA_FWD(
        q,
        k,
        v,
        None,  # k_new
        None,  # v_new
        None,  # qv
        out,  # out_ (pre-allocated output)
        cu_seqlens_q,  # cu_seqlens_q
        cu_seqlens_k,  # cu_seqlens_k
        None,  # cu_seqlens_k_new
        None,  # seqused_q
        seqused_k,  # seqused_k
        max_q,  # max_seqlen_q
        max_k,  # max_seqlen_k
        block_table,  # block_table,
        None,  # kv_batch_idx,
        None,  # leftpad_k,
        None,  # rotary_cos,
        None,  # rotary_sin,
        None,  # seqlens_rotary,
        q_descale,  # q_descale,
        k_descale,  # k_descale,
        v_descale,  # v_descale,
        scale,  # softmax_scale,
        is_causal,  # causal,
        window_size_left if window_size_left is not None else -1,  # window_size_left
        window_size_right if window_size_right is not None else -1,  # window_size_right
        0,  # attention_chunk,
        0.0,  # softcap,
        True,  # rotary_interleaved,
        None,  # scheduler_metadata,
        num_splits
        or (1 if tensorplay.are_deterministic_algorithms_enabled() else 0),  # num_splits,
        None,  # pack_gqa,
        tensorplay._C._get_sm_carveout_experimental() or 0,  # sm_margin,
    )
    return out, softmax_lse.contiguous()


def _fa3_run_backward(
    grad_out: tensorplay.Tensor,
    query: tensorplay.Tensor,
    key: tensorplay.Tensor,
    value: tensorplay.Tensor,
    out: tensorplay.Tensor,
    logsumexp: tensorplay.Tensor,
    cu_seq_q: tensorplay.Tensor | None,
    cu_seq_k: tensorplay.Tensor | None,
    max_seqlen_q: int | None,
    max_seqlen_k: int | None,
    scale: float | None,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool = False,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor, tensorplay.Tensor]:
    if _FA3_CUDA_BWD is None:
        raise RuntimeError("FA3 not registered")

    # Ensure contiguous
    dout = _maybe_contiguous(grad_out)
    q = query.contiguous() if query.stride(-1) != 1 else query
    k = key.contiguous() if key.stride(-1) != 1 else key
    v = value.contiguous() if value.stride(-1) != 1 else value
    o = _maybe_contiguous(out)
    lse = _maybe_contiguous(logsumexp)

    # Pre-allocate gradient tensors
    dq = tensorplay.empty_like(q)
    dk = tensorplay.empty_like(k)
    dv = tensorplay.empty_like(v)
    _FA3_CUDA_BWD(
        dout,
        q,
        k,
        v,
        o,
        lse,
        dq,
        dk,
        dv,
        cu_seq_q,
        cu_seq_k,
        None,
        None,
        max_seqlen_q,
        max_seqlen_k,
        scale,
        is_causal,
        window_size_left,
        window_size_right,
        0.0,
        deterministic,
        tensorplay._C._get_sm_carveout_experimental() or 0,
    )
    return dq, dk, dv


def _fa3_flash_attention_forward_impl(
    query: tensorplay.Tensor,
    key: tensorplay.Tensor,
    value: tensorplay.Tensor,
    cum_seq_q: tensorplay.Tensor | None,
    cum_seq_k: tensorplay.Tensor | None,
    max_q: int,
    max_k: int,
    dropout_p: float,
    is_causal: bool,
    return_debug_mask: bool,
    q_descale: tensorplay.Tensor | None = None,
    k_descale: tensorplay.Tensor | None = None,
    v_descale: tensorplay.Tensor | None = None,
    *,
    scale: float | None = None,
    window_size_left: int = -1,
    window_size_right: int = -1,
    seqused_k: tensorplay.Tensor | None = None,
    alibi_slopes: tensorplay.Tensor | None = None,
    out: tensorplay.Tensor | None = None,
    block_table: tensorplay.Tensor | None = None,
    compute_auxiliary: bool = True,
    num_splits: int | None = None,
):
    error = _fa3_forward_support_error(
        query,
        key,
        value,
        dropout_p,
        return_debug_mask,
        alibi_slopes,
        seqused_k,
        cum_seq_q,
        q_descale,
        k_descale,
        v_descale,
    )
    if error is not None:
        raise RuntimeError(f"FA3 flash_attention forward unsupported: {error}")
    out, lse = _fa3_run_forward(
        query,
        key,
        value,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        scale,
        is_causal,
        window_size_left,
        window_size_right,
        seqused_k,
        out,
        q_descale,
        k_descale,
        v_descale,
        block_table,
        num_splits,
    )
    if compute_auxiliary:
        rng_state = tensorplay.zeros((2,), dtype=tensorplay.uint64, device=query.device)
        philox_offset = tensorplay.zeros((), dtype=tensorplay.uint64, device=query.device)
        debug_mask = tensorplay.empty(0, dtype=query.dtype, device=query.device)
    else:
        rng_state = None
        philox_offset = None
        debug_mask = None
    return out, lse, rng_state, philox_offset, debug_mask


def _fa3_flash_attention_forward_no_dropout_inplace_impl(
    out: tensorplay.Tensor,
    query: tensorplay.Tensor,
    key: tensorplay.Tensor,
    value: tensorplay.Tensor,
    cum_seq_q: tensorplay.Tensor | None,
    cum_seq_k: tensorplay.Tensor | None,
    max_q: int,
    max_k: int,
    dropout_p: float,
    is_causal: bool,
    return_debug_mask: bool,
    *,
    scale: float | None = None,
    window_size_left: int = -1,
    window_size_right: int = -1,
    seqused_k: tensorplay.Tensor | None = None,
    alibi_slopes: tensorplay.Tensor | None = None,
    block_table: tensorplay.Tensor | None = None,
    num_splits: int | None = None,
):
    _, lse, _, _, _ = _fa3_flash_attention_forward_impl(
        query,
        key,
        value,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        return_debug_mask,
        None,
        None,
        None,
        scale=scale,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        seqused_k=seqused_k,
        alibi_slopes=alibi_slopes,
        out=out,
        block_table=block_table,
        compute_auxiliary=False,
        num_splits=num_splits,
    )
    return lse


def _fa3_flash_attention_forward_impl_default(
    query: tensorplay.Tensor,
    key: tensorplay.Tensor,
    value: tensorplay.Tensor,
    cum_seq_q: tensorplay.Tensor | None,
    cum_seq_k: tensorplay.Tensor | None,
    max_q: int,
    max_k: int,
    dropout_p: float,
    is_causal: bool,
    return_debug_mask: bool,
    *,
    scale: float | None = None,
    window_size_left: int = -1,
    window_size_right: int = -1,
    seqused_k: tensorplay.Tensor | None = None,
    alibi_slopes: tensorplay.Tensor | None = None,
    block_table: tensorplay.Tensor | None = None,
    out: tensorplay.Tensor | None = None,
    num_splits: int | None = None,
):
    return _fa3_flash_attention_forward_impl(
        query,
        key,
        value,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        return_debug_mask,
        None,
        None,
        None,
        scale=scale,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        seqused_k=seqused_k,
        alibi_slopes=alibi_slopes,
        out=out,
        block_table=block_table,
        num_splits=num_splits,
    )


def _fa3_flash_attention_backward_impl(
    grad_out: tensorplay.Tensor,
    query: tensorplay.Tensor,
    key: tensorplay.Tensor,
    value: tensorplay.Tensor,
    out: tensorplay.Tensor,
    logsumexp: tensorplay.Tensor,
    cum_seq_q: tensorplay.Tensor | None,
    cum_seq_k: tensorplay.Tensor | None,
    max_q: int,
    max_k: int,
    dropout_p: float,
    is_causal: bool,
    rng_state: tensorplay.Tensor,
    unused: tensorplay.Tensor,
    *,
    scale: float | None = None,
    window_size_left: int | None = None,
    window_size_right: int | None = None,
):
    """FA3 implementation of _flash_attention_backward."""
    error = _fa3_backward_support_error(
        grad_out,
        query,
        key,
        value,
        out,
        logsumexp,
        dropout_p,
        cum_seq_q,
        window_size_left,
        window_size_right,
    )

    if error is not None:
        raise RuntimeError(f"FA3 flash_attention backward unsupported: {error}")

    deterministic = tensorplay.are_deterministic_algorithms_enabled()

    dq, dk, dv = _fa3_run_backward(
        grad_out,
        query,
        key,
        value,
        out,
        logsumexp,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        scale,
        is_causal,
        window_size_left if window_size_left is not None else -1,
        window_size_right if window_size_right is not None else -1,
        deterministic,
    )
    return dq, dk, dv


def _fa3_scaled_dot_product_flash_attention_forward_impl(
    query: tensorplay.Tensor,
    key: tensorplay.Tensor,
    value: tensorplay.Tensor,
    q_descale: tensorplay.Tensor | None = None,
    k_descale: tensorplay.Tensor | None = None,
    v_descale: tensorplay.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    *,
    scale: float | None = None,
):
    error = _fa3_forward_support_error(
        query,
        key,
        value,
        dropout_p,
        return_debug_mask,
        None,
        None,
        None,
        q_descale,
        k_descale,
        v_descale,
    )
    if error is not None:
        raise RuntimeError(f"FA3 SDPA forward unsupported: {error}")
    q, k, v = _transpose_dense(query, key, value)

    # Pre-allocate output with query's strides (BHSD layout), then create
    # a BSHD view for the kernel. This ensures the returned output has
    # the same memory layout as the input query.
    out_dtype = tensorplay.bfloat16 if query.dtype == float8_e4m3fn else query.dtype
    out_bhsd = tensorplay.empty_like(query, dtype=out_dtype)
    out_bshd = out_bhsd.transpose(1, 2)

    max_q_flash = q.size(1)
    max_k_flash = k.size(1)
    _, lse, rng_state, philox_offset, debug_mask = _fa3_flash_attention_forward_impl(
        q,
        k,
        v,
        None,
        None,
        max_q_flash,
        max_k_flash,
        dropout_p,
        is_causal,
        return_debug_mask,
        scale=scale,
        out=out_bshd,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    max_q = query.size(2)
    max_k = key.size(2)
    return (
        out_bhsd,
        lse,
        None,
        None,
        max_q,
        max_k,
        rng_state,
        philox_offset,
        debug_mask,
    )


def _fa3_scaled_dot_product_flash_attention_forward_impl_default(
    query: tensorplay.Tensor,
    key: tensorplay.Tensor,
    value: tensorplay.Tensor,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    *,
    scale: float | None = None,
):
    return _fa3_scaled_dot_product_flash_attention_forward_impl(
        query,
        key,
        value,
        None,
        None,
        None,
        dropout_p,
        is_causal,
        return_debug_mask,
        scale=scale,
    )


def _fa3_scaled_dot_product_flash_attention_backward_impl(
    grad_out: tensorplay.Tensor,
    query: tensorplay.Tensor,
    key: tensorplay.Tensor,
    value: tensorplay.Tensor,
    out: tensorplay.Tensor,
    logsumexp: tensorplay.Tensor,
    cum_seq_q: tensorplay.Tensor | None,
    cum_seq_k: tensorplay.Tensor | None,
    max_q: int,
    max_k: int,
    dropout_p: float,
    is_causal: bool,
    philox_seed: tensorplay.Tensor,
    philox_offset: tensorplay.Tensor,
    *,
    scale: float | None = None,
):
    """FA3 implementation of _scaled_dot_product_flash_attention_backward."""
    error = _fa3_backward_support_error(
        grad_out, query, key, value, out, logsumexp, dropout_p, None, None, None
    )
    if error is not None:
        raise RuntimeError(f"FA3 SDPA backward unsupported: {error}")

    # SDPA uses BHSD layout, FA3 uses BSHD - transpose
    grad_out_t, q_t, k_t, v_t, out_t = _transpose_dense(
        grad_out, query, key, value, out
    )

    dq, dk, dv = _fa3_flash_attention_backward_impl(
        grad_out_t,
        q_t,
        k_t,
        v_t,
        out_t,
        logsumexp,
        None,  # cum_seq_q (dense attention)
        None,  # cum_seq_k
        max_q,  # max_seqlen_q
        max_k,  # max_seqlen_k
        dropout_p,
        is_causal,
        philox_seed,
        philox_offset,
        scale=scale,
    )

    # Transpose gradients back to BHSD layout
    dq_out, dk_out, dv_out = _transpose_dense(dq, dk, dv)
    return dq_out, dk_out, dv_out


_registry.register_flash_attention_impl("FA3", register_fn=register_flash_attention_fa3)
