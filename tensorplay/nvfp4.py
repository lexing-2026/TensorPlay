"""Narrow four-bit weight quantization with per-block E4M3 scales.

A weight is stored as two E2M1 codes per byte along the reduction axis, one
E4M3 scale for every sixteen neighbouring codes, and one global float scale:

    w[n, k] = e2m1(code[n, k]) * block_scale[n, k // 16] * global_scale

The decoded value only ever appears next to the product it feeds, so the
matrix-vector product in :func:`gemv` decodes inside the kernel and never
materializes a wide copy of the weight.
"""

import numpy as np

import tensorplay as tp

__all__ = ["pack_weight", "unpack_weight", "gemv"]

BLOCK = 16
# Magnitudes an E2M1 code can take, per sign, in code order 0..7.
_E2M1_MAGNITUDES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def _encode_e2m1(value):
    """Nearest E2M1 code (sign in bit 3) for an array of floats."""
    sign = (value < 0).astype(np.uint8)
    magnitude = np.abs(value)
    idx = np.searchsorted(_E2M1_MAGNITUDES, magnitude)
    idx = np.clip(idx, 1, len(_E2M1_MAGNITUDES) - 1)
    lower = _E2M1_MAGNITUDES[idx - 1]
    upper = _E2M1_MAGNITUDES[idx]
    pick = np.where(np.abs(magnitude - lower) <= np.abs(upper - magnitude), idx - 1, idx)
    return (pick.astype(np.uint8) | (sign << 3)).astype(np.uint8)


def _upload(array, dtype, device):
    result = tp.tensor(np.ascontiguousarray(array), dtype=dtype)
    return result.cuda() if str(device).startswith("cuda") else result


def pack_weight(weight):
    """Pack a ``[out_features, reduction]`` weight into the narrow layout.

    Returns ``(packed, block_scales, global_scale)`` where ``packed`` is
    ``[out_features, reduction / 2]`` bytes, ``block_scales`` is
    ``[out_features, reduction / 16]`` E4M3 and ``global_scale`` is a single
    float32 tensor on the same device.
    """
    if hasattr(weight, "detach"):
        device = weight.device
        source = weight.detach().float().cpu().numpy()
    else:
        device = "cpu"
        source = np.asarray(weight, dtype=np.float32)
    if source.ndim != 2:
        raise ValueError("pack_weight expects a 2-D weight")
    out_features, reduction = source.shape
    # The kernel walks the reduction in sixteen-byte spans and reads each row
    # through a sixteen-byte aligned pointer, so the packed row stride has to
    # be a whole number of spans.
    if reduction % (2 * BLOCK) != 0:
        raise ValueError("reduction extent must be a multiple of 32")

    blocks = source.reshape(out_features, reduction // BLOCK, BLOCK)
    block_max = np.max(np.abs(blocks), axis=-1)
    # Six is the largest magnitude an E2M1 code represents, so the block scale
    # maps the block's widest value onto it.
    block_scale = np.maximum(block_max / 6.0, np.finfo(np.float32).tiny)
    global_scale = float(np.max(block_scale))
    scales = _upload(block_scale / global_scale, tp.float8_e4m3fn, device)
    # Quantize against the scale the kernel will actually read back, so the
    # codes stay optimal for the rounded block scale rather than the ideal one.
    effective = scales.detach().float().cpu().numpy() * np.float32(global_scale)
    codes = _encode_e2m1(blocks / effective[..., None])

    codes = codes.reshape(out_features, reduction)
    packed = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)

    return (
        _upload(packed, tp.uint8, device),
        scales,
        _upload(np.array([global_scale], dtype=np.float32), tp.float32, device),
    )


def unpack_weight(packed, block_scales, global_scale):
    """Reference decode of a packed weight, for accuracy checks."""
    codes = packed.detach().cpu().numpy().astype(np.uint8)
    scales = block_scales.detach().float().cpu().numpy().astype(np.float32)
    global_value = float(global_scale.detach().cpu().numpy()[0])
    low = codes & 0x0F
    high = codes >> 4
    out_features, half = codes.shape
    interleaved = np.empty((out_features, half * 2), dtype=np.uint8)
    interleaved[:, 0::2] = low
    interleaved[:, 1::2] = high
    magnitudes = _E2M1_MAGNITUDES[interleaved & 7]
    signs = np.where((interleaved & 8) != 0, -1.0, 1.0)
    values = (magnitudes * signs).reshape(out_features, -1, BLOCK)
    block = (scales * np.float32(global_value))[..., None]
    return (values * block).reshape(out_features, -1)


def gemv(x, packed, block_scales, global_scale):
    """Rows of ``x`` against a packed weight: ``[rows, reduction] -> [rows, out]``."""
    return tp._C._nvfp4_gemv(x, packed, block_scales, global_scale)
