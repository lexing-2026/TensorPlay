"""Nested (ragged) tensors.

A nested tensor stores a variable-length batch of dense constituents in one
flat buffer plus per-constituent shape metadata (one size row per
constituent).  Two entry representations share that metadata:

* strided -- the constituents are packed back to back and each size row is
  walked with row-major strides;
* jagged -- one dense values buffer holds every constituent along a packed
  ragged axis, and cumulative offsets split that axis into rows.

``dim()`` reports ``R + 1`` for rank-``R`` constituents, ``size(0)`` is the
batch and deeper dimensions report the largest extent across constituents;
``numel()`` counts only the stored elements.

Construction and padding run through dispatcher-visible primitives, so both
operations work on every device that implements the dense kernels.
"""

import tensorplay as tp
from tensorplay._C import (
    _nested_tensor_from_tensor_list,
    _nested_view_from_buffer,
    nested_to_padded_tensor,
    _nested_view_from_jagged,
    _nested_get_jagged_dummy,
)

__all__ = [
    "as_nested_tensor",
    "nested_tensor",
    "nested_tensor_from_jagged",
    "narrow",
    "masked_select",
    "to_padded_tensor",
]

# Tag the packed-row construction kernel expects for the strided layout.  The
# public ``tensorplay.strided`` enum uses a different ordinal, so callers'
# layout values are translated before they reach the kernel.
_STRIDED_TAG = 0


def _resolve_layout(layout, op):
    """Maps a public layout value to ``"strided"`` or ``"jagged"``."""
    if layout == tp.jagged:
        return "jagged"
    if layout is None or layout == tp.strided:
        return "strided"
    raise RuntimeError(
        op + ": specified layout is unsupported for nested tensors: "
        + str(layout)
    )


def _row_major(sizes):
    """Row-major strides of one shape row: the last axis advances by one
    element and each earlier axis by its extent times the stride after it."""
    strides = [1] * len(sizes)
    for j in range(len(sizes) - 2, -1, -1):
        strides[j] = strides[j + 1] * sizes[j + 1]
    return strides


def _contiguous_strides_offsets(nested_sizes):
    """Row-major strides per size row plus the packed start offset of each row.

    The last axis of every constituent advances by one element and each
    earlier axis advances by its extent times the stride of the axis after
    it; packed rows place constituent ``i`` at the total volume of the rows
    before it.
    """
    # Metadata may sit beside a non-CPU buffer; the row-wise walk reads it
    # on the host (the tables are tiny, so the copy is negligible).
    rows = nested_sizes.cpu().tolist()
    strides, offsets = [], []
    running = 0
    for row in rows:
        strides.append(_row_major(row))
        offsets.append(running)
        volume = 1
        for extent in row:
            volume *= extent
        running += volume
    device = nested_sizes.device
    return (
        tp.tensor(strides, dtype=tp.int64, device=device),
        tp.tensor(offsets, dtype=tp.int64, device=device),
    )


def _lengths_to_offsets(lengths):
    """Prefixes a zero to the cumulative sums of ``lengths`` (Int64)."""
    lengths = lengths.to(tp.int64)
    return tp.cat(
        [
            tp.zeros(1, dtype=tp.int64, device=lengths.device),
            lengths.cumsum(0),
        ],
        0,
    )


def _jagged_ragged_axis(sizes):
    """Returns the outer ragged axis; rejects a second ragged dimension."""
    component_dim = len(sizes[0])
    ragged_idx = None
    for d in range(component_dim):
        if any(size[d] != sizes[0][d] for size in sizes):
            if ragged_idx is None:
                ragged_idx = d + 1
            else:
                raise RuntimeError(
                    "nested tensor construction: the jagged representation "
                    "allows a single ragged axis"
                )
    # A rectangular list still gets a well-defined ragged axis next to the
    # batch dimension.
    if ragged_idx is None:
        ragged_idx = 1
    return ragged_idx


def _jagged_from_list(tensors, dtype=None, device=None):
    """Packs a tensor list into one buffer split by cumulative offsets."""
    tensors = list(tensors)
    if not tensors:
        raise RuntimeError(
            "nested tensor construction: expected a non-empty list of tensors"
        )
    if len({t.dim() for t in tensors}) != 1:
        raise RuntimeError(
            "nested tensor construction: all constituents must have the same "
            "dim()"
        )
    if tensors[0].dim() == 0:
        raise RuntimeError(
            "nested tensor construction: constituents must not be zero-dim"
        )
    sizes = [tuple(t.shape) for t in tensors]
    ragged_idx = _jagged_ragged_axis(sizes)
    values = tp.cat(tensors, ragged_idx - 1)
    if dtype is not None or device is not None:
        values = values.to(device=device, dtype=dtype)
    ragged_lengths = tp.tensor(
        [size[ragged_idx - 1] for size in sizes],
        dtype=tp.int64,
        device=values.device,
    )
    offsets = _lengths_to_offsets(ragged_lengths)
    return _nested_view_from_jagged(
        values, offsets, _nested_get_jagged_dummy(values), None, ragged_idx,
        None, None,
    )


def _jagged_from_dense(ts, dtype=None, device=None):
    """Splits a dense batch along its second axis into equal-length rows."""
    batch, ragged = ts.size(0), ts.size(1)
    values = ts.reshape(batch * ragged, *tuple(ts.shape)[2:])
    if dtype is not None or device is not None:
        values = values.to(device=device, dtype=dtype)
    offsets = tp.arange(
        0, batch * ragged + 1, ragged, dtype=tp.int64, device=values.device
    )
    return _nested_view_from_jagged(
        values, offsets, _nested_get_jagged_dummy(values), None, 1, None, None
    )


def _broadcast_ints(value, batch, name):
    """Broadcasts a scalar or a length-``batch`` tensor to a Python list."""
    if isinstance(value, tp.Tensor):
        items = value.to(tp.int64).reshape(-1).cpu().tolist()
        if len(items) == 1:
            items = items * batch
        if len(items) != batch:
            raise RuntimeError(
                "narrow(): " + name + " must broadcast to the batch size"
            )
        return items
    return [int(value)] * batch


def as_nested_tensor(ts, dtype=None, device=None, layout=None):
    """Constructs a nested tensor preserving autograd history from a tensor
    or a list / tuple of tensors.

    If a nested tensor is passed, it is returned directly unless the dtype
    / device differ.  A dense tensor of rank two or more is treated as a batch
    of constituents of consistent size; its storage is shared when no device
    / dtype conversion is requested.  Constituents given as a list / tuple
    are always copied into one packed buffer.

    Args:
        ts (Tensor or List[Tensor] or Tuple[Tensor]): a tensor to treat as a
            nested tensor or a list / tuple of tensors with the same rank.

    Keyword args:
        dtype (tensorplay.dtype, optional): desired dtype of the result.
            Default: the dtype of the first input.
        device (tensorplay.device, optional): desired device of the result.
            Default: the device of the first input.
        layout: ``None`` / ``tensorplay.strided`` for the packed-row
            representation, or ``tensorplay.jagged`` for the values+offsets
            representation.

    Returns:
        Tensor: the nested tensor.
    """
    kind = _resolve_layout(layout, "as_nested_tensor")
    if isinstance(ts, tp.Tensor):
        if ts.is_nested():
            return ts.to(device=device, dtype=dtype)
        if ts.dim() < 2:
            raise RuntimeError(
                "as_nested_tensor(): expected the tensor argument to have "
                "dim() > 1, got " + str(ts.dim())
            )
        if kind == "jagged":
            return _jagged_from_dense(ts, dtype=dtype, device=device)
        buffer = ts.reshape(-1)
        if dtype is not None:
            buffer = buffer.to(dtype)
        if device is not None:
            buffer = buffer.to(device)
        batch = ts.size(0)
        row_shape = list(ts.shape)[1:]
        nested_sizes = tp.tensor(
            [row_shape] * batch, dtype=tp.int64, device=buffer.device
        )
        strides, offsets = _contiguous_strides_offsets(nested_sizes)
        return _nested_view_from_buffer(
            buffer, nested_sizes, strides, offsets
        )
    if isinstance(ts, (list, tuple)) and all(isinstance(t, tp.Tensor) for t in ts):
        if kind == "jagged":
            return _jagged_from_list(ts, dtype=dtype, device=device)
        return _nested_tensor_from_tensor_list(
            list(ts), dtype=dtype, layout=_STRIDED_TAG, device=device,
            pin_memory=None,
        )
    raise TypeError(
        "as_nested_tensor(): expected the first argument to be a tensor or a "
        "list / tuple of tensors"
    )


def nested_tensor(ts, *, dtype=None, device=None, requires_grad=False,
                  layout=None, pin_memory=False):
    """Constructs a nested tensor from a list / tuple of tensors.

    Constituents must share the same rank.  The strided representation copies
    them into one packed buffer; the jagged representation concatenates them
    along the ragged axis and records cumulative offsets.

    Args:
        ts (List[Tensor] or Tuple[Tensor]): tensors of the same rank.

    Keyword args:
        dtype (tensorplay.dtype, optional): desired dtype of the result.
        device (tensorplay.device, optional): desired device of the result.
        requires_grad (bool, optional): whether the result tracks gradients.
        layout: ``None`` / ``tensorplay.strided`` for the packed-row
            representation, or ``tensorplay.jagged`` for the values+offsets
            representation.
        pin_memory (bool, optional): whether the packed buffer is pinned.

    Returns:
        Tensor: the nested tensor.
    """
    if not isinstance(ts, (list, tuple)) or not all(
        isinstance(t, tp.Tensor) for t in ts
    ):
        raise TypeError(
            "nested_tensor(): expected the first argument to be a list / "
            "tuple of tensors"
        )
    kind = _resolve_layout(layout, "nested_tensor")
    if kind == "jagged":
        if pin_memory:
            raise RuntimeError(
                "nested_tensor(): pin_memory is not supported for the jagged "
                "layout"
            )
        nt = _jagged_from_list(ts, dtype=dtype, device=device)
    else:
        nt = _nested_tensor_from_tensor_list(
            list(ts), dtype=dtype, layout=_STRIDED_TAG, device=device,
            pin_memory=pin_memory,
        )
    if requires_grad:
        nt.requires_grad_()
    return nt


def nested_tensor_from_jagged(values, offsets=None, lengths=None,
                              jagged_dim=None, min_seqlen=None,
                              max_seqlen=None):
    """Constructs a nested tensor from a values buffer and ragged metadata.

    ``values`` holds every constituent packed along ``jagged_dim``; ``offsets``
    gives the ``batch + 1`` split points along that axis.  The result is a view
    of ``values`` (no copy).  ``min_seqlen`` and ``max_seqlen`` are accepted as
    length-statistics hints.

    Args:
        values (Tensor): a buffer whose ``jagged_dim`` axis is the packed
            ragged axis.

    Keyword args:
        offsets (Tensor, optional): ``batch + 1`` cumulative split points.
        lengths (Tensor, optional): per-row lengths.  Converted to offsets when
            ``offsets`` is omitted; when both are given, ``offsets`` gives each
            row's packed start and ``lengths`` its span, so rows may be
            separated by holes in the buffer.
        jagged_dim (int, optional): the packed ragged axis; only the axis next
            to the batch dimension (``1``) is supported.  Default: ``1``.
        min_seqlen (int, optional): smallest row length hint.
        max_seqlen (int, optional): largest row length hint.

    Returns:
        Tensor: the nested tensor.
    """
    if offsets is None:
        if lengths is None:
            raise RuntimeError(
                "nested_tensor_from_jagged(): at least one of offsets or "
                "lengths is required"
            )
        offsets = _lengths_to_offsets(lengths)
        lengths = None
    if not isinstance(offsets, tp.Tensor) or offsets.dim() != 1:
        raise RuntimeError(
            "nested_tensor_from_jagged(): offsets must be a 1-D tensor"
        )
    if offsets.dtype != tp.int64:
        raise RuntimeError(
            "nested_tensor_from_jagged(): offsets must hold 64-bit integers"
        )
    if lengths is not None:
        if not isinstance(lengths, tp.Tensor) or lengths.dim() != 1:
            raise RuntimeError(
                "nested_tensor_from_jagged(): lengths must be a 1-D tensor"
            )
        if lengths.dtype != tp.int64:
            raise RuntimeError(
                "nested_tensor_from_jagged(): lengths must hold 64-bit "
                "integers"
            )
    if jagged_dim is None:
        jagged_dim = 1
    elif jagged_dim < 1:
        raise ValueError(
            "expected jagged_dim >= 1, but got " + str(jagged_dim)
        )
    return _nested_view_from_jagged(
        values, offsets, _nested_get_jagged_dummy(values), lengths, jagged_dim,
        None, None,
    )


def narrow(tensor, dim, start, length, layout=None):
    """Constructs a nested tensor from a dense tensor over a narrowed interval.

    In nested-dimension ``dim`` the result shows only ``[start, start +
    length)``.  The strided representation takes integer bounds and copies the
    selected constituents; the jagged representation takes a scalar or a
    length-``batch`` tensor per bound and returns a view whose storage offsets
    route each row.

    Args:
        tensor (Tensor): the dense backing tensor.
        dim (int): the nested dimension to narrow (``0`` is the batch).
        start (int or Tensor): starting element per row.
        length (int or Tensor): number of elements per row.

    Keyword args:
        layout: ``None`` / ``tensorplay.strided`` or ``tensorplay.jagged``.

    Returns:
        Tensor: the nested tensor.
    """
    kind = _resolve_layout(layout, "narrow")
    if not isinstance(start, (int, tp.Tensor)):
        raise RuntimeError("start must be an integer or a tensor")
    if not isinstance(length, (int, tp.Tensor)):
        raise RuntimeError("length must be an integer or a tensor")
    if kind == "strided":
        if isinstance(start, tp.Tensor) or isinstance(length, tp.Tensor):
            raise RuntimeError(
                "start and length must be integers for the strided layout"
            )
        if tensor.is_nested():
            raise RuntimeError("narrow(): expected a dense tensor")
        parts = list(tensor.unbind(0))
        if dim == 0:
            parts = parts[start:start + length]
        else:
            parts = [
                part.narrow(dim - 1, start, length) for part in parts
            ]
        return _nested_tensor_from_tensor_list(
            parts, dtype=None, layout=_STRIDED_TAG, device=None,
            pin_memory=None,
        )
    if dim != 1:
        raise RuntimeError("jagged layout only supports dim=1")
    if tensor.is_nested():
        raise RuntimeError("narrow(): expected a dense tensor")
    if tensor.dim() < 2:
        raise RuntimeError("narrow(): tensor must be at least 2-D")
    batch, ragged = tensor.size(0), tensor.size(1)
    trailing = list(tuple(tensor.shape)[2:])
    starts = _broadcast_ints(start, batch, "start")
    row_lengths = _broadcast_ints(length, batch, "length")
    for i in range(batch):
        if (starts[i] < 0 or row_lengths[i] < 0
                or starts[i] + row_lengths[i] > ragged):
            raise RuntimeError(
                "narrow(): start + length exceeds the ragged extent at row "
                + str(i)
            )
    # Pack the batch and ragged axes into one line so each kept window is an
    # absolute offset into the values buffer; the offsets/lengths pair carries
    # the gaps between rows.
    values = tensor.contiguous().reshape(batch * ragged, *trailing)
    row_starts = [i * ragged + starts[i] for i in range(batch)]
    offsets = tp.tensor(
        row_starts + [batch * ragged],
        dtype=tp.int64,
        device=tensor.device,
    )
    return _nested_view_from_jagged(
        values,
        offsets,
        _nested_get_jagged_dummy(values),
        tp.tensor(row_lengths, dtype=tp.int64, device=tensor.device),
        1,
        None,
        None,
    )


def masked_select(tensor, mask):
    """Constructs a nested tensor from the entries of ``tensor`` selected by
    ``mask``; the ragged axis keeps one row per leading index.

    Args:
        tensor (Tensor): a strided tensor.
        mask (Tensor): a strided boolean mask matching ``tensor``'s shape.

    Returns:
        Tensor: the nested tensor (jagged representation).
    """
    if tensor.is_nested():
        raise RuntimeError("masked_select(): expected a strided tensor")
    if mask.is_nested():
        raise RuntimeError("masked_select(): expected a strided mask")
    if tensor.layout != tp.strided:
        raise RuntimeError(
            "masked_select(): requires a strided tensor, got layout "
            + str(tensor.layout)
        )
    if mask.layout != tp.strided:
        raise RuntimeError(
            "masked_select(): requires a strided mask, got layout "
            + str(mask.layout)
        )
    res_values = tp.masked_select(tensor, mask)
    expanded_mask = mask.expand(tensor.shape)
    res_lengths = expanded_mask.sum(dim=tensor.dim() - 1).view(-1)
    offsets = _lengths_to_offsets(res_lengths)
    return _nested_view_from_jagged(
        res_values, offsets, _nested_get_jagged_dummy(res_values), None, 1,
        None, None,
    )


def to_padded_tensor(input, padding, output_size=None, out=None):
    """Pads a nested tensor into a regular dense tensor and returns it.

    The leading entries of each output slice carry the nested data while the
    trailing entries are filled with ``padding``.  Padding always copies the
    underlying data, since the nested and dense representations differ in
    memory layout.

    Args:
        input (Tensor): the nested tensor.
        padding (float): the fill value for the trailing entries.

    Keyword args:
        output_size (Tuple[int], optional): the size of the output.  If
            given, it must be large enough to contain all nested data;
            otherwise the maximum extent of the constituents along each
            dimension is inferred.
        out (Tensor, optional): the destination tensor.

    Returns:
        Tensor: the dense padded tensor.
    """
    result = nested_to_padded_tensor(input, padding, output_size)
    if out is not None:
        out.copy_(result)
        return out
    return result
