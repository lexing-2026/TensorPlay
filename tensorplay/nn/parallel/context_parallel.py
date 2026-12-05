# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Context parallelism for attention.

The residual stream is sharded along the sequence axis: rank ``r`` owns the
contiguous block ``[r * L, (r + 1) * L)`` of a longer sequence. Everything that
does not mix positions (the token embedding, the MLP, the norms) therefore runs
on a shorter activation. Attention is the only place that needs to see positions
owned by another rank, and :func:`context_parallel_attention` supplies that:

* each rank all-gathers the key/value blocks of the group, keeping only its own
  query block;
* the local queries attend to the gathered prefix up to their global position,
  which is an ordinary causal mask shifted by the block offset;
* the backward of the gather sums the key/value gradients and reduce-scatters
  them to the rank that owns each block.

This is the all-gather-key/value form of context parallelism: it removes the
sequence-sharded activation memory and does not materialise the full attention
matrix, trading instead a key/value gather per layer. A ring schedule avoids the
full gather at the cost of a per-block rotation; both have the same semantics
and the same result.

Parameters stay replicated over the context-parallel group, and each rank sees
a different token block, so the ordinary data-parallel gradient reduction over
that group turns the per-block partial gradients into the full one.
"""

from __future__ import annotations

import tensorplay as tp
from tensorplay.autograd.function import Function
from tensorplay.nn import functional as F

from .tensor_parallel import (
    _all_gather_dim,
    _group_rank,
    _group_size,
    _reduce_scatter_dim,
)

__all__ = [
    "context_parallel_attention",
    "local_sequence_bounds",
]


def _sequence_dim(dim: int, rank: int) -> int:
    return dim if dim >= 0 else dim + rank


class _GatherContextKV(Function):
    """All-gather key/value blocks; the backward reduces them to their owner."""

    @staticmethod
    def forward(ctx, tensor, group, dim):
        ctx.group = group
        ctx.dim = _sequence_dim(dim, tensor.dim())
        return _all_gather_dim(tensor, group, ctx.dim)

    @staticmethod
    def backward(ctx, grad):
        return _reduce_scatter_dim(grad, ctx.group, ctx.dim), None, None


def _causal_prefix_mask(offset: int, local_length: int, prefix: int, device):
    """Allow key ``j`` for local query ``i`` iff ``j <= offset + i``."""
    query_positions = tp.arange(local_length, device=device).unsqueeze(1) + offset
    key_positions = tp.arange(prefix, device=device).unsqueeze(0)
    return (query_positions >= key_positions).unsqueeze(0).unsqueeze(0)


def context_parallel_attention(
    query,
    key,
    value,
    group=None,
    *,
    is_causal: bool = True,
    sequence_dim: int = 2,
    scale=None,
    dropout_p: float = 0.0,
):
    """Scaled dot-product attention over a sequence split across a group.

    ``query``, ``key`` and ``value`` hold this rank's sequence block and share
    the ``(batch, heads, sequence, head_dim)`` layout by default. The result is
    the same block of query outputs, so the caller can keep the residual stream
    sequence-sharded.

    Under a causal mask each rank only needs the key/value prefix up to the end
    of its own block, so the gather result is sliced to that prefix before the
    attention; the backward of the slice still fills the full gathered gradient
    and the gather's reduce-scatter routes each block's gradient home.
    """
    world = _group_size(group)
    dim = _sequence_dim(sequence_dim, query.dim())
    if world == 1:
        # A single block is the ordinary causal case; use the fused path.
        if is_causal and scale is None and dropout_p == 0.0:
            return F.scaled_dot_product_attention(query, key, value, is_causal=True)
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            is_causal=is_causal,
            scale=scale,
            dropout_p=dropout_p,
        )

    rank = _group_rank(group)
    local_length = query.shape[dim]
    if key.shape[dim] != local_length or key.shape[dim] != value.shape[dim]:
        raise ValueError(
            "context parallelism expects query, key and value to hold the same "
            "local sequence block"
        )

    key_full = _GatherContextKV.apply(key, group, dim)
    value_full = _GatherContextKV.apply(value, group, dim)
    full_length = key_full.shape[dim]
    prefix = full_length
    if is_causal:
        # Everything past this block's last position is masked out, so the
        # gather only needs to retain the reachable prefix.
        prefix = (rank + 1) * local_length
        if prefix < full_length:
            key_full = key_full.narrow(dim, 0, prefix)
            value_full = value_full.narrow(dim, 0, prefix)

    if is_causal:
        mask = _causal_prefix_mask(
            rank * local_length, local_length, prefix, query.device
        )
        return F.scaled_dot_product_attention(
            query,
            key_full,
            value_full,
            attn_mask=mask,
            is_causal=False,
            scale=scale,
            dropout_p=dropout_p,
        )
    return F.scaled_dot_product_attention(
        query,
        key_full,
        value_full,
        is_causal=False,
        scale=scale,
        dropout_p=dropout_p,
    )


def local_sequence_bounds(group, full_length: int) -> tuple[int, int]:
    """The half-open token range this rank owns, in global positions."""
    world = _group_size(group)
    if full_length % world:
        raise ValueError(f"sequence length {full_length} must divide by {world} ranks")
    rank = _group_rank(group)
    width = full_length // world
    return rank * width, (rank + 1) * width