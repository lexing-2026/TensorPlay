# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Vocabulary-sharded output projection and its cross entropy.

Large-vocabulary models spend a third of their gradient payload on the output
projection: ``vocab * hidden`` parameters that plain data parallelism reduces
every step. Sharding the vocabulary over the data-parallel ranks replaces that
reduction with two much smaller ones.

Each rank owns a contiguous range of vocabulary rows. For a step the ranks
exchange their hidden states, so every shard sees every token of the global
batch; that makes the shard's parameter gradient complete locally, and the
only cross-rank traffic is the hidden exchange, the per-token normalizers
(a max and a sum of exponentials) and the input gradient.

Traffic per step, per rank, with ``N`` local tokens, ``H`` hidden and ``V``
vocabulary: ``N*H`` for the hidden exchange, ``N*H`` for the input gradient and
a handful of ``N``-length vectors for the normalizers. The weight gradient
never crosses the wire.
"""

from __future__ import annotations

import math

import tensorplay as tp
from tensorplay.autograd.function import Function
from tensorplay.nn.init import kaiming_uniform_
from tensorplay.nn.modules.module import Module
from tensorplay.nn.parameter import Parameter


def _dist():
    """Imported lazily: the package is still initializing when this module loads."""
    import tensorplay.distributed as dist

    return dist


def _world_size(group=None) -> int:
    """Ranks sharing the shard, or 1 when no process group is initialized."""
    dist = _dist()
    if group is None and (not dist.is_available() or not dist.is_initialized()):
        return 1
    return dist.get_world_size(group) if group is not None else dist.get_world_size()


def _rank(group=None) -> int:
    dist = _dist()
    if group is None and (not dist.is_available() or not dist.is_initialized()):
        return 0
    return dist.get_rank(group) if group is not None else dist.get_rank()


class _VocabParallelCrossEntropy(Function):
    """Per-token cross entropy for a vocabulary-sharded projection.

    ``hidden`` holds this rank's tokens. With ``gather`` the ranks exchange
    them first, so each shard computes the whole global batch and its weight
    gradient is complete without another collective; the returned loss still
    covers only this rank's rows, which keeps the data-parallel accounting
    (every token counted once) unchanged.
    """

    @staticmethod
    def forward(ctx, hidden, weight, target, group, shard_start, gather, weight_scale):
        world = _world_size(group)
        local_tokens = hidden.shape[0]
        exchange = world > 1 and gather
        if exchange:
            parts = [tp.empty_like(hidden) for _ in range(world)]
            _dist().all_gather(parts, hidden.contiguous(), group=group)
            hidden_all = tp.cat(parts, dim=0)
            target_parts = [tp.empty_like(target) for _ in range(world)]
            _dist().all_gather(target_parts, target.contiguous(), group=group)
            target = tp.cat(target_parts)
            first = _rank(group) * local_tokens
        else:
            hidden_all = hidden
            first = 0
        rows = weight.shape[0]

        logits = hidden_all @ weight.t()
        local_max = logits.max(dim=1).values
        gmax = local_max.clone()
        if world > 1:
            _dist().all_reduce(gmax, op=_dist().ReduceOp.MAX, group=group)
        exp = (logits - gmax.unsqueeze(1)).exp()
        gsum = exp.sum(dim=1).clamp(min=1e-30)
        if world > 1:
            _dist().all_reduce(gsum, op=_dist().ReduceOp.SUM, group=group)
        logz = gmax + gsum.log()

        ignored = target < 0
        local = target - shard_start
        inside = (local >= 0) & (local < rows) & (target >= 0)
        safe = local.clamp(min=0, max=rows - 1)
        picked = logits.gather(1, safe.unsqueeze(1)).squeeze(1)
        picked = tp.where(inside, picked, tp.full_like(picked, float("-inf")))
        gpick = picked.clone()
        if world > 1:
            # The owning rank holds the real value; everyone else holds -inf.
            _dist().all_reduce(gpick, op=_dist().ReduceOp.MAX, group=group)
        gpick = tp.where(ignored, logz.detach(), gpick)
        loss = (logz - gpick)[first : first + local_tokens]

        ctx.save_for_backward(hidden_all, weight, exp, gsum, target)
        ctx.group = group
        ctx.shard_start = shard_start
        ctx.first = first
        ctx.local_tokens = local_tokens
        ctx.world = world
        ctx.exchange = exchange
        # A sharded weight gradient is complete on the owning rank and is not
        # reduced across ranks, so it carries the averaging the data-parallel
        # reduction would otherwise have applied.
        ctx.weight_scale = (
            ((1.0 / world) if weight_scale is None else float(weight_scale))
            if exchange
            else (1.0 if weight_scale is None else float(weight_scale))
        )
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        hidden_all, weight, exp, gsum, target = ctx.saved_tensors
        group = ctx.group
        world = ctx.world
        first, local_tokens = ctx.first, ctx.local_tokens

        if ctx.exchange:
            # The saved target already covers every rank's tokens (the forward
            # gathered it), so only the upstream gradient must be exchanged.
            grads = [tp.empty_like(grad_loss) for _ in range(world)]
            _dist().all_gather(grads, grad_loss.contiguous(), group=group)
            grad = tp.cat(grads)
        else:
            grad = grad_loss
        rows = weight.shape[0]
        local = target - ctx.shard_start
        inside = (local >= 0) & (local < rows) & (target >= 0)
        safe = local.clamp(min=0, max=rows - 1)

        # ``exp`` already holds exp(logits - max); the global sum is the only
        # remaining normalizer, so the softmax is exp / gsum.
        dlogits = exp / gsum.unsqueeze(1) * grad.unsqueeze(1)
        at_target = dlogits.gather(1, safe.unsqueeze(1)).squeeze(1)
        # Subtract the upstream gradient at the target row, but only on the
        # shard that actually holds it; then drop ignored tokens entirely.
        correction = grad * inside.to(grad.dtype)
        dlogits.scatter_(1, safe.unsqueeze(1), (at_target - correction).unsqueeze(1))
        dlogits = dlogits * (target >= 0).to(grad.dtype).unsqueeze(1)

        d_hidden = dlogits @ weight
        if world > 1:
            _dist().all_reduce(d_hidden, op=_dist().ReduceOp.SUM, group=group)
        d_weight = dlogits.t() @ hidden_all
        return (
            d_hidden[first : first + local_tokens],
            d_weight * ctx.weight_scale,
            None,
            None,
            None,
            None,
            None,
        )


def vocab_parallel_cross_entropy(hidden, weight, target, *, group=None, shard_start=0, gather=True, weight_scale=None):
    """Per-token cross entropy over a vocabulary-sharded projection.

    Args:
        hidden: ``[..., hidden_size]`` states for this rank's tokens.
        weight: ``[rows, hidden_size]`` local shard of the projection.
        target: ``[...]`` integer targets; negative values are ignored.
        group: process group the shards are split over.
        shard_start: first vocabulary row held by this rank.
        gather: exchange hidden states across ``group`` so every shard sees the
            whole batch. Required when the ranks carry different tokens; the
            weight gradient is then complete on the owning rank.
        weight_scale: multiplier on the weight gradient. Defaults to
            ``1 / world_size`` when the shards are split, because the sharded
            weight is not part of the data-parallel reduction and therefore
            needs the averaging that reduction applies to the other tensors.

    Returns:
        ``[...]`` per-token losses for this rank's tokens, differentiable with
        respect to ``hidden`` and ``weight``.
    """
    shape = tuple(hidden.shape[:-1])
    flat_hidden = hidden.reshape(-1, hidden.shape[-1])
    flat_target = target.reshape(-1)
    loss = _VocabParallelCrossEntropy.apply(flat_hidden, weight, flat_target, group, shard_start, gather, weight_scale)
    return loss.reshape(shape)


class VocabParallelHead(Module):
    """Output projection whose vocabulary rows are split across ranks.

    Use :func:`vocab_parallel_cross_entropy` (or :meth:`loss`) for training;
    :meth:`forward` returns only the local logit shard, so a gather is needed
    if you want full logits for inference.
    """

    def __init__(self, in_features: int, vocab_size: int, *, group=None, weight=None, bias: bool = False) -> None:
        super().__init__()
        if bias:
            raise NotImplementedError("VocabParallelHead does not implement an output bias")
        self.group = group
        self.world = _world_size(group)
        if vocab_size % self.world:
            raise ValueError(f"vocab_size {vocab_size} must be divisible by {self.world} ranks")
        self.in_features = in_features
        self.vocab_size = vocab_size
        self.local_vocab = vocab_size // self.world
        self.rank = _rank(group)
        self.shard_start = self.rank * self.local_vocab
        if weight is not None:
            if tuple(weight.shape) != (vocab_size, in_features):
                raise ValueError(f"weight must be [{vocab_size}, {in_features}], got {tuple(weight.shape)}")
            shard = weight[self.shard_start : self.shard_start + self.local_vocab]
            self.weight = Parameter(shard.clone().contiguous())
        else:
            self.weight = Parameter(tp.empty((self.local_vocab, in_features)))
            self.reset_parameters()

    def reset_parameters(self) -> None:
        kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden):
        return hidden @ self.weight.t()

    def loss(self, hidden, target, *, gather: bool = True, weight_scale=None):
        """Per-token cross entropy for this rank's tokens."""
        return vocab_parallel_cross_entropy(
            hidden,
            self.weight,
            target,
            group=self.group,
            shard_start=self.shard_start,
            gather=gather,
            weight_scale=weight_scale,
        )


__all__ = ["VocabParallelHead", "vocab_parallel_cross_entropy"]
