# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel layers.

Splits a transformer's projections across a process group:

* ``ColumnParallelLinear`` shards the output features. The input is replicated,
  each rank computes its own output slice, and the input gradient is summed
  across ranks in backward.
* ``RowParallelLinear`` shards the input features. The activations are already
  split from the previous column-parallel layer, the partial outputs are summed
  in forward, and the input gradient stays local.
* ``QKVParallelLinear`` is a column-parallel layer that keeps attention head
  boundaries aligned with the fused query/key/value layout.
* ``VocabParallelEmbedding`` shards the token table; a lookup all-reduces the
  rows owned by the other ranks.

Together they form the standard tensor-parallel block: attention and MLP
weights are split, the residual stream and layer norms stay replicated, and the
only collectives are one all-reduce per row-parallel projection plus the
embedding gather. Pair it with a data-parallel group for 3-D parallelism, or
use it alone to fit a model that does not fit on one device.
"""

from __future__ import annotations

import math

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.autograd.function import Function
from tensorplay.nn.init import kaiming_uniform_, normal_
from tensorplay.nn.modules.module import Module
from tensorplay.nn.parameter import Parameter


def _dist():
    """Imported lazily: the package is still initializing when this module loads."""
    import tensorplay.distributed as dist

    return dist


def _group_size(group=None) -> int:
    dist = _dist()
    if group is None and (not dist.is_available() or not dist.is_initialized()):
        return 1
    return dist.get_world_size(group) if group is not None else dist.get_world_size()


def _group_rank(group=None) -> int:
    dist = _dist()
    if group is None and (not dist.is_available() or not dist.is_initialized()):
        return 0
    return dist.get_rank(group) if group is not None else dist.get_rank()


class _ReduceForward(Function):
    """Sum a replicated result across ranks; the backward keeps it replicated."""

    @staticmethod
    def forward(ctx, tensor, group):
        out = tensor.clone()
        if _group_size(group) > 1:
            _dist().all_reduce(out, op=_dist().ReduceOp.SUM, group=group)
        return out

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class _ReduceBackward(Function):
    """Identity forward; the backward sums the input gradient across ranks."""

    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        return tensor

    @staticmethod
    def backward(ctx, grad):
        if _group_size(ctx.group) > 1:
            grad = grad.clone()
            _dist().all_reduce(grad, op=_dist().ReduceOp.SUM, group=ctx.group)
        return grad, None


class _GatherForward(Function):
    """Concatenate the output shards; the backward keeps this rank's slice."""

    @staticmethod
    def forward(ctx, tensor, group):
        world = _group_size(group)
        ctx.world = world
        ctx.rank = _group_rank(group)
        if world == 1:
            return tensor
        parts = [tp.empty_like(tensor) for _ in range(world)]
        _dist().all_gather(parts, tensor.contiguous(), group=group)
        return tp.cat(parts, dim=tensor.dim() - 1)

    @staticmethod
    def backward(ctx, grad):
        if ctx.world == 1:
            return grad, None
        width = grad.shape[-1] // ctx.world
        start = ctx.rank * width
        return grad[..., start : start + width], None


def _sequence_dim(dim: int, rank: int) -> int:
    return dim if dim >= 0 else dim + rank


def _all_gather_dim(tensor, group, dim: int):
    """Concatenate every rank's local shard along ``dim``."""
    world = _group_size(group)
    if world == 1:
        return tensor
    moved = tensor.movedim(dim, 0).contiguous()
    parts = [tp.empty_like(moved) for _ in range(world)]
    _dist().all_gather(parts, moved, group=group)
    return tp.cat(parts, dim=0).movedim(0, dim)


def _reduce_scatter_dim(tensor, group, dim: int):
    """Sum the tensors across ranks, then keep this rank's slice along ``dim``."""
    world = _group_size(group)
    if world == 1:
        return tensor
    moved = tensor.movedim(dim, 0).contiguous()
    size = moved.shape[0]
    if size % world:
        raise ValueError(f"sequence length {size} must divide by {world} ranks")
    out = tp.empty(
        (size // world, *moved.shape[1:]),
        dtype=moved.dtype,
        device=moved.device,
    )
    _dist().reduce_scatter_tensor(out, moved, group=group)
    return out.movedim(0, dim)


class _GatherSequence(Function):
    """Reconstruct the full sequence before a projection that needs all tokens.

    The input is sharded along the sequence dimension. The backward is the
    matching reduce-scatter: every rank holds the partial gradient contributed
    by its own weight shard, and the sum is split back into sequence shards.
    """

    @staticmethod
    def forward(ctx, tensor, group, dim):
        ctx.group = group
        ctx.dim = _sequence_dim(dim, tensor.dim())
        return _all_gather_dim(tensor, group, ctx.dim)

    @staticmethod
    def backward(ctx, grad):
        return _reduce_scatter_dim(grad, ctx.group, ctx.dim), None, None


class _GatherSequenceReplicated(Function):
    """Reconstruct the full sequence when the consumer is replicated.

    A loss computed on gathered logits produces the same gradient on every
    rank. The backward therefore keeps this rank's sequence slice instead of
    summing the (already complete) gradients across ranks.
    """

    @staticmethod
    def forward(ctx, tensor, group, dim):
        world = _group_size(group)
        ctx.dim = _sequence_dim(dim, tensor.dim())
        ctx.world = world
        ctx.rank = _group_rank(group)
        return _all_gather_dim(tensor, group, ctx.dim)

    @staticmethod
    def backward(ctx, grad):
        if ctx.world == 1:
            return grad, None, None
        moved = grad.movedim(ctx.dim, 0)
        width = moved.shape[0] // ctx.world
        return (
            moved[ctx.rank * width : (ctx.rank + 1) * width].movedim(0, ctx.dim),
            None,
            None,
        )


class _ScatterSequence(Function):
    """Keep this rank's sequence shard; the backward reconstructs the full one."""

    @staticmethod
    def forward(ctx, tensor, group, dim):
        world = _group_size(group)
        ctx.group = group
        ctx.dim = _sequence_dim(dim, tensor.dim())
        ctx.world = world
        ctx.rank = _group_rank(group)
        if world == 1:
            return tensor
        moved = tensor.movedim(ctx.dim, 0)
        size = moved.shape[0]
        if size % world:
            raise ValueError(f"sequence length {size} must divide by {world} ranks")
        width = size // world
        return moved[ctx.rank * width : (ctx.rank + 1) * width].movedim(0, ctx.dim)

    @staticmethod
    def backward(ctx, grad):
        if ctx.world == 1:
            return grad, None, None
        return _all_gather_dim(grad, ctx.group, ctx.dim), None, None


class _ReduceScatterSequence(Function):
    """Sum partial outputs across ranks and hand each rank its sequence shard."""

    @staticmethod
    def forward(ctx, tensor, group, dim):
        ctx.group = group
        ctx.dim = _sequence_dim(dim, tensor.dim())
        return _reduce_scatter_dim(tensor, group, ctx.dim)

    @staticmethod
    def backward(ctx, grad):
        return _all_gather_dim(grad, ctx.group, ctx.dim), None, None


class SequenceParallelOutput(Module):
    """Wrap a replicated module whose output should enter the sequence-sharded region."""

    def __init__(self, module, group, *, sequence_dim: int = 1) -> None:
        super().__init__()
        self.module = module
        self.group = group
        self.sequence_dim = sequence_dim

    def forward(self, *args, **kwargs):
        out = self.module(*args, **kwargs)
        return _ScatterSequence.apply(out, self.group, self.sequence_dim)


def gather_sequence(
    tensor,
    group=None,
    *,
    sequence_dim: int = 1,
    reduce_grad: bool = True,
):
    """All-gather a sequence-sharded activation before a head or loss.

    ``reduce_grad=True`` is the projection case: the consumer sees a different
    weight shard on every rank, so its input gradients are partial and the
    backward reduce-scatters the sum. Pass ``False`` when the consumer is
    replicated (a loss over gathered logits): every rank then holds the same
    complete gradient and the backward keeps its own sequence slice.
    """
    function = _GatherSequence if reduce_grad else _GatherSequenceReplicated
    return function.apply(tensor, group, sequence_dim)


def _full_or_shard(full, shard, *, dim=0, start=0, length=None):
    """Take a contiguous slice of a full tensor, or fall back to the shard."""
    if full is not None:
        full = full.detach()
        if dim == 0:
            return full[start : start + length]
        return full[..., start : start + length]
    return shard


def _init_weight(shape, *, device=None, dtype=None):
    weight = tp.empty(shape, device=device, dtype=dtype)
    kaiming_uniform_(weight, a=math.sqrt(5))
    return weight


def _init_bias(length, in_features, *, device=None, dtype=None):
    bound = 1.0 / math.sqrt(in_features) if in_features > 0 else 0.0
    return tp.empty((length,), device=device, dtype=dtype).uniform_(-bound, bound)


class ColumnParallelLinear(Module):
    """Linear layer whose output features are split across ``group``."""

    weight_parallel = True
    bias_parallel = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group=None,
        bias: bool = True,
        gather_output: bool = False,
        sequence_parallel: bool = False,
        sequence_dim: int = 1,
        weight=None,
        bias_weight=None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        world = _group_size(group)
        if out_features % world:
            raise ValueError(f"out_features {out_features} must divide by {world} ranks")
        self.in_features = in_features
        self.out_features = out_features
        self.out_per_rank = out_features // world
        self.group = group
        self.gather_output = gather_output
        self.sequence_parallel = sequence_parallel
        self.sequence_dim = sequence_dim
        self.rank = _group_rank(group)
        self.start = self.rank * self.out_per_rank
        local = _full_or_shard(
            weight,
            _init_weight((self.out_per_rank, in_features), device=device, dtype=dtype),
            dim=0,
            start=self.start,
            length=self.out_per_rank,
        )
        self.weight = Parameter(local.clone().contiguous())
        if bias:
            local_bias = _full_or_shard(
                bias_weight,
                _init_bias(self.out_per_rank, in_features, device=device, dtype=dtype),
                dim=0,
                start=self.start,
                length=self.out_per_rank,
            )
            self.bias = Parameter(local_bias.clone().contiguous())
        else:
            self.bias = None

    def forward(self, x):
        # The projection needs every sequence position, while the residual
        # stream is sequence-sharded. Reconstruct the full sequence here; the
        # backward reduce-scatters the summed input gradient back to the shard.
        if self.sequence_parallel:
            # The gather's backward already sums the per-rank input gradients
            # and splits them back into sequence shards, so a second all-reduce
            # would double the residual gradient.
            x = _GatherSequence.apply(x, self.group, self.sequence_dim)
        else:
            # Backward sums the input gradient because each rank saw only its
            # slice of the output, so the full input gradient is the sum.
            x = _ReduceBackward.apply(x, self.group)
        out = x @ self.weight.t()
        if self.bias is not None:
            out = out + self.bias
        if self.gather_output:
            out = _GatherForward.apply(out, self.group)
        return out


class RowParallelLinear(Module):
    """Linear layer whose input features are split across ``group``."""

    weight_parallel = True
    bias_parallel = False

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group=None,
        bias: bool = True,
        sequence_parallel: bool = False,
        sequence_dim: int = 1,
        weight=None,
        bias_weight=None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        world = _group_size(group)
        if in_features % world:
            raise ValueError(f"in_features {in_features} must divide by {world} ranks")
        self.in_features = in_features
        self.out_features = out_features
        self.in_per_rank = in_features // world
        self.group = group
        self.sequence_parallel = sequence_parallel
        self.sequence_dim = sequence_dim
        self.rank = _group_rank(group)
        self.start = self.rank * self.in_per_rank
        local = _full_or_shard(
            weight,
            _init_weight((out_features, self.in_per_rank), device=device, dtype=dtype),
            dim=1,
            start=self.start,
            length=self.in_per_rank,
        )
        self.weight = Parameter(local.clone().contiguous())
        if bias:
            full_bias = (
                bias_weight.detach().clone()
                if bias_weight is not None
                else _init_bias(out_features, in_features, device=device, dtype=dtype)
            )
            self.bias = Parameter(full_bias.contiguous())
        else:
            self.bias = None

    def forward(self, x):
        out = x @ self.weight.t()
        # Each rank holds a partial sum over its input slice. With a
        # sequence-sharded residual stream, sum and split in one pass instead
        # of materializing the full-sequence sum on every rank.
        if self.sequence_parallel:
            out = _ReduceScatterSequence.apply(out, self.group, self.sequence_dim)
        else:
            out = _ReduceForward.apply(out, self.group)
        if self.bias is not None:
            out = out + self.bias
        return out


class QKVParallelLinear(Module):
    """Column-parallel query/key/value projection with head-aligned shards.

    The fused weight is laid out as ``[q; k; v]`` with one block of
    ``head_dim`` rows per head. A naive row split would cut a head in half, so
    each rank takes its own head range from each of the three blocks.
    """

    weight_parallel = True
    bias_parallel = True

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        *,
        group=None,
        bias: bool = True,
        sequence_parallel: bool = False,
        sequence_dim: int = 1,
        weight=None,
        bias_weight=None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        world = _group_size(group)
        if num_heads % world:
            raise ValueError(f"num_heads {num_heads} must divide by {world} ranks")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.local_heads = num_heads // world
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.head_dim = hidden_size // num_heads
        self.local_hidden = self.local_heads * self.head_dim
        self.group = group
        self.sequence_parallel = sequence_parallel
        self.sequence_dim = sequence_dim
        self.rank = _group_rank(group)
        lo = self.rank * self.local_hidden
        hi = lo + self.local_hidden

        def slice_qkv(full):
            full = full.detach()
            q = full[:hidden_size]
            k = full[hidden_size : 2 * hidden_size]
            v = full[2 * hidden_size : 3 * hidden_size]
            return tp.cat([q[lo:hi], k[lo:hi], v[lo:hi]], dim=0)

        if weight is not None:
            local = slice_qkv(weight)
        else:
            full = _init_weight((3 * hidden_size, hidden_size), device=device, dtype=dtype)
            local = slice_qkv(full)
            del full
        self.weight = Parameter(local.clone().contiguous())
        if bias:
            if bias_weight is not None:
                local_bias = slice_qkv(bias_weight.reshape(3 * hidden_size, 1)).reshape(-1)
            else:
                local_bias = _init_bias(3 * self.local_hidden, hidden_size, device=device, dtype=dtype)
            self.bias = Parameter(local_bias.clone().contiguous())
        else:
            self.bias = None

    def forward(self, x):
        if self.sequence_parallel:
            x = _GatherSequence.apply(x, self.group, self.sequence_dim)
        else:
            x = _ReduceBackward.apply(x, self.group)
        out = x @ self.weight.t()
        if self.bias is not None:
            out = out + self.bias
        return out


class VocabParallelEmbedding(Module):
    """Token embedding table split across ``group``.

    A lookup is local only when the token is in this rank's range; the rows the
    other ranks own are filled by a sum all-reduce. The weight gradient needs no
    reduction: every row belongs to exactly one rank, and the reduced forward
    hands every rank the same upstream gradient.
    """

    weight_parallel = True
    bias_parallel = False

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        group=None,
        weight=None,
        sequence_parallel: bool = False,
        sequence_dim: int = 1,
    ) -> None:
        super().__init__()
        world = _group_size(group)
        if num_embeddings % world:
            raise ValueError(f"num_embeddings {num_embeddings} must divide by {world} ranks")
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.num_per_rank = num_embeddings // world
        self.group = group
        self.sequence_parallel = sequence_parallel
        self.sequence_dim = sequence_dim
        self.rank = _group_rank(group)
        self.start = self.rank * self.num_per_rank
        if weight is not None:
            local = weight.detach()[self.start : self.start + self.num_per_rank]
        else:
            local = tp.empty((self.num_per_rank, embedding_dim))
            normal_(local, mean=0.0, std=1.0)
        self.weight = Parameter(local.clone().contiguous())

    def forward(self, ids):
        local = ids - self.start
        inside = (local >= 0) & (local < self.num_per_rank)
        safe = local.clamp(min=0, max=self.num_per_rank - 1)
        out = F.embedding(safe, self.weight)
        out = out * inside.unsqueeze(-1).to(out.dtype)
        out = _ReduceForward.apply(out, self.group)
        if self.sequence_parallel:
            out = _ScatterSequence.apply(out, self.group, self.sequence_dim)
        return out


class TensorParallelPlan:
    """Marks modules for conversion and gives the driver a single entry point."""

    def __init__(self, group, num_heads: int) -> None:
        self.group = group
        self.num_heads = num_heads


def column_parallel(
    module,
    group,
    *,
    gather_output: bool = False,
    sequence_parallel: bool = False,
    sequence_dim: int = 1,
):
    return ColumnParallelLinear(
        module.in_features,
        module.out_features,
        group=group,
        bias=module.bias is not None,
        gather_output=gather_output,
        sequence_parallel=sequence_parallel,
        sequence_dim=sequence_dim,
        weight=module.weight,
        bias_weight=module.bias,
    )


def row_parallel(module, group, *, sequence_parallel: bool = False, sequence_dim: int = 1):
    return RowParallelLinear(
        module.in_features,
        module.out_features,
        group=group,
        bias=module.bias is not None,
        sequence_parallel=sequence_parallel,
        sequence_dim=sequence_dim,
        weight=module.weight,
        bias_weight=module.bias,
    )


def _replace_module(root, qualified_name: str, factory) -> None:
    parent_path, _, attr = qualified_name.rpartition(".")
    parent = root
    if parent_path:
        for part in parent_path.split("."):
            parent = getattr(parent, part)
    if attr.isdigit():
        index = int(attr)
        parent[index] = factory(parent[index])
        return
    target = getattr(parent, attr)
    parent.add_module(attr, factory(target))


def _plan_entry(plan: dict, name: str):
    """Most specific pattern wins; exact names beat wildcards."""
    best = None
    best_key = None
    for pattern, entry in plan.items():
        if pattern == name:
            return entry
        if _matches(pattern, name):
            key = (pattern.count("."), -pattern.count("*"), len(pattern))
            if best_key is None or key > best_key:
                best, best_key = entry, key
    return best


def _matches(pattern: str, name: str) -> bool:
    from fnmatch import fnmatchcase

    return fnmatchcase(name, pattern)


def tp_sharded_parameter_names(module) -> set[str]:
    """Qualified parameter names that hold a rank-specific shard.

    The data-parallel reduction must skip these: each rank owns a different
    slice, so the correct gradient is already local and an element-wise
    all-reduce would either mix unrelated rows or double-count.
    """
    from tensorplay.nn.parallel.vocab_parallel import VocabParallelHead

    classes = (
        ColumnParallelLinear,
        RowParallelLinear,
        QKVParallelLinear,
        VocabParallelEmbedding,
        VocabParallelHead,
    )
    sharded = set()
    for name, submodule in module.named_modules():
        if not isinstance(submodule, classes):
            continue
        prefix = f"{name}." if name else ""
        if isinstance(submodule, VocabParallelHead) or getattr(submodule, "weight_parallel", False):
            sharded.add(f"{prefix}weight")
        if getattr(submodule, "bias_parallel", False) and getattr(submodule, "bias", None) is not None:
            sharded.add(f"{prefix}bias")
    return sharded


def apply_tensor_parallel(
    module,
    group,
    plan: dict | None = None,
    *,
    sequence_parallel: bool = False,
    sequence_dim: int = 1,
):
    """Rewrite a replicated model into tensor-parallel layers in place.

    ``plan`` maps module names (``fnmatch`` patterns) to a style:

    ``"column"``
        Shard output features; the input gradient is all-reduced in backward.
    ``"column-gather"``
        Same, and all-gather the output so downstream code sees full features.
    ``"row"``
        Shard input features; partial outputs are all-reduced in forward.
    ``("qkv", num_heads)``
        Column-parallel query/key/value projection that keeps each rank's
        shard aligned to whole attention heads.
    ``"vocab"``
        Shard a token embedding table by vocabulary rows.
    ``"replicate"``
        Leave the module untouched (layer norms, positional tables).
    ``"sequence"``
        Wrap a replicated module so its output enters the sequence-sharded
        region (a positional embedding, for example).

    ``sequence_parallel=True`` enables the sequence-sharded residual stream on
    the converted projections and token embedding: column-parallel layers
    all-gather the sequence before computing, row-parallel layers sum and
    reduce-scatter in one pass, and the embedding keeps only this rank's
    positions after its vocabulary all-reduce. Norms and residuals then run on
    the shard, and :func:`gather_sequence` restores the full sequence before
    an output head.

    Returns the set of qualified names whose parameters are shards, which the
    caller forwards to the data-parallel reducer as an ignore list.
    """
    if plan is None:
        plan = getattr(module, "tp_plan", None)
        if callable(plan):
            plan = plan()
    if not plan:
        raise ValueError("tensor parallelism needs a plan: pass one explicitly or expose `tp_plan` on the model")
    specs = []
    for name, submodule in module.named_modules():
        if not name:
            continue
        entry = _plan_entry(plan, name)
        if entry is None or entry == "replicate":
            continue
        specs.append((name, entry))

    for name, entry in specs:
        if entry == "column":
            _replace_module(
                module,
                name,
                lambda m, g=group, sp=sequence_parallel, d=sequence_dim: column_parallel(
                    m, g, sequence_parallel=sp, sequence_dim=d
                ),
            )
        elif entry == "column-gather":
            _replace_module(
                module,
                name,
                lambda m, g=group: column_parallel(m, g, gather_output=True),
            )
        elif entry == "row":
            _replace_module(
                module,
                name,
                lambda m, g=group, sp=sequence_parallel, d=sequence_dim: row_parallel(
                    m, g, sequence_parallel=sp, sequence_dim=d
                ),
            )
        elif entry == "vocab":

            def make_vocab(m, g=group, sp=sequence_parallel, d=sequence_dim):
                return VocabParallelEmbedding(
                    m.num_embeddings,
                    m.embedding_dim,
                    group=g,
                    weight=m.weight,
                    sequence_parallel=sp,
                    sequence_dim=d,
                )

            _replace_module(module, name, make_vocab)
        elif entry == "sequence":
            _replace_module(
                module,
                name,
                lambda m, g=group, d=sequence_dim: SequenceParallelOutput(m, g, sequence_dim=d),
            )
        elif isinstance(entry, (tuple, list)) and entry[0] == "qkv":
            num_heads = int(entry[1])

            def make_qkv(m, g=group, heads=num_heads, sp=sequence_parallel, d=sequence_dim):
                return QKVParallelLinear(
                    m.in_features,
                    heads,
                    group=g,
                    bias=m.bias is not None,
                    sequence_parallel=sp,
                    sequence_dim=d,
                    weight=m.weight,
                    bias_weight=m.bias,
                )

            _replace_module(module, name, make_qkv)
        else:
            raise ValueError(f"unknown tensor-parallel style {entry!r} for {name!r}")
    module._tp_group = group
    module._tp_sharded_parameter_names = tp_sharded_parameter_names(module)
    return module._tp_sharded_parameter_names


__all__ = [
    "ColumnParallelLinear",
    "QKVParallelLinear",
    "RowParallelLinear",
    "SequenceParallelOutput",
    "TensorParallelPlan",
    "VocabParallelEmbedding",
    "apply_tensor_parallel",
    "column_parallel",
    "gather_sequence",
    "row_parallel",
    "tp_sharded_parameter_names",
]
