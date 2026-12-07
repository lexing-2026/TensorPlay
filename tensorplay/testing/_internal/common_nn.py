"""Reference implementations and small helpers for ``nn`` tests.

The functions here compute an operator's result from first principles so a
test can compare the module implementation against mathematics rather than
against another framework.  They intentionally mirror the shape of the module
calls: ``reference(input, target, **kwargs)``.

Module fixtures live in :mod:`tensorplay.testing._internal.common_modules`;
this module only holds the math.
"""

import tensorplay as tp

__all__ = [
    "PRECISION",
    "get_weight",
    "get_reduction",
    "single_batch_reference_fn",
    "get_new_module_tests",
    "mseloss_reference",
    "l1loss_reference",
    "nllloss_reference",
    "cross_entropy_loss_reference",
    "kldivloss_reference",
    "softmax_reference",
    "log_softmax_reference",
]

PRECISION = 1e-5


def get_weight(m):
    """Returns the module's ``weight`` parameter, or ``None``."""
    return getattr(m, "weight", None)


def get_reduction(m):
    """Returns the module's ``reduction`` attribute, or ``None``."""
    return getattr(m, "reduction", None)


def _apply_reduction(loss, reduction):
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.mean()
    raise ValueError(f"unsupported reduction {reduction!r}")


def mseloss_reference(input, target, reduction="mean"):
    """Mean/sum/none squared error from first principles."""
    return _apply_reduction((input - target).pow(2), reduction)


def l1loss_reference(input, target, reduction="mean"):
    """Mean/sum/none absolute error from first principles."""
    return _apply_reduction((input - target).abs(), reduction)


def nllloss_reference(input, target, weight=None, ignore_index=-100,
                      reduction="mean"):
    """Negative log-likelihood for integer targets.

    ``input`` holds log-probabilities of shape ``(N, C)`` and ``target`` holds
    class indices of shape ``(N,)``.
    """
    n, c = input.shape
    flat = input.reshape(n, c)
    picked = flat[tp.arange(n), target]
    if weight is not None:
        picked = picked * weight[target]
    mask = target != ignore_index
    picked = picked[mask]
    total_weight = weight[target][mask].sum() if weight is not None else mask.sum()
    if reduction == "none":
        # Ignored positions keep the placeholder value of zero.
        out = tp.zeros(n, dtype=input.dtype, device=input.device)
        out[mask] = -picked
        return out
    if reduction == "sum":
        return -picked.sum()
    if reduction == "mean":
        return -picked.sum() / total_weight.to(input.dtype)
    raise ValueError(f"unsupported reduction {reduction!r}")


def log_softmax_reference(input, dim):
    shifted = input - input.max(dim, keepdim=True).values
    return shifted - shifted.exp().sum(dim, keepdim=True).log()


def softmax_reference(input, dim):
    return log_softmax_reference(input, dim).exp()


def cross_entropy_loss_reference(input, target, weight=None, ignore_index=-100,
                                 reduction="mean"):
    """Cross entropy as ``log_softmax`` followed by NLL."""
    log_probs = log_softmax_reference(input, 1)
    return nllloss_reference(
        log_probs, target, weight=weight, ignore_index=ignore_index,
        reduction=reduction,
    )


def kldivloss_reference(input, target, reduction="mean", log_target=False):
    """Kullback-Leibler divergence for probability or log-probability targets."""
    if log_target:
        loss = target.exp() * (target - input)
    else:
        # ``target`` may contain zeros, whose contribution is defined as zero.
        loss = tp.where(target > 0, target * (target.log() - input), 0.0)
    if reduction == "batchmean":
        return loss.sum() / input.shape[0]
    return _apply_reduction(loss, reduction)


def single_batch_reference_fn(input, parameters, module):
    """Applies ``module`` to the first element of a batched input.

    Used for modules whose output is independent across the batch dimension.
    ``parameters`` is accepted for signature compatibility and is unused.
    """
    if isinstance(input, tp.Tensor):
        return module(input[:1])
    return module(input)


def get_new_module_tests():
    """Returns a mapping from module name to its :class:`ModuleInfo`.

    Imported lazily so this math-only module does not pull in the fixture
    constructors at import time.
    """
    from tensorplay.testing._internal.common_modules import get_module_infos

    return {info.name: info for info in get_module_infos()}
