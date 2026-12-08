"""Optimizer/DDP overlap and hierarchical model averaging.

The overlap wrapper installs a communication hook, so a stub DDP records the
hook and the tests invoke it with hand-made buckets. Hierarchical averaging is
checked on a one-rank hierarchy, where every group is the default group.
"""

from collections import OrderedDict

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed.algorithms._optimizer_overlap import (
    optimizer_overlap,
)
from tensorplay.distributed.algorithms.model_averaging import (
    hierarchical_model_averager,
)


class _CountingOptimizer:
    def __init__(self, params, *args, **kwargs):
        self.param_groups = [{"params": list(params)}]
        self.args = args
        self.kwargs = kwargs
        self.steps = 0

    def step(self):
        self.steps += 1


class _Bucket:
    def __init__(self, params):
        self._params = list(params)

    def parameters(self):
        return list(self._params)


class _DDP:
    def __init__(self, module):
        self.module = module
        self.hook = None

    def register_comm_hook(self, state, hook):
        self.hook = hook


# --- overlap wrapper -------------------------------------------------------


def test_the_base_class_does_not_support_overlapped_ddp():
    with pytest.raises(NotImplementedError, match="does not support"):
        optimizer_overlap.OptimizerOverlap().register_ddp(object())


def test_the_factory_keeps_the_optimizer_arguments():
    wrapped = optimizer_overlap.as_overlapped_optim(
        _CountingOptimizer, ["params"], 3, lr=0.5
    )

    assert wrapped.optim_cls is _CountingOptimizer
    assert wrapped.optim_params == ["params"]
    assert wrapped.args == (3,)
    assert wrapped.kwargs == {"lr": 0.5}


def test_registering_installs_a_hook():
    module = tp.nn.Linear(2, 2)
    ddp = _DDP(module)

    optimizer_overlap.as_overlapped_optim(_CountingOptimizer, None).register_ddp(ddp)

    assert callable(ddp.hook)


def test_the_hook_creates_and_steps_an_optimizer_for_gradients():
    module = tp.nn.Linear(2, 2)
    first, second = list(module.parameters())
    first.grad = tp.ones_like(first)
    ddp = _DDP(module)
    optimizer_overlap.as_overlapped_optim(
        _CountingOptimizer, [first, second], lr=0.1
    ).register_ddp(ddp)

    ddp.hook(None, _Bucket([first, second]))

    optimizer = ddp._overlap_optim
    assert isinstance(optimizer, _CountingOptimizer)
    assert optimizer.param_groups[0]["params"] == [first]
    assert optimizer.kwargs == {"lr": 0.1}
    assert optimizer.steps == 1


def test_a_second_bucket_reuses_the_optimizer():
    module = tp.nn.Linear(2, 2)
    first, second = list(module.parameters())
    first.grad = tp.ones_like(first)
    ddp = _DDP(module)
    optimizer_overlap.as_overlapped_optim(
        _CountingOptimizer, [first, second]
    ).register_ddp(ddp)

    ddp.hook(None, _Bucket([first, second]))
    first.grad = None
    ddp.hook(None, _Bucket([first, second]))

    assert ddp._overlap_optim.steps == 2
    assert ddp._overlap_optim.param_groups[0]["params"] == []


def test_without_explicit_parameters_the_module_parameters_are_used():
    module = tp.nn.Linear(2, 2)
    first, second = list(module.parameters())
    first.grad = tp.ones_like(first)
    second.grad = tp.ones_like(second)
    ddp = _DDP(module)
    optimizer_overlap.as_overlapped_optim(_CountingOptimizer, None).register_ddp(ddp)

    ddp.hook(None, _Bucket([first, second]))

    assert ddp._overlap_optim.param_groups[0]["params"] == [first, second]


# --- hierarchical averager -------------------------------------------------


def build(periods, warmup_steps=0):
    return hierarchical_model_averager.HierarchicalModelAverager(
        OrderedDict(periods), warmup_steps=warmup_steps
    )


def test_a_hierarchy_needs_at_least_one_period(single_rank_group):
    with pytest.raises(ValueError, match="must not be empty"):
        build([])


def test_the_smallest_period_must_be_positive(single_rank_group):
    with pytest.raises(ValueError, match="minimum period"):
        build([(0, 1)])


def test_the_last_group_size_must_match_the_overall_group(single_rank_group):
    with pytest.raises(ValueError, match="must be equal to the size"):
        build([(2, 2)])


def test_the_warmup_length_must_not_be_negative(single_rank_group):
    with pytest.raises(ValueError, match="non-negative"):
        build([(2, 1)], warmup_steps=-1)


def test_a_maximum_period_of_one_warns(single_rank_group):
    with pytest.warns(UserWarning, match="no need to use model averaging"):
        build([(1, 1)])


def test_a_single_level_hierarchy_uses_the_default_group(single_rank_group):
    averager = build([(2, 1)])

    assert averager.warmup_steps == 0
    assert averager.step == 0
    assert averager.period_process_group_dict[2] is dist.group.WORLD


def test_averaging_is_the_identity_on_one_rank(single_rank_group):
    averager = build([(2, 1)])
    parameter = tp.nn.Parameter(tp.tensor([3.0, 5.0]))
    parameter.grad = tp.ones_like(parameter)

    averager.average_parameters([parameter])

    assert parameter.tolist() == [3.0, 5.0]
    assert averager.step == 1


def test_the_warmup_steps_skip_averaging(single_rank_group, monkeypatch):
    calls = []
    monkeypatch.setattr(
        hierarchical_model_averager.utils,
        "average_parameters_or_parameter_groups",
        lambda params, group: calls.append(group),
    )
    averager = build([(2, 1)], warmup_steps=1)

    averager.average_parameters([tp.nn.Parameter(tp.tensor([1.0]))])

    assert calls == []
    assert averager.step == 1


def test_the_selected_group_comes_from_the_largest_matching_period(
    single_rank_group,
):
    averager = build([(2, 1), (4, 1)])
    averager.period_process_group_dict = {2: "small", 4: "large"}

    averager.step = 2
    assert averager._find_process_group() == "small"
    averager.step = 4
    assert averager._find_process_group() == "large"
    averager.step = 3
    assert averager._find_process_group() is None
