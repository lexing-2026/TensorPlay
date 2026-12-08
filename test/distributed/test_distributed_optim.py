"""Optimizer helpers that distribute sharded state or step parameters by hand.

A one-rank group keeps every parameter on the local shard, so the update rules
can be compared with the plain optimizers while the wrapper bookkeeping
(consolidation, averager steps, join metadata) stays observable.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.algorithms.join import JoinHook
from tensorplay.distributed.algorithms.model_averaging import averagers
from tensorplay.distributed.optim import (
    PostLocalSGDOptimizer,
    ZeroRedundancyOptimizer,
    as_functional_optim,
)
from tensorplay.distributed.optim.utils import (
    functional_optim_map,
    register_functional_optim,
)


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


class _Model(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = tp.nn.Linear(3, 2)

    def forward(self, value):
        return self.linear(value)


def model():
    tp.manual_seed(0)
    return _Model()


def parameter(values):
    value = tp.nn.Parameter(tp.tensor(values, dtype=tp.float32))
    value.grad = tp.ones_like(value)
    return value


FUNCTIONAL_CLASSES = [
    tp.optim.SGD,
    tp.optim.Adam,
    tp.optim.AdamW,
    tp.optim.Adagrad,
    tp.optim.Adadelta,
    tp.optim.Adamax,
    tp.optim.RMSprop,
    tp.optim.Rprop,
]


# --- functional optimizers -------------------------------------------------


@pytest.mark.parametrize("optimizer_class", FUNCTIONAL_CLASSES)
def test_as_functional_optim_creates_an_empty_optimizer(optimizer_class):
    functional = as_functional_optim(optimizer_class, lr=0.1)

    assert functional.param_group["params"] == []
    assert functional.state == {}
    assert functional.defaults["lr"] == 0.1


def test_as_functional_optim_rejects_unknown_classes():
    with pytest.raises(ValueError, match="does not have a functional counterpart"):
        as_functional_optim(object)


def test_a_custom_functional_optimizer_can_be_registered():
    class _Custom:
        def __init__(self, params, **kwargs):
            self.params = params

    register_functional_optim("custom-optimizer", _Custom)

    try:
        assert isinstance(as_functional_optim("custom-optimizer"), _Custom)
        assert functional_optim_map["custom-optimizer"] is _Custom
    finally:
        functional_optim_map.pop("custom-optimizer", None)


def test_functional_sgd_matches_the_local_optimizer():
    reference = parameter([1.0, 2.0])
    candidate = parameter([1.0, 2.0])

    tp.optim.SGD([reference], lr=0.1).step()
    as_functional_optim(tp.optim.SGD, lr=0.1).step_param(candidate, candidate.grad)

    assert candidate.tolist() == reference.tolist()


def test_functional_sgd_tracks_the_momentum_buffer():
    value = parameter([1.0, 2.0])
    functional = as_functional_optim(tp.optim.SGD, lr=0.1, momentum=0.9)

    functional.step_param(value, tp.ones(2))
    functional.step_param(value, tp.ones(2))

    state = functional.state[value]
    assert "momentum_buffer" in state
    assert state["momentum_buffer"].tolist() == pytest.approx([1.9, 1.9])


def test_step_param_ignores_a_missing_gradient():
    value = parameter([1.0, 2.0])
    functional = as_functional_optim(tp.optim.SGD, lr=0.1)

    assert functional.step_param(value, None) is None
    assert functional.state == {}
    assert value.tolist() == [1.0, 2.0]


def test_step_checks_the_gradient_count():
    functional = as_functional_optim(tp.optim.SGD, lr=0.1)

    with pytest.raises(ValueError, match="does not equal"):
        functional.step([tp.ones(2)])


# --- zero redundancy optimizer ---------------------------------------------


def test_zero_redundancy_wraps_the_local_optimizer(single_rank_group):
    optimizer = ZeroRedundancyOptimizer(
        model().parameters(), optimizer_class=tp.optim.SGD, lr=0.1, momentum=0.9
    )

    assert optimizer.world_size == 1
    assert optimizer.rank == 0
    assert optimizer.global_rank == 0
    assert optimizer.process_group is single_rank_group.group.WORLD
    assert isinstance(optimizer.optim, tp.optim.SGD)
    assert optimizer.defaults == {"lr": 0.1, "momentum": 0.9}
    assert optimizer.parameters_as_bucket_view is False


def test_zero_redundancy_step_matches_the_local_optimizer():
    first = model()
    second = model()
    first.linear(tp.ones(3)).sum().backward()
    second.linear(tp.ones(3)).sum().backward()

    sharded = ZeroRedundancyOptimizer(
        first.parameters(), optimizer_class=tp.optim.SGD, lr=0.1, momentum=0.9
    )
    sharded.step()
    reference = tp.optim.SGD(second.parameters(), lr=0.1, momentum=0.9)
    reference.step()

    assert first.linear.weight.tolist() == second.linear.weight.tolist()


def test_consolidated_state_uses_parameter_indices():
    module = model()
    optimizer = ZeroRedundancyOptimizer(
        module.parameters(), optimizer_class=tp.optim.SGD, lr=0.1, momentum=0.9
    )
    module.linear(tp.ones(3)).sum().backward()
    optimizer.step()
    optimizer.consolidate_state_dict()

    state = optimizer.state_dict()

    assert sorted(state) == ["param_groups", "state"]
    assert sorted(state["state"]) == [0, 1]
    assert state["param_groups"][0]["params"] == [0, 1]


def test_state_dict_requires_consolidation():
    optimizer = ZeroRedundancyOptimizer(
        model().parameters(), optimizer_class=tp.optim.SGD, lr=0.1
    )

    with pytest.raises(RuntimeError, match="has not been consolidated"):
        optimizer.state_dict()


def test_load_state_dict_restores_the_local_state():
    source_model = model()
    source = ZeroRedundancyOptimizer(
        source_model.parameters(),
        optimizer_class=tp.optim.SGD,
        lr=0.1,
        momentum=0.9,
    )
    source_model.linear(tp.ones(3)).sum().backward()
    source.step()
    source.consolidate_state_dict()
    state = source.state_dict()

    target_model = model()
    target = ZeroRedundancyOptimizer(
        target_model.parameters(),
        optimizer_class=tp.optim.SGD,
        lr=0.1,
        momentum=0.9,
    )
    target.load_state_dict(state)

    assert len(target.optim.state) == 2
    assert target.param_groups[0]["lr"] == 0.1


def test_add_param_group_appends_a_group():
    optimizer = ZeroRedundancyOptimizer(
        model().parameters(), optimizer_class=tp.optim.SGD, lr=0.1
    )
    extra = tp.nn.Linear(3, 1)

    optimizer.add_param_group({"params": list(extra.parameters()), "lr": 0.5})

    assert [group["lr"] for group in optimizer.param_groups] == [0.1, 0.5]
    assert len(optimizer.optim.param_groups) == 2


def test_an_empty_parameter_list_is_rejected():
    with pytest.raises(ValueError, match="empty parameter list"):
        ZeroRedundancyOptimizer([], optimizer_class=tp.optim.SGD, lr=0.1)


def test_a_non_optimizer_class_is_rejected():
    with pytest.raises(TypeError):
        ZeroRedundancyOptimizer(
            model().parameters(), optimizer_class=object, lr=0.1
        )


def test_bucket_view_groups_the_parameters():
    optimizer = ZeroRedundancyOptimizer(
        model().parameters(),
        optimizer_class=tp.optim.SGD,
        lr=0.1,
        parameters_as_bucket_view=True,
    )

    assert optimizer.parameters_as_bucket_view is True
    assert len(optimizer._buckets) == 1
    assert sorted(len(bucket) for bucket in optimizer._buckets) == [1]


def test_the_join_hook_describes_the_optimizer(single_rank_group):
    optimizer = ZeroRedundancyOptimizer(
        model().parameters(), optimizer_class=tp.optim.SGD, lr=0.1
    )

    assert isinstance(optimizer.join_hook(), JoinHook)
    assert optimizer.join_device == "cpu"
    assert optimizer.join_process_group is single_rank_group.group.WORLD


def test_zero_grad_clears_the_gradients():
    module = model()
    optimizer = ZeroRedundancyOptimizer(
        module.parameters(), optimizer_class=tp.optim.SGD, lr=0.1
    )
    module.linear(tp.ones(3)).sum().backward()

    optimizer.zero_grad()

    assert all(value.grad is None for value in module.parameters())


# --- post-local SGD --------------------------------------------------------


def test_post_local_wraps_the_local_optimizer():
    local = tp.optim.SGD(model().parameters(), lr=0.1)
    averager = averagers.PeriodicModelAverager(period=2)

    optimizer = PostLocalSGDOptimizer(local, averager)

    assert optimizer.optim is local
    assert optimizer.averager is averager
    assert optimizer.param_groups is local.param_groups
    assert optimizer.state is local.state


def test_post_local_step_runs_the_averager():
    module = model()
    local = tp.optim.SGD(module.parameters(), lr=0.1)
    averager = averagers.PeriodicModelAverager(period=2)
    optimizer = PostLocalSGDOptimizer(local, averager)
    module.linear(tp.ones(3)).sum().backward()

    optimizer.step()

    assert averager.step == 1


def test_post_local_state_dict_records_the_averager_step():
    local = tp.optim.SGD(model().parameters(), lr=0.1)
    averager = averagers.PeriodicModelAverager(period=2)
    averager.step = 7
    optimizer = PostLocalSGDOptimizer(local, averager)

    state = optimizer.state_dict()

    assert state["step"] == 7


def test_post_local_restores_the_averager_step():
    local = tp.optim.SGD(model().parameters(), lr=0.1)
    averager = averagers.PeriodicModelAverager(period=2)
    optimizer = PostLocalSGDOptimizer(local, averager)
    state = dict(optimizer.state_dict())
    state["step"] = 5

    optimizer.load_state_dict(state)

    assert averager.step == 5


def test_post_local_warns_when_the_step_is_missing():
    local = tp.optim.SGD(model().parameters(), lr=0.1)
    averager = averagers.PeriodicModelAverager(period=2)
    averager.step = 3
    optimizer = PostLocalSGDOptimizer(local, averager)
    state = dict(optimizer.state_dict())
    state.pop("step")

    with pytest.warns(UserWarning, match="does not contain a step"):
        optimizer.load_state_dict(state)

    assert averager.step == 0
