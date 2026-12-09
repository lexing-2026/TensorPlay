"""Hierarchical model averaging.

The averager builds one process group per averaging period and selects the
largest period that divides the current step. The tests use a one-rank world
so the groups are trivial, plus a monkeypatched hierarchy for the subgroup
construction path.
"""

import warnings
from collections import OrderedDict

import pytest

import tensorplay as tp
from tensorplay.distributed.algorithms.model_averaging import averagers
from tensorplay.distributed.algorithms.model_averaging import utils
from tensorplay.distributed.algorithms.model_averaging.hierarchical_model_averager import (
    HierarchicalModelAverager,
)


def parameter(values, grad=None):
    value = tp.nn.Parameter(tp.tensor(values, dtype=tp.float32))
    if grad is not None:
        value.grad = tp.tensor(grad, dtype=tp.float32)
    return value


@pytest.fixture
def averager(single_rank_group):
    return HierarchicalModelAverager({2: 1, 4: 1})


# --- construction ----------------------------------------------------------


def test_the_averager_starts_at_step_zero(averager):
    assert averager.step == 0
    assert averager.warmup_steps == 0
    assert averager._periods == [2, 4]


def test_periods_keep_their_order(averager):
    assert list(averager.period_process_group_dict) == [2, 4]
    assert isinstance(averager.period_process_group_dict, OrderedDict)


def test_the_world_sized_period_uses_the_process_group(averager, single_rank_group):
    assert averager.period_process_group_dict[2] is single_rank_group.group.WORLD
    assert averager.period_process_group_dict[4] is single_rank_group.group.WORLD


def test_the_averager_is_a_model_averager(averager):
    assert isinstance(averager, averagers.ModelAverager)


def test_an_empty_hierarchy_is_rejected(single_rank_group):
    with pytest.raises(ValueError, match="must not be empty"):
        HierarchicalModelAverager()
    with pytest.raises(ValueError, match="must not be empty"):
        HierarchicalModelAverager({})


def test_the_smallest_period_must_be_positive(single_rank_group):
    with pytest.raises(ValueError, match="minimum period"):
        HierarchicalModelAverager({0: 1})


def test_a_period_of_one_warns(single_rank_group):
    with pytest.warns(UserWarning, match="maximum period"):
        HierarchicalModelAverager({1: 1})


def test_the_last_group_size_must_match_the_process_group(single_rank_group):
    with pytest.raises(ValueError, match="must be equal to the size"):
        HierarchicalModelAverager({2: 2})


def test_warmup_steps_must_be_non_negative(single_rank_group):
    with pytest.raises(ValueError, match="non-negative"):
        HierarchicalModelAverager({2: 1}, warmup_steps=-1)


def test_a_custom_process_group_is_used_for_the_world_period(
    averager, single_rank_group
):
    subgroup = single_rank_group.new_group(ranks=[0])
    custom = HierarchicalModelAverager({2: 1}, process_group=subgroup)

    assert custom.process_group is subgroup
    assert custom.period_process_group_dict[2] is subgroup


def test_smaller_groups_are_created_by_new_subgroups(
    monkeypatch, single_rank_group
):
    import tensorplay.distributed as dist

    calls = []
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(
        dist,
        "new_subgroups",
        lambda group_size, group: (calls.append(group_size) or ("subgroup", [])),
    )

    averager = HierarchicalModelAverager({2: 1, 4: 4})

    assert calls == [1]
    assert averager.period_process_group_dict[2] == "subgroup"
    assert averager.period_process_group_dict[4] is dist.group.WORLD


# --- group selection -------------------------------------------------------


def test_the_largest_matching_period_wins(averager):
    averager.step = 4

    assert averager._find_process_group() is averager.period_process_group_dict[4]


def test_the_smaller_period_is_used_when_it_does_not_divide_the_larger(averager):
    averager.step = 2

    assert averager._find_process_group() is averager.period_process_group_dict[2]


def test_no_group_matches_an_odd_step(averager):
    averager.step = 3

    assert averager._find_process_group() is None


def test_step_zero_matches_the_largest_period(averager):
    assert averager._find_process_group() is averager.period_process_group_dict[4]


# --- averaging -------------------------------------------------------------


def test_averaging_is_skipped_during_warmup(single_rank_group, monkeypatch):
    averager = HierarchicalModelAverager({2: 1}, warmup_steps=2)
    calls = []
    monkeypatch.setattr(
        averager,
        "_find_process_group",
        lambda: calls.append("lookup") or None,
    )

    averager.average_parameters([parameter([1.0])])

    assert calls == []
    assert averager.step == 1


def test_averaging_runs_on_matching_steps(single_rank_group, monkeypatch):
    averager = HierarchicalModelAverager({2: 1})
    calls = []
    monkeypatch.setattr(
        utils, "average_parameters_or_parameter_groups", lambda params, group: calls.append((params, group))
    )
    params = [parameter([1.0], grad=[1.0])]

    averager.average_parameters(params)
    averager.average_parameters(params)

    assert calls == [(params, single_rank_group.group.WORLD)]
    assert averager.step == 2


def test_averaging_is_skipped_off_the_period(single_rank_group, monkeypatch):
    averager = HierarchicalModelAverager({2: 1})
    calls = []
    monkeypatch.setattr(
        utils,
        "average_parameters_or_parameter_groups",
        lambda params, group: calls.append(group),
    )
    params = [parameter([1.0], grad=[1.0])]
    averager.step = 1

    averager.average_parameters(params)

    assert calls == []
    assert averager.step == 2


def test_parameter_groups_are_forwarded(single_rank_group, monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        averager = HierarchicalModelAverager({1: 1}, warmup_steps=0)
    seen = []
    monkeypatch.setattr(
        utils,
        "average_parameters_or_parameter_groups",
        lambda params, group: seen.append(params),
    )
    groups = [{"params": [parameter([2.0], grad=[1.0])]}]

    averager.average_parameters(groups)

    assert seen == [groups]


def test_averaging_advances_every_step(single_rank_group, monkeypatch):
    averager = HierarchicalModelAverager({2: 1})
    monkeypatch.setattr(
        utils, "average_parameters_or_parameter_groups", lambda params, group: None
    )
    params = [parameter([1.0], grad=[1.0])]

    for expected in range(1, 5):
        averager.average_parameters(params)
        assert averager.step == expected
