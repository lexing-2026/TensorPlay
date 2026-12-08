"""Model averaging and the generic join context manager.

Model averaging is a flat all-reduce over parameters, so one rank makes it an
identity; the tests therefore observe when it runs and how it filters inputs.
The join manager only needs collectives, which a one-rank group provides.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed import distributed_core as dist
from tensorplay.distributed.algorithms.join import (
    Join,
    Joinable,
    JoinHook,
    _JoinConfig,
)
from tensorplay.distributed.algorithms.model_averaging import averagers, utils


def parameter(values, grad=None, dtype=tp.float32):
    value = tp.nn.Parameter(tp.tensor(values, dtype=dtype))
    if grad is not None:
        value.grad = tp.tensor(grad, dtype=dtype)
    return value


class _Joinable(Joinable):
    def __init__(self, process_group=dist.group.WORLD, device="cpu"):
        super().__init__()
        self._process_group = process_group
        self._device = device
        self.main_calls = 0
        self.post_calls = []

    def join_hook(self, **kwargs):
        self.kwargs = kwargs
        joinable = self

        class _Hook(JoinHook):
            def main_hook(self):
                joinable.main_calls += 1

            def post_hook(self, is_last_joiner):
                joinable.post_calls.append(is_last_joiner)

        return _Hook()

    @property
    def join_device(self):
        return self._device

    @property
    def join_process_group(self):
        return self._process_group


# --- parameter averaging ---------------------------------------------------


def test_get_params_to_average_keeps_only_graded_parameters():
    without_grad = parameter([1.0, 2.0])
    with_grad = parameter([3.0], grad=[1.0])

    assert utils.get_params_to_average([without_grad, with_grad]) == [with_grad]


def test_get_params_to_average_accepts_optimizer_groups():
    without_grad = parameter([1.0])
    with_grad = parameter([2.0], grad=[1.0])

    assert utils.get_params_to_average([{"params": [without_grad, with_grad]}]) == [
        with_grad
    ]


def test_get_params_to_average_rejects_other_inputs():
    with pytest.raises(NotImplementedError, match="not supported"):
        utils.get_params_to_average([object()])


def test_average_parameters_is_the_identity_for_one_rank(single_rank_group):
    values = [parameter([2.0, 4.0]), parameter([6.0])]

    utils.average_parameters(iter(values), single_rank_group.group.WORLD)

    assert [value.tolist() for value in values] == [[2.0, 4.0], [6.0]]


def test_average_parameters_replaces_parameter_data(single_rank_group):
    values = [parameter([2.0, 4.0])]
    original = values[0].data

    utils.average_parameters(iter(values), single_rank_group.group.WORLD)

    assert values[0].data is not original
    assert values[0].shape == (2,)


def test_average_parameters_or_parameter_groups_filters_grads(single_rank_group):
    graded = parameter([2.0, 4.0], grad=[1.0, 1.0])
    ungraded = parameter([9.0])

    utils.average_parameters_or_parameter_groups(
        [graded, ungraded], single_rank_group.group.WORLD
    )

    assert graded.tolist() == [2.0, 4.0]
    assert ungraded.tolist() == [9.0]


# --- periodic averager -----------------------------------------------------


def test_periodic_averager_defaults(single_rank_group):
    averager = averagers.PeriodicModelAverager(period=4)

    assert averager.period == 4
    assert averager.warmup_steps == 0
    assert averager.step == 0
    assert averager.process_group is single_rank_group.group.WORLD


def test_periodic_averager_rejects_bad_periods(single_rank_group):
    with pytest.raises(ValueError, match="period"):
        averagers.PeriodicModelAverager(period=0)
    with pytest.raises(ValueError, match="warmup_steps"):
        averagers.PeriodicModelAverager(period=2, warmup_steps=-1)


def test_periodic_averager_warns_when_period_is_one(single_rank_group):
    with pytest.warns(UserWarning, match="period is 1"):
        averagers.PeriodicModelAverager(period=1)


def test_periodic_averager_runs_after_warmup_and_on_the_period(
    single_rank_group, monkeypatch
):
    averager = averagers.PeriodicModelAverager(period=2, warmup_steps=1)
    calls = []

    def record(params, process_group):
        calls.append((averager.step, process_group))

    monkeypatch.setattr(
        averagers.utils, "average_parameters_or_parameter_groups", record
    )
    params = [parameter([1.0], grad=[1.0])]

    for _ in range(6):
        averager.average_parameters(params)

    assert [step for step, _ in calls] == [1, 3, 5]
    assert all(group is single_rank_group.group.WORLD for _, group in calls)
    assert averager.step == 6


def test_periodic_averager_uses_the_default_group(
    single_rank_group, monkeypatch
):
    calls = []
    averager = averagers.PeriodicModelAverager(period=1)

    monkeypatch.setattr(
        averagers.utils,
        "average_parameters_or_parameter_groups",
        lambda params, process_group: calls.append(process_group),
    )
    averager.average_parameters([parameter([1.0])])

    assert calls == [averager.process_group]


# --- join context manager --------------------------------------------------


def test_join_requires_a_joinable():
    with pytest.raises(ValueError, match="at least one joinable"):
        Join([])


def test_join_requires_joinable_objects():
    with pytest.raises(AttributeError):
        Join([object()])


def test_join_rejects_mixed_process_groups(single_rank_group):
    first = _Joinable(single_rank_group.group.WORLD)
    second = _Joinable(single_rank_group.new_group(ranks=[0]))

    with pytest.raises(ValueError, match="multiple process groups"):
        Join([first, second])


def test_join_configures_each_joinable(single_rank_group):
    first = _Joinable(single_rank_group.group.WORLD)
    second = _Joinable(single_rank_group.group.WORLD)

    Join([first, second])

    assert first._join_config == _JoinConfig(
        enable=True, throw_on_early_termination=False, is_first_joinable=True
    )
    assert second._join_config == _JoinConfig(
        enable=True, throw_on_early_termination=False, is_first_joinable=False
    )


def test_join_passes_keyword_arguments_to_the_hooks(single_rank_group):
    joinable = _Joinable(single_rank_group.group.WORLD)

    Join([joinable], custom="value")

    assert joinable.kwargs == {"custom": "value"}


def test_join_runs_post_hooks_when_everyone_has_joined(single_rank_group):
    joinable = _Joinable(single_rank_group.group.WORLD)

    with Join([joinable]):
        pass

    assert joinable.main_calls == 0
    assert joinable.post_calls == [True]


def test_a_disabled_join_skips_the_hooks(single_rank_group):
    joinable = _Joinable(single_rank_group.group.WORLD)

    with Join([joinable], enable=False):
        pass

    assert joinable.main_calls == 0
    assert joinable.post_calls == []


def test_an_exception_propagates_without_running_the_hooks(single_rank_group):
    joinable = _Joinable(single_rank_group.group.WORLD)

    with pytest.raises(RuntimeError, match="boom"):
        with Join([joinable]):
            raise RuntimeError("boom")

    assert joinable.main_calls == 0
    assert joinable.post_calls == []


def test_the_context_manager_returns_itself(single_rank_group):
    joinable = _Joinable(single_rank_group.group.WORLD)
    manager = Join([joinable])

    with manager as entered:
        assert entered is manager


def test_join_hook_defaults_are_no_ops():
    hook = JoinHook()

    assert hook.main_hook() is None
    assert hook.post_hook(True) is None


def test_disabled_join_config():
    config = _JoinConfig.construct_disabled_join_config()

    assert config.enable is False
    assert config.throw_on_early_termination is False
    assert config.is_first_joinable is False


def test_notify_join_context_requires_the_base_constructor(single_rank_group):
    class Broken(Joinable):
        def __init__(self):
            pass

        def join_hook(self, **kwargs):
            return JoinHook()

        @property
        def join_device(self):
            return "cpu"

        @property
        def join_process_group(self):
            return single_rank_group.group.WORLD

    with pytest.raises(AssertionError, match="Joinable"):
        Join.notify_join_context(Broken())


def test_notify_join_context_only_acts_for_the_first_joinable(single_rank_group):
    first = _Joinable(single_rank_group.group.WORLD)
    second = _Joinable(single_rank_group.group.WORLD)
    Join([first, second])

    work = Join.notify_join_context(first)
    assert work.wait() is True
    assert Join.notify_join_context(second) is None


def test_notify_join_context_is_inert_when_disabled(single_rank_group):
    joinable = _Joinable(single_rank_group.group.WORLD)
    Join([joinable], enable=False)

    assert Join.notify_join_context(joinable) is None
