"""The generic join context manager."""

from types import SimpleNamespace

import pytest

from tensorplay.distributed.algorithms import join as join_module
from tensorplay.distributed.algorithms.join import (
    Join,
    Joinable,
    JoinHook,
    _JoinConfig,
)


class RecordingHook(JoinHook):
    def __init__(self):
        self.main_calls = 0
        self.post_calls = []

    def main_hook(self):
        self.main_calls += 1

    def post_hook(self, is_last_joiner):
        self.post_calls.append(is_last_joiner)


class RecordingJoinable(Joinable):
    def __init__(self, process_group="group", device="cpu", hook=None):
        super().__init__()
        self.process_group = process_group
        self.device = device
        self.hook = hook or RecordingHook()
        self.kwargs = None

    def join_hook(self, **kwargs):
        self.kwargs = kwargs
        return self.hook

    @property
    def join_device(self):
        return self.device

    @property
    def join_process_group(self):
        return self.process_group


@pytest.fixture(autouse=True)
def single_rank(monkeypatch):
    monkeypatch.setattr(join_module.dist, "get_rank", lambda group: 0)


# --- configuration ---------------------------------------------------------

def test_the_disabled_configuration_is_all_false():
    config = _JoinConfig.construct_disabled_join_config()

    assert config == _JoinConfig(
        enable=False, throw_on_early_termination=False, is_first_joinable=False
    )


def test_a_joinable_starts_with_join_disabled():
    assert RecordingJoinable()._join_config.enable is False


# --- hooks -----------------------------------------------------------------

def test_the_base_hook_methods_are_no_ops():
    hook = JoinHook()

    assert hook.main_hook() is None
    assert hook.post_hook(True) is None


# --- construction ----------------------------------------------------------

def test_at_least_one_joinable_is_required():
    with pytest.raises(ValueError, match="at least one joinable"):
        Join([])


def test_hooks_are_built_in_joinable_order():
    first = RecordingJoinable()
    second = RecordingJoinable()

    manager = Join([first, second])

    assert manager._join_hooks == [first.hook, second.hook]


def test_construction_arguments_reach_every_hook():
    first = RecordingJoinable()
    second = RecordingJoinable()

    Join([first, second], enable=True, some_option=7)

    assert first.kwargs == {"some_option": 7}
    assert second.kwargs == {"some_option": 7}


def test_only_the_first_joinable_is_marked_as_first():
    first = RecordingJoinable()
    second = RecordingJoinable()

    Join([first, second])

    assert first._join_config.is_first_joinable is True
    assert second._join_config.is_first_joinable is False
    assert first._join_config.enable is True


def test_the_flags_are_copied_into_every_config():
    joinable = RecordingJoinable()

    Join([joinable], enable=False, throw_on_early_termination=True)

    assert joinable._join_config == _JoinConfig(
        enable=False, throw_on_early_termination=True, is_first_joinable=True
    )


def test_setting_configs_requires_a_joinable():
    owner = SimpleNamespace(_joinables=[])

    with pytest.raises(AssertionError):
        Join._set_joinable_configs(owner)


# --- distributed information ----------------------------------------------

def test_the_process_group_device_and_rank_are_recorded(monkeypatch):
    monkeypatch.setattr(join_module.dist, "get_rank", lambda group: 5)

    manager = Join([RecordingJoinable(process_group="pg", device="cpu")])

    assert manager._process_group == "pg"
    assert manager._device == "cpu"
    assert manager._rank == 5


def test_the_first_available_device_wins():
    manager = Join([RecordingJoinable(device=None), RecordingJoinable(device="cpu")])

    assert manager._device == "cpu"


def test_two_different_process_groups_are_rejected():
    with pytest.raises(ValueError, match="multiple process groups"):
        Join([RecordingJoinable(process_group="a"), RecordingJoinable(process_group="b")])


def test_matching_process_groups_are_accepted():
    manager = Join([RecordingJoinable(process_group="a"), RecordingJoinable(process_group="a")])

    assert manager._process_group == "a"


# --- entering and leaving --------------------------------------------------

def test_entering_returns_the_manager():
    manager = Join([RecordingJoinable()])

    assert manager.__enter__() is manager


def test_leaving_a_disabled_manager_does_nothing(monkeypatch):
    manager = Join([RecordingJoinable()], enable=False)
    monkeypatch.setattr(manager, "_get_num_nonjoined_procs", lambda: pytest.fail("called"))

    assert manager.__exit__(None, None, None) is None


def test_an_exception_in_the_body_skips_the_hooks(monkeypatch):
    manager = Join([RecordingJoinable()])
    monkeypatch.setattr(manager, "_get_num_nonjoined_procs", lambda: pytest.fail("called"))

    assert manager.__exit__(ValueError, ValueError("boom"), None) is None


def test_hooks_run_until_every_process_has_joined(monkeypatch):
    hook = RecordingHook()
    manager = Join([RecordingJoinable(hook=hook)])
    counts = iter([2, 1, 0])
    monkeypatch.setattr(manager, "_get_num_nonjoined_procs", lambda: next(counts))

    manager.__exit__(None, None, None)

    assert hook.main_calls == 2
    assert hook.post_calls == [False]


def test_a_process_that_joins_immediately_is_the_last_joiner(monkeypatch):
    hook = RecordingHook()
    manager = Join([RecordingJoinable(hook=hook)])
    monkeypatch.setattr(manager, "_get_num_nonjoined_procs", lambda: 0)

    manager.__exit__(None, None, None)

    assert hook.main_calls == 0
    assert hook.post_calls == [True]


def test_every_hook_runs_for_each_waiting_round(monkeypatch):
    first = RecordingHook()
    second = RecordingHook()
    manager = Join([RecordingJoinable(hook=first), RecordingJoinable(hook=second)])
    counts = iter([1, 0])
    monkeypatch.setattr(manager, "_get_num_nonjoined_procs", lambda: next(counts))

    manager.__exit__(None, None, None)

    assert (first.main_calls, second.main_calls) == (1, 1)
    assert first.post_calls == [False]
    assert second.post_calls == [False]


def test_early_termination_raises_before_running_hooks(monkeypatch):
    hook = RecordingHook()
    manager = Join(
        [RecordingJoinable(hook=hook)],
        throw_on_early_termination=True,
    )
    monkeypatch.setattr(manager, "_get_num_nonjoined_procs", lambda: 1)
    monkeypatch.setattr(
        join_module.dist, "all_reduce", lambda tensor, group=None: None
    )

    with pytest.raises(RuntimeError, match="Rank 0 exhausted all inputs"):
        manager.__exit__(None, None, None)

    assert hook.main_calls == 0


def test_notification_raises_after_the_all_reduce(monkeypatch):
    manager = Join([RecordingJoinable()])
    manager._rank = 4
    calls = []
    monkeypatch.setattr(
        join_module.dist,
        "all_reduce",
        lambda tensor, group=None: calls.append(group),
    )

    with pytest.raises(RuntimeError, match="Rank 4 exhausted"):
        manager._notify_procs_to_terminate()

    assert calls == ["group"]


def test_a_large_skew_triggers_a_warning(monkeypatch):
    import warnings

    hook = RecordingHook()
    manager = Join([RecordingJoinable(hook=hook)])
    values = iter([1] * 1002 + [0])
    monkeypatch.setattr(manager, "_get_num_nonjoined_procs", lambda: next(values))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manager.__exit__(None, None, None)

    assert any("uneven input skew" in str(item.message) for item in caught)
    assert hook.main_calls == 1002


def test_the_number_of_nonjoined_processes_comes_from_the_reduction(monkeypatch):
    manager = Join([RecordingJoinable(device="cpu")])
    captured = {}

    def all_reduce(tensor, group=None):
        captured["group"] = group
        tensor.fill_(3)

    monkeypatch.setattr(join_module.dist, "all_reduce", all_reduce)

    assert manager._get_num_nonjoined_procs() == 3
    assert captured["group"] == "group"


# --- notify_join_context ---------------------------------------------------

def test_a_joinable_without_a_config_is_rejected():
    with pytest.raises(AssertionError, match="constructor calls"):
        Join.notify_join_context(object())


def test_a_non_first_joinable_does_not_communicate():
    joinable = RecordingJoinable()
    joinable._join_config = _JoinConfig(
        enable=True, throw_on_early_termination=False, is_first_joinable=False
    )

    assert Join.notify_join_context(joinable) is None


def test_a_disabled_configuration_does_not_communicate():
    joinable = RecordingJoinable()
    joinable._join_config = _JoinConfig(
        enable=False, throw_on_early_termination=False, is_first_joinable=True
    )

    assert Join.notify_join_context(joinable) is None


def test_the_first_joinable_schedules_an_async_reduction(monkeypatch):
    joinable = RecordingJoinable(process_group="pg", device="cpu")
    joinable._join_config = _JoinConfig(
        enable=True, throw_on_early_termination=False, is_first_joinable=True
    )
    calls = []

    def all_reduce(tensor, group=None, async_op=False):
        calls.append((float(tensor.item()), group, async_op))
        return "work"

    monkeypatch.setattr(join_module.dist, "all_reduce", all_reduce)

    assert Join.notify_join_context(joinable) == "work"
    assert calls == [(1.0, "pg", True)]


def test_uneven_inputs_raise_when_early_termination_is_enabled(monkeypatch):
    joinable = RecordingJoinable(process_group="pg", device="cpu")
    joinable._join_config = _JoinConfig(
        enable=True, throw_on_early_termination=True, is_first_joinable=True
    )
    calls = []

    def all_reduce(tensor, group=None, async_op=False):
        calls.append(async_op)
        if not async_op:
            tensor.fill_(1)
        return "work"

    monkeypatch.setattr(join_module.dist, "all_reduce", all_reduce)

    with pytest.raises(RuntimeError, match="exhausted inputs"):
        Join.notify_join_context(joinable)

    assert calls == [True, False]


def test_balanced_inputs_do_not_raise(monkeypatch):
    joinable = RecordingJoinable(process_group="pg", device="cpu")
    joinable._join_config = _JoinConfig(
        enable=True, throw_on_early_termination=True, is_first_joinable=True
    )

    monkeypatch.setattr(
        join_module.dist, "all_reduce", lambda tensor, group=None, async_op=False: "work"
    )

    assert Join.notify_join_context(joinable) == "work"
