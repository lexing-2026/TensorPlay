"""Module tracking, storage discovery and collective operation helpers.

The tracker is exercised with a nested module whose forward and backward passes
are recorded through the registered hooks, and the collective helpers are fed
plain tensors and stand-in callables.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed._tools.common_utils import get_untyped_storages
from tensorplay.distributed._tools.fake_collectives import (
    CollectiveOp,
    collective_ops,
    functional_collectives,
    non_functional_collectives,
    sync_ops,
)
from tensorplay.distributed._tools.mod_tracker import ModTracker


class Linear(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = tp.nn.Linear(2, 2)

    def forward(self, value):
        return self.linear(value)


class Net(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Linear()

    def forward(self, value):
        return self.block(value)


# --- module tracking -------------------------------------------------------


def test_a_tracker_starts_at_the_global_scope():
    tracker = ModTracker()

    assert tracker.parents == {"Global"}
    assert tracker.is_bw is False
    assert tracker.get_known_fqn(Net()) is None


def test_the_forward_pass_records_the_nested_names():
    tracker = ModTracker()
    model = Net()
    events = []

    with tracker:
        tracker.register_user_hooks(
            pre_fw_hook=lambda mod, inputs: events.append(("pre", type(mod).__name__)),
            post_fw_hook=lambda mod, inputs, output: events.append(
                ("post", type(mod).__name__)
            ),
        )
        model(tp.ones(1, 2))

    assert events == [
        ("pre", "Net"),
        ("pre", "Linear"),
        ("pre", "Linear"),
        ("post", "Linear"),
        ("post", "Linear"),
        ("post", "Net"),
    ]
    assert tracker.get_known_fqn(model) == "Net"
    assert tracker.get_known_fqn(model.block) == "Net.block"
    # Only the first level uses attribute names; deeper modules are named by
    # their class because the parent is already known.
    assert tracker.get_known_fqn(model.block.linear) == "Net.block.Linear"


def test_leaving_the_context_restores_the_initial_state():
    tracker = ModTracker()
    model = Net()

    with tracker:
        model(tp.ones(1, 2))
        assert tracker.parents == {"Global"}

    assert tracker.parents == {"Global"}
    assert tracker.is_bw is False
    assert tracker._handles == []


def test_a_second_forward_pre_hook_is_rejected():
    tracker = ModTracker()

    with tracker:
        tracker.register_user_hooks(pre_fw_hook=lambda *args: None)

        with pytest.raises(AssertionError, match="only one pre_fw_hook"):
            tracker.register_user_hooks(pre_fw_hook=lambda *args: None)


def test_user_hooks_can_be_cleared():
    tracker = ModTracker()
    tracker.register_user_hooks(
        pre_fw_hook=lambda *args: None,
        post_bw_hook=lambda *args: None,
    )

    tracker.clear_user_hooks()

    assert tracker._user_pre_fw_hook is None
    assert tracker._user_post_bw_hook is None


def test_only_modules_can_have_a_known_name():
    tracker = ModTracker()

    with pytest.raises(TypeError):
        tracker.get_known_fqn("not a module")


# --- storage discovery -----------------------------------------------------


def test_a_tensor_exposes_one_storage():
    storages = get_untyped_storages(tp.ones(2, 3))

    assert len(storages) == 1


def test_two_independent_tensors_expose_two_storages():
    first = tp.ones(2, 3)
    second = tp.ones(2, 3)

    combined = get_untyped_storages(first) | get_untyped_storages(second)

    assert len(combined) == 2


def test_a_non_tensor_is_reported_and_skipped():
    with pytest.warns(UserWarning, match="expected a tensor-like object"):
        storages = get_untyped_storages("text")

    assert storages == set()


# --- collective helpers ----------------------------------------------------


def test_tensor_bytes_are_summed_over_arguments():
    value = tp.ones(2, 3)

    assert CollectiveOp.sum_tensors(value) == 24
    assert CollectiveOp.sum_tensors([value, value]) == 48
    assert CollectiveOp.sum_tensors({"a": value}) == 24


def test_a_missing_process_group_is_reported():
    with pytest.raises(TypeError, match="no process group"):
        CollectiveOp.get_process_group(tp.add, (tp.ones(2),))


def test_gather_and_all_to_all_report_the_larger_of_the_two_sides():
    value = tp.ones(2, 3)

    def gather():
        return None

    def all_to_all():
        return None

    assert CollectiveOp.get_comm_tensor_size(gather, value, ([value],), {}) == 24
    assert CollectiveOp.get_comm_tensor_size(all_to_all, value, (value,), {}) == 24


def test_barriers_and_waits_do_not_move_data():
    value = tp.ones(2, 3)

    def barrier():
        return None

    def wait():
        return None

    assert CollectiveOp.get_comm_tensor_size(barrier, None, (value,), {}) == 0
    assert CollectiveOp.get_comm_tensor_size(wait, None, (value,), {}) == 0


def test_an_operation_without_tensor_arguments_is_empty():
    def gather():
        return None

    assert CollectiveOp.get_comm_tensor_size(gather, None, (), {}) == 0


def test_a_pending_work_object_is_recognised():
    class Work:
        def wait(self):
            return True

    work = Work()

    assert CollectiveOp.get_work(tp.add, work) is work
    assert CollectiveOp.get_work(tp.add, None) is None

    def wait():
        return None

    assert CollectiveOp.get_work(wait, "value") == "value"


def test_the_collective_sets_start_empty():
    assert non_functional_collectives == set()
    assert functional_collectives == set()
    assert sync_ops == set()
    assert collective_ops == set()
