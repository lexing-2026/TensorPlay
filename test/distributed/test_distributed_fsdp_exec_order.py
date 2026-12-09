"""Execution-order tracking for parameter prefetching."""

import warnings

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import _common_utils, _traversal_utils
from tensorplay.distributed.fsdp import _exec_order_utils as exec_order


class Debug:
    def __init__(self, name):
        self.name = name


class Handle:
    def __init__(self, name, flat_param=None):
        self.name = name
        self.flat_param = flat_param


def data(**overrides):
    return exec_order._ExecOrderData(**overrides)


# --- debug levels ----------------------------------------------------------

def test_detail_and_debug_enable_ordering_checks():
    assert data(debug_level=None)._checking_order is False
    assert data(debug_level=Debug("DETAIL"))._checking_order is True
    assert data(debug_level=Debug("DEBUG"))._checking_order is True
    assert data(debug_level=Debug("INFO"))._checking_order is False


def test_the_warning_status_values_are_distinct():
    names = [member.name for member in exec_order._ExecOrderWarnStatus]
    assert names == ["NONE", "WARNING", "WARNED"]


# --- initialization --------------------------------------------------------

def test_initialization_indexes_handles_and_parameters(monkeypatch):
    handles = [Handle("a"), Handle("b")]
    monkeypatch.setattr(
        _traversal_utils, "_get_fsdp_handles", lambda module: handles
    )
    monkeypatch.setattr(
        _common_utils, "_get_param_to_fqns", lambda module: {"param": ["fqn"]}
    )
    state = data()

    state.init(None, tp.nn.Linear(2, 2), None)

    assert state.all_handles == handles
    assert [handle._handle_index for handle in handles] == [0, 1]
    assert state.param_to_fqn == {"param": ["fqn"]}
    assert state.world_size == 1
    assert state.rank == 0


def test_a_process_group_supplies_rank_and_world_size(monkeypatch):
    monkeypatch.setattr(_traversal_utils, "_get_fsdp_handles", lambda module: [])
    monkeypatch.setattr(_common_utils, "_get_param_to_fqns", lambda module: {})

    class Group:
        rank = 2
        size = 8

    state = data()
    state.init(None, tp.nn.Linear(2, 2), Group())

    assert (state.rank, state.world_size) == (2, 8)


def test_the_first_iteration_is_detected():
    state = data()

    assert state.is_first_iter is True
    state.next_iter()
    assert state.is_first_iter is False


# --- recording -------------------------------------------------------------

def test_a_pre_forward_record_is_indexed_on_the_first_iteration():
    state = data()
    handle = Handle("a")

    state.record_pre_forward(handle)

    assert handle._pre_forward_order_index == 0
    assert state.handles_pre_forward_order == [handle]
    assert state.forward_order is state.handles_pre_forward_order


def test_later_iterations_do_not_extend_the_forward_order():
    state = data()
    first = Handle("a")
    second = Handle("b")
    state.record_pre_forward(first)
    state.next_iter()

    state.record_pre_forward(first)
    state.record_pre_forward(second)

    assert state.handles_pre_forward_order == [first]


def test_none_handles_are_ignored():
    state = data()

    state.record_pre_forward(None)
    state.record_post_forward(None)

    assert state.handles_pre_forward_order == []
    assert state.handles_post_forward_order == []


def test_a_post_forward_record_is_indexed_once():
    state = data()
    handle = Handle("a")

    state.record_post_forward(handle)
    state.record_post_forward(handle)

    assert handle._post_forward_index == 0
    assert state.handles_post_forward_order == [handle, handle]
    assert state.backward_order is state.handles_post_forward_order


def test_forward_and_backward_helpers_delegate():
    state = data()
    handle = Handle("a")

    state.record_forward(handle)
    state.record_backward(handle)

    assert state.handles_pre_forward_order == [handle]
    assert state.handles_post_forward_order == [handle]


# --- prefetch selection ----------------------------------------------------

def test_backward_prefetch_walks_backwards():
    state = data(backward_prefetch_limit=2)
    handles = [Handle(str(index)) for index in range(3)]
    state.handles_post_forward_order.extend(handles)
    for index, handle in enumerate(handles):
        handle._post_forward_index = index

    assert state.get_handle_to_backward_prefetch(handles[2]) is handles[0]
    assert state.get_handle_to_backward_prefetch(handles[1]) is handles[0]
    assert state.get_handle_to_backward_prefetch(handles[0]) is None


def test_backward_prefetch_requires_an_index():
    state = data()
    state.handles_post_forward_order = [Handle("a")]

    assert state.get_handle_to_backward_prefetch(Handle("b")) is None


def test_forward_prefetch_walks_forwards():
    state = data(forward_prefetch_limit=2)
    handles = [Handle(str(index)) for index in range(3)]
    state.handles_pre_forward_order.extend(handles)
    for index, handle in enumerate(handles):
        handle._pre_forward_order_index = index

    assert state.get_handle_to_forward_prefetch(handles[0]) is handles[2]
    assert state.get_handle_to_forward_prefetch(handles[1]) is handles[2]
    assert state.get_handle_to_forward_prefetch(handles[2]) is None


def test_a_zero_prefetch_limit_selects_nothing():
    state = data(backward_prefetch_limit=0, forward_prefetch_limit=0)
    handle = Handle("a")
    handle._post_forward_index = 1
    handle._pre_forward_order_index = 0
    state.handles_post_forward_order = [Handle("x"), handle]
    state.handles_pre_forward_order = [handle, Handle("y")]

    assert state.get_handle_to_backward_prefetch(handle) is None
    assert state.get_handle_to_forward_prefetch(handle) is None


# --- iteration and ordering checks ----------------------------------------

def test_the_next_iteration_resets_transient_state():
    state = data()
    state.record_post_forward(Handle("a"))
    state.current_order_index = 3

    state.next_iter()

    assert state.handles_post_forward_order == []
    assert state.current_order_index == 0
    assert state._iter == 1


def test_a_warning_promotes_to_warned_after_an_iteration():
    state = data()
    state.warn_status = exec_order._ExecOrderWarnStatus.WARNING

    state.next_iter()

    assert state.warn_status is exec_order._ExecOrderWarnStatus.WARNED


def test_checks_are_skipped_outside_training_or_checking():
    state = data(debug_level=None)
    state.handles_pre_forward_order = [Handle("a")]

    state._check_order(Handle("b"), True)

    assert state.warn_status is exec_order._ExecOrderWarnStatus.NONE


def test_the_first_iteration_accepts_a_new_order_on_one_rank():
    state = data(debug_level=Debug("DETAIL"))
    state.handles_pre_forward_order = [Handle("a")]

    state._check_order(Handle("b"), True)

    assert state.warn_status is exec_order._ExecOrderWarnStatus.NONE


def test_a_changed_order_warns_until_the_next_iteration():
    state = data(debug_level=Debug("DETAIL"))
    first = Handle("a")
    second = Handle("b")
    state.handles_pre_forward_order = [first]
    state.next_iter()

    with pytest.warns(UserWarning, match="execution order changed"):
        state._check_order(second, True)

    assert state.warn_status is exec_order._ExecOrderWarnStatus.WARNING
    assert state.current_order_index == 1

    # The warning persists for the rest of the iteration, then is silenced.
    with pytest.warns(UserWarning):
        state._check_order(second, True)
    state.next_iter()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        state._check_order(second, True)


def test_extra_parameters_are_reported_as_a_change():
    state = data(debug_level=Debug("DETAIL"))
    state.next_iter()

    with pytest.warns(UserWarning, match="gathered extra parameters"):
        state._check_order(Handle("a"), True)


def test_the_expected_order_advances_after_a_match():
    state = data(debug_level=Debug("DETAIL"))
    first = Handle("a")
    state.handles_pre_forward_order = [first]
    state.next_iter()

    state._check_order(first, True)

    assert state.current_order_index == 1
    assert state.warn_status is exec_order._ExecOrderWarnStatus.NONE


# --- name resolution -------------------------------------------------------

def test_handle_indices_are_collected():
    state = data()
    handle = Handle("a")
    handle._handle_index = 3

    assert state._get_handle_indices(handle) == (3,)
    assert state._get_handle_indices(None) == ()


def test_names_come_from_the_indexed_handles():
    first = Handle("a")
    first.flat_param = "flat-a"
    second = Handle("b")
    second.flat_param = "flat-b"
    state = data()
    state.all_handles = [first, second]
    state.param_to_fqn = {"flat-a": ["a"], "flat-b": ["b"]}

    names = state._get_names_from_handle_indices((0, 1, 5, None, -1))

    assert names == [["a"], ["b"]]


def test_names_of_a_handle_come_from_its_flat_parameter():
    handle = Handle("a")
    handle.flat_param = "flat-a"
    state = data()
    state.param_to_fqn = {"flat-a": ["a"]}

    assert state._get_names_from_handles(handle) == [["a"]]
    assert state._get_names_from_handles(Handle("other")) == []
