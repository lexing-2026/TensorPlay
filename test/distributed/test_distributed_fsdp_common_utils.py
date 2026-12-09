"""Shared state, traversal and mixed-precision helpers for sharded modules."""

import dataclasses
from collections import namedtuple
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import _common_utils as utils


def leaf(requires_grad):
    return tp.zeros(2, requires_grad=requires_grad)


# --- enumerations and defaults --------------------------------------------

def test_training_states_are_distinct():
    states = list(utils.TrainingState)

    assert len(states) == len(set(states))
    assert utils.TrainingState.IDLE in states


def test_handle_training_states_are_distinct():
    states = list(utils.HandleTrainingState)

    assert len(states) == len(set(states))


def test_a_fresh_state_starts_idle():
    state = utils._FSDPState()

    assert state._fsdp_state is state
    assert state._training_state is utils.TrainingState.IDLE
    assert state._handles == []


# --- device handles --------------------------------------------------------

def test_a_device_handle_remembers_its_type():
    assert utils._FSDPDeviceHandle("cuda").device_type == "cuda"
    assert utils._FSDPDeviceHandle().device_type == "cpu"


def test_a_known_device_type_resolves_to_its_backend():
    assert utils._FSDPDeviceHandle.from_device("cpu") is tp.cpu
    assert utils._FSDPDeviceHandle.from_device("cpu:0") is tp.cpu


def test_an_unknown_device_type_falls_back_to_a_handle():
    handle = utils._FSDPDeviceHandle.from_device("spaceship:1")

    assert isinstance(handle, utils._FSDPDeviceHandle)
    assert handle.device_type == "spaceship"


def test_an_uninitialised_handle_rejects_every_access():
    handle = utils._UninitializedDeviceHandle()

    assert handle.device_type == "cpu"
    with pytest.raises(RuntimeError, match="not initialized"):
        handle.current_stream()
    with pytest.raises(RuntimeError, match="not initialized"):
        handle.synchronize()


# --- state lookup ----------------------------------------------------------

class Net(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = tp.nn.Linear(2, 2)
        self.b = tp.nn.Linear(2, 2)


def test_a_module_without_state_reports_none():
    module = Net()

    assert utils._get_module_fsdp_state(module) is None
    assert utils._get_module_fsdp_state_if_fully_sharded_module(module) is None
    assert utils._module_handle(module) is None
    assert utils._has_fsdp_params(module) is False


def test_state_can_live_in_the_object_attribute():
    module = Net()
    state = utils._FSDPState()
    module._fsdp_state_obj = state

    assert utils._get_module_fsdp_state(module) is state


def test_a_module_that_is_its_own_state_is_found():
    module = Net()
    module._fsdp_state = module

    assert utils._get_module_fsdp_state_if_fully_sharded_module(module) is module


def test_an_unrelated_state_does_not_mark_a_module_as_sharded():
    module = Net()
    module._fsdp_state = utils._FSDPState()

    assert utils._get_module_fsdp_state_if_fully_sharded_module(module) is None


def test_a_shared_state_is_found_through_its_handle_map():
    module = Net()
    state = utils._FSDPState()
    state._fully_sharded_module_to_handle = {module.a: "handle"}
    module.a._fsdp_state = state

    assert utils._get_module_fsdp_state_if_fully_sharded_module(module.a) is state
    assert utils._module_handle(state, module.a) == "handle"


def test_a_shared_state_is_found_through_its_param_groups():
    module = Net()
    state = SimpleNamespace(_all_param_groups=lambda: [SimpleNamespace(modules={module.a})])
    module.a._fsdp_state = state

    assert utils._get_module_fsdp_state_if_fully_sharded_module(module.a) is state
    assert utils._module_handle(state, module.a).modules == {module.a}


def test_a_failing_group_lookup_is_treated_as_empty():
    module = Net()
    state = SimpleNamespace(_all_param_groups=lambda: (_ for _ in ()).throw(RuntimeError("no groups")))

    assert utils._module_handle(state, module.a) is None


def test_a_non_composable_state_exposes_its_root_handle():
    module = Net()
    state = utils._FSDPState()
    state._handle = "root"
    module._fsdp_state = state

    assert utils._is_composable(state) is True
    assert utils._module_handle(module) == "root"
    assert utils._has_fsdp_params(module) is True


def test_a_composable_state_is_detected_by_its_mapping():
    assert utils._is_composable(utils._FSDPState()) is True
    assert utils._is_composable(SimpleNamespace(_fully_sharded_module_to_handle={})) is False


def test_the_sharding_strategy_is_read_when_present():
    assert utils._get_sharding_strategy(utils._FSDPState()) is None
    assert utils._get_sharding_strategy(SimpleNamespace(sharding_strategy="FULL_SHARD")) == "FULL_SHARD"


# --- gradient traversal ----------------------------------------------------

def test_named_tuples_are_recognised():
    Pair = namedtuple("Pair", "a b")

    assert utils._is_namedtuple(Pair(1, 2)) is True
    assert utils._is_namedtuple((1, 2)) is False
    assert utils._is_namedtuple([1, 2]) is False


def test_grad_tensors_are_collected_from_every_container():
    Record = dataclasses.make_dataclass("Record", ["x", "y"])
    Pair = namedtuple("Pair", "a b")
    value = {
        "t": leaf(True),
        "pair": Pair(leaf(True), leaf(False)),
        "record": Record(leaf(True), 5),
        "list": [leaf(False), leaf(True)],
        "scalar": 1,
    }

    found = utils.collect_grad_tensors(value)

    assert len(found) == 4
    assert all(item.requires_grad for item in found)


def test_replacement_uses_the_supplied_tensors():
    value = {"t": leaf(True), "inner": [leaf(True)]}
    first = tp.ones(2)
    second = tp.full((2,), 7.0)

    replaced = utils.replace_grad_tensors(value, [first, second])

    assert replaced["t"] is first
    assert replaced["inner"][0] is second
    assert value["t"] is not first


def test_values_without_gradients_are_left_in_place():
    plain = tp.ones(2)
    value = [plain, leaf(True)]

    replaced = utils.replace_grad_tensors(value, [tp.zeros(2)])

    assert replaced[0] is plain
    assert replaced is not value


def test_named_tuples_stay_named_tuples():
    Pair = namedtuple("Pair", "a b")

    replaced = utils.replace_grad_tensors(Pair(leaf(True), leaf(False)), [tp.ones(2)])

    assert isinstance(replaced, Pair)


def test_dataclasses_stay_dataclasses():
    Record = dataclasses.make_dataclass("Record", ["x", "y"])
    updated = tp.ones(2)

    replaced = utils.replace_grad_tensors(Record(leaf(True), 5), [updated])

    assert isinstance(replaced, Record)
    assert replaced.x is updated
    assert replaced.y == 5


def test_unused_replacement_tensors_are_an_error():
    with pytest.raises(RuntimeError, match="were not consumed"):
        utils.replace_grad_tensors(leaf(True), [tp.zeros(2), tp.zeros(2)])


def test_too_few_replacement_tensors_raise():
    with pytest.raises(StopIteration):
        utils.replace_grad_tensors(leaf(True), [])


def test_traversal_stops_at_the_depth_limit():
    value = leaf(True)
    for _ in range(130):
        value = [value]

    with pytest.raises(RuntimeError, match="max depth"):
        utils.collect_grad_tensors(value)
    with pytest.raises(RuntimeError, match="max depth"):
        utils.replace_grad_tensors(value, [])


# --- names and flags -------------------------------------------------------

def test_the_wrapper_name_is_stripped_from_paths():
    assert utils.clean_tensor_name("a._fsdp_wrapped_module.b") == "a.b"
    assert utils.clean_tensor_name("plain") == "plain"


def test_the_flattened_flag_round_trips():
    parameter = tp.zeros(2)

    assert utils._is_fsdp_flattened(parameter) is False
    utils._set_fsdp_flattened(parameter, True)
    assert utils._is_fsdp_flattened(parameter) is True
    utils._set_fsdp_flattened(parameter, 0)
    assert utils._is_fsdp_flattened(parameter) is False


def test_the_duplicate_removal_flag_is_managed_here():
    with pytest.raises(AssertionError, match="managed by this helper"):
        utils._named_parameters_with_duplicates(Net(), remove_duplicate=True)


def test_parameter_names_are_mapped_for_each_tensor():
    module = Net()

    mapping = utils._get_param_to_fqns(module)

    assert sorted(name for names in mapping.values() for name in names) == [
        "a.bias",
        "a.weight",
        "b.bias",
        "b.weight",
    ]


def test_shared_parameters_keep_only_one_name_by_default():
    module = Net()
    shared = tp.nn.Parameter(tp.zeros(2))
    module.a.weight = shared
    module.b.weight = shared

    assert utils._get_param_to_fqns(module)[shared] == ["a.weight"]


def test_shared_parameters_can_keep_every_name():
    module = Net()
    shared = tp.nn.Parameter(tp.zeros(2))
    module.a.weight = shared
    module.b.weight = shared

    assert utils._get_param_to_fqns(module, dedup_shared_params=False)[shared] == [
        "a.weight",
        "b.weight",
    ]


# --- module traversal ------------------------------------------------------

def test_traversal_visits_modules_with_their_prefixes():
    seen = []

    utils._apply_to_modules(
        Net(),
        lambda module, prefix, level, sink: sink.append((type(module).__name__, prefix, level)),
        lambda sink: sink,
        None,
        seen,
    )

    assert seen == [("Net", "", 0), ("Linear", "a.", 1), ("Linear", "b.", 1)]


def test_traversal_without_a_return_callback_returns_the_root():
    module = Net()

    assert utils._apply_to_modules(module, lambda item: None) is module


def test_traversal_can_be_restricted_to_named_paths():
    seen = []

    utils._apply_to_modules(
        Net(),
        lambda module, prefix, level, sink: sink.append(prefix),
        lambda sink: sink,
        ["a.weight", "b.bias"],
        seen,
    )

    assert seen == ["", "a.", "b."]


def test_the_root_callback_is_omitted_without_a_return_function():
    seen = []

    utils._apply_to_modules(Net(), lambda module: seen.append(type(module).__name__))

    assert seen == ["Net", "Linear", "Linear"]


# --- roots and handles -----------------------------------------------------

def test_a_single_root_is_wrapped_in_a_list():
    module = Net()

    assert utils._get_root_modules(module) == [module]


def test_only_top_level_roots_are_kept():
    parent = Net()
    child = Net()
    parent.add_module("child", child)

    assert utils._get_root_modules([parent, child]) == [parent]
    assert utils._get_root_modules({parent, child}) == {parent}


def test_handle_names_come_from_its_parameters():
    module = Net()
    handle = SimpleNamespace(params=[module.a.weight])

    assert utils._get_handle_fqns_from_root(module, handle) == ["a.weight"]


# --- validation and utilities ---------------------------------------------

def test_the_current_training_state_must_match():
    state = SimpleNamespace(_training_state=utils.TrainingState.IDLE)

    utils._assert_in_training_states(state, [utils.TrainingState.IDLE])

    with pytest.raises(ValueError, match="current state is"):
        utils._assert_in_training_states(state, [utils.TrainingState.FORWARD])


def test_a_missing_training_state_is_rejected():
    with pytest.raises(ValueError, match="current state is None"):
        utils._assert_in_training_states(SimpleNamespace(), [utils.TrainingState.IDLE])


def test_overridden_modules_get_cast_hooks():
    seen = {}

    class Inner(tp.nn.Linear):
        def forward(self, value):
            seen["dtype"] = value.dtype
            return value

    class Root(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = Inner(2, 2)

    root = Root()

    overridden = utils._override_module_mixed_precision(root, [Inner])

    assert overridden == {Inner}
    assert root.inner._wrap_overrides == {"mixed_precision": None}
    output = root.inner(tp.ones(2, dtype=tp.float64))
    assert seen["dtype"] == tp.float32
    assert output.dtype == tp.float64


def test_non_floating_inputs_are_not_cast():
    seen = {}

    class Inner(tp.nn.Linear):
        def forward(self, value):
            seen["dtype"] = value.dtype
            return value

    class Root(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = Inner(2, 2)

    root = Root()
    utils._override_module_mixed_precision(root, [Inner])

    output = root.inner(tp.ones(2, dtype=tp.int64))

    assert seen["dtype"] == tp.int64
    assert output.dtype == tp.int64


def test_an_explicit_override_dictionary_is_installed():
    class Inner(tp.nn.Linear):
        pass

    class Root(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = Inner(2, 2)

    root = Root()
    overrides = {"mixed_precision": tp.bfloat16}

    utils._override_module_mixed_precision(root, [Inner], overrides)

    assert root.inner._wrap_overrides is overrides


def test_stream_recording_is_optional():
    class Recorder:
        def __init__(self):
            self.calls = []

        def record_stream(self, stream):
            self.calls.append(stream)

    recorder = Recorder()

    utils._no_dispatch_record_stream(recorder, "stream")

    assert recorder.calls == ["stream"]
    utils._no_dispatch_record_stream(object(), "stream")


def test_the_post_backward_hook_is_a_no_op():
    assert utils._log_post_backward_hook(1, 2, keyword=3) is None
