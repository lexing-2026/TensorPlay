"""Optimizer-state flattening helpers for sharded modules."""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import _optim_utils as optim_utils


class Net(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = tp.nn.Linear(2, 2)


def trained(model):
    optimizer = tp.optim.SGD(model.parameters(), lr=0.1)
    for param in model.parameters():
        param.grad = tp.ones_like(param)
    optimizer.step()
    return optimizer


# --- construction ----------------------------------------------------------

def test_the_param_info_defaults_are_empty():
    info = optim_utils.FSDPParamInfo(state="state", handle="handle")

    assert info.param_indices == {}
    assert info.param_requires_grad == []


def test_the_consolidated_state_starts_empty():
    state = optim_utils._ConsolidatedOptimState()

    assert state.tensor_state == {}
    assert state.zero_dim_tensor_state == {}
    assert state.non_tensor_state == {}


def test_the_state_info_holds_two_dictionaries():
    info = optim_utils.StateInfo()

    assert info.state == {}
    assert info.metadata == {}


def test_an_optim_state_key_is_hashable_and_ordered():
    key = optim_utils._OptimStateKey(("a", "b"), True)

    assert key.unflat_param_names == ("a", "b")
    assert key.is_fsdp_managed is True
    assert {key: 1}[key] == 1


def test_a_positional_dimension_info_keeps_shape_and_dtype():
    info = optim_utils._PosDimTensorInfo((2, 3), tp.float32)

    assert info.shape == (2, 3)
    assert info.dtype == tp.float32


# --- dictionary ordering ---------------------------------------------------

def test_items_are_yielded_in_key_order():
    assert list(optim_utils.sorted_items({"b": 2, "a": 1})) == [("a", 1), ("b", 2)]


# --- value helpers ---------------------------------------------------------

def test_tensors_are_recognised_including_scalars():
    assert optim_utils._is_tensor(tp.zeros(2)) is True
    assert optim_utils._is_tensor(5) is False
    assert optim_utils._is_zero_dim_tensor(tp.tensor(1.0)) is True
    assert optim_utils._is_zero_dim_tensor(tp.zeros(2)) is False


def test_cloning_copies_tensors_and_containers():
    source = {"tensor": tp.ones(2), "nested": [tp.zeros(1)], "plain": [1, 2]}
    copied = optim_utils._clone_state(source)

    assert copied["tensor"] is not source["tensor"]
    assert copied["tensor"].tolist() == [1.0, 1.0]
    assert copied["nested"][0] is not source["nested"][0]
    assert copied["plain"] is not source["plain"]


def test_cloning_detaches_from_the_graph():
    tensor = tp.ones(2, requires_grad=True) * 2
    copied = optim_utils._clone_state(tensor)

    assert copied.requires_grad is False


def test_cloning_can_move_values_to_the_cpu():
    copied = optim_utils._clone_state({"tensor": tp.ones(2)}, cpu_offload=True)

    assert copied["tensor"].device.type == "cpu"


def test_cloning_keeps_values_that_cannot_be_copied():
    class Stubborn:
        def __deepcopy__(self, memo):
            raise TypeError("cannot copy")

    value = Stubborn()

    assert optim_utils._clone_state(value) is value


def test_tensors_compare_by_shape_dtype_and_value():
    assert optim_utils._same_value(tp.ones(2), tp.ones(2)) is True
    assert optim_utils._same_value(tp.ones(2), tp.zeros(2)) is False
    assert optim_utils._same_value(tp.ones(2), tp.ones(2, dtype=tp.float64)) is False
    assert optim_utils._same_value(tp.ones(2), 1) is False
    assert optim_utils._same_value(1, tp.ones(2)) is False


def test_plain_values_compare_by_value():
    assert optim_utils._same_value("a", "a") is True
    assert optim_utils._same_value("a", "b") is False
    assert optim_utils._same_value(1, 1.0) is False


# --- parameter naming ------------------------------------------------------

def test_parameter_names_are_grouped_by_identity():
    model = Net()

    names = optim_utils._parameter_names(model)

    assert names[id(model.a.weight)] == ["a.weight"]
    assert names[id(model.a.bias)] == ["a.bias"]


def test_exact_aliases_map_to_themselves():
    model = Net()

    assert optim_utils._fqn_aliases(model, {"a.weight": "info"}) == {"a.weight": "a.weight"}


def test_a_unique_suffix_resolves_the_alias():
    model = Net()

    assert optim_utils._fqn_aliases(model, {"weight": "info"}) == {"a.weight": "weight"}


def test_an_unknown_target_produces_no_alias():
    model = Net()

    assert optim_utils._fqn_aliases(model, {"missing": "info"}) == {}


# --- optimizer key maps ----------------------------------------------------

def test_keys_are_matched_between_the_optimizer_and_its_state_dict():
    model = Net()
    keys, names = optim_utils._optimizer_key_maps(model, trained(model))

    assert sorted(names) == [0, 1]
    assert names[0] == ["a.weight"]
    assert names[1] == ["a.bias"]


def test_without_an_optimizer_the_model_order_is_used():
    model = Net()

    keys, names = optim_utils._optimizer_key_maps(model, None)

    assert list(keys) == [0, 1]
    assert list(keys.values()) == [model.a.weight, model.a.bias]


def test_the_param_key_maps_are_inverses():
    model = Net()
    optimizer = trained(model)

    by_key = optim_utils._get_param_key_to_param(optimizer, model, False, None, None)
    by_param = optim_utils._get_param_to_param_key(optimizer, model, False, None, None)

    assert {value: key for key, value in by_key.items()} == by_param


# --- named state -----------------------------------------------------------

def test_integer_keys_are_rewritten_to_parameter_names():
    model = Net()
    optimizer = trained(model)

    named, _, _ = optim_utils._named_state({"state": {0: {"step": 1}}}, model, optimizer)

    assert named == {"a.weight": {"step": 1}}


def test_string_keys_are_kept():
    model = Net()

    named, _, _ = optim_utils._named_state({"state": {"a.bias": {"step": 2}}}, model)

    assert named == {"a.bias": {"step": 2}}


def test_string_keys_are_not_resolved_without_a_sharded_state():
    # Aliasing only consults the module paths registered by a sharded state;
    # a plain model leaves an unrecognised string key untouched.
    model = Net()

    named, _, _ = optim_utils._named_state({"state": {"weight": {"step": 3}}}, model)

    assert named == {"weight": {"step": 3}}


def test_structured_keys_pass_through_untouched():
    model = Net()
    key = optim_utils._OptimStateKey(("custom",), False)

    named, _, _ = optim_utils._named_state({"state": {key: {"step": 4}}}, model)

    assert named == {key: {"step": 4}}


def test_keys_without_a_parameter_are_dropped():
    model = Net()

    assert optim_utils._named_state({"state": {99: {"step": 1}}}, model)[0] == {}


# --- state keys ------------------------------------------------------------

def test_integer_optimizer_keys_become_structured_keys():
    model = Net()
    param_to_fqns = {model.a.weight: ["a.weight"], model.a.bias: ["a.bias"]}

    keys, mapping = optim_utils._map_param_key_to_optim_keys(
        {"state": {0: {"state": 1}}},
        "group",
        {0: model.a.weight, 1: model.a.bias},
        param_to_fqns,
        {"a.weight": "info"},
        False,
    )

    assert keys == [optim_utils._OptimStateKey(("a.weight",), True)]
    assert mapping[keys[0]] == 0


def test_string_keys_are_marked_unmanaged_when_unknown():
    keys, mapping = optim_utils._map_param_key_to_optim_keys(
        {"state": {"custom": {"state": 1}}}, None, {}, {}, {}, False
    )

    assert keys == [optim_utils._OptimStateKey(("custom",), False)]
    assert mapping[keys[0]] == "custom"


def test_structured_keys_are_preserved():
    key = optim_utils._OptimStateKey(("a",), True)

    keys, mapping = optim_utils._map_param_key_to_optim_keys(
        {"state": {key: {}}}, None, {}, {}, {}, False
    )

    assert keys == [key]
    assert mapping[key] is key


def test_parameters_without_names_are_skipped():
    keys, mapping = optim_utils._map_param_key_to_optim_keys(
        {"state": {0: {}}}, None, {0: "param"}, {}, {}, False
    )

    assert keys == []
    assert mapping == {}


# --- unflattening ----------------------------------------------------------

def test_parameter_keys_are_expanded_to_names():
    model = Net()
    keys = {0: model.a.weight}
    names = {model.a.weight: ["shared.weight"], model.a.bias: ["a.bias"]}

    result = optim_utils._unflatten_param_groups(
        {"param_groups": [{"params": [0], "lr": 0.1}]}, keys, names
    )

    assert result == {"param_groups": [{"params": ["shared.weight"], "lr": 0.1}]}


def test_string_parameters_are_left_alone():
    result = optim_utils._unflatten_param_groups(
        {"param_groups": [{"params": ["a.weight"]}]}, {}, {}
    )

    assert result == {"param_groups": [{"params": ["a.weight"]}]}


def test_groups_without_parameters_are_untouched():
    assert optim_utils._unflatten_param_groups({}, {}, {}) == {}


def test_the_source_state_dict_is_not_mutated():
    source = {"param_groups": [{"params": [0]}]}

    optim_utils._unflatten_param_groups(source, {0: "param"}, {"param": ["a.weight"]})

    assert source == {"param_groups": [{"params": [0]}]}


# --- validation ------------------------------------------------------------

def test_a_named_optimizer_is_detected_from_its_groups():
    assert optim_utils._is_named_optimizer({"param_groups": [{"params": ["a.weight"]}]}) is True


def test_integer_groups_are_not_named():
    assert optim_utils._is_named_optimizer({"param_groups": [{"params": [0]}]}) is False
    assert optim_utils._is_named_optimizer({}) is False


def test_missing_state_keys_are_reported_with_the_rank():
    with pytest.raises(RuntimeError, match=r"rank 7 is missing optimizer states for \['b'\]"):
        optim_utils._check_missing_keys_on_rank({"a": 1}, ["a", "b"], rank=7)


def test_complete_state_passes_validation():
    assert optim_utils._check_missing_keys_on_rank({"a": 1, "b": 2}, ["a", "b"]) is None


def test_the_dtensor_flag_is_read_from_the_config():
    state = SimpleNamespace()
    settings = SimpleNamespace(state_dict_config=SimpleNamespace(_use_dtensor=True))

    optim_utils._set_optim_use_dtensor(state, settings)

    assert state._use_dtensor is True


def test_the_dtensor_flag_defaults_to_false():
    state = SimpleNamespace()

    optim_utils._set_optim_use_dtensor(state, SimpleNamespace())

    assert state._use_dtensor is False
