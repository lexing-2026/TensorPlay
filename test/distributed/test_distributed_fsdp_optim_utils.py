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


# --- process-group resolution ---------------------------------------------

def test_the_process_group_is_taken_from_the_state():
    group = object()

    assert (
        optim_utils._group_for_info(
            optim_utils.FSDPParamInfo(SimpleNamespace(process_group=group), None)
        )
        is group
    )


def test_the_process_group_falls_back_to_the_param_group():
    group = SimpleNamespace(_all_gather_process_group=lambda: "aggregate")
    state = SimpleNamespace(_param_group=group)

    assert (
        optim_utils._group_for_info(optim_utils.FSDPParamInfo(state, None))
        == "aggregate"
    )


def test_the_process_group_falls_back_to_a_param_group_getter():
    group = SimpleNamespace(_all_gather_process_group=lambda: "aggregate")
    state = SimpleNamespace(_fsdp_param_group=lambda: group)

    assert (
        optim_utils._group_for_info(optim_utils.FSDPParamInfo(state, None))
        == "aggregate"
    )


def test_the_process_group_can_be_looked_up_from_the_mesh():
    mesh = SimpleNamespace(get_group=lambda dim: ("mesh", dim))
    state = SimpleNamespace(_device_mesh=mesh, mesh_info=SimpleNamespace(shard_mesh_dim=1))

    assert optim_utils._group_for_info(
        optim_utils.FSDPParamInfo(state, None)
    ) == ("mesh", 1)


def test_the_process_group_can_be_looked_up_from_the_handle_mesh():
    mesh = SimpleNamespace(get_group=lambda dim: ("handle", dim))
    handle = SimpleNamespace(mesh_info=SimpleNamespace(mesh=mesh, shard_mesh_dim=2))

    assert optim_utils._group_for_info(
        optim_utils.FSDPParamInfo(None, handle)
    ) == ("handle", 2)


def test_unresolved_process_groups_are_none():
    assert optim_utils._group_for_info(optim_utils.FSDPParamInfo(None, None)) is None


# --- rank helpers ----------------------------------------------------------

def test_world_size_and_rank_default_to_one_and_zero(monkeypatch):
    monkeypatch.setattr(optim_utils.dist, "is_initialized", lambda: False)

    assert optim_utils._world_size(None) == 1
    assert optim_utils._rank(None) == 0


def test_world_size_and_rank_read_from_an_initialised_group(monkeypatch):
    monkeypatch.setattr(optim_utils.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(optim_utils.dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(optim_utils.dist, "get_rank", lambda group: 2)

    assert optim_utils._world_size("group") == 4
    assert optim_utils._rank("group") == 2


# --- parameter records -----------------------------------------------------

def test_records_keep_flat_storage_order_for_owned_parameters():
    first = SimpleNamespace(
        module_info=SimpleNamespace(fqn="a.weight"),
        param=tp.ones(2, requires_grad=True),
    )
    second = SimpleNamespace(
        module_info=SimpleNamespace(fqn="a.bias"),
        param=tp.zeros(3),
    )

    records = optim_utils._records(
        optim_utils.FSDPParamInfo(None, SimpleNamespace(params=[first, second]))
    )

    assert [record["name"] for record in records] == ["a.weight", "a.bias"]
    assert [record["shape"] for record in records] == [(2,), (3,)]
    assert [record["requires_grad"] for record in records] == [True, False]
    assert [record["index"] for record in records] == [0, 1]
    assert records[0]["owner"] is first
    assert records[0]["param"] is first.param


def test_records_use_parameter_module_names_and_metadata_shapes():
    flat = SimpleNamespace(_param_metadata=SimpleNamespace(shapes=[(2,), (3,)]))
    handle = SimpleNamespace(param_module_names=lambda: ["x", "y"], flat_param=flat)

    records = optim_utils._records(optim_utils.FSDPParamInfo(None, handle))

    assert [(record["name"], record["shape"]) for record in records] == [
        ("x", (2,)),
        ("y", (3,)),
    ]


def test_records_fall_back_to_flat_parameter_metadata():
    flat = SimpleNamespace(
        _param_metadata=SimpleNamespace(fqns=["only"], shapes=[(4,)])
    )

    records = optim_utils._records(
        optim_utils.FSDPParamInfo(None, SimpleNamespace(flat_param=flat))
    )

    assert [(record["name"], record["shape"]) for record in records] == [
        ("only", (4,))
    ]


def test_records_fall_back_to_sorted_parameter_indices():
    info = optim_utils.FSDPParamInfo(
        None, SimpleNamespace(), param_indices={"b": 1, "a": 0}
    )

    records = optim_utils._records(info)

    assert [(record["name"], record["index"]) for record in records] == [
        ("a", 0),
        ("b", 1),
    ]


def test_total_numel_sums_every_parameter():
    params = [
        SimpleNamespace(module_info=SimpleNamespace(fqn="a"), param=tp.ones(2)),
        SimpleNamespace(module_info=SimpleNamespace(fqn="b"), param=tp.ones(3, 4)),
    ]

    assert optim_utils._info_total_numel(
        optim_utils.FSDPParamInfo(None, SimpleNamespace(params=params))
    ) == 14


def test_local_numel_sums_the_sharded_local_tensors():
    params = [
        SimpleNamespace(
            module_info=SimpleNamespace(fqn="a"),
            param=tp.ones(2),
            _sharded_local_tensor=lambda: tp.ones(1),
        ),
        SimpleNamespace(
            module_info=SimpleNamespace(fqn="b"),
            param=tp.ones(2),
            _sharded_local_tensor=lambda: tp.ones(1),
        ),
    ]

    assert optim_utils._info_local_numel(
        optim_utils.FSDPParamInfo(None, SimpleNamespace(params=params))
    ) == 2


def test_local_numel_falls_back_to_the_flat_parameter():
    handle = SimpleNamespace(flat_param=tp.ones(5))

    assert optim_utils._info_local_numel(
        optim_utils.FSDPParamInfo(None, handle)
    ) == 5


def test_local_numel_is_none_without_storage_information():
    assert optim_utils._info_local_numel(optim_utils.FSDPParamInfo(None, None)) is None


# --- record lookup ---------------------------------------------------------

def test_record_lookup_matches_exact_names():
    param = SimpleNamespace(
        module_info=SimpleNamespace(fqn="a.weight"), param=tp.ones(2)
    )
    info = optim_utils.FSDPParamInfo(None, SimpleNamespace(params=[param]))

    assert optim_utils._record_for_name(info, "a.weight")["name"] == "a.weight"


def test_record_lookup_uses_the_parameter_index():
    flat = SimpleNamespace(_param_metadata=SimpleNamespace(fqns=["x", "y"], shapes=[(1,), (1,)]))
    info = optim_utils.FSDPParamInfo(
        None,
        SimpleNamespace(flat_param=flat),
        param_indices={"alias": 1},
    )

    assert optim_utils._record_for_name(info, "alias")["name"] == "y"


def test_record_lookup_accepts_a_unique_suffix():
    flat = SimpleNamespace(_param_metadata=SimpleNamespace(fqns=["x.unique"], shapes=[(1,)]))
    info = optim_utils.FSDPParamInfo(None, SimpleNamespace(flat_param=flat))

    assert optim_utils._record_for_name(info, "unique")["name"] == "x.unique"


def test_record_lookup_returns_none_for_ambiguous_or_missing_names():
    flat = SimpleNamespace(
        _param_metadata=SimpleNamespace(fqns=["a.w", "b.w"], shapes=[(1,), (1,)])
    )
    info = optim_utils.FSDPParamInfo(None, SimpleNamespace(flat_param=flat))

    assert optim_utils._record_for_name(info, "w") is None
    assert optim_utils._record_for_name(info, "missing") is None


# --- local sharding --------------------------------------------------------

def test_values_without_an_owner_are_cloned():
    value = tp.ones(2)

    result = optim_utils._local_shard(
        value, {"owner": None, "name": "w", "shape": (2,)}, optim_utils.FSDPParamInfo(None, None)
    )

    assert result.tolist() == [1.0, 1.0]
    assert result is not value


def test_values_matching_the_local_shape_are_cloned():
    class Owner:
        def _sharded_local_tensor(self):
            return tp.ones(2)

    value = tp.ones(2) * 3

    result = optim_utils._local_shard(
        value, {"owner": Owner(), "name": "w", "shape": (2,)}, optim_utils.FSDPParamInfo(None, None)
    )

    assert result.tolist() == [3.0, 3.0]
    assert result is not value


def test_mismatched_value_sizes_are_rejected():
    class Owner:
        def _sharded_local_tensor(self):
            return tp.ones(2)

    with pytest.raises(ValueError, match="does not match parameter"):
        optim_utils._local_shard(
            tp.ones(3),
            {"owner": Owner(), "name": "w", "shape": (4,)},
            optim_utils.FSDPParamInfo(None, None),
        )


def test_local_sharding_selects_the_rank_slice(monkeypatch):
    class Owner:
        def __init__(self, rank):
            self._placement = SimpleNamespace(dim=0)
            self.mesh_info = SimpleNamespace(
                shard_mesh_dim=0,
                mesh=SimpleNamespace(get_local_rank=lambda dim: rank),
            )

        def _sharded_local_tensor(self):
            return tp.ones(2)

    monkeypatch.setattr(optim_utils, "_world_size", lambda group: 2)
    value = tp.tensor([1.0, 2.0, 3.0, 4.0])
    record = {"owner": Owner(1), "name": "w", "shape": (4,)}

    result = optim_utils._local_shard(value, record, optim_utils.FSDPParamInfo(None, None))

    assert result.tolist() == [3.0, 4.0]


def test_local_sharding_pads_the_last_rank(monkeypatch):
    class Owner:
        def __init__(self):
            self._placement = SimpleNamespace(dim=0)
            self.mesh_info = SimpleNamespace(
                shard_mesh_dim=0,
                mesh=SimpleNamespace(get_local_rank=lambda dim: 1),
            )

        def _sharded_local_tensor(self):
            return tp.ones(3)

    monkeypatch.setattr(optim_utils, "_world_size", lambda group: 2)
    value = tp.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    record = {"owner": Owner(), "name": "w", "shape": (5,)}

    result = optim_utils._local_shard(value, record, optim_utils.FSDPParamInfo(None, None))

    # The final rank takes the remaining elements and pads the local shard.
    assert result.tolist() == [4.0, 5.0, 0.0]


# --- gathering -------------------------------------------------------------

def test_scalar_and_plain_values_are_only_cloned():
    info = optim_utils.FSDPParamInfo(None, None)
    record = {"owner": None, "shape": (2,)}

    assert optim_utils._gather_param_value(tp.tensor(1.0), record, info).item() == 1.0
    assert optim_utils._gather_param_value(5, record, info) == 5


def test_values_without_a_local_tensor_are_cloned():
    info = optim_utils.FSDPParamInfo(None, None)
    value = tp.ones(2)

    result = optim_utils._gather_param_value(
        value, {"owner": None, "shape": (2,)}, info
    )

    assert result.tolist() == [1.0, 1.0]
    assert result is not value


def test_values_with_a_different_local_shape_are_cloned():
    class Owner:
        def _sharded_local_tensor(self):
            return tp.ones(3)

    info = optim_utils.FSDPParamInfo(None, None)
    value = tp.ones(2)

    result = optim_utils._gather_param_value(
        value, {"owner": Owner(), "shape": (2,)}, info
    )

    assert result.tolist() == [1.0, 1.0]


def test_gathering_over_a_single_rank_clones_the_value():
    class Owner:
        def _sharded_local_tensor(self):
            return tp.ones(2)

    info = optim_utils.FSDPParamInfo(None, None)
    value = tp.ones(2) * 4

    result = optim_utils._gather_param_value(
        value, {"owner": Owner(), "shape": (2,)}, info
    )

    assert result.tolist() == [4.0, 4.0]


# --- state consolidation ---------------------------------------------------

def test_communication_groups_values_by_kind():
    info = optim_utils.FSDPParamInfo(SimpleNamespace(), SimpleNamespace())

    state = optim_utils._communicate_optim_state(
        info, {"tensor": tp.ones(2), "scalar": tp.tensor(1.0), "plain": 5}
    )

    assert sorted(state.tensor_state) == ["tensor"]
    assert sorted(state.zero_dim_tensor_state) == ["scalar"]
    assert sorted(state.non_tensor_state) == ["plain"]


def test_unflattening_without_saving_only_communicates():
    info = optim_utils.FSDPParamInfo(SimpleNamespace(), SimpleNamespace())

    assert (
        optim_utils._unflatten_optim_state(
            info, {"tensor": tp.ones(2)}, to_save=False, shard_state=False, cpu_offload=False
        )
        == []
    )


def test_sharding_without_saving_is_rejected():
    info = optim_utils.FSDPParamInfo(SimpleNamespace(), SimpleNamespace())

    with pytest.raises(AssertionError, match="shard_state requires to_save"):
        optim_utils._unflatten_optim_state(
            info, {}, to_save=False, shard_state=True, cpu_offload=False
        )


def test_communicated_state_is_split_per_parameter():
    params = [
        SimpleNamespace(module_info=SimpleNamespace(fqn="a"), param=tp.ones(2)),
        SimpleNamespace(module_info=SimpleNamespace(fqn="b"), param=tp.ones(3)),
    ]
    info = optim_utils.FSDPParamInfo(None, SimpleNamespace(params=params))
    state = optim_utils._ConsolidatedOptimState(
        tensor_state={"exp": tp.tensor([1.0, 2.0, 3.0, 4.0, 5.0])},
        zero_dim_tensor_state={"step": tp.tensor(9.0)},
        non_tensor_state={"note": "kept"},
    )

    output = optim_utils._unflatten_communicated_optim_state(info, state, shard_state=False)

    assert output[0]["exp"].tolist() == [1.0, 2.0]
    assert output[1]["exp"].tolist() == [3.0, 4.0, 5.0]
    assert output[0]["step"].item() == 9.0
    assert output[1]["note"] == "kept"


def test_short_communicated_state_is_rejected():
    params = [SimpleNamespace(module_info=SimpleNamespace(fqn="a"), param=tp.ones(3))]
    info = optim_utils.FSDPParamInfo(None, SimpleNamespace(params=params))
    state = optim_utils._ConsolidatedOptimState(
        tensor_state={"exp": tp.tensor([1.0, 2.0])}
    )

    with pytest.raises(ValueError, match="shorter than the managed parameters"):
        optim_utils._unflatten_communicated_optim_state(info, state, shard_state=False)


# --- broadcasting ----------------------------------------------------------

def test_broadcasting_short_circuits_for_a_single_rank(monkeypatch):
    monkeypatch.setattr(optim_utils, "_world_size", lambda group: 1)
    value = object()

    assert optim_utils._broadcast_processed_state(None, value, None) is value
    assert optim_utils._broadcast_state(None, value, None) is value


# --- original-parameter state ---------------------------------------------

def test_sharding_an_empty_optimizer_state_returns_empty():
    info = optim_utils.FSDPParamInfo(None, SimpleNamespace())

    assert optim_utils._shard_orig_param_state(info, "w", {}) == {}


def test_sharding_an_unknown_parameter_is_rejected():
    info = optim_utils.FSDPParamInfo(None, SimpleNamespace())

    with pytest.raises(KeyError):
        optim_utils._shard_orig_param_state(info, "missing", {"state": 1})


def test_sharding_an_original_parameter_state_copies_values():
    param = SimpleNamespace(module_info=SimpleNamespace(fqn="w"), param=tp.ones(2))
    info = optim_utils.FSDPParamInfo(None, SimpleNamespace(params=[param]))

    result = optim_utils._shard_orig_param_state(
        info, "w", {"step": 1, "moment": tp.ones(2)}
    )

    assert result["step"] == 1
    assert result["moment"].tolist() == [1.0, 1.0]
