"""Internal helpers for model and optimizer state dictionaries."""

import contextlib
import gc
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay import nn
from tensorplay.distributed.checkpoint import state_dict as state_dict_module
from tensorplay.distributed.checkpoint.state_dict import (
    StateDictOptions,
    _EXTRA_STATE,
    _StateDictInfo,
    _clone_value,
    _flatten_optim_state_dict,
    _gc_context,
    _get_fqns,
    _get_model_state_dict,
    _get_optim_state_dict,
    _init_optim_state,
    _iterate_valid_model_state,
    _maybe_full_or_cpu_state_dict,
    _name_by_param,
    _offload_value,
    _param_fqns,
    _param_key,
    _patch_model_state_dict,
    _patch_optimizer_state_dict,
    _split_optim_state_dict,
    _unflatten_model_state_dict,
    _unflatten_optim_state_dict,
    _unwrap,
    _verify_options,
    _verify_state_dict,
)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(tp.ones(2))
        self.bias = nn.Parameter(tp.zeros(1))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block()
        self.weight = nn.Parameter(tp.ones(1))


# --- garbage collection ----------------------------------------------------

def test_gc_context_disables_collection_temporarily():
    was_enabled = gc.isenabled()
    gc.enable()
    try:
        with _gc_context():
            assert gc.isenabled() is False
        assert gc.isenabled() is True
    finally:
        if not was_enabled:
            gc.disable()


def test_gc_context_preserves_a_disabled_state():
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        with _gc_context():
            assert gc.isenabled() is False
        assert gc.isenabled() is False
    finally:
        if was_enabled:
            gc.enable()


# --- value cloning ---------------------------------------------------------

def test_cloning_tensors_detaches_and_copies_attributes():
    tensor = tp.arange(3)
    tensor.shadow = tp.ones(2)

    clone = _clone_value(tensor)
    clone[0] = 9

    assert clone is not None
    assert tensor.tolist() == [0, 1, 2]
    assert clone.tolist() == [9, 1, 2]
    assert clone.shadow is not tensor.shadow


def test_cloning_containers_preserves_reference_cycles():
    payload = {}
    payload["self"] = payload

    clone = _clone_value(payload)

    assert clone["self"] is clone


def test_cloning_lists_and_tuples_keeps_the_types():
    payload = [tp.arange(2), (1, 2)]

    clone = _clone_value(payload)

    assert isinstance(clone, list)
    assert clone[0].tolist() == [0, 1]
    assert isinstance(clone[1], tuple)


def test_cloning_plain_objects_uses_deep_copy():
    class Plain:
        pass

    value = Plain()
    value.attribute = [1, 2]

    clone = _clone_value(value)

    assert clone is not value
    assert clone.attribute is not value.attribute


def test_cloning_distributed_tensors_uses_detach_and_clone():
    class Distributed:
        def __init__(self):
            self.calls = []
            self.device_mesh = object()

        def to_local(self):
            return self

        def detach(self):
            self.calls.append("detach")
            return self

        def clone(self):
            self.calls.append("clone")
            return "cloned"

    value = Distributed()

    assert _clone_value(value) == "cloned"
    assert value.calls == ["detach", "clone"]


def test_cloning_sharded_tensors_copies_shard_metadata(monkeypatch):
    class Metadata:
        def __init__(self):
            self.shards_metadata = [
                SimpleNamespace(shard_offsets=[0], shard_sizes=[2])
            ]
            self.tensor_properties = {"dtype": "float32"}

    class Shard:
        def __init__(self, tensor, metadata):
            self.tensor = tensor
            self.metadata = metadata

    class Sharded:
        def __init__(self):
            self._metadata = Metadata()
            self._shards = [
                Shard(tp.arange(2), SimpleNamespace(shard_offsets=[0], shard_sizes=[2]))
            ]

        def metadata(self):
            return self._metadata

        def local_shards(self):
            return self._shards

        @classmethod
        def _init_from_local_shards_and_global_metadata(
            cls, shards, metadata, spec=None, group=None
        ):
            value = cls()
            value._shards = shards
            value._metadata = metadata
            value.spec = spec
            value.group = group
            return value

    monkeypatch.setattr(state_dict_module, "ShardedTensor", Sharded)
    value = Sharded()

    clone = _clone_value(value)

    assert clone is not value
    assert clone.metadata() is not value.metadata()
    assert clone.local_shards()[0] is not value.local_shards()[0]
    assert clone.local_shards()[0].metadata.shard_offsets == [0]


# --- module unwrapping -----------------------------------------------------

def test_unwrapping_follows_module_attributes():
    class Wrapper:
        pass

    inner = Wrapper()
    outer = Wrapper()
    outer.module = inner

    assert _unwrap(outer) is inner


def test_unwrapping_tolerates_module_cycles():
    class Wrapper:
        pass

    value = Wrapper()
    value.module = value

    assert _unwrap(value) is value


# --- fully-qualified names -------------------------------------------------

def test_fqns_are_returned_for_plain_attributes():
    value = SimpleNamespace(weight=1)

    assert _get_fqns(value, "weight") == {"weight"}


def test_checkpoint_wrapper_prefixes_are_stripped():
    value = SimpleNamespace(weight=1)

    assert _get_fqns(value, "_checkpoint_wrapper.weight") == {"weight"}


def test_ddp_module_prefix_is_skipped():
    value = SimpleNamespace(module=SimpleNamespace(weight=1))

    assert _get_fqns(value, "module.weight") == {"weight"}


def test_original_module_prefix_is_skipped():
    value = SimpleNamespace(_orig_mod=SimpleNamespace(weight=1))

    assert _get_fqns(value, "_orig_mod.weight") == {"weight"}


def test_flat_parameters_expand_to_their_fqns():
    class Flat:
        _flat_param = SimpleNamespace(_fqns=["block.weight", "block.bias"])

    assert _get_fqns(Flat(), "_flat_param") == {"block.weight", "block.bias"}


def test_flat_parameters_can_live_on_the_state():
    class FlatState:
        _fsdp_state = SimpleNamespace(
            _flat_param=SimpleNamespace(_fqns=["weight"])
        )

    assert _get_fqns(FlatState(), "_flat_param") == {"weight"}


def test_flat_parameters_without_fqns_keep_the_name():
    class Flat:
        _flat_param = SimpleNamespace(_fqns=[])

    assert _get_fqns(Flat(), "_flat_param") == {"_flat_param"}


def test_fqn_modifiers_rename_parts():
    class Modified:
        def __init__(self):
            self.weight = 1

        def _fqn_modifiers(self):
            return {"w": "weight"}

    assert _get_fqns(Modified(), "w") == {"weight"}


def test_fqn_modifiers_without_a_target_keep_the_name():
    class Modified:
        def _fqn_modifiers(self):
            return {"w": "missing"}

    assert _get_fqns(Modified(), "w") == {"w"}


def test_extra_state_names_are_kept():
    assert _get_fqns(object(), "_extra_state") == {"_extra_state"}


# --- traversing model state ------------------------------------------------

def test_traversal_reports_buffers_and_parameters():
    model = Model()
    model.block.register_buffer("scale", tp.ones(1))

    entries = dict(_iterate_valid_model_state(model))

    assert set(entries) == {"block.weight", "block.bias", "block.scale", "weight"}


def test_traversal_skips_non_persistent_buffers():
    model = Model()
    model.register_buffer("temporary", tp.ones(1), persistent=False)
    model.register_buffer("durable", tp.ones(1))

    entries = dict(_iterate_valid_model_state(model))

    assert "temporary" not in entries
    assert "durable" in entries


def test_traversal_applies_child_name_modifiers():
    class Modified(nn.Module):
        def __init__(self):
            super().__init__()
            self.child = Block()

        def _fqn_modifiers(self):
            return {"child": "renamed"}

    entries = dict(_iterate_valid_model_state(Modified()))

    assert set(entries) == {"renamed.weight", "renamed.bias"}


def test_traversal_reports_custom_extra_state():
    class WithExtra(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(tp.ones(1))

        def get_extra_state(self):
            return {}

    entries = dict(_iterate_valid_model_state(WithExtra()))

    assert isinstance(entries["_extra_state"], _EXTRA_STATE)


def test_traversal_does_not_visit_shared_modules_twice():
    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            block = Block()
            self.first = block
            self.second = block

    entries = dict(_iterate_valid_model_state(Shared()))

    assert set(entries) == {"first.weight", "first.bias"}


# --- parameter keys and lookups -------------------------------------------

def test_hashable_parameters_are_used_directly_as_keys():
    parameter = nn.Parameter(tp.ones(1))

    assert _param_key(parameter) is parameter


def test_unhashable_values_fall_back_to_identity():
    value = [1, 2]

    assert _param_key(value) == id(value)


def test_param_fqns_read_mapping_sets():
    parameter = nn.Parameter(tp.ones(1))
    info = _StateDictInfo(fqn_param_mapping={parameter: {"first", "second"}})

    assert _param_fqns(info, parameter) == {"first", "second"}


def test_param_fqns_accept_sequences():
    parameter = nn.Parameter(tp.ones(1))
    info = _StateDictInfo(fqn_param_mapping={parameter: ("only",)})

    assert _param_fqns(info, parameter) == {"only"}


def test_param_fqns_missing_entries_are_empty():
    info = _StateDictInfo()

    assert _param_fqns(info, nn.Parameter(tp.ones(1))) == set()


# --- option verification ---------------------------------------------------

def test_optim_only_requires_an_optimizer():
    with pytest.raises(RuntimeError, match="optimizers are required"):
        _verify_options(Model(), (), True)


def test_broadcast_requires_a_full_state_dict():
    options = StateDictOptions(full_state_dict=False, broadcast_from_rank0=True)

    with pytest.raises(ValueError, match="full_state_dict must be enabled"):
        _verify_options(Model(), (), False, options=options)


def test_verification_records_parameter_fqns():
    info = _verify_options(Model(), (), False)

    names = {key for key in info.fqn_param_mapping if isinstance(key, str)}
    assert names == {"block.weight", "block.bias", "weight"}


def test_verification_records_shared_parameters():
    class Shared:
        def __init__(self):
            self.parameter = nn.Parameter(tp.ones(1))

        def named_modules(self):
            return [("", self)]

        def named_parameters(self, recurse=True, remove_duplicate=True):
            return [("first", self.parameter), ("second", self.parameter)]

        def named_buffers(self, recurse=True, remove_duplicate=True):
            return []

    info = _verify_options(Shared(), (), False)

    assert len(info.shared_params_mapping) == 1


def test_verification_collects_submodule_prefixes():
    model = Model()
    info = _verify_options(model, (), False, submodules={model.block})

    assert info.submodule_prefixes == {"block."}


def test_verification_marks_which_halves_are_handled():
    optimizer = tp.optim.SGD(Model().parameters(), lr=0.1)

    info = _verify_options(Model(), (optimizer,), False)

    assert info.handle_model is True
    assert info.handle_optim is True


def test_verification_can_skip_the_model():
    optimizer = tp.optim.SGD(Model().parameters(), lr=0.1)

    info = _verify_options(Model(), (optimizer,), True)

    assert info.handle_model is False


def test_verification_without_optimizers_skips_optimizer_state():
    info = _verify_options(Model(), (), False)

    assert info.handle_optim is False


# --- state dictionary checks ----------------------------------------------

def test_verification_rejects_an_empty_model_state_dict():
    info = _verify_options(Model(), (), False)

    with pytest.raises(RuntimeError, match="model state dictionary is empty"):
        _verify_state_dict({}, {}, info)


def test_verification_rejects_an_empty_optimizer_state_dict():
    optimizer = tp.optim.SGD(Model().parameters(), lr=0.1)
    info = _verify_options(Model(), (optimizer,), True)

    with pytest.raises(RuntimeError, match="optimizer state dictionary is empty"):
        _verify_state_dict({}, {}, info)


def test_verification_allows_emptiness_when_broadcasting():
    options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)
    info = _verify_options(Model(), (), False, options=options)

    _verify_state_dict({}, {}, info)


def test_verification_rejects_flat_parameter_keys():
    info = _verify_options(Model(), (), False)

    with pytest.raises(RuntimeError, match="invalid model state key"):
        _verify_state_dict({"_flat_param.weight": tp.ones(1)}, {}, info)


# --- offloading ------------------------------------------------------------

def test_offloading_moves_tensors_to_the_cpu():
    value = tp.arange(3)

    assert _offload_value(value).device.type == "cpu"


def test_offloading_recurses_into_containers():
    value = {"a": [tp.arange(2), (tp.ones(1),)]}

    result = _offload_value(value)

    assert result["a"][0].device.type == "cpu"
    assert result["a"][1][0].device.type == "cpu"


def test_offloading_leaves_plain_values_untouched():
    assert _offload_value(5) == 5
    assert _offload_value("x") == "x"


def test_offloading_rebuilds_distributed_tensors():
    class Distributed:
        def __init__(self, local, mesh, placements, shape=None):
            self._local = local
            self.device_mesh = mesh
            self.placements = placements
            self.shape = shape if shape is not None else tuple(local.shape)

        def to_local(self):
            return self._local

    local = tp.ones(2)
    value = Distributed(local, "mesh", "placements")

    result = _offload_value(value)

    assert isinstance(result, Distributed)
    assert result.to_local().device.type == "cpu"
    assert result.device_mesh == "mesh"
    assert result.placements == "placements"


def test_offloading_prefers_the_cpu_method_for_sharded_values(monkeypatch):
    class Sharded:
        def cpu(self):
            return "cpu-copy"

    monkeypatch.setattr(state_dict_module, "_is_sharded", lambda value: isinstance(value, Sharded))

    assert _offload_value(Sharded()) == "cpu-copy"


# --- full and CPU state dicts ---------------------------------------------

def test_full_state_dicts_gather_distributed_values():
    class Distributed:
        def __init__(self):
            self.device_mesh = object()

        def to_local(self):
            return tp.ones(1)

        def gather(self):
            return "gathered"

    state = {"a": Distributed(), "b": 3}

    result = _maybe_full_or_cpu_state_dict(state, _StateDictInfo(full_state_dict=True))

    assert result["a"] == "gathered"
    assert result["b"] == 3


def test_full_state_dicts_gather_sharded_values(monkeypatch):
    class Sharded:
        def gather(self):
            return "sharded-gather"

    monkeypatch.setattr(state_dict_module, "_is_sharded", lambda value: isinstance(value, Sharded))

    result = _maybe_full_or_cpu_state_dict(
        {"a": Sharded()}, _StateDictInfo(full_state_dict=True)
    )

    assert result["a"] == "sharded-gather"


def test_cpu_offload_moves_the_whole_state_dict():
    state = {"a": tp.ones(1), "b": {"c": tp.ones(1)}}

    result = _maybe_full_or_cpu_state_dict(state, _StateDictInfo(cpu_offload=True))

    assert result["a"].device.type == "cpu"
    assert result["b"]["c"].device.type == "cpu"


def test_default_options_leave_the_state_dict_unchanged():
    state = {"a": tp.ones(1)}

    result = _maybe_full_or_cpu_state_dict(state, _StateDictInfo())

    assert result is state


# --- model state helpers ---------------------------------------------------

def test_model_state_dict_copies_values():
    model = Model()
    info = _verify_options(model, (), False)

    state = _get_model_state_dict(model, info)

    assert set(state) == {"block.weight", "block.bias", "weight"}
    assert state["block.weight"] is not model.block.weight
    assert state["block.weight"].tolist() == [1.0, 1.0]


def test_model_state_dict_can_ignore_frozen_parameters():
    model = Model()
    model.block.bias.requires_grad_(False)
    options = StateDictOptions(ignore_frozen_params=True)
    info = _verify_options(model, (), False, options=options)

    state = _get_model_state_dict(model, info)

    assert "block.bias" not in state
    assert "block.weight" in state


def test_model_state_dict_can_filter_to_submodules():
    model = Model()
    info = _verify_options(model, (), False, submodules={model.block})

    state = _get_model_state_dict(model, info)

    assert set(state) == {"block.weight", "block.bias"}


def test_model_state_dict_is_empty_when_the_model_is_skipped():
    assert _get_model_state_dict(Model(), _StateDictInfo(handle_model=False)) == {}


# --- optimizer state helpers ----------------------------------------------

def test_initializing_optimizer_state_steps_and_restores_settings():
    model = Model()
    optimizer = tp.optim.Adam(model.parameters(), lr=0.01)

    _init_optim_state(optimizer)

    assert len(optimizer.state) == 3
    assert optimizer.param_groups[0]["lr"] == 0.01
    assert all(parameter.grad is None for parameter in model.parameters())


def test_initializing_optimizer_state_is_a_noop_once_populated():
    model = Model()
    optimizer = tp.optim.Adam(model.parameters(), lr=0.01)
    _init_optim_state(optimizer)
    state = dict(optimizer.state)

    _init_optim_state(optimizer)

    assert optimizer.state.keys() == state.keys()


def test_naming_parameters_uses_module_qualified_names():
    model = Model()

    names = _name_by_param(model)

    assert names[model.block.weight] == "block.weight"
    assert names[model.weight] == "weight"


def test_optimizer_state_dict_uses_parameter_names():
    model = Model()
    optimizer = tp.optim.Adam(model.parameters(), lr=0.01)
    info = _verify_options(model, (optimizer,), True)

    state = _get_optim_state_dict(model, (optimizer,), info)

    assert set(state["state"]) == {"block.weight", "block.bias", "weight"}
    assert state["param_groups"][0]["params"] == ["weight", "block.weight", "block.bias"]


def test_optimizer_state_dict_is_empty_when_skipped():
    model = Model()
    info = _verify_options(model, (), False)

    assert _get_optim_state_dict(model, (), info) == {}


def test_flattening_optimizer_state_produces_dotted_keys():
    model = Model()
    optimizer = tp.optim.Adam(model.parameters(), lr=0.01)
    info = _verify_options(model, (optimizer,), True)
    state = _get_optim_state_dict(model, (optimizer,), info)

    flat = _flatten_optim_state_dict(state)

    assert "state.weight.step" in flat
    assert "param_groups.weight.lr" in flat
    assert "param_groups.weight.params" not in flat


def test_unflattening_optimizer_state_rebuilds_nested_values():
    model = Model()
    optimizer = tp.optim.Adam(model.parameters(), lr=0.01)
    info = _verify_options(model, (optimizer,), True)
    flat = _flatten_optim_state_dict(_get_optim_state_dict(model, (optimizer,), info))

    state = _unflatten_optim_state_dict(optimizer, flat, info)

    assert set(state["state"]) == {"block.weight", "block.bias", "weight"}
    assert state["param_groups"][0]["params"] == ["weight", "block.weight", "block.bias"]
    assert state["param_groups"][0]["lr"] == 0.01


def test_unflattening_optimizer_state_reports_key_collisions():
    model = Model()
    optimizer = tp.optim.Adam(model.parameters(), lr=0.01)
    _init_optim_state(optimizer)
    info = _verify_options(model, (optimizer,), True)

    with pytest.raises(ValueError, match="key collision"):
        _unflatten_optim_state_dict(
            optimizer,
            {"state.weight.step.a": 1, "state.weight.step.a.b": 2},
            info,
        )


def test_splitting_optimizer_state_numbers_local_parameters():
    model = Model()
    optimizer = tp.optim.Adam(model.parameters(), lr=0.01)
    info = _verify_options(model, (optimizer,), True)
    state = _get_optim_state_dict(model, (optimizer,), info)

    local = _split_optim_state_dict(model, optimizer, state, info)

    assert local["param_groups"][0]["params"] == [0, 1, 2]
    assert set(local["state"]) == {0, 1, 2}
    assert local["param_groups"][0]["lr"] == 0.01


def test_splitting_accepts_flattened_state_dicts():
    model = Model()
    optimizer = tp.optim.Adam(model.parameters(), lr=0.01)
    info = _verify_options(model, (optimizer,), True)
    flat = _flatten_optim_state_dict(_get_optim_state_dict(model, (optimizer,), info))

    local = _split_optim_state_dict(model, optimizer, flat, info)

    assert local["param_groups"][0]["params"] == [0, 1, 2]
    assert set(local["state"]) == {0, 1, 2}


def test_splitting_reports_missing_state_in_strict_mode():
    model = Model()
    optimizer = tp.optim.Adam(model.parameters(), lr=0.01)
    info = _verify_options(model, (optimizer,), True)

    with pytest.raises(RuntimeError, match="missing optimizer state"):
        _split_optim_state_dict(model, optimizer, {"state": {}, "param_groups": []}, info)


def test_splitting_tolerates_missing_state_when_not_strict():
    model = Model()
    optimizer = tp.optim.Adam(model.parameters(), lr=0.01)
    options = StateDictOptions(strict=False)
    info = _verify_options(model, (optimizer,), True, options=options)

    local = _split_optim_state_dict(
        model, optimizer, {"state": {}, "param_groups": []}, info
    )

    assert local["state"] == {}
    assert local["param_groups"][0]["params"] == [0, 1, 2]


# --- module-keyed state dicts ---------------------------------------------

def test_module_keyed_state_dicts_are_flattened():
    model = Model()

    result = _unflatten_model_state_dict(model, {model.block: {"weight": tp.ones(2)}})

    assert set(result) == {"block.weight"}


def test_module_keyed_root_state_dicts_have_no_prefix():
    model = Model()

    result = _unflatten_model_state_dict(model, {model: {"weight": tp.ones(1)}})

    assert result == {"weight": tp.ones(1)}


def test_flat_state_dicts_are_returned_unchanged():
    model = Model()
    state = {"block.weight": tp.ones(2)}

    assert _unflatten_model_state_dict(model, state) is state


def test_empty_state_dicts_stay_empty():
    assert _unflatten_model_state_dict(Model(), {}) == {}


# --- patching state_dict methods ------------------------------------------

def test_patching_replaces_model_state_dict_methods():
    model = Model()
    _patch_model_state_dict(model)

    state = model.state_dict()

    assert set(state) == {"block.weight", "block.bias", "weight"}
    result = model.load_state_dict(state)
    assert result is not None


def test_patching_registers_the_forwarders(monkeypatch):
    import functools

    model = Model()
    state_dict_module._patched_state_dict.clear()

    _patch_model_state_dict(model)

    forwarder = state_dict_module._state_dict_fn(model, "state_dict")
    assert isinstance(forwarder, functools.partial)
    assert set(forwarder()) == {"block.weight", "block.bias", "weight"}


def test_patching_optimizer_state_dict_methods():
    model = Model()
    optimizer = tp.optim.Adam(model.parameters(), lr=0.01)
    _patch_optimizer_state_dict(model, optimizers=(optimizer,))

    state = optimizer.state_dict()
    assert set(state["state"]) == {"block.weight", "block.bias", "weight"}
    optimizer.load_state_dict(state)


def test_unpatched_methods_are_returned_directly():
    model = Model()
    state_dict_module._patched_state_dict.clear()

    assert state_dict_module._state_dict_fn(model, "state_dict") == model.state_dict
