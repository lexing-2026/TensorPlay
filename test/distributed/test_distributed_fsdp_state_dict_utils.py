"""State-dict hook helpers for sharded modules.

The helpers in this module translate between a module's state dict and the
fully sharded representation.  These checks drive the pure hook helpers with
lightweight stand-in state objects, so no sharded run is started.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import _state_dict_utils as state_dict
from tensorplay.distributed.fsdp.api import (
    FullStateDictConfig,
    ShardingStrategy,
    StateDictType,
)

STEM = "_fsdp_wrapped_module"


def make_param(fqn, name="weight", tensor=None):
    info = SimpleNamespace(fqn=fqn, name=name)
    return SimpleNamespace(module_info=info, _tensor=tensor)


class ShardedParam:
    def __init__(self, fqn, tensor):
        self.module_info = SimpleNamespace(fqn=fqn, name=fqn.rsplit(".", 1)[-1])
        self._tensor = tensor

    def _sharded_local_tensor(self):
        return self._tensor


def make_state(**kwargs):
    return SimpleNamespace(**kwargs)


# --- parameter groups ------------------------------------------------------


def test_param_groups_prefers_the_all_param_groups_getter():
    groups = [object(), object()]
    state = make_state(_all_param_groups=lambda: groups)

    assert state_dict._param_groups(state) == groups


def test_param_groups_falls_back_to_the_single_group():
    group = object()

    assert state_dict._param_groups(make_state(_param_group=group)) == [group]


def test_param_groups_without_configuration_are_empty():
    assert state_dict._param_groups(make_state()) == []


# --- unsharding decision ---------------------------------------------------


def test_no_shard_composable_modules_are_not_unsharded():
    state = make_state(
        sharding_strategy=ShardingStrategy.NO_SHARD,
        use_orig_params=False,
        _fsdp_param_groups=[],
    )

    assert state_dict._should_unshard_params(state) is False


def test_no_shard_orig_params_modules_are_not_unsharded():
    state = make_state(
        sharding_strategy=ShardingStrategy.NO_SHARD, use_orig_params=True
    )

    assert state_dict._should_unshard_params(state) is False


def test_plain_no_shard_modules_are_unsharded():
    state = make_state(sharding_strategy=ShardingStrategy.NO_SHARD)

    assert state_dict._should_unshard_params(state) is True


def test_sharded_strategies_are_unsharded():
    for strategy in (ShardingStrategy.FULL_SHARD, ShardingStrategy.SHARD_GRAD_OP):
        assert state_dict._should_unshard_params(make_state(sharding_strategy=strategy))


# --- name translation ------------------------------------------------------


def test_module_names_lose_the_wrapped_prefix():
    assert state_dict._convert_to_wrapped_module_name(f"{STEM}.linear") == ".linear."
    assert state_dict._convert_to_wrapped_module_name("linear") == "linear."
    assert state_dict._convert_to_wrapped_module_name("") == ""


# --- parameter name infos --------------------------------------------------


def test_parameter_name_infos_compute_fqns():
    param = make_param(f"{STEM}.linear.weight")
    state = make_state(_param_group=SimpleNamespace(params=[param]))

    assert list(state_dict._param_name_infos(None, state)) == [
        (".linear.weight", "weight", ".linear.")
    ]


def test_shared_parameter_name_infos_discover_modules():
    shared = object()

    class Module:
        def named_modules(self):
            return [("", None), ("linear", shared)]

    info = SimpleNamespace(
        shared_modules=[shared],
        shared_param_names=["shared.weight"],
        module=Module(),
    )
    state = make_state(_param_group=SimpleNamespace(params=[SimpleNamespace(module_info=info)]))

    assert list(state_dict._shared_param_name_infos(None, state)) == [
        ("linear.shared.weight", "shared.weight", "linear.")
    ]


def test_shared_parameter_name_infos_are_deduplicated():
    shared = object()

    class Module:
        def named_modules(self):
            return [("linear", shared)]

    def param():
        info = SimpleNamespace(
            shared_modules=[shared],
            shared_param_names=["shared.weight"],
            module=Module(),
        )
        return SimpleNamespace(module_info=info)

    state = make_state(_param_group=SimpleNamespace(params=[param(), param()]))

    assert len(list(state_dict._shared_param_name_infos(None, state))) == 1


# --- context map -----------------------------------------------------------


def test_the_context_map_is_created_on_demand():
    state = make_state()

    contexts = state_dict._context_map(state)

    assert contexts == {}
    assert state._unshard_params_ctx is contexts
    assert state_dict._context_map(state) is contexts


# --- context entry and exit ------------------------------------------------


def test_entering_the_context_records_the_requested_flags(monkeypatch):
    context = SimpleNamespace(entered=False)

    class Manager:
        def __enter__(self):
            context.entered = True

        def __exit__(self, *args):
            return False

    seen = []

    def fake_unshard(module, state, *flags):
        seen.append(flags)
        return Manager()

    import tensorplay.distributed.fsdp._unshard_param_utils as unshard

    monkeypatch.setattr(unshard, "_unshard_fsdp_state_params", fake_unshard)
    state = make_state()
    module = object()

    state_dict._enter_unshard_params_ctx(
        module, state, writeback=True, rank0_only=True, offload_to_cpu=True, with_grads=True
    )

    record = state._unshard_params_ctx[module]
    assert seen == [(True, True, True, True)]
    assert context.entered is True
    assert record["writeback"] is True
    assert record["rank0_only"] is True
    assert record["offload_to_cpu"] is True
    assert record["with_grads"] is True


def test_entering_the_context_twice_is_rejected(monkeypatch):
    import tensorplay.distributed.fsdp._unshard_param_utils as unshard

    class Manager:
        def __enter__(self):
            pass

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(unshard, "_unshard_fsdp_state_params", lambda *args: Manager())
    state = make_state()
    module = object()

    state_dict._enter_unshard_params_ctx(module, state)

    with pytest.raises(AssertionError, match="already active"):
        state_dict._enter_unshard_params_ctx(module, state)


def test_exiting_the_context_closes_the_manager(monkeypatch):
    events = []

    class Manager:
        def __enter__(self):
            pass

        def __exit__(self, *args):
            events.append("exit")
            return False

    import tensorplay.distributed.fsdp._unshard_param_utils as unshard

    monkeypatch.setattr(unshard, "_unshard_fsdp_state_params", lambda *args: Manager())
    state = make_state()
    module = object()
    state_dict._enter_unshard_params_ctx(module, state)

    state_dict._exit_unshard_params_ctx(module, state)

    assert state._unshard_params_ctx == {}
    assert events == ["exit"]


def test_exiting_a_missing_context_is_a_no_op():
    state = make_state(_unshard_params_ctx={})

    state_dict._exit_unshard_params_ctx(object(), state)

    assert state._unshard_params_ctx == {}


def test_exiting_without_a_manager_reshards_the_groups():
    events = []
    group = SimpleNamespace(reshard=lambda: events.append("reshard"))
    module = object()
    state = make_state(_unshard_params_ctx={module: {}}, _param_group=group)

    state_dict._exit_unshard_params_ctx(module, state)

    assert events == ["reshard"]


# --- cloning ---------------------------------------------------------------


def test_cloning_a_scalar_returns_it_unchanged():
    assert state_dict._clone_state_value(3) == 3


def test_cloning_a_tensor_detaches_and_copies():
    tensor = tp.ones(2)

    clone = state_dict._clone_state_value(tensor)

    assert clone.tolist() == [1.0, 1.0]
    assert clone is not tensor


# --- common hooks ----------------------------------------------------------


def test_common_pre_hook_synchronizes_and_initialises(monkeypatch):
    events = []

    class Handle:
        def synchronize(self):
            events.append("synchronize")

    monkeypatch.setattr(state_dict, "_lazy_init", lambda state, module: events.append("lazy"))
    monkeypatch.setattr(
        state_dict,
        "_reset_flat_param_grad_info_if_needed",
        lambda handles: events.append(("reset", handles)),
    )
    state = make_state(_device_handle=Handle(), _is_root=True)

    state_dict._common_pre_state_dict_hook(object(), state)

    assert events == ["synchronize", "lazy", ("reset", [])]


def test_common_pre_hook_resets_only_root_handles(monkeypatch):
    events = []
    monkeypatch.setattr(state_dict, "_lazy_init", lambda *args: events.append("lazy"))
    monkeypatch.setattr(
        state_dict,
        "_reset_flat_param_grad_info_if_needed",
        lambda handles: events.append(("reset", handles)),
    )
    state = make_state(_is_root=True, _all_handles=["handle"])

    state_dict._common_pre_state_dict_hook(object(), state)

    assert events == ["lazy", ("reset", ["handle"])]


def test_common_pre_hook_skips_reset_for_non_root(monkeypatch):
    events = []
    monkeypatch.setattr(state_dict, "_lazy_init", lambda *args: events.append("lazy"))
    monkeypatch.setattr(
        state_dict, "_reset_flat_param_grad_info_if_needed", lambda *_: events.append("reset")
    )
    state = make_state(_is_root=False)

    state_dict._common_pre_state_dict_hook(object(), state)

    assert events == ["lazy"]


def test_common_unshard_pre_hook_enters_when_needed(monkeypatch):
    seen = []
    monkeypatch.setattr(state_dict, "_should_unshard_params", lambda state: True)
    monkeypatch.setattr(
        state_dict,
        "_enter_unshard_params_ctx",
        lambda module, state, **kwargs: seen.append(kwargs),
    )

    state_dict._common_unshard_pre_state_dict_hook(
        object(), make_state(), offload_to_cpu=True, rank0_only=False
    )

    assert seen == [
        {"writeback": False, "offload_to_cpu": True, "rank0_only": False}
    ]


def test_common_unshard_pre_hook_skips_without_unsharding(monkeypatch):
    seen = []
    monkeypatch.setattr(state_dict, "_should_unshard_params", lambda state: False)
    monkeypatch.setattr(
        state_dict, "_enter_unshard_params_ctx", lambda *a, **k: seen.append(a)
    )

    state_dict._common_unshard_pre_state_dict_hook(
        object(), make_state(), offload_to_cpu=False, rank0_only=False
    )

    assert seen == []


def test_common_post_hook_strips_the_wrapped_prefix():
    state_dict_value = {f"{STEM}.linear.weight": 1, "other": 2}

    result = state_dict._common_unshard_post_state_dict_hook(
        object(),
        make_state(),
        state_dict_value,
        "",
        lambda *args: None,
    )

    assert result == {"other": 2, ".linear.weight": 1}


def test_common_post_hook_exits_the_context_for_empty_state(monkeypatch):
    events = []
    monkeypatch.setattr(state_dict, "_should_unshard_params", lambda state: True)
    monkeypatch.setattr(state_dict, "_has_fsdp_params", lambda module: False)
    monkeypatch.setattr(
        state_dict,
        "_exit_unshard_params_ctx",
        lambda module, state: events.append("exit"),
    )

    state_dict._common_unshard_post_state_dict_hook(
        object(), make_state(), {}, "", lambda *args: None
    )

    assert events == ["exit"]


def test_common_post_hook_clones_parameter_values(monkeypatch):
    monkeypatch.setattr(state_dict, "_has_fsdp_params", lambda module: True)
    monkeypatch.setattr(state_dict, "_has_fsdp_params", lambda module: True)
    monkeypatch.setattr(state_dict, "_should_unshard_params", lambda state: False)
    param = make_param(f"{STEM}.linear.weight")
    state = make_state(_param_group=SimpleNamespace(params=[param]))
    state_dict_value = {".linear.weight": tp.ones(2) * 4}

    def param_hook(destination, unused_prefix, key):
        destination[key] = state_dict._clone_state_value(destination[key])

    state_dict._common_unshard_post_state_dict_hook(
        object(), state, state_dict_value, "", param_hook
    )

    assert state_dict_value[".linear.weight"].tolist() == [4.0, 4.0]


def test_common_post_hook_drops_values_for_other_ranks(monkeypatch):
    monkeypatch.setattr(state_dict, "_has_fsdp_params", lambda module: True)
    monkeypatch.setattr(state_dict, "_should_unshard_params", lambda state: False)
    param = make_param(f"{STEM}.linear.weight")
    state = make_state(
        _param_group=SimpleNamespace(params=[param]),
        _state_dict_config=FullStateDictConfig(rank0_only=True),
        rank=1,
    )
    state_dict_value = {".linear.weight": 1}

    state_dict._common_unshard_post_state_dict_hook(
        object(), state, state_dict_value, "", lambda *args: None
    )

    assert state_dict_value == {}


# --- full state-dict hooks -------------------------------------------------


def test_full_pre_state_dict_hook_passes_configuration(monkeypatch):
    events = []
    monkeypatch.setattr(
        state_dict,
        "_common_pre_state_dict_hook",
        lambda module, state: events.append("common"),
    )
    monkeypatch.setattr(
        state_dict,
        "_common_unshard_pre_state_dict_hook",
        lambda module, state, offload_to_cpu, rank0_only: events.append(
            ("unshard", offload_to_cpu, rank0_only)
        ),
    )
    state = make_state(_state_dict_config=FullStateDictConfig(offload_to_cpu=True, rank0_only=True))

    state_dict._full_pre_state_dict_hook(state, object())

    assert events == ["common", ("unshard", True, True)]


def test_full_post_state_dict_hook_clones_values(monkeypatch):
    monkeypatch.setattr(state_dict, "_has_fsdp_params", lambda module: True)
    monkeypatch.setattr(state_dict, "_should_unshard_params", lambda state: False)
    param = make_param(f"{STEM}.linear.weight")
    state = make_state(_param_group=SimpleNamespace(params=[param]))
    value = {".linear.weight": tp.ones(2) * 6}

    state_dict._full_post_state_dict_hook(object(), state, value, "")

    assert value[".linear.weight"].tolist() == [6.0, 6.0]


def test_full_post_state_dict_hook_keeps_empty_state(monkeypatch):
    monkeypatch.setattr(state_dict, "_should_unshard_params", lambda state: False)

    result = state_dict._full_post_state_dict_hook(object(), make_state(), {}, "")

    assert result == {}


# --- loading hooks ---------------------------------------------------------


def test_full_pre_load_hook_wraps_keys(monkeypatch):
    monkeypatch.setattr(state_dict, "_lazy_init", lambda *args: None)
    monkeypatch.setattr(state_dict, "_should_unshard_params", lambda state: False)
    value = {"linear.weight": 1, "other": 2}

    state_dict._full_pre_load_state_dict_hook(object(), make_state(), value, "")

    assert value == {f"{STEM}linear.weight": 1, f"{STEM}other": 2}


def test_full_pre_load_hook_enters_the_context(monkeypatch):
    seen = []
    monkeypatch.setattr(state_dict, "_lazy_init", lambda *args: None)
    monkeypatch.setattr(state_dict, "_should_unshard_params", lambda state: True)
    monkeypatch.setattr(
        state_dict,
        "_enter_unshard_params_ctx",
        lambda module, state, writeback=False: seen.append(writeback),
    )

    state_dict._full_pre_load_state_dict_hook(object(), make_state(), {}, "")

    assert seen == [True]


def test_full_post_load_hook_exits_the_context(monkeypatch):
    events = []
    monkeypatch.setattr(state_dict, "_should_unshard_params", lambda state: True)
    monkeypatch.setattr(
        state_dict,
        "_exit_unshard_params_ctx",
        lambda module, state: events.append("exit"),
    )

    state_dict._full_post_load_state_dict_hook(object(), make_state())

    assert events == ["exit"]


def test_local_pre_state_dict_hook_initialises(monkeypatch):
    events = []
    monkeypatch.setattr(state_dict, "_lazy_init", lambda *args: events.append("lazy"))

    state_dict._local_pre_state_dict_hook(make_state(), object())

    assert events == ["lazy"]


def test_local_post_state_dict_hook_clones_sharded_tensors(monkeypatch):
    param = ShardedParam("linear.weight", tp.ones(2) * 7)
    state = make_state(_param_group=SimpleNamespace(params=[param]))
    value = {f"{STEM}.linear.weight": 0, "linear.weight": 0, "other": 1}

    result = state_dict._local_post_state_dict_hook(object(), state, value, "")

    assert result["other"] == 1
    assert result["linear.weight"].tolist() == [7.0, 7.0]
    # The wrapped key is renamed by stripping the shared prefix, not the stem.
    assert result[".linear.weight"] == 0


def test_local_pre_load_hook_wraps_keys(monkeypatch):
    monkeypatch.setattr(state_dict, "_lazy_init", lambda *args: None)
    value = {"linear.weight": 1}

    state_dict._local_pre_load_state_dict_hook(object(), make_state(), value, "")

    assert value == {f"{STEM}linear.weight": 1}


def test_local_post_load_hook_reshards_the_groups():
    events = []
    group = SimpleNamespace(params=[], reshard=lambda: events.append("reshard"))

    state_dict._local_post_load_state_dict_hook(object(), make_state(_param_group=group))

    assert events == ["reshard"]


# --- sharded loading hooks -------------------------------------------------


def test_sharded_pre_load_hook_warns_about_missing_parameters(monkeypatch):
    events = []
    monkeypatch.setattr(state_dict, "_lazy_init", lambda *args: None)
    monkeypatch.setattr(state_dict, "_has_fsdp_params", lambda module: True)
    monkeypatch.setattr(
        state_dict,
        "_enter_unshard_params_ctx",
        lambda module, state, writeback=False: events.append(writeback),
    )
    param = make_param(f"{STEM}.linear.weight")
    state = make_state(
        _param_group=SimpleNamespace(params=[param]),
        _fsdp_param_groups=None,
        _state_dict_wrapped_prefix=STEM,
    )

    with pytest.warns(UserWarning, match="missing sharded parameter"):
        state_dict._sharded_pre_load_state_dict_hook(object(), state, {}, "")

    assert events == [True]


def test_sharded_pre_load_hook_wraps_composable_parameters(monkeypatch):
    monkeypatch.setattr(state_dict, "_lazy_init", lambda *args: None)
    monkeypatch.setattr(state_dict, "_has_fsdp_params", lambda module: True)
    monkeypatch.setattr(
        state_dict, "_enter_unshard_params_ctx", lambda *args, **kwargs: None
    )
    param = make_param(f"{STEM}.linear.weight")
    state = make_state(
        _param_group=SimpleNamespace(params=[param]),
        _fsdp_param_groups=None,
        _state_dict_wrapped_prefix=STEM,
    )
    value = {".linear.weight": tp.ones(2) * 4}

    state_dict._sharded_pre_load_state_dict_hook(object(), state, value, "")

    assert value == {f"{STEM}.linear.weight": value[f"{STEM}.linear.weight"]}
    assert value[f"{STEM}.linear.weight"].tolist() == [4.0, 4.0]


def test_sharded_post_load_hook_delegates_to_full(monkeypatch):
    events = []
    monkeypatch.setattr(
        state_dict,
        "_full_post_load_state_dict_hook",
        lambda *args, **kwargs: events.append("full"),
    )

    state_dict._sharded_post_load_state_dict_hook(object(), make_state())

    assert events == ["full"]


def test_sharded_pre_state_dict_hook_unshards_without_offloading(monkeypatch):
    events = []
    monkeypatch.setattr(state_dict, "_common_pre_state_dict_hook", lambda *args: events.append("common"))
    monkeypatch.setattr(
        state_dict,
        "_common_unshard_pre_state_dict_hook",
        lambda module, state, offload_to_cpu, rank0_only: events.append(
            (offload_to_cpu, rank0_only)
        ),
    )

    state_dict._sharded_pre_state_dict_hook(make_state(), object())

    assert events == ["common", (False, False)]


# --- configuration ---------------------------------------------------------


def test_setting_use_dtensor_updates_configuration_and_state():
    config = SimpleNamespace(_use_dtensor=False)
    state = make_state(_state_dict_config=config)

    state_dict._set_use_dtensor(state, True)

    assert config._use_dtensor is True
    assert state._use_dtensor is True


def test_setting_use_dtensor_without_configuration():
    state = make_state(_state_dict_config=None)

    state_dict._set_use_dtensor(state, True)

    assert state._use_dtensor is True


def test_replacing_with_full_state_dict_type_resets_the_config():
    state = make_state()

    result = state_dict._replace_with_full_state_dict_type(state)

    assert result is state
    assert state._state_dict_type is StateDictType.FULL_STATE_DICT
    assert isinstance(state._state_dict_config, FullStateDictConfig)


# --- hook dispatch ---------------------------------------------------------


@pytest.mark.parametrize(
    "state_type, hook_name",
    [
        (StateDictType.FULL_STATE_DICT, "_full_pre_state_dict_hook"),
        (StateDictType.LOCAL_STATE_DICT, "_local_pre_state_dict_hook"),
        (StateDictType.SHARDED_STATE_DICT, "_sharded_pre_state_dict_hook"),
    ],
)
def test_pre_state_dict_hook_dispatches_by_state_type(monkeypatch, state_type, hook_name):
    calls = []
    monkeypatch.setattr(state_dict, "_get_module_fsdp_state", lambda module: make_state(_state_dict_type=state_type))
    monkeypatch.setattr(state_dict, hook_name, lambda state, module: calls.append("called"))

    state_dict._pre_state_dict_hook(object(), "", False)

    assert calls == ["called"]


def test_pre_state_dict_hook_without_state_is_a_no_op(monkeypatch):
    monkeypatch.setattr(state_dict, "_get_module_fsdp_state", lambda module: None)

    assert state_dict._pre_state_dict_hook(object(), "", False) is None


@pytest.mark.parametrize(
    "state_type, hook_name",
    [
        (StateDictType.FULL_STATE_DICT, "_full_post_state_dict_hook"),
        (StateDictType.LOCAL_STATE_DICT, "_local_post_state_dict_hook"),
        (StateDictType.SHARDED_STATE_DICT, "_sharded_post_state_dict_hook"),
    ],
)
def test_post_state_dict_hook_dispatches_by_state_type(monkeypatch, state_type, hook_name):
    monkeypatch.setattr(state_dict, "_get_module_fsdp_state", lambda module: make_state(_state_dict_type=state_type))
    monkeypatch.setattr(state_dict, hook_name, lambda module, state, value, prefix: "dispatched")

    assert state_dict._post_state_dict_hook(object(), {}, "") == "dispatched"


def test_post_state_dict_hook_without_state_returns_the_input():
    state = {"w": 1}
    original = state_dict._get_module_fsdp_state
    state_dict._get_module_fsdp_state = lambda module: None
    try:
        assert state_dict._post_state_dict_hook(object(), state, "") is state
    finally:
        state_dict._get_module_fsdp_state = original


def test_pre_load_state_dict_hook_dispatches_by_state_type(monkeypatch):
    calls = []
    monkeypatch.setattr(
        state_dict,
        "_get_module_fsdp_state",
        lambda module: make_state(_state_dict_type=StateDictType.LOCAL_STATE_DICT),
    )
    monkeypatch.setattr(
        state_dict, "_local_pre_load_state_dict_hook", lambda *args: calls.append("called")
    )

    state_dict._pre_load_state_dict_hook(object(), {}, "", None, False, [], [], [])

    assert calls == ["called"]


def test_post_load_state_dict_hook_cleans_incompatible_keys(monkeypatch):
    monkeypatch.setattr(
        state_dict,
        "_get_module_fsdp_state",
        lambda module: make_state(_state_dict_type=StateDictType.FULL_STATE_DICT),
    )
    monkeypatch.setattr(state_dict, "_full_post_load_state_dict_hook", lambda *args: None)
    incompatible = SimpleNamespace(
        missing_keys=["missing._fsdp_wrapped_module.weight"],
        unexpected_keys=["extra._fsdp_wrapped_module.bias"],
    )

    state_dict._post_load_state_dict_hook(object(), incompatible)

    assert incompatible.missing_keys == ["missing.weight"]
    assert incompatible.unexpected_keys == ["extra.bias"]


def test_post_load_state_dict_hook_accepts_key_tuples(monkeypatch):
    monkeypatch.setattr(
        state_dict,
        "_get_module_fsdp_state",
        lambda module: make_state(_state_dict_type=StateDictType.LOCAL_STATE_DICT),
    )
    monkeypatch.setattr(state_dict, "_local_post_load_state_dict_hook", lambda *args: None)
    missing, unexpected = ["a._fsdp_wrapped_module.b"], []

    state_dict._post_load_state_dict_hook(object(), (missing, unexpected))

    assert missing == ["a.b"]


# --- registration ----------------------------------------------------------


def test_registration_base_returns_none_without_a_register_function():
    module = SimpleNamespace()

    assert state_dict._register_state_dict_hooks_base(
        make_state(module=module), "register_state_dict_pre_hook", lambda: None
    ) is None


def test_registration_base_calls_the_register_function():
    seen = []

    class Module:
        def register_state_dict_pre_hook(self, hook, **kwargs):
            seen.append((hook, kwargs))
            return "registered"

    hook = lambda: None
    result = state_dict._register_state_dict_hooks_base(
        make_state(module=Module()),
        "register_state_dict_pre_hook",
        hook,
        {"with_module": True},
    )

    assert result == "registered"
    assert seen == [(hook, {"with_module": True})]


def test_registering_all_hooks_installs_each_hook():
    calls = []

    class Module:
        def register_state_dict_pre_hook(self, hook, **kwargs):
            calls.append(("pre", kwargs))

        def _register_state_dict_hook(self, hook, **kwargs):
            calls.append(("post", kwargs))

        def _register_load_state_dict_pre_hook(self, hook, **kwargs):
            calls.append(("load_pre", kwargs))

        def register_load_state_dict_post_hook(self, hook, **kwargs):
            calls.append(("load_post", kwargs))

    state = make_state(module=Module())

    state_dict._register_all_state_dict_hooks(state)

    assert state._state_dict_hooks_registered is True
    assert calls == [
        ("pre", {}),
        ("post", {}),
        ("load_pre", {"with_module": True}),
        ("load_post", {}),
    ]


def test_registering_all_hooks_twice_is_a_no_op():
    class Module:
        def register_state_dict_pre_hook(self, hook, **kwargs):
            raise AssertionError("should not be called")

    state = make_state(module=Module(), _state_dict_hooks_registered=True)

    state_dict._register_all_state_dict_hooks(state)