"""Initialization helpers for sharded module state."""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import _init_utils as init_utils
from tensorplay.distributed.fsdp._common_utils import _FSDPDeviceHandle


class Device:
    def __init__(self, kind):
        self.type = kind

    def __eq__(self, other):
        return isinstance(other, Device) and self.type == other.type

    def __hash__(self):
        return hash((Device, self.type))

    def __repr__(self):
        return f"Device({self.type})"


class FakeParam:
    def __init__(self, kind="cpu"):
        self.device = Device(kind)

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    def numel(self):
        return 2


class ParamModule:
    def __init__(self, kinds=()):
        self.params = [FakeParam(kind) for kind in kinds]

    def parameters(self, recurse=True):
        return list(self.params)


def patch_dist(monkeypatch, **values):
    for name, value in values.items():
        monkeypatch.setattr(init_utils.dist, name, value, raising=False)


# --- device helpers --------------------------------------------------------

def test_device_type_accepts_none_objects_and_names():
    assert init_utils._device_type(None) is None
    assert init_utils._device_type(SimpleNamespace(type="cuda")) == "cuda"
    assert init_utils._device_type("cpu:0") == "cpu"
    assert init_utils._device_type(3) == "cuda"
    assert init_utils._device_type("") is None


def test_device_name_expands_integer_indices():
    assert init_utils._device_name(2) == "cuda:2"
    assert init_utils._device_name("cpu") == "cpu"


# --- process group state ---------------------------------------------------

def test_process_group_and_mesh_are_mutually_exclusive():
    with pytest.raises(ValueError, match="cannot both be specified"):
        init_utils._init_process_group_state(
            SimpleNamespace(), "pg", "FULL_SHARD", None, "mesh"
        )


def test_a_plain_strategy_uses_the_supplied_group(monkeypatch):
    patch_dist(
        monkeypatch,
        is_initialized=lambda: False,
        get_rank=lambda group: 2,
        get_world_size=lambda group: 4,
    )
    state = SimpleNamespace()

    init_utils._init_process_group_state(
        state, "pg", SimpleNamespace(name="FULL_SHARD"), "policy", None
    )

    assert state.process_group == "pg"
    assert state.sharding_strategy.name == "FULL_SHARD"
    assert state.device_mesh is None
    assert state.rank == 2
    assert state.world_size == 4
    assert state._gradient_predivide_factor == 1.0
    assert state._gradient_postdivide_factor == 4.0
    assert state._device_mesh is None
    assert state._process_group == "pg"
    assert state._policy == "policy"


def test_without_a_group_the_world_group_is_used(monkeypatch):
    patch_dist(
        monkeypatch,
        is_initialized=lambda: True,
        group=SimpleNamespace(WORLD="world"),
        get_rank=lambda group: 0,
        get_world_size=lambda group: 1,
    )
    state = SimpleNamespace()

    init_utils._init_process_group_state(state, None, "FULL_SHARD", None, None)

    assert state.process_group == "world"


def test_an_unavailable_group_falls_back_to_single_rank(monkeypatch):
    def failing(*args):
        raise RuntimeError("no group")

    patch_dist(
        monkeypatch,
        is_initialized=lambda: False,
        get_rank=failing,
        get_world_size=failing,
    )
    state = SimpleNamespace()

    init_utils._init_process_group_state(state, "pg", "FULL_SHARD", None, None)

    assert state.rank == 0
    assert state.world_size == 1


def test_a_mesh_supplies_the_default_group(monkeypatch):
    patch_dist(
        monkeypatch,
        is_initialized=lambda: False,
        get_rank=lambda group: 0,
        get_world_size=lambda group: 1,
    )

    class Mesh:
        ndim = 2

        def get_group(self, mesh_dim):
            return f"group-{mesh_dim}"

    state = SimpleNamespace()

    init_utils._init_process_group_state(
        state, None, "FULL_SHARD", None, Mesh()
    )

    assert state.process_group == "group-0"
    assert state.device_mesh is not None


def test_hybrid_sharding_uses_the_two_mesh_groups(monkeypatch):
    patch_dist(
        monkeypatch,
        is_initialized=lambda: False,
        get_rank=lambda group: 0,
        get_world_size=lambda group: 2 if group == "group-1" else 8,
    )

    class Mesh:
        ndim = 2

        def get_group(self, mesh_dim):
            return f"group-{mesh_dim}"

    state = SimpleNamespace()

    init_utils._init_process_group_state(
        state, None, SimpleNamespace(name="HYBRID_SHARD"), None, Mesh()
    )

    assert state.process_group == "group-1"
    assert state._intra_node_pg == "group-1"
    assert state._inter_node_pg == "group-0"
    assert state._gradient_postdivide_factor == 16.0


def test_hybrid_sharding_can_take_a_group_pair(monkeypatch):
    patch_dist(
        monkeypatch,
        is_initialized=lambda: False,
        get_rank=lambda group: 0,
        get_world_size=lambda group: 2,
    )
    first = SimpleNamespace(size=lambda: 2)
    second = SimpleNamespace(size=lambda: 2)
    state = SimpleNamespace()

    init_utils._init_process_group_state(
        state, (first, second), SimpleNamespace(name="_HYBRID_SHARD_ZERO2"), None, None
    )

    assert state._intra_node_pg is first
    assert state._inter_node_pg is second
    assert state.process_group is first


def test_a_hybrid_strategy_needs_two_groups(monkeypatch):
    patch_dist(monkeypatch, is_initialized=lambda: False)

    with pytest.raises(ValueError, match="two process groups"):
        init_utils._init_process_group_state(
            SimpleNamespace(),
            (SimpleNamespace(size=lambda: 2),),
            SimpleNamespace(name="HYBRID_SHARD"),
            None,
            None,
        )


def test_a_hybrid_strategy_needs_a_two_dimensional_mesh(monkeypatch):
    patch_dist(monkeypatch, is_initialized=lambda: False)

    with pytest.raises(ValueError, match="two-dimensional mesh"):
        init_utils._init_process_group_state(
            SimpleNamespace(),
            None,
            SimpleNamespace(name="HYBRID_SHARD"),
            None,
            object(),
        )


def test_a_hybrid_group_pair_is_validated():
    assert init_utils._is_valid_hybrid_shard_pg_type(None) is True
    assert init_utils._is_valid_hybrid_shard_pg_type(
        (SimpleNamespace(size=1), SimpleNamespace(size=2))
    ) is True
    assert init_utils._is_valid_hybrid_shard_pg_type(
        [SimpleNamespace(size=1), SimpleNamespace(size=2)]
    ) is False
    assert init_utils._is_valid_hybrid_shard_pg_type((SimpleNamespace(size=1),)) is False
    assert init_utils._is_valid_hybrid_shard_pg_type((1, 2)) is False


def test_a_hybrid_mesh_is_validated_by_its_dimension():
    assert init_utils._is_valid_hybrid_shard_device_mesh(None) is True
    assert init_utils._is_valid_hybrid_shard_device_mesh(SimpleNamespace(ndim=2)) is True
    assert init_utils._is_valid_hybrid_shard_device_mesh(object()) is False


def test_hybrid_state_without_groups_is_empty():
    state = SimpleNamespace()

    init_utils._init_process_group_state_for_hybrid_shard(state, None, None)

    assert state.process_group is None
    assert state._intra_node_pg is None
    assert state._inter_node_pg is None


# --- process group construction -------------------------------------------

def test_intra_node_groups_require_a_positive_device_count():
    with pytest.raises(ValueError, match="must be positive"):
        init_utils._init_intra_node_process_group(0)
    with pytest.raises(ValueError, match="must be positive"):
        init_utils._init_intra_node_process_group(-1)


def test_intra_node_groups_are_absent_before_initialization(monkeypatch):
    patch_dist(monkeypatch, is_initialized=lambda: False)

    assert init_utils._init_intra_node_process_group(2) is None


def test_the_world_size_must_divide_the_devices_per_node(monkeypatch):
    patch_dist(
        monkeypatch,
        is_initialized=lambda: True,
        get_world_size=lambda: 5,
    )

    with pytest.raises(ValueError, match="must be divisible"):
        init_utils._init_intra_node_process_group(2)


def test_intra_node_groups_are_created_by_the_backend(monkeypatch):
    patch_dist(
        monkeypatch,
        is_initialized=lambda: True,
        get_world_size=lambda: 4,
        new_subgroups=lambda size: ("current", ["all"]),
    )

    assert init_utils._init_intra_node_process_group(2) == "current"


def test_inter_node_groups_return_the_global_group_before_initialization(monkeypatch):
    patch_dist(monkeypatch, is_initialized=lambda: False)

    assert init_utils._init_inter_node_process_group("global", 2) == "global"


def test_inter_node_groups_select_the_matching_node_rank(monkeypatch):
    created = []
    patch_dist(
        monkeypatch,
        is_initialized=lambda: True,
        get_world_size=lambda group: 4,
        get_process_group_ranks=lambda group: [0, 1, 2, 3],
        get_rank=lambda group: 1,
        get_backend=lambda group: "gloo",
        new_group=lambda ranks, backend: created.append((tuple(ranks), backend)) or f"g{len(created)}",
    )

    selected = init_utils._init_inter_node_process_group("global", 2)

    assert selected == "g2"
    assert created == [((0, 2), "gloo"), ((1, 3), "gloo")]


def test_intra_and_inter_groups_are_returned_together(monkeypatch):
    patch_dist(
        monkeypatch,
        is_initialized=lambda: True,
        get_world_size=lambda group=None: 4,
        get_process_group_ranks=lambda group: [0, 1, 2, 3],
        get_rank=lambda group: 0,
        get_backend=lambda group: "gloo",
        new_subgroups=lambda size: ("intra", ["all"]),
        new_group=lambda ranks, backend: "inter",
    )

    assert init_utils._init_intra_and_inter_node_groups("global", 2) == ("intra", "inter")


# --- ignored state ---------------------------------------------------------

class HashableModule:
    def __init__(self):
        self.state = None

    def parameters(self):
        return []


class HashableParam:
    def __init__(self, name="p"):
        self.name = name

    def numel(self):
        return 1

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other


def test_ignored_states_may_be_modules():
    module = HashableModule()
    state = SimpleNamespace()

    init_utils._init_ignored_module_states(state, object(), None, [module])

    assert state._ignored_modules == {module}
    assert state._ignored_params == set()


def test_ignored_states_may_be_parameters():
    parameter = HashableParam()
    state = SimpleNamespace()

    init_utils._init_ignored_module_states(state, object(), None, [parameter])

    assert state._ignored_modules == set()
    assert state._ignored_params == {parameter}


def test_ignored_modules_and_states_cannot_be_mixed():
    with pytest.raises(ValueError, match="cannot both be supplied"):
        init_utils._init_ignored_module_states(
            SimpleNamespace(), object(), [HashableModule()], [HashableParam()]
        )


def test_mixed_ignored_states_are_rejected():
    with pytest.raises(TypeError, match="only parameters or modules"):
        init_utils._init_ignored_module_states(
            SimpleNamespace(), object(), None, [HashableParam(), object()]
        )


def test_ignoring_the_root_module_warns():
    root = HashableModule()

    with pytest.warns(UserWarning, match="all parameters of the root module"):
        init_utils._init_ignored_module_states(
            SimpleNamespace(), root, [root], None
        )


def test_ignored_state_collections_must_agree():
    init_utils._check_ignored_states(None, [1])
    init_utils._check_ignored_states([1], [1])

    with pytest.raises(ValueError, match="disagree"):
        init_utils._check_ignored_states([1], [2])


def test_ignored_modules_are_gathered_with_their_children():
    root = tp.nn.Module()
    child = tp.nn.Module()
    root.add_module("child", child)

    assert init_utils._get_ignored_modules(root, {child}) == {child}


def test_a_sharded_module_cannot_be_ignored():
    root = tp.nn.Module()
    child = tp.nn.Module()
    child._fsdp_state = child
    root.add_module("child", child)

    with pytest.raises(ValueError, match="cannot contain a sharded module"):
        init_utils._get_ignored_modules(root, {child})


def test_ignored_module_values_must_be_modules():
    root = tp.nn.Module()

    with pytest.raises(TypeError, match="iterable of modules"):
        init_utils._get_ignored_modules(root, 5)
    with pytest.raises(TypeError, match="contain modules"):
        init_utils._get_ignored_modules(root, {object()})


def test_nested_ignored_modules_are_inherited():
    root = tp.nn.Module()
    nested = tp.nn.Module()
    nested._fsdp_state = SimpleNamespace(_ignored_modules={"nested-ignored"})
    root.add_module("nested", nested)

    assert "nested-ignored" in init_utils._get_ignored_modules(root, set())


def test_ignored_parameters_lose_flattened_entries():
    root = tp.nn.Module()
    kept = tp.zeros(2)
    flattened = tp.zeros(2)
    init_utils._set_fsdp_flattened(flattened, True)

    ignored = init_utils._get_ignored_params(root, set(), {kept, flattened})

    assert ignored == {kept}


def test_nested_ignored_parameters_are_inherited():
    root = tp.nn.Module()
    nested = tp.nn.Module()
    parameter = tp.zeros(2)
    nested._fsdp_state = SimpleNamespace(_ignored_params={parameter})
    root.add_module("nested", nested)

    assert init_utils._get_ignored_params(root, set(), set()) == {parameter}


def test_ignored_buffer_names_are_cleaned_and_matched():
    root = tp.nn.Module()
    root.register_buffer("root-buffer", tp.zeros(2))
    child = tp.nn.Module()
    child.register_buffer("inner", tp.ones(2))
    root.add_module("child", child)

    assert init_utils._get_buffer_names(root) == {"root-buffer", "child.inner"}
    assert init_utils._get_ignored_buffer_names(root, {child}) == {"child.inner"}


# --- device selection ------------------------------------------------------

def test_a_device_handle_defaults_to_cpu():
    state = SimpleNamespace()

    init_utils._init_device_handle(state, ParamModule(["cpu", "meta"]), set(), None)

    assert isinstance(state._device_handle, _FSDPDeviceHandle)
    assert state._device_handle.device_type == "cpu"


def test_a_requested_device_overrides_cpu_parameters():
    state = SimpleNamespace()

    init_utils._init_device_handle(state, ParamModule(["cpu"]), set(), "cuda")

    assert state._device_handle.device_type == "cuda"


def test_a_device_handle_skips_ignored_parameters():
    module = ParamModule(["cuda"])
    state = SimpleNamespace()

    init_utils._init_device_handle(state, module, set(module.params), None)

    assert state._device_handle.device_type == "cpu"


def test_parameters_must_share_one_device():
    with pytest.raises(ValueError, match="one device type"):
        init_utils._init_device_handle(
            SimpleNamespace(), ParamModule(["cuda", "xpu"]), set(), None
        )


def test_the_requested_device_must_match_the_parameters():
    with pytest.raises(ValueError, match="does not match"):
        init_utils._init_device_handle(
            SimpleNamespace(), ParamModule(["cuda"]), set(), "cpu"
        )


def test_a_single_device_module_reports_its_device():
    assert init_utils._check_single_device_module(
        ParamModule(["cpu", "meta"]), set(), None
    ) == "cpu"
    assert init_utils._check_single_device_module(
        ParamModule(["cuda"]), set(), None
    ) == "cuda"
    assert init_utils._check_single_device_module(
        ParamModule(["cuda"]), set(), "cuda"
    ) == "cuda"


def test_a_single_device_module_rejects_mixed_devices():
    with pytest.raises(RuntimeError, match="different device types"):
        init_utils._check_single_device_module(
            ParamModule(["cuda", "xpu"]), set(), None
        )

    with pytest.raises(RuntimeError, match="does not match"):
        init_utils._check_single_device_module(ParamModule(["cuda"]), set(), "cpu")


def test_a_device_id_resolves_to_a_concrete_device():
    assert init_utils._get_device_from_device_id(None, 0, None) is None
    assert init_utils._get_device_from_device_id("cpu:1", 0, None) == "cpu:1"

    resolved = init_utils._get_device_from_device_id(
        1, 0, SimpleNamespace(device_type="cpu")
    )
    assert str(resolved) == "cpu:1"


def test_the_compute_device_prefers_the_parameter_device():
    module = ParamModule(["cpu"])

    result = init_utils._get_compute_device(
        module, set(), None, 0, SimpleNamespace(device_type="cuda")
    )

    assert result is module.params[0].device


def test_the_compute_device_falls_back_to_the_requested_device():
    assert init_utils._get_compute_device(
        ParamModule([]), set(), "cpu", 0, SimpleNamespace(device_type="cuda")
    ) == "cpu"


def test_the_compute_device_can_come_from_the_handle():
    handle = SimpleNamespace(current_device=lambda: 7)

    assert init_utils._get_compute_device(ParamModule([]), set(), None, 0, handle) == 7


def test_an_inconsistent_compute_device_is_rejected():
    with pytest.raises(ValueError, match="inconsistent compute device"):
        init_utils._get_compute_device(
            ParamModule(["cpu"]), set(), "cuda", 3, SimpleNamespace(device_type="cuda")
        )


# --- buffers and core state ------------------------------------------------

def test_buffer_state_records_names_and_dtypes():
    module = tp.nn.Module()
    module.register_buffer("first", tp.zeros(2))
    child = tp.nn.Module()
    child.register_buffer("second", tp.zeros(2, dtype=tp.int64))
    module.add_module("child", child)
    state = SimpleNamespace()

    init_utils._init_buffer_state(state, module)

    assert state._buffer_names == {"first", "child.second"}
    assert state._buffer_name_to_orig_dtype == {
        "first": tp.float32,
        "child.second": tp.int64,
    }
    assert state._ignored_buffer_names == set()


def test_core_state_records_the_configuration():
    state = SimpleNamespace(_ignored_buffer_names={"keep"})

    init_utils._init_core_state(
        state, "strategy", "precision", "offload", True, False, 2, 3
    )

    assert state.sharding_strategy == "strategy"
    assert state.mixed_precision == "precision"
    assert state.cpu_offload == "offload"
    assert state.limit_all_gathers is True
    assert state.use_orig_params is False
    assert state.backward_prefetch_limit == 2
    assert state.forward_prefetch_limit == 3
    assert state._use_orig_params is False
    assert state._use_full_prec_in_eval is False
    assert state._reshard_after_forward is True
    assert state._reshard_after_backward is True
    assert state._sync_gradients is True
    assert state._ignored_buffer_names == {"keep"}


def test_runtime_state_starts_idle():
    state = SimpleNamespace()

    init_utils._init_runtime_state(state)

    assert state._training_state is init_utils.TrainingState.IDLE
    assert state._is_root is None
    assert state._handle is None
    assert state._fully_sharded_module_to_handle == {}
    assert state.compute_device is None
    assert state._comm_hook is None
    assert state._comm_hook_state is None
    assert state._streams_initialized is False
    assert state._all_fsdp_states == []
    assert state._all_handles == []
    assert state._sync_gradients is True
    assert state._post_backward_callback_queued is False


def test_prefetching_state_builds_execution_order_data():
    state = SimpleNamespace()

    init_utils._init_prefetching_state(state, "backward", True)

    assert state.backward_prefetch == "backward"
    assert state.forward_prefetch is True
    assert state._states_to_backward_prefetch == []
    assert state._states_to_forward_prefetch == []
    assert state._modules_to_forward_prefetch == []
    assert state._modules_to_backward_prefetch == []
    assert type(state._exec_order_data).__name__ == "_ExecOrderData"
    assert state._exec_order_data._backward_prefetch_limit == 1
    assert state._exec_order_data._forward_prefetch_limit == 1


def test_extension_state_can_be_empty(monkeypatch):
    installed = []
    monkeypatch.setattr(init_utils, "_set_fsdp_extensions", installed.append)
    state = SimpleNamespace(_device_mesh=None)

    assert init_utils._init_extension(state) is state
    assert state._fsdp_extension is None
    assert installed == [None]


def test_a_different_root_mesh_installs_the_tensor_extension(monkeypatch):
    installed = []
    monkeypatch.setattr(init_utils, "_set_fsdp_extensions", installed.append)

    class Mesh:
        def _get_root_mesh(self):
            return "root"

    state = SimpleNamespace(_device_mesh="other", _device_handle="handle")

    init_utils._init_extension(state, Mesh())

    assert type(state._fsdp_extension).__name__ == "DTensorExtensions"
    assert installed == [state._fsdp_extension]


def test_a_matching_root_mesh_keeps_the_extension_empty(monkeypatch):
    monkeypatch.setattr(init_utils, "_set_fsdp_extensions", lambda extension: None)

    class Mesh:
        def _get_root_mesh(self):
            return "root"

    state = SimpleNamespace(_device_mesh="root")

    init_utils._init_extension(state, Mesh())

    assert state._fsdp_extension is None


def test_state_dict_state_uses_full_configurations():
    state = SimpleNamespace()

    init_utils._init_state_dict_state(state)

    assert state._state_dict_type.name == "FULL_STATE_DICT"
    assert type(state._state_dict_config).__name__ == "FullStateDictConfig"
    assert type(state._optim_state_dict_config).__name__ == "FullOptimStateDictConfig"


# --- managed parameters ----------------------------------------------------

def test_managed_parameters_must_belong_to_the_module():
    module = SimpleNamespace(parameters=lambda: [1, 2])

    init_utils._verify_managed_params(module, [1])

    with pytest.raises(ValueError, match="must belong"):
        init_utils._verify_managed_params(module, [3])


def test_flattened_parameters_are_skipped():
    first = HashableParam("first")
    second = HashableParam("second")
    module = SimpleNamespace(parameters=lambda: [first, second])

    assert list(init_utils._get_orig_params(module, set())) == [first, second]
    assert list(init_utils._get_orig_params(module, {first})) == [second]

    init_utils._set_fsdp_flattened(second, True)
    assert list(init_utils._get_orig_params(module, set())) == [first]


def test_flattening_is_verified_for_every_original_parameter():
    name = HashableParam("name")
    flattened = HashableParam("flattened")
    init_utils._set_fsdp_flattened(flattened, True)
    module = SimpleNamespace(
        named_parameters=lambda: [("name", name), ("flat", flattened)]
    )

    with pytest.raises(ValueError, match=r"not flattened: \['name'\]"):
        init_utils._check_orig_params_flattened(module, set())

    init_utils._check_orig_params_flattened(module, {name})


# --- materialisation -------------------------------------------------------

def test_a_module_with_meta_parameters_needs_materialisation():
    class Module:
        def __init__(self, parameter_kinds, buffer_kinds=()):
            self.params = [FakeParam(kind) for kind in parameter_kinds]
            self.buffers_ = [FakeParam(kind) for kind in buffer_kinds]

        def modules(self):
            return [self]

        def parameters(self, recurse=True):
            return list(self.params)

        def buffers(self, recurse=True):
            return list(self.buffers_)

    assert init_utils._need_to_materialize_module(Module(["cpu"]), set(), set()) is False
    assert init_utils._need_to_materialize_module(Module(["meta"]), set(), set()) is True
    assert init_utils._need_to_materialize_module(Module([], ["meta"]), set(), set()) is True

    module = Module(["meta"])
    assert init_utils._need_to_materialize_module(module, set(), {module}) is False


def test_initialization_callbacks_run_for_every_materialised_module():
    calls = []

    class Module:
        def __init__(self, name):
            self.name = name

        def modules(self):
            return [self]

        def parameters(self, recurse=True):
            return []

        def buffers(self, recurse=True):
            return []

        def children(self):
            return []

    root = Module("root")

    init_utils._materialize_with_param_init_fn(root, lambda module: calls.append(module.name), set())

    assert calls == ["root"]


def test_a_parameter_initializer_must_be_callable():
    with pytest.raises(ValueError, match="not callable"):
        init_utils._materialize_with_param_init_fn(object(), 5, set())

    assert init_utils._materialize_with_param_init_fn(object(), None, set()) is None


def test_meta_modules_are_emptied_then_reset():
    calls = []

    class Module:
        def __init__(self):
            self.meta = True

        def parameters(self, recurse=True):
            return [SimpleNamespace(device=SimpleNamespace(type="meta"))] if not recurse else []

        def buffers(self, recurse=True):
            return []

        def children(self):
            return []

        def modules(self):
            return [self]

        def to_empty(self, device, recurse):
            calls.append(("empty", device, recurse))
            self.meta = False

        def reset_parameters(self):
            calls.append(("reset",))

    init_utils._materialize_meta_module(
        Module(), "cpu", set(), SimpleNamespace(device_type="cpu")
    )

    assert calls == [("empty", "cpu", False), ("reset",)]


def test_meta_modules_without_helpers_are_rejected():
    class Module:
        def parameters(self, recurse=True):
            return [SimpleNamespace(device=SimpleNamespace(type="meta"))] if not recurse else []

        def buffers(self, recurse=True):
            return []

        def children(self):
            return []

        def modules(self):
            return [self]

    with pytest.raises(RuntimeError, match="to_empty"):
        init_utils._materialize_meta_module(
            Module(), "cpu", set(), SimpleNamespace(device_type="cpu")
        )

    class NoReset(Module):
        def to_empty(self, device, recurse):
            pass

    with pytest.raises(RuntimeError, match="reset_parameters"):
        init_utils._materialize_meta_module(
            NoReset(), "cpu", set(), SimpleNamespace(device_type="cpu")
        )


def test_modules_to_materialise_skip_ignored_and_sharded_children():
    root = tp.nn.Module()
    regular = tp.nn.Module()
    sharded = tp.nn.Module()
    sharded._fsdp_state = sharded
    root.add_module("regular", regular)
    root.add_module("sharded", sharded)

    modules = init_utils._get_modules_to_materialize(root, set())
    assert modules == [root, regular]

    ignored = init_utils._get_modules_to_materialize(root, {regular})
    assert ignored == [root]


# --- moving state ----------------------------------------------------------

class Movable:
    def __init__(self, with_grad=False):
        self.data = "old"
        self.moved = []
        self.grad = Movable() if with_grad else None

    def to(self, device):
        self.moved.append(device)
        return f"data-on-{device}"


def test_states_are_moved_with_their_gradients():
    value = Movable(with_grad=True)

    init_utils._move_states_to_device([value], [None], "cpu")

    assert value.data == "data-on-cpu"
    assert value.moved == ["cpu"]
    assert value.grad.data == "data-on-cpu"
    assert value.grad.moved == ["cpu"]


def test_a_missing_device_warns_for_cpu_parameters():
    module = ParamModule(["cpu"])

    with pytest.warns(UserWarning, match="running on CPU"):
        init_utils._move_module_to_device(module, set(), set(), None)


def test_a_requested_device_moves_cpu_parameters():
    class Module:
        def __init__(self):
            self.param = Movable()
            self.param.device = Device("cpu")

        def parameters(self, recurse=True):
            return [] if recurse else [self.param]

        def buffers(self, recurse=True):
            return []

        def children(self):
            return []

    module = Module()

    init_utils._move_module_to_device(module, set(), set(), "cpu")

    assert module.param.data == "data-on-cpu"


def test_module_synchronisation_broadcasts_unique_values(monkeypatch):
    broadcasts = []
    patch_dist(
        monkeypatch,
        is_initialized=lambda: True,
        broadcast=lambda value, src, group: broadcasts.append((value, src, group)),
    )
    first = HashableParam("first")
    second = HashableParam("second")

    module = SimpleNamespace(buffers=lambda: [first, first])
    init_utils._sync_module_params_and_buffers(module, [first, second], "group")

    assert [id(value) for value, _, _ in broadcasts] == [id(first), id(second)]
    assert all(source == 0 and group == "group" for _, source, group in broadcasts)
    assert getattr(first, "_fsdp_synced", False) is True


def test_synchronisation_is_skipped_before_initialization(monkeypatch):
    patch_dist(monkeypatch, is_initialized=lambda: False)

    assert init_utils._sync_module_params_and_buffers(object(), [], None) is None


def test_module_states_must_be_a_sequence():
    init_utils._check_module_states_for_sync_module_states([])
    init_utils._check_module_states_for_sync_module_states(())

    with pytest.raises(TypeError, match="must be a sequence"):
        init_utils._check_module_states_for_sync_module_states({})


def test_default_communication_hooks_follow_the_strategy():
    assert init_utils._get_default_comm_hook(SimpleNamespace(name="NO_SHARD")).__name__ == "all_reduce"
    assert init_utils._get_default_comm_hook("FULL_SHARD").__name__ == "reduce_scatter"
    assert init_utils._get_default_comm_hook_state("group") == {"process_group": "group"}


# --- parameter handles -----------------------------------------------------

def test_empty_params_clear_the_handle_state():
    state = SimpleNamespace()

    init_utils._init_param_handle_from_params(state, [object()], object())

    assert state._handles == []
    assert state._flat_param is None


def test_a_parameter_handle_is_built_and_sharded(monkeypatch):
    recorded = {}

    class FakeHandle:
        def __init__(self, params, module, **kwargs):
            recorded["params"] = params
            recorded["module"] = module
            recorded["kwargs"] = kwargs
            recorded["handle"] = self
            self.flat_param = tp.zeros(2)

        def shard(self):
            recorded["sharded"] = True

    monkeypatch.setattr(init_utils, "FlatParamHandle", FakeHandle)
    strategy = SimpleNamespace(name="HYBRID_SHARD")
    parameter = tp.zeros(2)
    module = tp.nn.Module()
    state = SimpleNamespace(
        sharding_strategy=strategy,
        compute_device="cpu",
        cpu_offload=SimpleNamespace(offload_params=True),
        process_group="group",
        use_orig_params=True,
    )

    init_utils._init_param_handle_from_params(state, [parameter], module)

    assert recorded["params"] == [parameter]
    assert recorded["sharded"] is True
    assert recorded["kwargs"]["offload_params"] is True
    assert recorded["kwargs"]["process_group"] == "group"
    assert recorded["kwargs"]["use_orig_params"] is True
    assert state._handles == [recorded["handle"]]
    assert state._handle is recorded["handle"]
    assert state._flat_param is recorded["handle"].flat_param
    assert state._fully_sharded_module_to_handle == {module: recorded["handle"]}
    assert init_utils._is_fsdp_flattened(state._flat_param) is True


def test_the_handle_strategy_defaults_when_unknown(monkeypatch):
    recorded = {}

    class FakeHandle:
        def __init__(self, params, module, **kwargs):
            recorded["strategy"] = kwargs["sharding_strategy"]
            self.flat_param = tp.zeros(2)

        def shard(self):
            pass

    monkeypatch.setattr(init_utils, "FlatParamHandle", FakeHandle)
    state = SimpleNamespace(
        sharding_strategy=SimpleNamespace(name="NOT_A_STRATEGY"),
        compute_device="cpu",
        cpu_offload=None,
        process_group=None,
        use_orig_params=False,
    )

    init_utils._init_param_handle_from_params(state, [tp.zeros(2)], tp.nn.Module())

    assert recorded["strategy"].name == "FULL_SHARD"
