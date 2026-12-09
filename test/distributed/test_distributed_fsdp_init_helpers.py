"""Mesh and module preparation for composable fully sharded modules."""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import DeviceMesh
from tensorplay.distributed.fsdp._fully_shard import _fsdp_init as init
from tensorplay.distributed.fsdp._fully_shard._fsdp_common import (
    DDPMeshInfo,
    FSDPMeshInfo,
    HSDPMeshInfo,
)
from tensorplay.nn.modules.container import ModuleList


class _Mesh:
    def __init__(self, shape, names=None):
        self.shape = shape
        self.mesh_dim_names = names

    def ndim(self):
        return len(self.shape)

    def size(self, dim):
        return self.shape[dim]


class _SizedModule(tp.nn.Module):
    def __init__(self, size=2):
        super().__init__()
        self.weight = tp.nn.Parameter(tp.arange(float(size)))

    def forward(self, value):
        return value


class _EmptyModule(tp.nn.Module):
    def forward(self, value):
        return value


class _BufferedModule(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("state", tp.zeros(2))

    def forward(self, value):
        return value


# --- module validation ----------------------------------------------------


def test_real_modules_pass_validation():
    init._validate_module(_SizedModule())


def test_objects_without_parameters_or_forward_are_rejected():
    with pytest.raises(TypeError, match="expects a module with parameters and forward"):
        init._validate_module(object())


def test_bare_containers_are_rejected():
    with pytest.raises(ValueError, match="does not support containers"):
        init._validate_module(ModuleList([_SizedModule()]))


def test_the_function_name_is_reported():
    with pytest.raises(TypeError, match="custom_name expects"):
        init._validate_module(object(), "custom_name")


# --- mesh validation ------------------------------------------------------


@pytest.mark.parametrize("mesh", [None, object()])
def test_meshes_must_expose_geometry(mesh):
    with pytest.raises(TypeError, match="ndim\\(\\) and size\\(\\)"):
        init._validate_mesh(mesh)


def test_one_dimensional_meshes_are_accepted():
    init._validate_mesh(_Mesh((2,)))


def test_two_dimensional_meshes_need_names():
    with pytest.raises(ValueError, match="requires dimension names"):
        init._validate_mesh(_Mesh((2, 3)))


def test_named_two_dimensional_meshes_are_accepted():
    init._validate_mesh(_Mesh((2, 3), names=("replicate", "shard")))


def test_three_dimensional_meshes_are_rejected():
    with pytest.raises(ValueError, match="one- or two-dimensional"):
        init._validate_mesh(_Mesh((2, 3, 4)))


def test_data_parallel_dimensions_need_a_name():
    dims = SimpleNamespace(shard_names=(), replicate_names=())

    with pytest.raises(ValueError, match="at least one data-parallel"):
        init._validate_mesh(_Mesh((2, 3), names=("a", "b")), dims)


def test_data_parallel_dimensions_need_mesh_names():
    dims = SimpleNamespace(shard_names=("shard",), replicate_names=())

    with pytest.raises(ValueError, match="dimension names are required"):
        init._validate_mesh(_Mesh((2, 3)), dims)


def test_unknown_data_parallel_dimensions_are_rejected():
    dims = SimpleNamespace(shard_names=("missing",), replicate_names=())

    with pytest.raises(ValueError, match="is not present in mesh_dim_names"):
        init._validate_mesh(_Mesh((2, 3), names=("a", "b")), dims)


def test_shard_and_replicate_dimensions_must_differ():
    dims = SimpleNamespace(shard_names=("a",), replicate_names=("a",))

    with pytest.raises(ValueError, match="must be different"):
        init._validate_mesh(_Mesh((2, 3), names=("a", "b")), dims)


def test_valid_data_parallel_dimensions_pass():
    dims = SimpleNamespace(shard_names=("b",), replicate_names=("a",))

    init._validate_mesh(_Mesh((2, 3), names=("a", "b")), dims)


# --- mesh information -----------------------------------------------------


def test_one_dimensional_meshes_describe_plain_sharding():
    info = init._get_mesh_info(_Mesh((2,)))

    assert isinstance(info, FSDPMeshInfo)
    assert info.shard_mesh_dim == 0


def test_two_dimensional_meshes_describe_hybrid_sharding():
    info = init._get_mesh_info(_Mesh((2, 3), names=("replicate", "shard")))

    assert isinstance(info, HSDPMeshInfo)
    assert info.shard_mesh_dim == 1
    assert info.replicate_mesh_dim == 0


def test_named_dimension_mappings_are_used():
    mesh = DeviceMesh(
        "cpu", [[0, 1], [2, 3]], mesh_dim_names=("replicate", "shard")
    )
    dims = SimpleNamespace(shard_names=("shard",), replicate_names=())

    info = init._get_mesh_info(mesh, dims)

    assert isinstance(info, FSDPMeshInfo)


def test_duplicate_dimensions_are_rejected():
    mesh = _Mesh((2, 3), names=("replicate", "shard"))
    dims = SimpleNamespace(shard_names=("shard", "shard"), replicate_names=())

    with pytest.raises(ValueError, match="must be unique"):
        init._normalize_dp_dims(mesh, dims)


def test_duplicate_resolved_dimensions_are_rejected():
    mesh = _Mesh((2, 3), names=("replicate", "shard"))
    dims = SimpleNamespace(shard_names=("shard", -1), replicate_names=())

    with pytest.raises(ValueError, match="must be unique"):
        init._normalize_dp_dims(mesh, dims)


# --- named dimension submeshes -------------------------------------------


@pytest.fixture
def hybrid_mesh():
    return DeviceMesh(
        "cpu", [[0, 1], [2, 3]], mesh_dim_names=("replicate", "shard")
    )


def test_a_single_shard_name_builds_a_shard_mesh(hybrid_mesh):
    info = init._get_mesh_info_from_named_dims(hybrid_mesh, "shard")

    assert isinstance(info, FSDPMeshInfo)
    assert info.shard_mesh_dim == 0


def test_a_single_replicate_name_builds_a_replicate_mesh(hybrid_mesh):
    info = init._get_mesh_info_from_named_dims(
        hybrid_mesh, (), ("replicate",)
    )

    assert isinstance(info, DDPMeshInfo)
    assert info.replicate_mesh_dim == 0


def test_both_names_build_a_hybrid_mesh(hybrid_mesh):
    info = init._get_mesh_info_from_named_dims(
        hybrid_mesh, ("shard",), ("replicate",)
    )

    assert isinstance(info, HSDPMeshInfo)
    assert info.shard_mesh_dim == 1
    assert info.replicate_mesh_dim == 0


def test_the_original_mesh_is_kept_for_later_use(hybrid_mesh):
    info = init._get_mesh_info_from_named_dims(
        hybrid_mesh, ("shard",), ("replicate",)
    )

    assert info.spmd_mesh is hybrid_mesh
    assert info.dp_mesh_dims is not None


# --- post-forward layouts -------------------------------------------------


def test_a_boolean_reshard_keeps_or_drops_the_layout():
    info = init._get_mesh_info(_Mesh((2,)))

    assert init._get_post_forward_mesh_info(True, info) is info
    assert init._get_post_forward_mesh_info(False, info) is None


def test_invalid_reshard_values_are_rejected():
    with pytest.raises(ValueError, match="should be a bool or an int"):
        init._get_post_forward_mesh_info("yes", None)


def test_reshard_factors_must_divide_the_shard_group():
    info = init._get_mesh_info(_Mesh((4,)))

    with pytest.raises(ValueError, match="should be a factor of 4"):
        init._get_post_forward_mesh_info(3, info)


def test_reshard_factors_below_one_are_rejected():
    info = init._get_mesh_info(_Mesh((4,)))

    with pytest.raises(ValueError, match="should be a factor of 4"):
        init._get_post_forward_mesh_info(0, info)


def test_a_factor_of_one_uses_a_world_size_one_layout():
    info = init._get_mesh_info(_Mesh((4,)))

    with pytest.warns(UserWarning, match="world-size-one"):
        assert init._get_post_forward_mesh_info(1, info) is None


def test_the_full_shard_group_keeps_the_layout():
    info = init._get_mesh_info(_Mesh((4,)))

    assert init._get_post_forward_mesh_info(4, info) is info


def test_intermediate_factors_build_a_new_layout():
    mesh = DeviceMesh(
        "cpu", [[0, 1, 2, 3], [4, 5, 6, 7]], mesh_dim_names=("replicate", "shard")
    )
    info = init._get_mesh_info(mesh)

    post = init._get_post_forward_mesh_info(2, info)

    assert isinstance(post, HSDPMeshInfo)
    assert post.shard_mesh_dim == 1
    assert post.replicate_mesh_dim == 0
    assert post.shard_world_size == 2


def test_non_rectangular_layouts_are_rejected():
    info = SimpleNamespace(
        shard_world_size=6,
        mesh=SimpleNamespace(mesh=[0, 1, 2, 3], device_type="cpu"),
    )

    with pytest.raises(ValueError, match="not rectangular"):
        init._get_post_forward_mesh_info(3, info)


def test_mesh_values_flatten_to_integers():
    assert init._flatten_mesh_value([[0, 1], [2, 3]]) == [0, 1, 2, 3]
    assert init._flatten_mesh_value(tp.tensor([[0, 1]])) == [0, 1]
    assert init._flatten_mesh_value(5) == [5]


# --- default meshes -------------------------------------------------------


def test_uninitialized_runs_use_a_single_rank_mesh(monkeypatch):
    monkeypatch.setattr(init.dist, "is_initialized", lambda: False)

    mesh = init._init_default_mesh("cpu")

    assert isinstance(mesh, DeviceMesh)
    assert mesh.size(0) == 1


def test_initialized_runs_use_the_world_size(monkeypatch):
    recorded = {}

    def fake_init(device_type, shape):
        recorded["args"] = (device_type, shape)
        return "mesh"

    monkeypatch.setattr(init.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(init.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(init, "init_device_mesh", fake_init)

    assert init._init_default_mesh("cpu") == "mesh"
    assert recorded["args"] == ("cpu", (4,))


def test_the_default_device_type_comes_from_the_accelerator(monkeypatch):
    monkeypatch.setattr(init, "_current_accelerator_type", lambda: "cpu")
    monkeypatch.setattr(init.dist, "is_initialized", lambda: False)

    mesh = init._init_default_fully_shard_mesh()

    assert mesh.size(0) == 1


def test_accelerator_types_are_detected(monkeypatch):
    accelerator = pytest.importorskip("tensorplay.accelerator")
    monkeypatch.setattr(
        accelerator, "current_accelerator", lambda: SimpleNamespace(type="cuda")
    )

    assert init._current_accelerator_type() == "cuda"


def test_missing_accelerator_types_fall_back_to_cpu(monkeypatch):
    accelerator = pytest.importorskip("tensorplay.accelerator")
    monkeypatch.setattr(
        accelerator, "current_accelerator", lambda: SimpleNamespace(type=None)
    )

    assert init._current_accelerator_type() == "cpu"


def test_cpu_meshes_select_the_cpu_device():
    assert init._get_device_from_mesh(SimpleNamespace(device_type="cpu")) == "cpu"


def test_accelerator_meshes_select_the_current_device(monkeypatch):
    accelerator = pytest.importorskip("tensorplay.accelerator")
    monkeypatch.setattr(accelerator, "current_device_index", lambda: 3)

    assert (
        init._get_device_from_mesh(SimpleNamespace(device_type="cuda")) == "cuda:3"
    )


def test_meshes_without_a_device_type_default_to_cpu():
    assert init._get_device_from_mesh(SimpleNamespace()) == "cpu"


# --- managed modules ------------------------------------------------------


class _Root(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = _SizedModule()
        self.second = _EmptyModule()

    def forward(self, value):
        return value


def test_children_are_managed_before_their_parent():
    root = _Root()

    managed = init._get_managed_modules(root)

    assert [type(module).__name__ for module in managed] == [
        "_SizedModule",
        "_EmptyModule",
        "_Root",
    ]


def test_managed_roots_accept_iterables():
    root = _Root()

    managed = init._get_managed_modules([root.first, root.second])

    assert [type(module).__name__ for module in managed] == [
        "_SizedModule",
        "_EmptyModule",
    ]


def test_non_composable_modules_stop_the_walk():
    root = _Root()

    managed = init._get_managed_modules(root, is_composable_fn=lambda module: False)

    assert managed == []


def test_submodules_with_sharding_state_are_skipped():
    root = _Root()
    root.first._fsdp_state = object()

    managed = init._get_managed_modules(root)

    assert root.first not in managed
    assert managed[-1] is root


def test_roots_with_sharding_state_are_not_composable():
    root = _Root()
    root._fsdp_state = object()

    assert init._get_managed_modules(root) == []


def test_shared_modules_are_visited_once():
    root = _Root()
    root.first.shared = root.first

    managed = init._get_managed_modules(root)

    assert managed.count(root.first) == 1


def test_ignored_params_prune_the_module_tree():
    root = _Root()

    managed = init._adjust_managed_modules([root], {root.first.weight})

    assert root not in managed


def test_modules_without_ignored_parameters_are_kept():
    root = _Root()

    managed = init._adjust_managed_modules([root], set())

    assert root in managed


def test_adjustment_can_be_a_noop():
    root = _Root()

    assert init._adjust_managed_modules([root]) == [root]


def test_empty_modules_are_ignorable():
    assert init._ignore_module(_EmptyModule(), set(), {}) is True


def test_modules_with_a_live_parameter_are_not_ignorable():
    assert init._ignore_module(_SizedModule(), set(), {}) is False


def test_modules_with_ignored_parameters_are_ignorable():
    module = _SizedModule()

    assert init._ignore_module(module, {module.weight}, {}) is True


def test_modules_with_a_child_that_is_not_ignorable_are_kept():
    assert init._ignore_module(_Root(), set(), {}) is False


def test_cached_ignore_decisions_win():
    module = _SizedModule()

    assert init._ignore_module(module, set(), {module: True}) is True


def test_ignore_checks_without_a_decision_map_match_membership():
    module = object()

    assert init._ignore_module(module) is False
    assert init._ignore_module(module, {module}) is True


def test_multi_element_buffers_cannot_be_truth_tested():
    module = _BufferedModule()

    with pytest.raises(RuntimeError, match="Boolean value of Tensor"):
        init._ignore_module(module, set(), {})


# --- managed states -------------------------------------------------------


def test_parameters_and_buffers_are_collected():
    root = _Root()
    module = _SizedModule()
    module.register_buffer("running", tp.zeros(2))

    params, buffers = init._get_managed_states([module])

    assert params == [module.weight]
    assert buffers == [module.running]


def test_shared_parameters_are_collected_once():
    shared = tp.nn.Parameter(tp.arange(2.0))
    first, second = tp.nn.Linear(2, 2), tp.nn.Linear(2, 2)
    first.weight = shared
    second.weight = shared

    params, _ = init._get_managed_states([first, second])

    assert params[0] is shared
    assert sum(param is shared for param in params) == 1


def test_scalar_parameters_are_rejected():
    module = tp.nn.Module()
    module.weight = tp.nn.Parameter(tp.tensor(1.0))

    with pytest.raises(ValueError, match="scalar parameter"):
        init._get_managed_states([module])


def test_ignored_parameters_are_skipped():
    module = _SizedModule()

    params, _ = init._get_managed_states([module], {module.weight})

    assert params == []


def test_ignored_parameters_bypass_the_scalar_check():
    module = tp.nn.Module()
    module.weight = tp.nn.Parameter(tp.tensor(1.0))

    params, _ = init._get_managed_states([module], {module.weight})

    assert params == []


def test_standalone_scalar_parameters_are_reported():
    assert init._verify_managed_param(tp.nn.Parameter(tp.arange(2.0))) is True

    with pytest.raises(ValueError, match="scalar parameters"):
        init._verify_managed_param(tp.nn.Parameter(tp.tensor(2.0)))


def test_ignored_standalone_parameters_are_not_verified():
    param = tp.nn.Parameter(tp.arange(2.0))

    assert init._verify_managed_param(param, {param}) is False


# --- device movement ------------------------------------------------------


def test_matching_devices_are_left_alone():
    tensor = tp.arange(2.0)

    init._move_states_to_device([tensor], [], "cpu")

    assert tensor.device.type == "cpu"


def test_meta_tensors_are_left_alone():
    tensor = tp.empty(2, device="meta")

    init._move_states_to_device([tensor], [], "cpu")

    assert str(tensor.device) == "meta"


def test_moving_modules_moves_their_state():
    module = tp.nn.Linear(2, 2)

    init._move_states_to_device([module], "cpu")

    assert next(module.parameters()).device.type == "cpu"


def test_states_are_applied_to_modules():
    module = _EmptyModule()

    assert init._apply_to_module(module, "state") is module
    assert module._fsdp_state == "state"


# --- module and state discovery -------------------------------------------


def test_single_modules_are_their_own_roots():
    root = _Root()

    arg, roots, managed, params, buffers = init._get_modules_and_states(
        root, "cpu", None
    )

    assert arg is root
    assert roots == (root,)
    assert managed[-1] is root
    assert len(params) == 1


def test_empty_module_lists_are_rejected():
    with pytest.raises(ValueError, match="at least one module"):
        init._get_modules_and_states([], "cpu", None)


def test_shared_ancestors_become_the_roots():
    root = _Root()

    _, roots, _, _, _ = init._get_modules_and_states(
        [root.first, root.second], "cpu", None
    )

    assert roots == (root.first, root.second)


def test_custom_composability_and_state_hooks_are_used():
    root = _Root()
    seen = []

    def is_composable(module):
        seen.append(module)
        return True

    def get_state(module):
        return None

    init._get_modules_and_states(
        root, "cpu", None, is_composable_fn=is_composable, get_state_fn=get_state
    )

    assert seen


# --- parameter groups -----------------------------------------------------


class _RecordingParamGroup:
    instances = []

    def __init__(self, *args):
        self.args = args
        _RecordingParamGroup.instances.append(self)


@pytest.fixture
def param_group_recorder(monkeypatch):
    _RecordingParamGroup.instances = []
    monkeypatch.setattr(init, "FSDPParamGroup", _RecordingParamGroup)
    return _RecordingParamGroup.instances


def _param(placement=None, mesh_info=None):
    return SimpleNamespace(
        _placement=placement, mesh_info=mesh_info, post_forward_mesh_info="original"
    )


def _state():
    return SimpleNamespace(_fsdp_param_groups=[])


def _fsdp_info():
    info = FSDPMeshInfo(_Mesh((2,)))
    info.shard_process_group = object()
    return info


def _hsdp_info(process_group):
    info = HSDPMeshInfo(_Mesh((2, 2)), shard_mesh_dim=1, replicate_mesh_dim=0)
    info.shard_process_group = process_group
    info.replicate_process_group = object()
    return info


def test_no_parameters_create_no_group(param_group_recorder):
    state = _state()

    init._init_param_group(state, [], [], None, None, "cpu", None, None, None)

    assert state._fsdp_param_groups == []


def test_plain_parameter_groups_copy_all_settings(param_group_recorder):
    state = _state()
    info = _fsdp_info()
    params = [_param()]

    init._init_param_group(
        state, params, ["module"], info, "post", "cpu", None, "mp", "offload"
    )

    assert len(state._fsdp_param_groups) == 1
    args = state._fsdp_param_groups[0].args
    assert args[0] is params
    assert args[1] == ["module"]
    assert args[2] is info
    assert args[3] == "post"


def test_replicated_parameters_are_allowed_without_a_shard_mesh(param_group_recorder):
    state = _state()
    info = DDPMeshInfo(_Mesh((2,)), replicate_mesh_dim=0)
    params = [_param(placement=init.Replicate())]

    init._init_param_group(
        state, params, [], info, None, "cpu", lambda value: value, "mp", "offload"
    )

    assert len(state._fsdp_param_groups) == 1


def test_sharded_parameters_require_a_shard_mesh(param_group_recorder):
    state = _state()
    info = DDPMeshInfo(_Mesh((2,)), replicate_mesh_dim=0)
    params = [_param(placement=init.Replicate()), _param(placement="shard")]

    with pytest.raises(ValueError, match="requires an FSDP mesh"):
        init._init_param_group(
            state, params, [], info, None, "cpu", lambda value: value, "mp", "offload"
        )


def test_per_parameter_meshes_must_be_fsdp_meshes(param_group_recorder):
    state = _state()
    info = _fsdp_info()
    params = [_param(placement="shard", mesh_info=object())]

    with pytest.raises(ValueError, match="must return an FSDP mesh"):
        init._init_param_group(
            state, params, [], info, None, "cpu", lambda value: value, "mp", "offload"
        )


def test_parameters_with_the_same_groups_share_a_group(param_group_recorder):
    state = _state()
    info = _fsdp_info()
    shared = _param(placement="shard", mesh_info=info)
    params = [shared, _param(placement="shard", mesh_info=info)]

    init._init_param_group(
        state, params, [], info, "post", "cpu", lambda value: value, "mp", "offload"
    )

    assert len(state._fsdp_param_groups) == 1
    assert state._fsdp_param_groups[0].args[0] == params
    assert all(param.post_forward_mesh_info == "post" for param in params)


def test_each_process_group_gets_its_own_parameter_group(param_group_recorder):
    state = _state()
    info = _fsdp_info()
    first = _param(placement="shard", mesh_info=_hsdp_info(object()))
    second = _param(placement="shard", mesh_info=_hsdp_info(object()))

    init._init_param_group(
        state, [first, second], [], info, "post", "cpu", lambda value: value, "mp", "offload"
    )

    assert len(state._fsdp_param_groups) == 2


def test_conflicting_mesh_information_is_rejected(param_group_recorder):
    state = _state()
    info = _fsdp_info()
    shared_group = object()
    first_mesh_info = _hsdp_info(shared_group)
    second_mesh_info = _hsdp_info(shared_group)
    second_mesh_info.replicate_process_group = (
        first_mesh_info.replicate_process_group
    )
    first = _param(placement="shard", mesh_info=first_mesh_info)
    second = _param(placement="shard", mesh_info=second_mesh_info)

    with pytest.raises(ValueError, match="must share mesh info"):
        init._init_param_group(
            state,
            [first, second],
            [],
            info,
            "post",
            "cpu",
            lambda value: value,
            "mp",
            "offload",
        )


def test_other_groups_recompute_their_post_forward_layout(param_group_recorder):
    state = _state()
    info = _fsdp_info()
    group_info = _hsdp_info(object())
    params = [_param(placement="shard", mesh_info=group_info)]

    init._init_param_group(
        state, params, [], info, "post", "cpu", lambda value: value, "mp", "offload"
    )

    assert state._fsdp_param_groups[0].args[0] == params
    assert params[0].post_forward_mesh_info is group_info
