"""Grouped parameter state transitions and communication settings.

The checks drive the configuration-independent helpers and state predicates of
the parameter group with lightweight stand-in parameters, so no sharded run is
started.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp._fully_shard._fsdp_param_group import (
    AllGatherState,
    AllReduceState,
    FSDPCommContext,
    FSDPParamGroup,
    ReduceScatterState,
    RegisterPostBackwardFunction,
    _cast_tree,
    _get_param_module_infos,
)
from tensorplay.distributed.fsdp._fully_shard._fsdp_param import ShardedState
from tensorplay.distributed.fsdp._fully_shard._fsdp_common import TrainingState


class FakeParam:
    def __init__(self, fqn="weight"):
        self.module_info = SimpleNamespace(fqn=fqn)
        self.owner = None

    def set_gradient_sync_owner(self, owner):
        self.owner = owner


def make_group(mesh_info=None, post_forward_mesh_info=None, params=None):
    return FSDPParamGroup(
        params if params is not None else [FakeParam()],
        [object()],
        mesh_info if mesh_info is not None else SimpleNamespace(),
        post_forward_mesh_info,
        SimpleNamespace(type="cpu"),
        None,
        None,
        None,
    )


# --- communication context -------------------------------------------------

def test_the_communication_context_starts_empty():
    context = FSDPCommContext()

    assert context.device is None
    assert context.initialized is False
    assert context.device_handle is None
    assert context.all_gather_state is None
    assert context.reduce_scatter_states == []
    assert context.post_forward_order == []


def test_a_cpu_context_is_initialised_without_a_device_handle():
    context = FSDPCommContext()

    context.lazy_init(SimpleNamespace(type="cpu"))

    assert context.initialized is True
    assert context.device_handle is None


def test_a_cpu_context_exposes_no_streams():
    context = FSDPCommContext()
    context.lazy_init(SimpleNamespace(type="cpu"))

    assert context.get_all_gather_streams(False, TrainingState.FORWARD) == (None, None)


def test_the_communication_states_default_to_empty():
    assert AllGatherState().results == []
    assert AllGatherState().event is None
    assert ReduceScatterState().reduce_scatter_input is None
    assert AllReduceState().all_reduce_input is None


# --- construction ----------------------------------------------------------

def test_the_group_stores_its_parameters_and_modules():
    param = FakeParam()
    module = object()
    group = FSDPParamGroup(
        [param], [module], SimpleNamespace(), None,
        SimpleNamespace(type="cpu"), None, None, None,
    )

    assert group.params == [param]
    assert group.fsdp_params == group.params
    assert group.modules == [module]
    assert param.owner is group


def test_the_group_defaults_to_sharded():
    group = make_group()

    assert group.is_sharded() is True
    assert group.is_sharded_post_forward() is False
    assert group.is_unsharded() is False
    assert group._is_unsharded is False
    assert group._reshard_after_forward_enabled is True


def test_the_group_state_predicates_follow_the_sharded_state():
    group = make_group()

    group._sharded_state = ShardedState.UNSHARDED
    assert group.is_unsharded() is True
    assert group.is_sharded() is False

    group._sharded_state = ShardedState.SHARDED_POST_FORWARD
    assert group.is_sharded_post_forward() is True


# --- active mesh -----------------------------------------------------------

def test_the_active_mesh_falls_back_to_the_regular_mesh():
    mesh_info = SimpleNamespace(name="mesh")

    group = make_group(mesh_info=mesh_info)

    assert group._active_mesh_info() is mesh_info


def test_the_post_forward_mesh_is_used_when_sharded_post_forward():
    mesh_info = SimpleNamespace(name="mesh")
    post_forward = SimpleNamespace(name="post")
    group = make_group(mesh_info=mesh_info, post_forward_mesh_info=post_forward)
    group._sharded_state = ShardedState.SHARDED_POST_FORWARD

    assert group._active_mesh_info() is post_forward


# --- process groups --------------------------------------------------------

def test_the_all_gather_group_is_taken_from_the_mesh():
    group = make_group(
        SimpleNamespace(shard_process_group="explicit")
    )

    assert group._all_gather_process_group() == "explicit"


def test_the_all_gather_group_is_none_without_a_mesh_dimension():
    group = make_group(
        SimpleNamespace(
            shard_process_group=None,
            shard_mesh_dim=None,
            shard_world_size=4,
        )
    )

    assert group._all_gather_process_group() is None


def test_the_all_gather_group_is_looked_up_from_the_mesh():
    mesh_info = SimpleNamespace(
        shard_process_group=None,
        shard_mesh_dim=0,
        shard_world_size=4,
        mesh=SimpleNamespace(get_group=lambda dim: ("group", dim)),
    )

    assert make_group(mesh_info)._all_gather_process_group() == ("group", 0)


def test_the_all_gather_world_size_is_read_from_the_mesh():
    mesh_info = SimpleNamespace(
        shard_mesh_dim=0, mesh=SimpleNamespace(size=lambda dim: 4)
    )
    assert make_group(mesh_info)._all_gather_world_size() == 4

    assert make_group(SimpleNamespace(shard_mesh_dim=None))._all_gather_world_size() == 1


def test_the_reduce_scatter_group_falls_back_to_the_all_gather_group():
    group = make_group(
        SimpleNamespace(reduce_scatter_process_group=None, shard_process_group="pg")
    )

    assert group._reduce_scatter_process_group() == "pg"


def test_the_reduce_scatter_group_prefers_the_explicit_group():
    group = make_group(
        SimpleNamespace(reduce_scatter_process_group="explicit", shard_process_group="pg")
    )

    assert group._reduce_scatter_process_group() == "explicit"


def test_the_all_reduce_group_resolves_from_the_replicate_mesh():
    explicit = make_group(SimpleNamespace(replicate_process_group="rpg"))
    assert explicit._all_reduce_process_group() == "rpg"

    none_dim = make_group(
        SimpleNamespace(replicate_process_group=None, replicate_mesh_dim=None)
    )
    assert none_dim._all_reduce_process_group() is None

    single = make_group(
        SimpleNamespace(
            replicate_process_group=None,
            replicate_mesh_dim=0,
            replicate_world_size=1,
        )
    )
    assert single._all_reduce_process_group() is None

    sharded = make_group(
        SimpleNamespace(
            replicate_process_group=None,
            replicate_mesh_dim=0,
            replicate_world_size=4,
            mesh=SimpleNamespace(get_group=lambda dim: ("replicate", dim)),
        )
    )
    assert sharded._all_reduce_process_group() == ("replicate", 0)


def test_separate_reduce_scatter_groups_require_a_fsdp_mesh_info():
    group = make_group(SimpleNamespace())

    with pytest.raises(AssertionError, match="Expected FSDPMeshInfo"):
        group._set_separate_reduce_scatter_group(enable=True)


# --- post-forward mesh -----------------------------------------------------

def test_the_post_forward_mesh_is_used_only_when_distinct():
    mesh_info = SimpleNamespace()

    assert make_group(mesh_info, None)._use_post_forward_mesh() is False
    assert make_group(mesh_info, mesh_info)._use_post_forward_mesh() is False
    assert (
        make_group(mesh_info, SimpleNamespace())._use_post_forward_mesh() is True
    )


def test_hybrid_sharding_is_detected_from_the_replicate_dim():
    assert make_group(SimpleNamespace(replicate_mesh_dim=0))._is_hsdp() is True
    assert make_group(SimpleNamespace(replicate_mesh_dim=None))._is_hsdp() is False


# --- training-state guard --------------------------------------------------

def test_the_training_state_guard_restores_the_previous_state():
    group = make_group()
    group._training_state = TrainingState.IDLE

    with group.use_training_state(TrainingState.FORWARD):
        assert group._training_state == TrainingState.FORWARD

    assert group._training_state == TrainingState.IDLE


def test_the_training_state_guard_returns_itself():
    group = make_group()

    with group.use_training_state(TrainingState.FORWARD) as guard:
        assert guard is not None


# --- validation ------------------------------------------------------------

def test_meta_parameters_are_rejected():
    param = SimpleNamespace(
        param=SimpleNamespace(device=SimpleNamespace(type="meta")),
        set_gradient_sync_owner=lambda owner: None,
    )
    group = make_group(params=[param])

    with pytest.raises(RuntimeError, match="meta parameters"):
        group._validate_no_meta_params()


def test_non_meta_parameters_pass_validation():
    param = SimpleNamespace(
        param=SimpleNamespace(device=SimpleNamespace(type="cpu")),
        set_gradient_sync_owner=lambda owner: None,
    )
    group = make_group(params=[param])

    group._validate_no_meta_params()


def test_the_reduce_scatter_buffer_limit_must_be_positive():
    group = make_group()
    group.reduce_scatter_max_input_buffers = 0

    with pytest.raises(ValueError, match="must be positive"):
        group._validate_reduce_scatter_max_input_buffers()


def test_an_empty_reduce_scatter_buffer_limit_passes():
    group = make_group()
    group.reduce_scatter_max_input_buffers = 1

    group._validate_reduce_scatter_max_input_buffers()


# --- state-dict hook registration -----------------------------------------

def test_state_dict_hooks_with_mismatched_counts_are_rejected():
    group = make_group()
    group._module_to_pre_save_state_dict_hook_handle = {object(): object()}

    with pytest.raises(AssertionError, match="pre-save hooks"):
        group._register_state_dict_hooks()


def test_registering_without_modules_marks_the_hooks_registered():
    group = make_group(params=[])

    group._register_state_dict_hooks()

    assert group._state_dict_hooks_registered is True


# --- module info -----------------------------------------------------------

def test_parameter_module_infos_record_flat_names():
    module = tp.nn.Linear(2, 2)
    params = list(module.parameters())

    infos = _get_param_module_infos(params, [module])

    assert [info.name for info in infos] == ["weight", "bias"]


def test_missing_parameters_are_rejected():
    module = tp.nn.Linear(2, 2)
    extra = tp.nn.Linear(2, 2).weight

    with pytest.raises(AssertionError, match="not in the module tree"):
        _get_param_module_infos([extra], [module])


# --- formatting helpers ----------------------------------------------------

def test_casting_a_tree_converts_every_tensor():
    casted = _cast_tree([SimpleNamespace(), tp.ones(2)], tp.float64)

    assert casted[1].dtype == tp.float64


def test_the_group_represents_itself_by_length_and_sharding():
    group = make_group()

    assert repr(group) == "FSDPParamGroup(num_params=1, sharded=True)"


# --- post-backward function ------------------------------------------------

def test_the_post_backward_function_passes_its_inputs_through():
    assert RegisterPostBackwardFunction.forward(None, 1, 2) == (1, 2)


def test_the_post_backward_function_jvp_returns_the_grad_inputs():
    assert RegisterPostBackwardFunction.jvp(None, None, 3, 4) == (3, 4)