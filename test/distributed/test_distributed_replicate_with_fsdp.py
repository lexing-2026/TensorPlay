"""Replicate wrapper layered over the legacy replicated module."""

import pytest

import tensorplay as tp
from tensorplay.distributed._composable import replicate_with_fsdp as rwf
from tensorplay.distributed._composable.contract import _get_registry
from tensorplay.distributed.fsdp._fully_shard._fsdp_api import (
    CPUOffloadPolicy,
    DataParallelMeshDims,
    MixedPrecisionPolicy,
)


class FakeMesh:
    def __init__(self, ndim=1, names=("replicate",)):
        self._ndim = ndim
        self.mesh_dim_names = names
        self.device_type = "cpu"

    def ndim(self):
        return self._ndim

    def get_group(self, index):
        assert index == 0
        return "process-group"


class FakeDDP:
    def __init__(self):
        self.require_backward_grad_sync = True
        self.hooks = []

    def register_comm_hook(self, *args, **kwargs):
        self.hooks.append((args, kwargs))


class FakeLegacy:
    def __init__(self):
        self._no_sync = None
        self._comm_hook_args = []
        self._ddp = None


class FakeReplicated(tp.nn.Module):
    """Stands in for the module returned by the legacy replicate helper."""


def install_fake_replicate(monkeypatch, legacy=None):
    seen = []
    legacy = legacy or FakeLegacy()

    def replicate(module, **kwargs):
        seen.append(kwargs)
        _get_registry(module)["__replicate_state_key__"] = legacy
        return module

    monkeypatch.setattr(rwf, "_replicate", replicate)
    return seen, legacy


# --- validation ------------------------------------------------------------

def test_a_module_needs_parameters_and_a_forward():
    with pytest.raises(TypeError, match="parameters and forward"):
        rwf._validate_module(object())


def test_only_modules_are_accepted():
    class LooksLikeAModule:
        def named_parameters(self):
            return []

        def forward(self):
            return None

    with pytest.raises(TypeError, match="expects a module"):
        rwf._validate_module(LooksLikeAModule())


def test_a_sharded_module_cannot_be_replicated(monkeypatch):
    module = tp.nn.Linear(2, 2)
    monkeypatch.setattr(module, "_fsdp_state", object(), raising=False)

    with pytest.raises(RuntimeError, match="cannot be applied after fully_shard"):
        rwf._validate_module(module)


def test_a_registered_fully_shard_blocks_replication():
    module = tp.nn.Linear(2, 2)
    _get_registry(module)["fully_shard"] = object()

    assert rwf.is_composable_with_replicate(module) is False


def test_a_plain_module_is_composable():
    assert rwf.is_composable_with_replicate(tp.nn.Linear(2, 2)) is True


def test_the_mesh_must_be_one_dimensional():
    rwf._validate_mesh(FakeMesh(ndim=1))

    with pytest.raises(ValueError, match="one-dimensional"):
        rwf._validate_mesh(FakeMesh(ndim=2))


# --- replicate entry point -------------------------------------------------

def test_at_least_one_module_is_required():
    with pytest.raises(ValueError, match="at least one module"):
        rwf.replicate([], mesh=FakeMesh())


def test_every_entry_must_be_a_module():
    with pytest.raises(TypeError, match="expects modules"):
        rwf.replicate([object()], mesh=FakeMesh())


def test_the_same_module_cannot_be_repeated():
    module = tp.nn.Linear(2, 2)

    with pytest.raises(ValueError, match="same module twice"):
        rwf.replicate([module, module], mesh=FakeMesh())


def test_ignored_parameters_must_belong_to_a_module():
    module = tp.nn.Linear(2, 2)

    with pytest.raises(ValueError, match="outside the module"):
        rwf.replicate(
            module, mesh=FakeMesh(), ignored_params={tp.nn.Parameter(tp.zeros(1))}
        )


def test_the_mixed_precision_policy_is_type_checked():
    with pytest.raises(TypeError, match="MixedPrecisionPolicy"):
        rwf.replicate(tp.nn.Linear(2, 2), mesh=FakeMesh(), mp_policy=object())


def test_the_offload_policy_is_type_checked():
    with pytest.raises(TypeError, match="OffloadPolicy"):
        rwf.replicate(tp.nn.Linear(2, 2), mesh=FakeMesh(), offload_policy=object())


def test_the_device_id_is_type_checked():
    with pytest.raises(TypeError, match="device_id"):
        rwf.replicate(tp.nn.Linear(2, 2), mesh=FakeMesh(), device_id=object())


def test_an_initialised_process_group_is_required(monkeypatch):
    monkeypatch.setattr(rwf.dist, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match="initialized process group"):
        rwf.replicate(tp.nn.Linear(2, 2))


def test_shard_mesh_dimensions_are_rejected():
    with pytest.raises(ValueError, match="only accepts replicate mesh dimensions"):
        rwf.replicate(
            tp.nn.Linear(2, 2), mesh=FakeMesh(), dp_mesh_dims=DataParallelMeshDims(shard="dp")
        )


def test_mesh_dimension_names_must_match():
    with pytest.raises(ValueError, match="cover the selected mesh"):
        rwf.replicate(
            tp.nn.Linear(2, 2),
            mesh=FakeMesh(names=("replicate",)),
            dp_mesh_dims=DataParallelMeshDims(replicate="other"),
        )


def test_matching_mesh_dimension_names_are_accepted(monkeypatch):
    install_fake_replicate(monkeypatch)

    module = rwf.replicate(
        tp.nn.Linear(2, 2),
        mesh=FakeMesh(names=("replicate",)),
        dp_mesh_dims=DataParallelMeshDims(replicate="replicate"),
    )

    assert isinstance(module, rwf.ReplicateModule)


# --- successful replication ------------------------------------------------

def test_a_single_module_is_wrapped(monkeypatch):
    seen, legacy = install_fake_replicate(monkeypatch)
    mesh = FakeMesh()

    module = rwf.replicate(
        tp.nn.Linear(2, 2), mesh=mesh, mp_policy=MixedPrecisionPolicy(tp.float16)
    )

    assert isinstance(module, rwf.ReplicateModule)
    assert type(module).__name__ == "ReplicateLinear"
    assert seen[0]["process_group"] == "process-group"
    state = rwf._get_module_replicate_state(module)
    assert state.mesh is mesh
    assert state.device == "cpu"
    assert state.mp_policy.param_dtype == tp.float16
    assert state._legacy_state is legacy


def test_a_list_of_modules_returns_a_list(monkeypatch):
    install_fake_replicate(monkeypatch)
    modules = [tp.nn.Linear(2, 2), tp.nn.Linear(3, 3)]

    wrapped = rwf.replicate(modules, mesh=FakeMesh())

    assert isinstance(wrapped, list)
    assert len(wrapped) == 2
    assert all(isinstance(item, rwf.ReplicateModule) for item in wrapped)


def test_an_explicit_process_group_is_forwarded(monkeypatch):
    seen, _ = install_fake_replicate(monkeypatch)

    rwf.replicate(tp.nn.Linear(2, 2), mesh=FakeMesh(), process_group="explicit")

    assert seen[0]["process_group"] == "explicit"


def test_ignored_parameters_are_recorded(monkeypatch):
    install_fake_replicate(monkeypatch)
    module = tp.nn.Linear(2, 2)

    rwf.replicate(module, mesh=FakeMesh(), ignored_params={module.weight})

    assert module._ddp_params_and_buffers_to_ignore == {"weight"}


def test_the_offload_policy_defaults_to_no_offload(monkeypatch):
    install_fake_replicate(monkeypatch)

    module = rwf.replicate(tp.nn.Linear(2, 2), mesh=FakeMesh())
    state = rwf._get_module_replicate_state(module)

    assert type(state.offload_policy) is rwf.OffloadPolicy

    module = rwf.replicate(
        tp.nn.Linear(2, 2), mesh=FakeMesh(), offload_policy=CPUOffloadPolicy()
    )
    state = rwf._get_module_replicate_state(module)

    assert isinstance(state.offload_policy, CPUOffloadPolicy)


def test_a_legacy_ddp_state_is_adopted(monkeypatch):
    legacy = FakeLegacy()
    legacy._ddp = FakeDDP()
    install_fake_replicate(monkeypatch, legacy)

    module = rwf.replicate(tp.nn.Linear(2, 2), mesh=FakeMesh())

    assert rwf._get_module_replicate_state(module)._ddp is legacy._ddp


# --- state -----------------------------------------------------------------

def test_a_fresh_state_has_its_defaults():
    state = rwf._ReplicateState()

    assert state._state_name == "Replicate"
    assert state.modules == ()
    assert state.mesh is None
    assert state._state_ctx.states == []


def test_initialising_a_state_records_the_policies():
    state = rwf._ReplicateState()
    module = tp.nn.Linear(2, 2)
    policy = MixedPrecisionPolicy(tp.bfloat16)
    offload = CPUOffloadPolicy(pin_memory=False)

    state.init(
        (module,),
        device="cpu",
        mp_policy=policy,
        auto_reshard_after_forward=True,
        offload_policy=offload,
        ignored_params={module.weight},
    )

    assert state.modules == (module,)
    assert state.mp_policy is policy
    assert state.auto_reshard_after_forward is True
    assert state.offload_policy is offload
    assert state.ignored_params == {module.weight}
    assert state._pending_requires_gradient_sync is True


def test_gradient_sync_reaches_the_ddp_state():
    state = rwf._ReplicateState()
    state.init(())
    ddp = FakeDDP()
    state.set_ddp(ddp)

    state.set_requires_gradient_sync(False)

    assert ddp.require_backward_grad_sync is False
    assert state._pending_requires_gradient_sync is False


def test_gradient_sync_reaches_the_legacy_state():
    state = rwf._ReplicateState()
    state.init(())
    legacy = FakeLegacy()
    state.set_legacy_state(legacy)

    state.set_requires_gradient_sync(False)

    assert legacy._no_sync is True

    state.set_requires_gradient_sync(True)

    assert legacy._no_sync is False


def test_communication_hooks_go_to_ddp():
    state = rwf._ReplicateState()
    state.init(())
    ddp = FakeDDP()
    state.set_ddp(ddp)

    state.register_comm_hook("hook", keyword=1)

    assert ddp.hooks == [(("hook",), {"keyword": 1})]


def test_communication_hooks_go_to_the_legacy_state():
    state = rwf._ReplicateState()
    state.init(())
    legacy = FakeLegacy()
    state.set_legacy_state(legacy)

    state.register_comm_hook("hook", keyword=1)

    assert legacy._comm_hook_args == [(("hook",), {"keyword": 1})]


def test_communication_hooks_need_an_initialised_state():
    state = rwf._ReplicateState()
    state.init(())

    with pytest.raises(RuntimeError, match="has not been initialized"):
        state.register_comm_hook("hook")


def test_the_state_for_a_module_is_looked_up_in_the_registry():
    module = tp.nn.Linear(2, 2)
    state = rwf._ReplicateState()
    state.init((module,))
    _get_registry(module)["__replicate_with_fsdp_state__"] = state

    assert rwf._get_module_replicate_state(module) is state
    assert state._get_state_for_module(module) is state


# --- wrapped module behaviour ---------------------------------------------

def wrapped_with_state(state=None):
    module = tp.nn.Linear(2, 2)
    state = state or rwf._ReplicateState()
    state.init(())
    _get_registry(module)["__replicate_with_fsdp_state__"] = state
    cls = type("ReplicateLinear", (rwf.ReplicateModule, type(module)), {})
    module.__class__ = cls
    return module, state


def test_a_module_without_state_is_rejected():
    module = tp.nn.Linear(2, 2)

    with pytest.raises(RuntimeError, match="not managed by replicate"):
        rwf.ReplicateModule._get_replicate_state(module)


def test_gradient_sync_is_exposed_on_the_module():
    module, state = wrapped_with_state()
    ddp = FakeDDP()
    state.set_ddp(ddp)

    module.set_requires_gradient_sync(False)
    assert ddp.require_backward_grad_sync is False

    module.set_requires_all_reduce(True, recurse=False)
    assert ddp.require_backward_grad_sync is True


def test_hooks_are_exposed_on_the_module():
    module, state = wrapped_with_state()
    ddp = FakeDDP()
    state.set_ddp(ddp)

    module.register_comm_hook("hook")

    assert ddp.hooks == [(("hook",), {})]


def test_resharding_is_a_no_op():
    module, _ = wrapped_with_state()

    assert module.reshard() is None
    handle = module.unshard(async_op=True)
    assert isinstance(handle, rwf._CompletedUnshardHandle)
    assert handle.wait() is None


def test_the_reshard_after_forward_flag_can_change():
    module, state = wrapped_with_state()

    module.set_reshard_after_forward(True, recurse=False)

    assert state.auto_reshard_after_forward is True


def test_the_legacy_state_is_read_from_its_registry_key():
    module = tp.nn.Linear(2, 2)
    _get_registry(module)["__replicate_state_key__"] = "legacy"

    assert rwf._replicate_state(module) == "legacy"
