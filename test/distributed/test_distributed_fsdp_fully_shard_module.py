"""Composable fully sharded module operations.

The checks drive the configuration-independent module wrappers and state
delegation helpers with light-weight stand-ins.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp._fully_shard import _fully_shard as fully_shard
from tensorplay.distributed.fsdp._fully_shard._fsdp_common import FSDPMeshInfo


class FakeMesh:
    ndim = 1
    mesh_dim_names = ("dp",)

    def size(self, dim):
        return 1

    def get_group(self, dim):
        return "group"


def make_mesh_info():
    return FSDPMeshInfo(FakeMesh(), shard_mesh_dim=0)


class FakeGroup:
    def __init__(self):
        self.calls = []
        self.params = [SimpleNamespace()]
        self.mesh_info = make_mesh_info()

    def reshard(self):
        self.calls.append("reshard")

    def lazy_init(self):
        self.calls.append("lazy")

    def unshard(self, async_op=False):
        self.calls.append(("unshard", async_op))

    def wait_for_unshard(self):
        self.calls.append("wait")

    def set_symm_mem(self, backend):
        self.calls.append(("symm", backend))

    def set_allocate_memory_from_process_group(self, enable):
        self.calls.append(("allocate", enable))


def make_state(group=None):
    return SimpleNamespace(
        _all_param_groups=lambda: [group] if group is not None else [],
        _state_ctx=SimpleNamespace(),
    )


def make_module(monkeypatch, state, module=None):
    module = fully_shard._as_fsdp_module(
        module if module is not None else tp.nn.Linear(2, 2)
    )
    monkeypatch.setattr(fully_shard, "_get_module_fsdp_state", lambda target: state)
    return module


# --- class registry --------------------------------------------------------

def test_get_cls_to_fsdp_cls_returns_the_registry():
    registry = fully_shard.get_cls_to_fsdp_cls()

    assert isinstance(registry, dict)


def test_as_fsdp_module_replaces_the_class_and_caches_it():
    class Base:
        pass

    module = Base()

    converted = fully_shard._as_fsdp_module(module)

    assert isinstance(converted, fully_shard.FSDPModule)
    assert type(converted).__name__ == "BaseFSDPModule"
    assert fully_shard.get_cls_to_fsdp_cls()[Base] is type(converted)
    assert fully_shard._as_fsdp_module(converted) is converted


def test_fsdp_modules_expose_themselves_as_module():
    module = fully_shard._as_fsdp_module(tp.nn.Linear(2, 2))

    assert module.module is module


def test_deepcopy_is_disabled():
    with pytest.raises(AssertionError, match="do not support deepcopy"):
        fully_shard._unimplemented_deepcopy()


def test_fully_shard_rejects_an_empty_module_list():
    with pytest.raises(ValueError, match="at least one module"):
        fully_shard.fully_shard([])


# --- state lookup ----------------------------------------------------------

def test_fully_shard_state_requires_a_managed_module(monkeypatch):
    monkeypatch.setattr(fully_shard, "_get_module_fsdp_state", lambda module: None)

    with pytest.raises(RuntimeError, match="not managed by fully_shard"):
        fully_shard._fully_shard_state(object())


def test_fully_shard_state_returns_the_attached_state(monkeypatch):
    state = object()
    monkeypatch.setattr(fully_shard, "_get_module_fsdp_state", lambda module: state)

    assert fully_shard._fully_shard_state(object()) is state


# --- module selection ------------------------------------------------------

def test_selected_modules_without_recursion_returns_the_root():
    module = fully_shard._as_fsdp_module(tp.nn.Linear(2, 2))

    assert fully_shard._selected_modules(module, False) == [module]


def test_selected_modules_with_recursion_filters_managed_modules():
    child = fully_shard._as_fsdp_module(tp.nn.Linear(2, 2))
    container = tp.nn.Sequential(child)

    assert fully_shard._selected_modules(container, True) == [child]


def test_assert_all_fsdp_modules_rejects_foreign_modules():
    with pytest.raises(TypeError, match="must be managed"):
        fully_shard._assert_all_fsdp_modules([object()])


def test_assert_all_fsdp_modules_accepts_managed_modules():
    module = fully_shard._as_fsdp_module(tp.nn.Linear(2, 2))

    fully_shard._assert_all_fsdp_modules([module])


# --- unsharding handle -----------------------------------------------------

def test_the_unsharding_handle_waits_for_every_group():
    group = FakeGroup()
    handle = fully_shard._UnshardHandleImpl([group])

    handle.wait()

    assert group.calls == ["wait"]
    assert handle._param_groups is None


def test_the_unsharding_handle_without_groups_is_a_no_op():
    fully_shard._UnshardHandleImpl(None).wait()


def test_the_base_unsharding_handle_waits_for_nothing():
    assert fully_shard.UnshardHandle().wait() is None


# --- forward method registration ------------------------------------------

def test_registering_a_forward_method_is_a_no_op_for_foreign_modules():
    fully_shard.register_fsdp_forward_method(object(), "missing")


def test_registering_a_missing_method_is_rejected():
    module = fully_shard._as_fsdp_module(tp.nn.Linear(2, 2))

    with pytest.raises(ValueError, match="does not have a method"):
        fully_shard.register_fsdp_forward_method(module, "missing")


def test_registering_a_forward_method_wraps_it():
    class Base:
        def run(self):
            return 1

    module = fully_shard._as_fsdp_module(Base())

    fully_shard.register_fsdp_forward_method(module, "run")

    assert callable(module.run)


# --- shared communication context -----------------------------------------

def test_sharing_a_comm_context_is_a_no_op_without_modules():
    fully_shard.share_comm_ctx([])


def test_sharing_a_comm_context_is_rejected_for_foreign_modules():
    with pytest.raises(ValueError, match="expected managed module"):
        fully_shard.share_comm_ctx([object()])


def test_sharing_a_comm_context_makes_the_first_state_dominant():
    class Base:
        pass

    first = fully_shard._as_fsdp_module(Base())
    second = fully_shard._as_fsdp_module(Base())
    first_group = SimpleNamespace()
    second_group = SimpleNamespace()
    first_state = SimpleNamespace(
        _comm_ctx="context", _all_param_groups=lambda: [first_group]
    )
    second_state = SimpleNamespace(
        _comm_ctx="other", _all_param_groups=lambda: [second_group]
    )
    first._get_fsdp_state = lambda: first_state
    second._get_fsdp_state = lambda: second_state

    fully_shard.share_comm_ctx([first, second])

    assert second_state._comm_ctx == "context"
    assert second_group.comm_ctx == "context"


# --- module new-init switch ------------------------------------------------

def test_disabling_module_new_init_restores_the_previous_value():
    previous = fully_shard._enable_fsdp_module_new_init

    with fully_shard.disable_fsdp_module_new_init():
        assert fully_shard._enable_fsdp_module_new_init is False

    assert fully_shard._enable_fsdp_module_new_init is previous


def test_disabling_module_new_init_restores_on_exception():
    previous = fully_shard._enable_fsdp_module_new_init

    with pytest.raises(RuntimeError):
        with fully_shard.disable_fsdp_module_new_init():
            raise RuntimeError("boom")

    assert fully_shard._enable_fsdp_module_new_init is previous


# --- state delegation ------------------------------------------------------

def test_set_requires_gradient_sync_reaches_the_groups(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    module = make_module(monkeypatch, state)

    module.set_requires_gradient_sync(False)

    assert state._requires_gradient_sync is False
    assert group.reduce_grads is False
    assert group.all_reduce_grads is False


def test_set_requires_all_reduce_reaches_the_groups(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    module = make_module(monkeypatch, state)

    module.set_requires_all_reduce(False)

    assert state._requires_all_reduce is False
    assert group.all_reduce_grads is False


def test_set_reshard_after_backward_reaches_the_groups(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    module = make_module(monkeypatch, state)

    module.set_reshard_after_backward(False)

    assert state._reshard_after_backward is False
    assert group.reshard_after_backward is False
    assert group._reshard_after_backward_enabled is False


def test_set_reduce_scatter_max_input_buffers_validates_its_argument(monkeypatch):
    state = make_state(FakeGroup())
    module = make_module(monkeypatch, state)

    with pytest.raises(TypeError, match="must be an int"):
        module.set_reduce_scatter_max_input_buffers(True)

    with pytest.raises(ValueError, match="positive int"):
        module.set_reduce_scatter_max_input_buffers(0)


def test_set_reduce_scatter_max_input_buffers_reaches_the_groups(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    module = make_module(monkeypatch, state)

    module.set_reduce_scatter_max_input_buffers(4)

    assert state._reduce_scatter_max_input_buffers == 4
    assert group.reduce_scatter_max_input_buffers == 4


def test_set_reduce_scatter_unused_params_reaches_the_groups(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    module = make_module(monkeypatch, state)

    module.set_reduce_scatter_unused_params(True)

    assert state._reduce_scatter_unused_params is True
    assert group.reduce_scatter_unused_params is True


def test_set_unshard_in_backward_reaches_the_groups(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    module = make_module(monkeypatch, state)

    module.set_unshard_in_backward(False)

    assert state._unshard_in_backward is False
    assert group.unshard_in_backward is False


def test_set_gradient_divide_factor_reaches_the_groups(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    module = make_module(monkeypatch, state)

    module.set_gradient_divide_factor(2.0)

    assert state._gradient_divide_factor == 2.0
    assert group.gradient_divide_factor == 2.0


def test_set_reduce_scatter_divide_factor_delegates_to_gradient_factor(monkeypatch):
    module = make_module(monkeypatch, make_state(FakeGroup()))

    module.set_reduce_scatter_divide_factor(3.0)


def test_set_force_sum_reduction_for_comms_reaches_the_groups(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    module = make_module(monkeypatch, state)

    module.set_force_sum_reduction_for_comms(True)

    assert state._force_sum_reduction_for_comms is True
    assert group.force_sum_reduction_for_comms is True


def test_set_is_last_backward_updates_the_state_context(monkeypatch):
    state = make_state(FakeGroup())
    module = make_module(monkeypatch, state)

    module.set_is_last_backward(True)

    assert state._state_ctx.is_last_backward is True


def test_reshard_delegates_to_every_group(monkeypatch):
    group = FakeGroup()
    module = make_module(monkeypatch, make_state(group))

    module.reshard()

    assert group.calls == ["reshard"]


def test_unshard_lazily_initialises_and_waits(monkeypatch):
    group = FakeGroup()
    module = make_module(monkeypatch, make_state(group))

    module.unshard()

    assert group.calls == ["lazy", ("unshard", False), "wait"]


def test_unshard_async_returns_a_handle(monkeypatch):
    group = FakeGroup()
    module = make_module(monkeypatch, make_state(group))

    handle = module.unshard(async_op=True)

    assert isinstance(handle, fully_shard._UnshardHandleImpl)


def test_reset_iter_state_delegates_to_the_state(monkeypatch):
    called = []
    state = make_state(FakeGroup())
    state._reset_iter_state = lambda: called.append("reset")
    module = make_module(monkeypatch, state)

    module.reset_iter_state()

    assert called == ["reset"]


def test_set_unshard_async_op_reaches_the_state_and_groups(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    module = make_module(monkeypatch, state)

    module._set_unshard_async_op(False)

    assert state._unshard_async_op is False
    assert group.unshard_async_op is False


def test_set_allocate_memory_delegates_to_every_group(monkeypatch):
    group = FakeGroup()
    module = make_module(monkeypatch, make_state(group))

    module.set_allocate_memory_from_process_group_for_comm(True)

    assert group.calls == [("allocate", True)]


def test_set_symm_mem_delegates_to_every_group(monkeypatch):
    group = FakeGroup()
    module = make_module(monkeypatch, make_state(group))

    module.set_symm_mem_for_comm("backend")

    assert group.calls == [("symm", "backend")]


def test_set_reshard_after_forward_validates_bool(monkeypatch):
    module = make_module(monkeypatch, make_state(FakeGroup()))

    with pytest.raises(ValueError, match="should be a bool"):
        module.set_reshard_after_forward(1)


def test_set_reshard_after_forward_requires_fsdp_mesh_info(monkeypatch):
    state = make_state(FakeGroup())
    state.mesh_info = SimpleNamespace()
    module = make_module(monkeypatch, state)

    with pytest.raises(AssertionError, match="requires FSDP mesh info"):
        module.set_reshard_after_forward(True)


def test_set_reshard_after_forward_installs_post_forward_mesh(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    state.mesh_info = make_mesh_info()
    module = make_module(monkeypatch, state)
    monkeypatch.setattr(
        fully_shard, "_get_post_forward_mesh_info", lambda flag, mesh: "post"
    )

    module.set_reshard_after_forward(True)

    assert group.post_forward_mesh_info == "post"
    assert group._reshard_after_forward_enabled is True
    assert group.params[0].post_forward_mesh_info == "post"


def test_set_custom_all_gather_reaches_the_only_group(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    module = make_module(monkeypatch, state)

    module.set_custom_all_gather("comm")

    assert state._custom_all_gather == "comm"
    assert group._all_gather_comm == "comm"


def test_set_custom_reduce_scatter_reaches_the_only_group(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    module = make_module(monkeypatch, state)

    module.set_custom_reduce_scatter("comm")

    assert state._custom_reduce_scatter == "comm"
    assert group._reduce_scatter_comm == "comm"


def test_custom_communications_require_a_single_group(monkeypatch):
    state = SimpleNamespace(
        _all_param_groups=lambda: [FakeGroup(), FakeGroup()],
        _state_ctx=SimpleNamespace(),
    )
    module = make_module(monkeypatch, state)

    with pytest.raises(ValueError, match="multiple parameter groups"):
        module.set_custom_all_gather("comm")

    with pytest.raises(ValueError, match="multiple parameter groups"):
        module.set_custom_reduce_scatter("comm")

    with pytest.raises(ValueError, match="multiple parameter groups"):
        module.set_all_reduce_hook("hook")


def test_set_all_reduce_hook_reaches_the_only_group(monkeypatch):
    group = FakeGroup()
    state = make_state(group)
    module = make_module(monkeypatch, state)

    module.set_all_reduce_hook("hook", stream=None)

    assert state._all_reduce_hook == ("hook", None)
    assert group._all_reduce_hook == "hook"


def test_set_post_optim_event_records_the_event(monkeypatch):
    state = make_state(FakeGroup())
    module = make_module(monkeypatch, state)

    module.set_post_optim_event("event")

    assert state._post_optim_event == "event"
    assert state._state_ctx.post_optim_event == "event"


def test_set_forward_prefetch_targets_require_managed_modules(monkeypatch):
    state = make_state(FakeGroup())
    module = make_module(monkeypatch, state)

    with pytest.raises(TypeError, match="must be managed"):
        module.set_modules_to_forward_prefetch([object()])


def test_set_forward_prefetch_targets_record_their_states(monkeypatch):
    state = make_state(FakeGroup())
    target = make_module(monkeypatch, state)
    module = make_module(monkeypatch, state)

    module.set_modules_to_forward_prefetch([target])

    assert state._states_to_forward_prefetch == [state]