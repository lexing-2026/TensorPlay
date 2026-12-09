"""Explicit full-parameter materialization for sharded modules."""

import contextlib
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import _runtime_utils as runtime
from tensorplay.distributed.fsdp import _unshard_param_utils as unshard
from tensorplay.distributed.fsdp._common_utils import (
    HandleTrainingState,
    TrainingState,
)


@contextlib.contextmanager
def _null_context(*args, **kwargs):
    yield


def _handle_with_flat_param(flat_param):
    return SimpleNamespace(flat_param=flat_param)


# --- state parameter groups ------------------------------------------------

def test_param_groups_reads_the_all_groups_getter():
    state = SimpleNamespace(_all_param_groups=lambda: ["first", "second"])

    assert unshard._param_groups(state) == ["first", "second"]


def test_param_groups_falls_back_to_a_single_group():
    assert unshard._param_groups(SimpleNamespace(_param_group="group")) == ["group"]
    assert unshard._param_groups(SimpleNamespace()) == []


# --- writeback -------------------------------------------------------------

def test_writeback_without_a_flat_parameter_is_a_noop():
    assert unshard._writeback_to_local_shard(SimpleNamespace()) is None


def test_writeback_copies_an_unsharded_parameter():
    flat_param = tp.arange(4.0)
    local = tp.zeros(4)
    handle = SimpleNamespace(
        flat_param=flat_param,
        _local_shard=local,
        uses_sharded_strategy=False,
    )

    unshard._writeback_to_local_shard(handle)

    assert local.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_writeback_slices_the_parameter_for_each_rank():
    first = tp.zeros(2)
    second = tp.zeros(2)

    unshard._writeback_to_local_shard(
        SimpleNamespace(
            flat_param=tp.arange(4.0),
            _local_shard=first,
            uses_sharded_strategy=True,
            rank=0,
            world_size=2,
        )
    )
    unshard._writeback_to_local_shard(
        SimpleNamespace(
            flat_param=tp.arange(4.0),
            _local_shard=second,
            uses_sharded_strategy=True,
            rank=1,
            world_size=2,
        )
    )

    assert first.tolist() == [0.0, 1.0]
    assert second.tolist() == [2.0, 3.0]


def test_writeback_ignores_gradients_by_default():
    flat_param = tp.arange(4.0)
    flat_param.grad = tp.arange(4.0) * 2
    local = tp.zeros(4)
    sharded_grad = tp.zeros(4)
    handle = SimpleNamespace(
        flat_param=flat_param,
        _local_shard=local,
        uses_sharded_strategy=False,
        sharded_grad=sharded_grad,
    )

    unshard._writeback_to_local_shard(handle)

    assert sharded_grad.tolist() == [0.0, 0.0, 0.0, 0.0]


def test_writeback_copies_the_gradient_when_requested():
    flat_param = tp.arange(4.0)
    flat_param.grad = tp.arange(4.0) * 2
    local = tp.zeros(4)
    sharded_grad = tp.zeros(4)
    handle = SimpleNamespace(
        flat_param=flat_param,
        _local_shard=local,
        uses_sharded_strategy=False,
        sharded_grad=sharded_grad,
    )

    unshard._writeback_to_local_shard(handle, writeback_grad=True)

    assert sharded_grad.tolist() == [0.0, 2.0, 4.0, 6.0]


def test_writeback_accepts_a_callable_gradient_accessor():
    flat_param = tp.arange(4.0)
    flat_param.grad = tp.arange(4.0) * 3
    local = tp.zeros(4)
    sharded_grad = tp.zeros(4)
    handle = SimpleNamespace(
        flat_param=flat_param,
        _local_shard=local,
        uses_sharded_strategy=False,
        sharded_grad=lambda: sharded_grad,
    )

    unshard._writeback_to_local_shard(handle, writeback_grad=True)

    assert sharded_grad.tolist() == [0.0, 3.0, 6.0, 9.0]


def test_writeback_slices_gradients_for_sharded_strategies():
    flat_param = tp.arange(4.0)
    flat_param.grad = tp.arange(4.0) * 2
    local = tp.zeros(2)
    sharded_grad = tp.zeros(2)
    handle = SimpleNamespace(
        flat_param=flat_param,
        _local_shard=local,
        uses_sharded_strategy=True,
        rank=1,
        world_size=2,
        sharded_grad=sharded_grad,
    )

    unshard._writeback_to_local_shard(handle, writeback_grad=True)

    assert sharded_grad.tolist() == [4.0, 6.0]


def test_writeback_requires_a_materialized_gradient():
    flat_param = tp.arange(4.0)
    handle = SimpleNamespace(
        flat_param=flat_param,
        _local_shard=tp.zeros(4),
        uses_sharded_strategy=False,
        sharded_grad=tp.zeros(4),
    )

    with pytest.raises(AssertionError, match="materialized gradient"):
        unshard._writeback_to_local_shard(handle, writeback_grad=True)


# --- flat parameter registration ------------------------------------------

class ParameterModule:
    def __init__(self):
        self._parameters = {"_flat_param": "old"}


class WrapperModule:
    def __init__(self):
        self.module = ParameterModule()


def test_deregistering_removes_and_saves_the_flat_parameter():
    module = ParameterModule()
    state = SimpleNamespace(_handle=_handle_with_flat_param("fresh"))

    unshard._deregister_flat_param(state, module)

    assert "_flat_param" not in module._parameters
    assert state._saved_flat_param == "fresh"
    assert state._flat_param is None


def test_deregistering_can_use_the_state_copy():
    module = ParameterModule()
    state = SimpleNamespace(_handle=SimpleNamespace(), _flat_param="state")

    unshard._deregister_flat_param(state, module)

    assert state._saved_flat_param == "state"


def test_deregistering_understands_wrapped_modules():
    wrapper = WrapperModule()
    state = SimpleNamespace(_handle=_handle_with_flat_param("fresh"))

    unshard._deregister_flat_param(state, wrapper)

    assert "_flat_param" not in wrapper.module._parameters


def test_deregistering_without_a_flat_parameter_is_a_noop():
    module = ParameterModule()

    unshard._deregister_flat_param(SimpleNamespace(_handle=SimpleNamespace()), module)
    assert module._parameters == {"_flat_param": "old"}


def test_deregistering_without_parameter_storage_is_a_noop():
    state = SimpleNamespace(_handle=_handle_with_flat_param("fresh"))

    unshard._deregister_flat_param(state, object())


def test_registering_installs_the_flat_parameter():
    module = ParameterModule()
    state = SimpleNamespace(_handle=_handle_with_flat_param("fresh"))

    unshard._register_flat_param(state, module)

    assert module._parameters["_flat_param"] == "fresh"
    assert state._flat_param == "fresh"


def test_registering_prefers_the_saved_parameter():
    module = ParameterModule()
    state = SimpleNamespace(_handle=SimpleNamespace(), _saved_flat_param="saved")

    unshard._register_flat_param(state, module)

    assert module._parameters["_flat_param"] == "saved"


def test_registering_can_use_the_state_copy():
    module = ParameterModule()
    state = SimpleNamespace(_handle=SimpleNamespace(), _flat_param="state")

    unshard._register_flat_param(state, module)

    assert module._parameters["_flat_param"] == "state"


def test_registering_without_a_parameter_is_a_noop():
    module = ParameterModule()

    unshard._register_flat_param(SimpleNamespace(_handle=SimpleNamespace()), module)

    assert module._parameters == {"_flat_param": "old"}


def test_registering_understands_wrapped_modules():
    wrapper = WrapperModule()
    state = SimpleNamespace(_handle=_handle_with_flat_param("fresh"))

    unshard._register_flat_param(state, wrapper)

    assert wrapper.module._parameters["_flat_param"] == "fresh"


# --- flattening context ----------------------------------------------------

def test_unflattening_without_a_handle_just_yields():
    with unshard._unflatten_as_params(SimpleNamespace(), object()):
        pass


def test_unflattening_restores_the_flat_parameter():
    recorded = []
    state = SimpleNamespace(
        _handle=SimpleNamespace(
            unflatten_as_params=lambda: _null_context(), _use_orig_params=False
        )
    )

    original_deregister = unshard._deregister_flat_param
    original_register = unshard._register_flat_param
    unshard._deregister_flat_param = lambda s, m: recorded.append("deregister")
    unshard._register_flat_param = lambda s, m: recorded.append("register")
    try:
        with unshard._unflatten_as_params(state, object()):
            recorded.append("body")
    finally:
        unshard._deregister_flat_param = original_deregister
        unshard._register_flat_param = original_register

    assert recorded == ["deregister", "body", "register"]


def test_unflattening_keeps_original_parameters_registered():
    recorded = []
    state = SimpleNamespace(
        _handle=SimpleNamespace(
            unflatten_as_params=lambda: _null_context(), _use_orig_params=True
        )
    )

    original_deregister = unshard._deregister_flat_param
    original_register = unshard._register_flat_param
    unshard._deregister_flat_param = lambda s, m: recorded.append("deregister")
    unshard._register_flat_param = lambda s, m: recorded.append("register")
    try:
        with unshard._unflatten_as_params(state, object()):
            recorded.append("body")
    finally:
        unshard._deregister_flat_param = original_deregister
        unshard._register_flat_param = original_register

    assert recorded == ["deregister", "body"]


def test_unflattening_restores_after_an_error():
    recorded = []
    state = SimpleNamespace(
        _handle=SimpleNamespace(
            unflatten_as_params=lambda: _null_context(), _use_orig_params=False
        )
    )

    def register(state, module):
        recorded.append("register")

    original_deregister = unshard._deregister_flat_param
    original_register = unshard._register_flat_param
    unshard._deregister_flat_param = lambda s, m: None
    unshard._register_flat_param = register
    try:
        with pytest.raises(RuntimeError, match="boom"):
            with unshard._unflatten_as_params(state, object()):
                raise RuntimeError("boom")
    finally:
        unshard._deregister_flat_param = original_deregister
        unshard._register_flat_param = original_register

    assert recorded == ["register"]


# --- argument validation ---------------------------------------------------

def test_validation_accepts_a_plain_handle():
    unshard._validate_unshard_params_args(
        SimpleNamespace(_handle=SimpleNamespace(uses_sharded_strategy=True)),
        False,
        False,
        False,
        False,
    )


def test_validation_rejects_writeback_with_rank_zero_only():
    with pytest.raises(ValueError, match="cannot be combined"):
        unshard._validate_unshard_params_args(
            SimpleNamespace(_handle=SimpleNamespace()),
            True,
            True,
            False,
            False,
        )


def test_validation_rejects_gradients_with_offloading():
    with pytest.raises(ValueError, match="cannot be combined"):
        unshard._validate_unshard_params_args(
            SimpleNamespace(_handle=SimpleNamespace()),
            False,
            False,
            True,
            True,
        )


def test_validation_requires_boolean_flags():
    with pytest.raises(TypeError, match="must be booleans"):
        unshard._validate_unshard_params_args(
            SimpleNamespace(_handle=SimpleNamespace()), 1, False, False, False
        )
    with pytest.raises(TypeError, match="must be booleans"):
        unshard._validate_unshard_params_args(
            SimpleNamespace(_handle=SimpleNamespace()), False, 1, False, False
        )


def test_validation_requires_a_sharded_state():
    with pytest.raises(TypeError, match="does not describe a sharded module"):
        unshard._validate_unshard_params_args(
            SimpleNamespace(), False, False, False, False
        )


def test_validation_accepts_param_groups_once_flags_agree():
    unshard._validate_unshard_params_args(
        SimpleNamespace(_all_param_groups=lambda: ["group"]),
        False,
        False,
        False,
        False,
    )


def test_validation_rejects_gradients_for_flat_parameters():
    with pytest.raises(NotImplementedError, match="with_grads"):
        unshard._validate_unshard_params_args(
            SimpleNamespace(
                _handle=SimpleNamespace(uses_sharded_strategy=True),
                _use_orig_params=False,
            ),
            False,
            False,
            False,
            True,
        )


def test_validation_requires_a_sharded_strategy_for_offloading():
    with pytest.raises(NotImplementedError, match="offload_to_cpu"):
        unshard._validate_unshard_params_args(
            SimpleNamespace(
                _handle=SimpleNamespace(uses_sharded_strategy=False),
                _use_orig_params=True,
            ),
            False,
            False,
            True,
            False,
        )


def test_validation_warns_about_duplicated_cpu_storage():
    state = SimpleNamespace(
        _handle=SimpleNamespace(uses_sharded_strategy=True),
        _use_orig_params=True,
    )

    with pytest.warns(UserWarning, match="duplicate CPU parameter storage"):
        unshard._validate_unshard_params_args(state, False, False, True, False)


def test_validation_does_not_warn_with_rank_zero_only():
    state = SimpleNamespace(
        _handle=SimpleNamespace(uses_sharded_strategy=True),
        _use_orig_params=True,
    )

    import warnings as warning_module

    with warning_module.catch_warnings(record=True) as caught:
        warning_module.simplefilter("always")
        unshard._validate_unshard_params_args(state, False, True, True, False)

    assert caught == []


# --- materialization context (handle path) --------------------------------

def patch_runtime(monkeypatch, **values):
    for name, value in values.items():
        monkeypatch.setattr(runtime, name, value, raising=False)


def test_materialization_with_gradients(monkeypatch):
    recorded = []
    patch_runtime(
        monkeypatch,
        _reset_flat_param_grad_info_if_needed=lambda handle: recorded.append("reset"),
        _unshard=lambda state, handle, a, b: recorded.append(("unshard", a, b)),
        _reshard=lambda state, handle, free: recorded.append(("reshard", free)),
        _unshard_grads=lambda handle: recorded.append("unshard-grads"),
        _reshard_grads=lambda handle: recorded.append("reshard-grads"),
    )
    handle = SimpleNamespace(
        _training_state=HandleTrainingState.IDLE,
        needs_unshard=lambda: True,
        uses_sharded_strategy=True,
        _use_orig_params=True,
    )
    state = SimpleNamespace(
        _handle=handle,
        _use_orig_params=True,
        _device_handle=SimpleNamespace(current_stream=lambda: "current"),
        _summoning_full_params=False,
    )

    with unshard._unshard_fsdp_state_params(
        "module", state, True, False, False, True
    ):
        recorded.append(("body", state._summoning_full_params))

    assert recorded == [
        "reset",
        ("unshard", "current", "current"),
        "unshard-grads",
        ("body", True),
        ("reshard", True),
        "reshard-grads",
    ]
    assert state._summoning_full_params is False
    assert handle._training_state is HandleTrainingState.IDLE


def test_materialization_unflattens_flat_parameters(monkeypatch):
    recorded = []
    patch_runtime(
        monkeypatch,
        _reset_flat_param_grad_info_if_needed=lambda handle: None,
        _unshard=lambda *args: None,
        _reshard=lambda state, handle, free: recorded.append(("reshard", free)),
    )

    @contextlib.contextmanager
    def unflatten(state, module):
        recorded.append("unflatten-enter")
        yield
        recorded.append("unflatten-exit")

    monkeypatch.setattr(unshard, "_unflatten_as_params", unflatten)
    handle = SimpleNamespace(
        _training_state=HandleTrainingState.IDLE,
        needs_unshard=lambda: True,
        uses_sharded_strategy=True,
        _use_orig_params=False,
    )
    state = SimpleNamespace(
        _handle=handle,
        _use_orig_params=False,
        _device_handle=None,
        _summoning_full_params=False,
    )

    with unshard._unshard_fsdp_state_params(
        "module", state, False, False, False, False
    ):
        recorded.append("body")

    assert recorded == ["unflatten-enter", "body", "unflatten-exit", ("reshard", True)]


def test_materialization_enters_the_cpu_offload_context(monkeypatch):
    recorded = []
    patch_runtime(
        monkeypatch,
        _reset_flat_param_grad_info_if_needed=lambda handle: None,
        _unshard=lambda *args: None,
        _reshard=lambda state, handle, free: recorded.append(("reshard", free)),
    )
    handle = SimpleNamespace(
        _training_state=HandleTrainingState.IDLE,
        needs_unshard=lambda: False,
        uses_sharded_strategy=True,
        _use_orig_params=True,
        to_cpu=lambda: recorded.append("to-cpu") or _null_context(),
    )
    state = SimpleNamespace(
        _handle=handle,
        _use_orig_params=True,
        _summoning_full_params=False,
    )

    with pytest.warns(UserWarning, match="duplicate CPU parameter storage"):
        with unshard._unshard_fsdp_state_params(
            "module", state, False, False, True, False
        ):
            recorded.append("body")

    assert recorded == ["to-cpu", "body", ("reshard", False)]


def test_materialization_on_non_zero_rank_reshards_immediately(monkeypatch):
    recorded = []
    patch_runtime(
        monkeypatch,
        _reset_flat_param_grad_info_if_needed=lambda handle: None,
        _unshard=lambda *args: None,
        _reshard=lambda state, handle, free: recorded.append(("reshard", free)),
        _unshard_grads=lambda handle: recorded.append("unshard-grads"),
        _reshard_grads=lambda handle: recorded.append("reshard-grads"),
    )
    handle = SimpleNamespace(
        _training_state=HandleTrainingState.IDLE,
        needs_unshard=lambda: False,
        uses_sharded_strategy=True,
        _use_orig_params=True,
    )
    state = SimpleNamespace(
        _handle=handle,
        _use_orig_params=True,
        _device_handle=None,
        _summoning_full_params=False,
        rank=1,
    )

    with unshard._unshard_fsdp_state_params(
        "module", state, False, True, False, True
    ):
        recorded.append("body")

    assert recorded == [
        "unshard-grads",
        ("reshard", False),
        "reshard-grads",
        "body",
    ]


def test_materialization_requires_an_idle_handle(monkeypatch):
    handle = SimpleNamespace(_training_state=HandleTrainingState.FORWARD)

    with pytest.raises(AssertionError, match="handle must be idle"):
        with unshard._unshard_fsdp_state_params(
            "module", SimpleNamespace(_handle=handle), False, False, False, False
        ):
            pass


def test_materialization_restores_the_summoning_flag_on_error(monkeypatch):
    patch_runtime(
        monkeypatch,
        _reset_flat_param_grad_info_if_needed=lambda handle: None,
        _unshard=lambda *args: None,
        _reshard=lambda *args: None,
    )
    handle = SimpleNamespace(
        _training_state=HandleTrainingState.IDLE,
        needs_unshard=lambda: False,
        uses_sharded_strategy=True,
        _use_orig_params=True,
    )
    state = SimpleNamespace(
        _handle=handle,
        _use_orig_params=True,
        _device_handle=None,
        _summoning_full_params=False,
    )

    with pytest.raises(RuntimeError, match="boom"):
        with unshard._unshard_fsdp_state_params(
            "module", state, False, False, False, False
        ):
            raise RuntimeError("boom")

    assert state._summoning_full_params is False
    assert handle._training_state is HandleTrainingState.IDLE


# --- materialization context (param group path) ---------------------------

class ParamGroup:
    def __init__(self, params):
        self.params = params
        self.calls = []

    def unshard(self):
        self.calls.append("unshard")

    def wait_for_unshard(self):
        self.calls.append("wait")

    def reshard(self):
        self.calls.append("reshard")


class ParamLike:
    def __init__(self, local, gradient=None):
        self._local = local
        self._gradient_hook_param = gradient
        self._full_tensor = None
        self._sharded_tensor = None
        self._unsharded_param = None
        self.param = SimpleNamespace(requires_grad=False)
        self.calls = []

    def _sharded_local_tensor(self):
        return self._local

    def _setattr_on_modules(self, parameter):
        self.calls.append(parameter)


def test_group_materialization_copies_back_by_default(monkeypatch):
    recorded = []
    local = tp.arange(4.0)
    parameter = ParamLike(local)
    parameter._sharded_tensor = SimpleNamespace(
        to_local=lambda: tp.zeros(4)
    )
    group = ParamGroup([parameter])
    state = SimpleNamespace(
        _all_param_groups=lambda: [group],
        _summoning_full_params=False,
    )
    monkeypatch.setattr(
        unshard,
        "_writeback_to_local_shard",
        lambda handle, with_grads: recorded.append("writeback"),
    )

    with unshard._unshard_fsdp_state_params(
        "module", state, True, False, False, False
    ):
        recorded.append(("body", list(group.calls)))

    assert recorded == [("body", ["unshard", "wait"])]
    assert group.calls == ["unshard", "wait", "reshard"]


def test_group_materialization_on_non_zero_rank_reshards_early(monkeypatch):
    recorded = []
    parameter = ParamLike(tp.arange(4.0))
    group = ParamGroup([parameter])
    state = SimpleNamespace(
        _all_param_groups=lambda: [group],
        _summoning_full_params=False,
        rank=1,
    )

    with unshard._unshard_fsdp_state_params(
        "module", state, False, True, False, False
    ):
        recorded.append(("body", list(group.calls)))

    assert recorded == [("body", ["unshard", "wait", "reshard"])]


def test_group_materialization_attaches_gradients(monkeypatch):
    gradient = tp.full((4,), 2.0)
    local = tp.arange(4.0)
    parameter = ParamLike(local, gradient=SimpleNamespace(grad=gradient))
    group = ParamGroup([parameter])
    state = SimpleNamespace(
        _all_param_groups=lambda: [group],
        _summoning_full_params=False,
    )

    # ``group.unshard`` normally fills the full tensor.
    def unshard_group():
        group.calls.append("unshard")
        parameter._full_tensor = tp.zeros(4)

    group.unshard = unshard_group
    with unshard._unshard_fsdp_state_params(
        "module", state, False, False, False, True
    ):
        pass

    assert parameter._full_tensor.grad.tolist() == [2.0, 2.0, 2.0, 2.0]


# --- summon contexts -------------------------------------------------------

def test_summoning_sets_and_restores_the_training_state(monkeypatch):
    recorded = []
    monkeypatch.setattr(runtime, "_lazy_init", lambda state, module: None)

    @contextlib.contextmanager
    def materialize(module, state, writeback, rank0_only, offload, with_grads):
        recorded.append((module, state._training_state, writeback))
        yield
        recorded.append("exit")

    monkeypatch.setattr(unshard, "_unshard_fsdp_state_params", materialize)
    state = SimpleNamespace(_training_state=TrainingState.IDLE, _handle=SimpleNamespace())

    with unshard._unshard_params_for_summon(
        "module", state, True, False, False, False
    ):
        recorded.append("body")

    assert recorded == [
        ("module", TrainingState.SUMMON_FULL_PARAMS, True),
        "body",
        "exit",
    ]
    assert state._training_state is TrainingState.IDLE


def test_summoning_is_rejected_during_forward_backward(monkeypatch):
    monkeypatch.setattr(runtime, "_lazy_init", lambda state, module: None)

    with pytest.raises(AssertionError, match="during forward/backward"):
        with unshard._unshard_params_for_summon(
            "module",
            SimpleNamespace(
                _training_state=TrainingState.FORWARD_BACKWARD,
                _handle=SimpleNamespace(),
            ),
            False,
            False,
            False,
            False,
        ):
            pass


def test_summoning_is_not_recursive(monkeypatch):
    monkeypatch.setattr(runtime, "_lazy_init", lambda state, module: None)

    with pytest.raises(AssertionError, match="recursively"):
        with unshard._unshard_params_for_summon(
            "module",
            SimpleNamespace(
                _training_state=TrainingState.SUMMON_FULL_PARAMS,
                _handle=SimpleNamespace(),
            ),
            False,
            False,
            False,
            False,
        ):
            pass


def test_summoning_rejects_the_internal_flag(monkeypatch):
    monkeypatch.setattr(runtime, "_lazy_init", lambda state, module: None)

    with pytest.raises(AssertionError, match="recursively"):
        with unshard._unshard_params_for_summon(
            "module",
            SimpleNamespace(
                _training_state=TrainingState.IDLE,
                _summoning_full_params=True,
                _handle=SimpleNamespace(),
            ),
            False,
            False,
            False,
            False,
        ):
            pass


def test_unshard_params_recurses_over_every_state(monkeypatch):
    import tensorplay.distributed.fsdp._traversal_utils as traversal

    monkeypatch.setattr(
        traversal,
        "_get_fsdp_states_with_modules",
        lambda module: (["first", "second"], ["module-a", "module-b"]),
    )
    order = []

    @contextlib.contextmanager
    def materialize(module, state, writeback, rank0_only, offload, with_grads):
        order.append(("enter", module, state))
        yield
        order.append(("exit", module))

    monkeypatch.setattr(unshard, "_unshard_params_for_summon", materialize)

    with unshard._unshard_params(
        "root", True, False, False, False, False
    ):
        order.append("body")

    assert order == [
        ("enter", "module-a", "first"),
        ("enter", "module-b", "second"),
        "body",
        ("exit", "module-b"),
        ("exit", "module-a"),
    ]


def test_unshard_params_can_target_only_the_root(monkeypatch):
    monkeypatch.setattr(unshard, "_get_module_fsdp_state", lambda module: "state")
    order = []

    @contextlib.contextmanager
    def materialize(module, state, writeback, rank0_only, offload, with_grads):
        order.append((module, state))
        yield

    monkeypatch.setattr(unshard, "_unshard_params_for_summon", materialize)

    with unshard._unshard_params(
        "root", False, False, False, False, False
    ):
        order.append("body")

    assert order == [("root", "state"), "body"]


def test_unshard_params_is_a_noop_for_unmanaged_modules(monkeypatch):
    monkeypatch.setattr(unshard, "_get_module_fsdp_state", lambda module: None)
    order = []

    with unshard._unshard_params(
        "root", False, False, False, False, False
    ):
        order.append("body")

    assert order == ["body"]


# --- original parameter views ---------------------------------------------

def test_deregistering_original_parameters_uses_the_handle(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        unshard, "_register_flat_param", lambda state, module: recorded.append("register")
    )
    handle = SimpleNamespace(
        _deregister_orig_params=lambda: recorded.append("deregister")
    )

    unshard._deregister_orig_params(SimpleNamespace(_handle=handle), "module")

    assert recorded == ["deregister", "register"]


def test_deregistering_original_parameters_without_a_handle_is_a_noop(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        unshard, "_register_flat_param", lambda state, module: recorded.append("register")
    )

    unshard._deregister_orig_params(SimpleNamespace(), "module")

    assert recorded == []


def test_registering_original_parameters_prefers_sharded_views(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        unshard, "_deregister_flat_param", lambda state, module: recorded.append("deregister")
    )
    handle = SimpleNamespace(
        flat_param="flat",
        is_sharded=lambda flat: True,
        _use_sharded_views=lambda: recorded.append("views"),
        _use_sharded_grad_views=lambda: recorded.append("grad-views"),
    )

    unshard._register_orig_params(SimpleNamespace(_handle=handle), "module")

    assert recorded == ["deregister", "views", "grad-views"]


def test_registering_original_parameters_uses_unsharded_views(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        unshard, "_deregister_flat_param", lambda state, module: recorded.append("deregister")
    )
    handle = SimpleNamespace(
        flat_param="flat",
        is_sharded=lambda flat: False,
        _use_unsharded_views=lambda as_params: recorded.append(("unsharded", as_params)),
    )

    unshard._register_orig_params(SimpleNamespace(_handle=handle), "module")

    assert recorded == ["deregister", ("unsharded", True)]


def test_registering_original_parameters_without_a_handle_is_a_noop(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        unshard, "_deregister_flat_param", lambda state, module: recorded.append("deregister")
    )

    unshard._register_orig_params(SimpleNamespace(), "module")

    assert recorded == []


def test_group_materialization_restores_sharded_values_without_writeback(monkeypatch):
    local = tp.arange(4.0)
    parameter = ParamLike(local)
    sharded_local = tp.zeros(4)
    parameter._sharded_tensor = SimpleNamespace(to_local=lambda: sharded_local)
    group = ParamGroup([parameter])
    state = SimpleNamespace(
        _all_param_groups=lambda: [group],
        _summoning_full_params=False,
    )

    with unshard._unshard_fsdp_state_params(
        "module", state, False, False, False, False
    ):
        pass

    assert sharded_local.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert parameter._state.name == "SHARDED"
    assert group.calls == ["unshard", "wait", "reshard"]
