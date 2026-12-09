"""Runtime transitions and hooks for sharded parameters."""

from enum import Enum
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import _runtime_utils as runtime
from tensorplay.distributed.fsdp._common_utils import (
    HandleTrainingState,
    TrainingState,
)


class Strategy(Enum):
    FULL_SHARD = 1
    HYBRID_SHARD = 2
    _HYBRID_SHARD_ZERO2 = 3
    SHARD_GRAD_OP = 4


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return None


def patch(monkeypatch, **values):
    for name, value in values.items():
        monkeypatch.setattr(runtime, name, value, raising=False)


def patch_dist(monkeypatch, **values):
    for name, value in values.items():
        monkeypatch.setattr(runtime.dist, name, value, raising=False)


class Stream:
    def __init__(self, name="stream"):
        self.name = name
        self.waits = []
        self.events = []

    def wait_stream(self, other):
        self.waits.append(other)

    def wait_event(self, event):
        self.events.append(event)


# --- prefetch mode ---------------------------------------------------------

def test_prefetch_modes_cover_both_directions():
    assert {member.name for member in runtime._PrefetchMode} == {"BACKWARD", "FORWARD"}


# --- root discovery --------------------------------------------------------

def test_root_states_are_unique_and_skip_non_roots():
    root = tp.nn.Module()
    first = tp.nn.Module()
    second = tp.nn.Module()
    root.add_module("first", first)
    root.add_module("second", second)

    root_state = SimpleNamespace(_is_root=True)
    first_state = SimpleNamespace(_is_root=False)
    second_state = SimpleNamespace(_is_root=True)
    root._fsdp_state = root_state
    first._fsdp_state = first_state
    second._fsdp_state = second_state

    pairs = runtime._get_fsdp_root_states_with_modules(root)
    assert [state for _, state in pairs] == [root_state, second_state]
    assert runtime._get_fsdp_root_states(root) == [root_state, second_state]


def test_shared_states_are_reported_once():
    root = tp.nn.Module()
    child = tp.nn.Module()
    root.add_module("child", child)
    shared = SimpleNamespace(_is_root=True)
    root._fsdp_state = shared
    child._fsdp_state = shared

    assert runtime._get_fsdp_root_states(root) == [shared]


def test_a_root_state_must_be_initialized():
    state = SimpleNamespace(_is_root=None, _lazy_init=lambda: None)

    with pytest.raises(AssertionError, match="root state to be initialized"):
        runtime._is_fsdp_root(state, object())


# --- lazy initialization ---------------------------------------------------

def test_lazy_init_is_a_noop_once_the_root_is_known():
    state = SimpleNamespace(_is_root=False)

    assert runtime._lazy_init(state, object()) is state


def test_lazy_init_delegates_to_a_module_initializer():
    calls = []
    state = SimpleNamespace(_is_root=None)
    state._lazy_init = lambda: calls.append("init")

    assert runtime._lazy_init(state, object()) is state
    assert calls == ["init"]


def test_lazy_init_populates_streams_and_state(monkeypatch):
    recorded = []
    state = SimpleNamespace(_is_root=None, compute_device=None)

    patch(
        monkeypatch,
        _assert_in_training_states=lambda state, states: recorded.append("states"),
        _check_flat_params_on_expected_device=lambda state, module: recorded.append("device"),
        _init_streams=lambda state: recorded.append("streams"),
        _get_buffers_and_dtypes_for_computation=lambda state, module: ([], []),
        _share_state_and_init_handle_attrs=lambda state, module: recorded.append("share"),
    )

    import tensorplay.distributed.fsdp._traversal_utils as traversal

    monkeypatch.setattr(traversal, "_get_fsdp_states", lambda module: ["discovered"])

    result = runtime._lazy_init(state, object())

    assert result is state
    assert state._is_root is True
    assert state._all_fsdp_states == ["discovered"]
    assert recorded == ["states", "device", "streams", "share"]


def test_lazy_init_casts_buffers_for_a_known_compute_device(monkeypatch):
    recorded = []
    buffer = tp.zeros(2)
    state = SimpleNamespace(_is_root=None, compute_device="cpu")

    patch(
        monkeypatch,
        _assert_in_training_states=lambda *args: None,
        _check_flat_params_on_expected_device=lambda *args: None,
        _init_streams=lambda *args: None,
        _share_state_and_init_handle_attrs=lambda *args: None,
        _get_buffers_and_dtypes_for_computation=lambda *args: ([buffer], [tp.float64]),
        _cast_buffers_to_dtype_and_device=lambda buffers, dtypes, device: recorded.append(
            (buffers, dtypes, device)
        ),
    )

    import tensorplay.distributed.fsdp._traversal_utils as traversal

    monkeypatch.setattr(traversal, "_get_fsdp_states", lambda module: [])

    runtime._lazy_init(state, object())

    assert recorded == [([buffer], [tp.float64], "cpu")]


def test_lazy_init_runs_execution_order_initialization(monkeypatch):
    recorded = []
    state = SimpleNamespace(
        _is_root=None,
        compute_device=None,
        process_group="group",
        _exec_order_data=SimpleNamespace(
            init=lambda state, module, group: recorded.append((module, group))
        ),
    )

    patch(
        monkeypatch,
        _assert_in_training_states=lambda *args: None,
        _check_flat_params_on_expected_device=lambda *args: None,
        _init_streams=lambda *args: None,
        _get_buffers_and_dtypes_for_computation=lambda *args: ([], []),
        _share_state_and_init_handle_attrs=lambda *args: None,
    )

    import tensorplay.distributed.fsdp._traversal_utils as traversal

    monkeypatch.setattr(traversal, "_get_fsdp_states", lambda module: [])
    module = object()

    runtime._lazy_init(state, module)

    assert recorded == [(module, "group")]


# --- flat parameter placement ---------------------------------------------

def test_flat_param_check_is_skipped_without_a_device():
    assert runtime._check_flat_params_on_expected_device(SimpleNamespace(), object()) is None


def test_flat_param_check_accepts_the_expected_device():
    handle = SimpleNamespace(flat_param=SimpleNamespace(device="cpu"))
    state = SimpleNamespace(compute_device="cpu", _handles=[handle])

    runtime._check_flat_params_on_expected_device(state, object())


def test_flat_param_check_reports_a_mismatch():
    handle = SimpleNamespace(flat_param=SimpleNamespace(device="cpu"))
    state = SimpleNamespace(compute_device="cuda", _handles=[handle])

    with pytest.raises(RuntimeError, match="managed parameter is on"):
        runtime._check_flat_params_on_expected_device(state, object())


def test_flat_param_check_includes_param_groups():
    good = SimpleNamespace(flat_param=SimpleNamespace(device="cpu"))
    state = SimpleNamespace(
        compute_device="cpu",
        _handles=[],
        _all_param_groups=lambda: [SimpleNamespace(params=[good])],
    )

    runtime._check_flat_params_on_expected_device(state, object())


def test_flat_param_check_includes_a_single_param_group():
    bad = SimpleNamespace(flat_param=SimpleNamespace(device="cuda"))
    state = SimpleNamespace(
        compute_device="cpu",
        _param_group=SimpleNamespace(params=[bad]),
    )

    with pytest.raises(RuntimeError, match="managed parameter is on"):
        runtime._check_flat_params_on_expected_device(state, object())


def test_flat_param_check_uses_the_device_handle_as_fallback():
    handle = SimpleNamespace(flat_param=SimpleNamespace(device="cpu"))
    state = SimpleNamespace(
        _device_handle=SimpleNamespace(device_type="cpu"),
        _handles=[handle],
    )

    runtime._check_flat_params_on_expected_device(state, object())


# --- sharing state ---------------------------------------------------------

class Item:
    def __init__(self, state):
        self._fsdp_state = state


class ModuleTree:
    def __init__(self, items):
        self.items = list(items)

    def modules(self):
        return list(self.items)


def test_state_sharing_copies_streams_and_handles():
    recorded = []
    root_state = SimpleNamespace(
        _is_root=True,
        _handles=[SimpleNamespace(init_flat_param_attributes=lambda: recorded.append("root"))],
        _param_group=None,
        _streams_initialized=True,
        _default_stream="default",
        _unshard_stream="unshard",
        _post_backward_stream="post",
        _pre_unshard_stream="pre",
        _all_reduce_stream="reduce",
    )
    child_state = SimpleNamespace(
        _is_root=True,
        _handles=[SimpleNamespace(init_flat_param_attributes=lambda: recorded.append("child"))],
        _param_group=None,
    )
    tree = ModuleTree([Item(root_state), Item(child_state)])

    runtime._share_state_and_init_handle_attrs(root_state, tree)

    assert child_state._shared_state is root_state
    assert child_state._default_stream == "default"
    assert child_state._unshard_stream == "unshard"
    assert child_state._post_backward_stream == "post"
    assert child_state._pre_unshard_stream == "pre"
    assert child_state._all_reduce_stream == "reduce"
    assert child_state._all_handles is root_state._handles
    assert recorded == ["child"]


def test_state_sharing_initializes_root_groups():
    recorded = []
    group = SimpleNamespace(init_flat_param_attributes=lambda: recorded.append("group"))
    root_state = SimpleNamespace(
        _is_root=True,
        _handles=[],
        _all_param_groups=lambda: [group],
    )
    tree = ModuleTree([Item(root_state)])

    runtime._share_state_and_init_handle_attrs(root_state, tree)

    assert recorded == ["group"]


# --- streams ---------------------------------------------------------------

def test_initialized_streams_are_not_rebuilt():
    state = SimpleNamespace(_streams_initialized=True)

    runtime._init_streams(state)

    assert not hasattr(state, "_default_stream")


def test_streams_default_to_none_without_a_handle():
    state = SimpleNamespace()

    runtime._init_streams(state)

    assert state._default_stream is None
    assert state._unshard_stream is None
    assert state._post_backward_stream is None
    assert state._pre_unshard_stream is None
    assert state._streams_initialized is True


def test_device_streams_are_created_when_available():
    class Handle:
        class Stream:
            pass

        def current_stream(self):
            return "current"

        def is_available(self):
            return True

    state = SimpleNamespace(_device_handle=Handle())

    runtime._init_streams(state)

    assert state._default_stream == "current"
    assert isinstance(state._unshard_stream, Handle.Stream)
    assert isinstance(state._post_backward_stream, Handle.Stream)
    assert isinstance(state._pre_unshard_stream, Handle.Stream)


def test_streams_stay_empty_on_unavailable_devices():
    class Handle:
        class Stream:
            pass

        def current_stream(self):
            return "current"

        def is_available(self):
            return False

    state = SimpleNamespace(_device_handle=Handle())

    runtime._init_streams(state)

    assert state._default_stream == "current"
    assert state._unshard_stream is None


# --- unshard / reshard -----------------------------------------------------

def test_unshard_without_a_handle_does_nothing():
    assert runtime._unshard(SimpleNamespace(), None) is None


def test_unshard_stops_when_the_pre_hook_declines():
    calls = []
    handle = SimpleNamespace(
        pre_unshard=lambda: False, unshard=lambda: calls.append("unshard")
    )

    runtime._unshard(SimpleNamespace(), handle)

    assert calls == []


def test_unshard_treats_pre_hook_signature_errors_as_consent():
    calls = []
    handle = SimpleNamespace(
        pre_unshard=lambda: (_ for _ in ()).throw(TypeError("no signature")),
        unshard=lambda: calls.append("unshard"),
        post_unshard=lambda: calls.append("post"),
    )

    runtime._unshard(SimpleNamespace(), handle)

    assert calls == ["unshard", "post"]


def test_unshard_waits_for_the_pre_unshard_stream():
    unshard_stream = Stream("unshard")
    pre_stream = Stream("pre")
    handle = SimpleNamespace(pre_unshard=lambda: True, unshard=lambda: None)

    runtime._unshard(SimpleNamespace(), handle, unshard_stream, pre_stream)

    assert unshard_stream.waits == [pre_stream]


def test_unshard_retries_with_the_async_flag():
    calls = []

    def unshard(*args):
        calls.append(args)
        if not args:
            raise TypeError("needs a flag")

    state = SimpleNamespace(_unshard_async_op=True)
    handle = SimpleNamespace(unshard=unshard)

    runtime._unshard(state, handle)

    assert calls == [(), (True,)]


def test_unshard_runs_the_post_hook():
    calls = []
    handle = SimpleNamespace(
        unshard=lambda: calls.append("unshard"),
        post_unshard=lambda: calls.append("post"),
    )

    runtime._unshard(SimpleNamespace(), handle)

    assert calls == ["unshard", "post"]


def test_unshard_without_a_callable_step_is_a_noop():
    calls = []
    handle = SimpleNamespace(post_unshard=lambda: calls.append("post"))

    runtime._unshard(SimpleNamespace(), handle)

    assert calls == []


def test_reshard_prefers_to_free_the_parameter():
    calls = []
    handle = SimpleNamespace(reshard=lambda free: calls.append(free))

    runtime._reshard(SimpleNamespace(), handle)

    assert calls == [True]
    assert handle._prefetched is False


def test_reshard_falls_back_to_a_plain_call():
    calls = []

    def reshard(*args):
        calls.append(args)
        if args:
            raise TypeError("no arguments")

    handle = SimpleNamespace(reshard=reshard)

    runtime._reshard(SimpleNamespace(), handle)

    assert calls == [(True,), ()]


def test_reshard_runs_the_post_hook():
    calls = []
    handle = SimpleNamespace(
        reshard=lambda free: calls.append(("reshard", free)),
        post_reshard=lambda: calls.append("post"),
    )

    runtime._reshard(SimpleNamespace(), handle, False)

    assert calls == [("reshard", False), "post"]


def test_reshard_without_a_handle_does_nothing():
    assert runtime._reshard(SimpleNamespace(), None) is None


def test_gradient_hooks_run_when_present():
    calls = []
    runtime._unshard_grads(SimpleNamespace(unshard_grad=lambda: calls.append("up")))
    runtime._reshard_grads(SimpleNamespace(reshard_grad=lambda: calls.append("down")))

    assert calls == ["up", "down"]


def test_gradient_hooks_ignore_missing_handles():
    runtime._unshard_grads(None)
    runtime._reshard_grads(None)

    runtime._unshard_grads(SimpleNamespace())
    runtime._reshard_grads(SimpleNamespace())


# --- forward hooks ---------------------------------------------------------

def test_pre_forward_returns_early_for_a_backward_handle():
    state = SimpleNamespace(_training_state=TrainingState.IDLE)
    handle = SimpleNamespace(_training_state=HandleTrainingState.BACKWARD_PRE)

    assert runtime._pre_forward(state, handle, None, None, "a", "k") == ("a", "k")


def test_pre_forward_records_order_with_a_fallback_signature():
    recorded = []

    def record(*args):
        recorded.append(args)
        if len(args) > 1:
            raise TypeError("only one argument")

    state = SimpleNamespace(
        _training_state=TrainingState.IDLE,
        _exec_order_data=SimpleNamespace(record_pre_forward=record),
    )
    handle = SimpleNamespace(_training_state=HandleTrainingState.IDLE)

    runtime._pre_forward(state, handle, None, SimpleNamespace(training=True), "a", "k")

    assert len(recorded) == 2
    assert recorded[-1] == (handle,)


def test_pre_forward_marks_both_training_states(monkeypatch):
    patch(
        monkeypatch,
        _unshard=lambda *args: None,
        _register_post_backward_hook=lambda *args: None,
        _register_post_backward_reshard_only_hook=lambda *args: None,
    )
    state = SimpleNamespace(_training_state=TrainingState.IDLE)
    handle = SimpleNamespace(_training_state=HandleTrainingState.IDLE)

    runtime._pre_forward(state, handle, None, SimpleNamespace(), (), {})

    assert state._training_state is TrainingState.FORWARD_BACKWARD
    assert handle._training_state is HandleTrainingState.FORWARD


def test_pre_forward_runs_a_custom_unshard(monkeypatch):
    calls = []
    patch(
        monkeypatch,
        _unshard=lambda *args: calls.append("default"),
        _register_post_backward_hook=lambda *args: None,
        _register_post_backward_reshard_only_hook=lambda *args: None,
    )
    state = SimpleNamespace(_training_state=TrainingState.IDLE)
    handle = SimpleNamespace(_training_state=HandleTrainingState.IDLE)

    runtime._pre_forward(
        state, handle, lambda s, h: calls.append("custom"), SimpleNamespace(), (), {}
    )

    assert calls == ["custom"]


def test_pre_forward_falls_back_to_the_default_unshard(monkeypatch):
    calls = []
    patch(
        monkeypatch,
        _unshard=lambda s, h: calls.append("default"),
        _register_post_backward_hook=lambda *args: None,
        _register_post_backward_reshard_only_hook=lambda *args: None,
    )
    state = SimpleNamespace(_training_state=TrainingState.IDLE)
    handle = SimpleNamespace(_training_state=HandleTrainingState.IDLE)

    runtime._pre_forward(state, handle, None, SimpleNamespace(), (), {})

    assert calls == ["default"]


def test_pre_forward_allocates_a_cpu_gradient_for_offload(monkeypatch):
    patch(
        monkeypatch,
        _unshard=lambda *args: None,
        _register_post_backward_hook=lambda *args: None,
        _register_post_backward_reshard_only_hook=lambda *args: None,
    )
    flat_param = tp.zeros(3)
    handle = SimpleNamespace(
        _training_state=HandleTrainingState.IDLE,
        _offload_params=True,
        flat_param=flat_param,
    )
    state = SimpleNamespace(_training_state=TrainingState.IDLE)

    runtime._pre_forward(state, handle, None, SimpleNamespace(), (), {})

    assert flat_param._cpu_grad.device.type == "cpu"


def test_pre_forward_keeps_an_existing_cpu_gradient(monkeypatch):
    patch(
        monkeypatch,
        _unshard=lambda *args: None,
        _register_post_backward_hook=lambda *args: None,
        _register_post_backward_reshard_only_hook=lambda *args: None,
    )
    existing = tp.ones(3)
    flat_param = tp.zeros(3)
    flat_param._cpu_grad = existing
    handle = SimpleNamespace(
        _training_state=HandleTrainingState.IDLE,
        _offload_params=True,
        flat_param=flat_param,
    )

    runtime._pre_forward(
        SimpleNamespace(_training_state=TrainingState.IDLE),
        handle,
        None,
        SimpleNamespace(),
        (),
        {},
    )

    assert flat_param._cpu_grad is existing


def test_pre_forward_casts_inputs(monkeypatch):
    calls = []
    patch(
        monkeypatch,
        _unshard=lambda *args: None,
        _register_post_backward_hook=lambda *args: None,
        _register_post_backward_reshard_only_hook=lambda *args: None,
    )
    state = SimpleNamespace(
        _training_state=TrainingState.IDLE,
        _cast_forward_inputs=lambda args, kwargs: (calls.append(1) or ("A", "K")),
        mixed_precision=SimpleNamespace(cast_forward_inputs=True),
    )
    handle = SimpleNamespace(_training_state=HandleTrainingState.IDLE)

    assert runtime._pre_forward(state, handle, None, SimpleNamespace(), "a", "k") == (
        "A",
        "K",
    )


def test_pre_forward_respects_a_callable_full_precision_flag(monkeypatch):
    calls = []
    patch(
        monkeypatch,
        _unshard=lambda *args: None,
        _register_post_backward_hook=lambda *args: None,
        _register_post_backward_reshard_only_hook=lambda *args: None,
    )
    state = SimpleNamespace(
        _training_state=TrainingState.IDLE,
        _cast_forward_inputs=lambda args, kwargs: (calls.append(1) or ("A", "K")),
        mixed_precision=SimpleNamespace(cast_forward_inputs=True),
    )
    handle = SimpleNamespace(
        _training_state=HandleTrainingState.IDLE,
        _force_full_precision=lambda: True,
    )

    assert runtime._pre_forward(state, handle, None, SimpleNamespace(), "a", "k") == (
        "a",
        "k",
    )
    assert calls == []


def test_pre_forward_respects_the_policy_switch(monkeypatch):
    calls = []
    patch(
        monkeypatch,
        _unshard=lambda *args: None,
        _register_post_backward_hook=lambda *args: None,
        _register_post_backward_reshard_only_hook=lambda *args: None,
    )
    state = SimpleNamespace(
        _training_state=TrainingState.IDLE,
        _cast_forward_inputs=lambda args, kwargs: (calls.append(1) or ("A", "K")),
        mixed_precision=SimpleNamespace(cast_forward_inputs=False),
    )
    handle = SimpleNamespace(_training_state=HandleTrainingState.IDLE)

    assert runtime._pre_forward(state, handle, None, SimpleNamespace(), "a", "k") == (
        "a",
        "k",
    )


def test_pre_forward_without_a_caster_leaves_inputs(monkeypatch):
    patch(
        monkeypatch,
        _unshard=lambda *args: None,
        _register_post_backward_hook=lambda *args: None,
        _register_post_backward_reshard_only_hook=lambda *args: None,
    )
    state = SimpleNamespace(_training_state=TrainingState.IDLE)
    handle = SimpleNamespace(_training_state=HandleTrainingState.IDLE)

    assert runtime._pre_forward(state, handle, None, SimpleNamespace(), "a", "k") == (
        "a",
        "k",
    )


# --- forward pre-unshard ---------------------------------------------------

def test_pre_forward_unshard_ignores_missing_handle():
    assert runtime._pre_forward_unshard(SimpleNamespace(), None) is None


def test_pre_forward_unshard_unshards_a_new_handle(monkeypatch):
    calls = []
    patch(
        monkeypatch,
        _unshard=lambda s, h: calls.append("unshard"),
        _prefetch_handle=lambda s, h, mode: None,
    )
    handle = SimpleNamespace(_prefetched=False)

    runtime._pre_forward_unshard(SimpleNamespace(_device_handle=None), handle)

    assert calls == ["unshard"]
    assert handle._needs_pre_forward_unshard is False


def test_pre_forward_unshard_skips_a_prefetched_handle(monkeypatch):
    calls = []
    patch(
        monkeypatch,
        _unshard=lambda *args: calls.append("unshard"),
        _prefetch_handle=lambda *args: None,
    )
    handle = SimpleNamespace(_prefetched=True)

    runtime._pre_forward_unshard(SimpleNamespace(_device_handle=None), handle)

    assert calls == []
    assert handle._prefetched is False


def test_pre_forward_unshard_waits_for_the_unshard_event(monkeypatch):
    patch(monkeypatch, _prefetch_handle=lambda *args: None)
    current = Stream("current")
    state = SimpleNamespace(
        _device_handle=SimpleNamespace(current_stream=lambda: current),
        _unshard_event="event",
    )
    handle = SimpleNamespace(_prefetched=True)

    runtime._pre_forward_unshard(state, handle)

    assert current.events == ["event"]
    assert state._unshard_event is None


def test_pre_forward_unshard_falls_back_to_stream_waiting(monkeypatch):
    patch(monkeypatch, _prefetch_handle=lambda *args: None)
    current = Stream("current")
    state = SimpleNamespace(
        _device_handle=SimpleNamespace(current_stream=lambda: current),
        _unshard_event=None,
        _unshard_stream="unshard",
    )
    handle = SimpleNamespace(_prefetched=True)

    runtime._pre_forward_unshard(state, handle)

    assert current.waits == ["unshard"]


# --- post forward ----------------------------------------------------------

def test_post_forward_returns_early_for_a_backward_handle():
    state = SimpleNamespace(_training_state=TrainingState.FORWARD_BACKWARD)
    handle = SimpleNamespace(_training_state=HandleTrainingState.BACKWARD_PRE)

    assert runtime._post_forward(state, handle, None, None, None, "out") == "out"


def test_post_forward_records_and_reshards(monkeypatch):
    calls = []
    patch(
        monkeypatch,
        _register_pre_backward_hooks=lambda *args: "hooked",
    )
    state = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD,
        _exec_order_data=SimpleNamespace(record_post_forward=calls.append),
    )
    handle = SimpleNamespace(_training_state=HandleTrainingState.FORWARD)

    result = runtime._post_forward(
        state, handle, lambda s, h: calls.append("reshard"), None, None, "out"
    )

    assert result == "hooked"
    assert calls == [handle, "reshard"]
    assert state._training_state is TrainingState.IDLE
    assert handle._training_state is HandleTrainingState.IDLE


def test_post_forward_reshards_by_default(monkeypatch):
    calls = []
    patch(monkeypatch, _reshard=lambda s, h: calls.append(h))
    state = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD,
        _reshard_after_forward=True,
    )
    handle = SimpleNamespace(_training_state=HandleTrainingState.FORWARD)

    runtime._post_forward(state, handle, None, None, None, "out")

    assert calls == [handle]


def test_post_forward_skips_the_default_reshard_when_disabled(monkeypatch):
    calls = []
    patch(monkeypatch, _reshard=lambda s, h: calls.append(h))
    state = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD,
        _reshard_after_forward=False,
    )
    handle = SimpleNamespace(_training_state=HandleTrainingState.FORWARD)

    runtime._post_forward(state, handle, None, None, None, "out")

    assert calls == []


def test_post_forward_reshard_frees_a_non_root_full_shard(monkeypatch):
    calls = []
    patch(monkeypatch, _reshard=lambda s, h, free: calls.append(free))
    handle = SimpleNamespace(_sharding_strategy=Strategy.FULL_SHARD)

    runtime._post_forward_reshard(SimpleNamespace(_is_root=False), handle)

    assert calls == [True]


@pytest.mark.parametrize("strategy", [Strategy.HYBRID_SHARD, Strategy._HYBRID_SHARD_ZERO2])
def test_post_forward_reshard_frees_hybrid_strategies(monkeypatch, strategy):
    calls = []
    patch(monkeypatch, _reshard=lambda s, h, free: calls.append(free))
    handle = SimpleNamespace(_sharding_strategy=strategy)

    runtime._post_forward_reshard(SimpleNamespace(_is_root=False), handle)

    assert calls == [True]


def test_post_forward_reshard_keeps_root_buffers(monkeypatch):
    calls = []
    patch(monkeypatch, _reshard=lambda s, h, free: calls.append(free))
    handle = SimpleNamespace(_sharding_strategy=Strategy.FULL_SHARD)

    runtime._post_forward_reshard(SimpleNamespace(_is_root=True), handle)

    assert calls == [False]


def test_post_forward_reshard_does_not_free_unsharded_strategies(monkeypatch):
    calls = []
    patch(monkeypatch, _reshard=lambda s, h, free: calls.append(free))
    handle = SimpleNamespace(_sharding_strategy=Strategy.SHARD_GRAD_OP)

    runtime._post_forward_reshard(SimpleNamespace(_is_root=False), handle)

    assert calls == [False]


def test_post_forward_reshard_ignores_missing_handles():
    runtime._post_forward_reshard(SimpleNamespace(), None)


# --- root pre forward ------------------------------------------------------

def test_root_pre_forward_casts_inputs_for_a_non_root(monkeypatch):
    patch(monkeypatch, _lazy_init=lambda s, m: s)

    assert runtime._root_pre_forward(
        SimpleNamespace(_is_root=False), SimpleNamespace(training=True), ("a",), {}
    ) == (("a",), {})


def test_root_pre_forward_marks_forward_state(monkeypatch):
    patch(monkeypatch, _lazy_init=lambda s, m: s)
    state = SimpleNamespace(
        _is_root=True,
        _handle=None,
        _all_handles=[],
        _needs_buffer_dtype_restore_check=False,
        _device_handle=None,
    )

    runtime._root_pre_forward(
        state, SimpleNamespace(training=True, named_buffers=lambda: []), ("a",), {}
    )

    assert state._training_state is TrainingState.FORWARD


def test_root_pre_forward_waits_for_both_streams(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _lazy_init=lambda s, m: s,
        _wait_for_computation_stream=lambda current, unshard, pre: recorded.append(
            (current, unshard, pre)
        ),
    )
    state = SimpleNamespace(
        _is_root=True,
        _handle=None,
        _all_handles=[],
        _device_handle=SimpleNamespace(current_stream=lambda: "current"),
        _unshard_stream="unshard",
        _pre_unshard_stream="pre",
        _needs_buffer_dtype_restore_check=False,
    )

    runtime._root_pre_forward(
        state, SimpleNamespace(training=True, named_buffers=lambda: []), (), {}
    )

    assert recorded == [("current", "unshard", "pre")]


def test_root_pre_forward_sets_prefetch_flags(monkeypatch):
    patch(monkeypatch, _lazy_init=lambda s, m: s)
    first = SimpleNamespace()
    second = SimpleNamespace()
    state = SimpleNamespace(
        _is_root=True,
        _handle=None,
        _all_handles=[first, second],
        forward_prefetch=True,
        _device_handle=None,
        _needs_buffer_dtype_restore_check=False,
    )

    runtime._root_pre_forward(
        state, SimpleNamespace(training=True, named_buffers=lambda: []), (), {}
    )

    assert first._needs_pre_forward_unshard is True
    assert first._prefetched is False
    assert second._needs_pre_forward_unshard is True


def test_root_pre_forward_restores_buffer_dtypes(monkeypatch):
    patch(monkeypatch, _lazy_init=lambda s, m: s)
    module = tp.nn.Module()
    module.register_buffer("weight", tp.zeros(2, dtype=tp.float16))
    state = SimpleNamespace(
        _is_root=True,
        _handle=SimpleNamespace(_force_full_precision=False),
        _all_handles=[],
        _needs_buffer_dtype_restore_check=True,
        mixed_precision=SimpleNamespace(buffer_dtype=tp.float32),
        _ignored_buffer_names=set(),
        _device_handle=None,
    )

    runtime._root_pre_forward(state, module, ("a",), {})

    assert module.weight.dtype == tp.float32
    assert state._needs_buffer_dtype_restore_check is False


def test_root_pre_forward_casts_buffers_for_full_precision(monkeypatch):
    patch(monkeypatch, _lazy_init=lambda s, m: s)
    recorded = []
    buffer = tp.zeros(2, dtype=tp.float16)
    module = SimpleNamespace(
        training=True,
        named_buffers=lambda: [("weight", buffer)],
    )
    state = SimpleNamespace(
        _is_root=True,
        _handle=None,
        _all_handles=[SimpleNamespace(_force_full_precision=True)],
        _buffer_name_to_orig_dtype={"weight": tp.float32},
        _needs_buffer_dtype_restore_check=False,
        _device_handle=None,
    )
    patch(
        monkeypatch,
        _cast_buffers_to_dtype_and_device=lambda buffers, dtypes, device: recorded.append(
            (dtypes, device)
        ),
    )

    runtime._root_pre_forward(state, module, (), {})

    assert recorded == [([tp.float32], None)]
    assert state._needs_buffer_dtype_restore_check is True


def test_root_pre_forward_uses_single_handles_when_needed(monkeypatch):
    patch(monkeypatch, _lazy_init=lambda s, m: s)
    handle = SimpleNamespace()
    state = SimpleNamespace(
        _is_root=True,
        _handle=None,
        _all_handles=[],
        _handles=[handle],
        forward_prefetch=True,
        _device_handle=None,
        _needs_buffer_dtype_restore_check=False,
    )

    runtime._root_pre_forward(
        state, SimpleNamespace(training=True, named_buffers=lambda: []), (), {}
    )

    assert handle._needs_pre_forward_unshard is True


# --- root input casting ----------------------------------------------------

def test_root_cast_forward_input_casts_floating_values():
    state = SimpleNamespace(
        mixed_precision=SimpleNamespace(param_dtype=tp.float64, cast_root_forward_inputs=True),
        _handle=SimpleNamespace(_force_full_precision=False),
    )

    args, _ = runtime._root_cast_forward_input(
        state,
        SimpleNamespace(training=True),
        (tp.ones(2, dtype=tp.float32), tp.ones(2, dtype=tp.int64)),
        {},
    )

    assert args[0].dtype == tp.float64
    assert args[1].dtype == tp.int64


def test_root_cast_forward_input_reads_the_alternate_policy():
    state = SimpleNamespace(
        _mp_policy=SimpleNamespace(param_dtype=tp.float64, cast_root_forward_inputs=True),
        _handle=SimpleNamespace(_force_full_precision=False),
    )

    args, _ = runtime._root_cast_forward_input(
        state, SimpleNamespace(training=True), (tp.ones(2, dtype=tp.float32),), {}
    )

    assert args[0].dtype == tp.float64


def test_root_cast_forward_input_prefers_a_custom_caster():
    calls = []
    state = SimpleNamespace(
        mixed_precision=SimpleNamespace(param_dtype=tp.float64, cast_root_forward_inputs=True),
        _handle=SimpleNamespace(_force_full_precision=False),
        _cast_forward_inputs=lambda args, kwargs: (
            calls.append(1) or ("A", "K")
        ),
    )

    assert runtime._root_cast_forward_input(
        state, SimpleNamespace(training=True), "a", "k"
    ) == ("A", "K")
    assert calls == [1]


def test_root_cast_forward_input_skips_when_disabled():
    state = SimpleNamespace(
        mixed_precision=SimpleNamespace(param_dtype=tp.float64, cast_root_forward_inputs=False),
        _handle=SimpleNamespace(_force_full_precision=False),
    )

    assert runtime._root_cast_forward_input(
        state, SimpleNamespace(training=True), ("a",), {}
    ) == (("a",), {})


def test_root_cast_forward_input_skips_eval_when_configured():
    state = SimpleNamespace(
        mixed_precision=SimpleNamespace(param_dtype=tp.float64, cast_root_forward_inputs=True),
        _handle=SimpleNamespace(_force_full_precision=False),
        _use_full_prec_in_eval=True,
    )

    assert runtime._root_cast_forward_input(
        state, SimpleNamespace(training=False), ("a",), {}
    ) == (("a",), {})


def test_root_cast_forward_input_respects_full_precision_handles():
    state = SimpleNamespace(
        mixed_precision=SimpleNamespace(param_dtype=tp.float64, cast_root_forward_inputs=True),
        _handle=SimpleNamespace(_force_full_precision=True),
    )

    assert runtime._root_cast_forward_input(
        state, SimpleNamespace(training=True), ("a",), {}
    ) == (("a",), {})


def test_root_cast_forward_input_without_a_dtype_leaves_inputs():
    state = SimpleNamespace(
        mixed_precision=SimpleNamespace(cast_root_forward_inputs=True),
        _handle=SimpleNamespace(_force_full_precision=False),
    )

    assert runtime._root_cast_forward_input(
        state, SimpleNamespace(training=True), ("a",), {}
    ) == (("a",), {})


# --- pre backward ----------------------------------------------------------

def test_pre_backward_returns_early_for_a_consumed_handle():
    handle = SimpleNamespace(_ran_pre_backward_hook=True)

    assert runtime._pre_backward_hook(SimpleNamespace(), None, handle, "g") == "g"


def test_pre_backward_registers_root_callback_and_resets_grad_info(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _register_post_backward_final_callback=lambda s, m: recorded.append("callback"),
        _reset_flat_param_grad_info_if_needed=lambda handles: recorded.append("reset"),
    )
    state = SimpleNamespace(_is_root=True, _post_backward_callback_queued=False, _all_handles=[])

    runtime._pre_backward_hook(state, None, None, "g")

    assert recorded == ["callback", "reset"]
    assert state._training_state is TrainingState.FORWARD_BACKWARD


def test_pre_backward_allows_forward_backward_state(monkeypatch):
    patch(
        monkeypatch,
        _unshard=lambda *args: None,
        _prefetch_handle=lambda *args: None,
    )
    handle = SimpleNamespace(
        _ran_pre_backward_hook=False,
        _needs_pre_backward_unshard=False,
        prepare_gradient_for_backward=lambda: None,
    )
    state = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD,
        _is_root=False,
    )

    runtime._pre_backward_hook(state, None, handle, "g")

    assert handle._training_state is HandleTrainingState.BACKWARD_PRE
    assert handle._ran_pre_backward_hook is True


def test_pre_backward_rejects_other_states(monkeypatch):
    patch(monkeypatch, _prefetch_handle=lambda *args: None)
    handle = SimpleNamespace(
        _ran_pre_backward_hook=False,
        _needs_pre_backward_unshard=False,
        prepare_gradient_for_backward=lambda: None,
    )
    state = SimpleNamespace(_training_state="other", _is_root=False)

    with pytest.raises(ValueError):
        runtime._pre_backward_hook(state, None, handle, "g")


def test_pre_backward_uses_state_callback_without_a_handle():
    state = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD,
        _is_root=False,
        _pre_backward=lambda grad: grad + 1,
    )

    result = runtime._pre_backward_hook(
        state, None, None, tp.ones(1)
    )

    assert result.tolist() == [2.0]


def test_pre_backward_unshards_and_waits_for_the_stream(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _unshard=lambda *args: recorded.append("unshard"),
        _prefetch_handle=lambda *args: recorded.append("prefetch"),
    )
    current = Stream("current")
    handle = SimpleNamespace(
        _ran_pre_backward_hook=False,
        _needs_pre_backward_unshard=True,
        _prefetched=False,
        prepare_gradient_for_backward=lambda: recorded.append("prepare"),
    )
    state = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD,
        _is_root=False,
        _device_handle=SimpleNamespace(current_stream=lambda: current),
        _unshard_stream="unshard-stream",
    )

    runtime._pre_backward_hook(state, None, handle, "g")

    assert recorded == ["unshard", "prefetch", "prepare"]
    assert current.waits == ["unshard-stream"]
    assert handle._needs_pre_backward_unshard is False


def test_pre_backward_skips_unshard_when_prefetched(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _unshard=lambda *args: recorded.append("unshard"),
        _prefetch_handle=lambda *args: recorded.append("prefetch"),
    )
    handle = SimpleNamespace(
        _ran_pre_backward_hook=False,
        _needs_pre_backward_unshard=True,
        _prefetched=True,
        prepare_gradient_for_backward=lambda: None,
    )
    state = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD,
        _is_root=False,
        _device_handle=None,
    )

    runtime._pre_backward_hook(state, None, handle, "g")

    assert recorded == ["prefetch"]


# --- post backward ---------------------------------------------------------

def test_post_backward_hook_ignores_missing_handles():
    runtime._post_backward_hook(SimpleNamespace(), None, None)


def test_post_backward_hook_ignores_missing_flat_parameters():
    runtime._post_backward_hook(SimpleNamespace(), SimpleNamespace(flat_param=None), None)


def test_post_backward_hook_requires_backward_training_state():
    flat_param = tp.zeros(2)
    flat_param.grad = tp.ones(2)
    handle = SimpleNamespace(
        flat_param=flat_param, _training_state=HandleTrainingState.BACKWARD_PRE
    )

    with pytest.raises(ValueError):
        runtime._post_backward_hook(
            SimpleNamespace(_training_state=TrainingState.IDLE), handle, flat_param
        )


def test_post_backward_hook_rejects_invalid_handle_states():
    flat_param = tp.zeros(2)
    flat_param.grad = tp.ones(2)
    handle = SimpleNamespace(
        flat_param=flat_param, _training_state=HandleTrainingState.IDLE
    )

    with pytest.raises(AssertionError, match="invalid handle state"):
        runtime._post_backward_hook(
            SimpleNamespace(_training_state=TrainingState.FORWARD_BACKWARD),
            handle,
            flat_param,
        )


def test_post_backward_hook_marks_a_missing_gradient():
    flat_param = tp.zeros(2)
    handle = SimpleNamespace(
        flat_param=flat_param, _training_state=HandleTrainingState.BACKWARD_PRE
    )

    runtime._post_backward_hook(
        SimpleNamespace(_training_state=TrainingState.FORWARD_BACKWARD),
        handle,
        flat_param,
    )

    assert flat_param._post_backward_called is True
    assert handle._training_state is HandleTrainingState.BACKWARD_POST


def test_post_backward_hook_rejects_higher_order_gradients():
    flat_param = tp.ones(2)
    flat_param.grad = tp.ones(2, requires_grad=True)
    handle = SimpleNamespace(
        flat_param=flat_param, _training_state=HandleTrainingState.BACKWARD_PRE
    )

    with pytest.raises(RuntimeError, match="gradients of gradients"):
        runtime._post_backward_hook(
            SimpleNamespace(_training_state=TrainingState.FORWARD_BACKWARD),
            handle,
            flat_param,
        )


def test_post_backward_hook_uses_views_when_sync_is_disabled(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _post_backward_reshard=lambda *args: recorded.append("reshard"),
        _post_backward_use_sharded_grad_views=lambda h: recorded.append("views"),
    )
    flat_param = tp.zeros(2)
    flat_param.grad = tp.ones(2)
    handle = SimpleNamespace(
        flat_param=flat_param, _training_state=HandleTrainingState.BACKWARD_PRE
    )
    state = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD, _sync_gradients=False
    )

    runtime._post_backward_hook(state, handle, flat_param)

    assert recorded == ["reshard", "views"]


def test_post_backward_hook_reduces_sharded_gradients(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _post_backward_reshard=lambda *args: recorded.append("reshard"),
        _reduce_grad=lambda s, h: recorded.append("reduce"),
    )
    flat_param = tp.zeros(2)
    flat_param.grad = tp.ones(2)
    handle = SimpleNamespace(
        flat_param=flat_param,
        _training_state=HandleTrainingState.BACKWARD_PRE,
        uses_sharded_strategy=True,
    )
    state = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD, _sync_gradients=True
    )

    runtime._post_backward_hook(state, handle, flat_param)

    assert recorded == ["reshard", "reduce"]


def test_post_backward_hook_reduces_unsharded_gradients(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _post_backward_reshard=lambda *args: recorded.append("reshard"),
        _reduce_grad_no_shard=lambda s, h: recorded.append("reduce"),
    )
    flat_param = tp.zeros(2)
    flat_param.grad = tp.ones(2)
    handle = SimpleNamespace(
        flat_param=flat_param,
        _training_state=HandleTrainingState.BACKWARD_PRE,
        uses_sharded_strategy=False,
    )
    state = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD, _sync_gradients=True
    )

    runtime._post_backward_hook(state, handle, flat_param)

    assert recorded == ["reshard", "reduce"]


def test_post_backward_hook_casts_gradients_to_the_reduce_dtype(monkeypatch):
    patch(
        monkeypatch,
        _post_backward_reshard=lambda *args: None,
        _reduce_grad_no_shard=lambda s, h: None,
    )
    flat_param = tp.zeros(2)
    flat_param.grad = tp.ones(2, dtype=tp.float64)
    handle = SimpleNamespace(
        flat_param=flat_param,
        _training_state=HandleTrainingState.BACKWARD_PRE,
        uses_sharded_strategy=False,
        _reduce_dtype=tp.float32,
    )
    state = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD, _sync_gradients=True
    )

    runtime._post_backward_hook(state, handle, flat_param)

    assert flat_param.grad.dtype == tp.float32


def test_post_backward_hook_keeps_dtype_with_a_communication_hook(monkeypatch):
    patch(
        monkeypatch,
        _post_backward_reshard=lambda *args: None,
        _reduce_grad_no_shard=lambda s, h: None,
    )
    flat_param = tp.zeros(2)
    flat_param.grad = tp.ones(2, dtype=tp.float64)
    handle = SimpleNamespace(
        flat_param=flat_param,
        _training_state=HandleTrainingState.BACKWARD_PRE,
        uses_sharded_strategy=False,
        _reduce_dtype=tp.float32,
    )
    state = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD,
        _sync_gradients=True,
        _comm_hook=lambda *args: None,
    )

    runtime._post_backward_hook(state, handle, flat_param)

    assert flat_param.grad.dtype == tp.float64


def test_post_backward_reshard_only_sets_states():
    state = SimpleNamespace()
    handle = SimpleNamespace(uses_sharded_strategy=False)

    runtime._post_backward_reshard_only_hook(state, handle)

    assert state._training_state is TrainingState.FORWARD_BACKWARD
    assert handle._training_state is HandleTrainingState.BACKWARD_POST


def test_post_backward_reshard_only_tolerates_missing_handles(monkeypatch):
    patch(monkeypatch, _post_backward_reshard=lambda *args: None)

    runtime._post_backward_reshard_only_hook(SimpleNamespace(), None)


# --- freeing decisions -----------------------------------------------------

def test_freeing_is_disabled_without_a_handle():
    assert runtime._should_free_in_backward(SimpleNamespace(), None) is False


def test_freeing_is_disabled_for_unsharded_handles():
    handle = SimpleNamespace(uses_sharded_strategy=False)

    assert runtime._should_free_in_backward(SimpleNamespace(), handle) is False


def test_freeing_follows_gradient_sync():
    handle = SimpleNamespace(
        uses_sharded_strategy=True, _sharding_strategy=Strategy.SHARD_GRAD_OP
    )

    assert runtime._should_free_in_backward(
        SimpleNamespace(_sync_gradients=True), handle
    ) is True
    assert runtime._should_free_in_backward(
        SimpleNamespace(_sync_gradients=False), handle
    ) is False


@pytest.mark.parametrize(
    "strategy", [Strategy.FULL_SHARD, Strategy.HYBRID_SHARD, Strategy._HYBRID_SHARD_ZERO2]
)
def test_freeing_ignores_sync_for_fully_sharded_strategies(strategy):
    handle = SimpleNamespace(uses_sharded_strategy=True, _sharding_strategy=strategy)

    assert runtime._should_free_in_backward(
        SimpleNamespace(_sync_gradients=False), handle
    ) is True


def test_freeing_accepts_the_alternate_sync_flag():
    handle = SimpleNamespace(
        uses_sharded_strategy=True, _sharding_strategy=Strategy.SHARD_GRAD_OP
    )

    assert runtime._should_free_in_backward(
        SimpleNamespace(_requires_gradient_sync=False), handle
    ) is False


# --- gradient reduction ----------------------------------------------------

def test_reduce_grad_without_a_gradient_is_a_noop():
    handle = SimpleNamespace(flat_param=tp.zeros(2))

    assert runtime._reduce_grad(SimpleNamespace(), handle) is None


def test_reduce_grad_slices_the_local_chunk_without_communication(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _accumulate_sharded_grad=lambda s, h, g: recorded.append(g) or g,
        _post_reduce_grad_callback=lambda *args: recorded.append("callback"),
    )
    patch_dist(monkeypatch, is_initialized=lambda: False)
    flat_param = tp.arange(6.0)
    flat_param.grad = tp.arange(6.0)
    handle = SimpleNamespace(
        flat_param=flat_param,
        world_size=1,
        process_group=None,
        _sharding_strategy=Strategy.SHARD_GRAD_OP,
    )
    state = SimpleNamespace(
        world_size=2,
        _gradient_predivide_factor=1.0,
        _gradient_postdivide_factor=1.0,
        _comm_hook=None,
        process_group=None,
        _handle=None,
    )

    result = runtime._reduce_grad(state, handle)

    assert result.tolist() == [0.0, 1.0, 2.0]
    assert recorded[-1] == "callback"


def test_reduce_grad_divides_by_both_factors(monkeypatch):
    patch(
        monkeypatch,
        _accumulate_sharded_grad=lambda s, h, g: g,
        _post_reduce_grad_callback=lambda *args: None,
    )
    patch_dist(monkeypatch, is_initialized=lambda: False)
    flat_param = tp.full((6,), 8.0)
    flat_param.grad = tp.full((6,), 8.0)
    handle = SimpleNamespace(
        flat_param=flat_param,
        world_size=1,
        process_group=None,
        _sharding_strategy=Strategy.SHARD_GRAD_OP,
    )
    state = SimpleNamespace(
        world_size=2,
        _gradient_predivide_factor=2.0,
        _gradient_postdivide_factor=2.0,
        _comm_hook=None,
        _handle=None,
    )

    result = runtime._reduce_grad(state, handle)

    assert result.tolist() == [2.0, 2.0, 2.0]


def test_reduce_grad_uses_reduce_scatter_when_distributed(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _accumulate_sharded_grad=lambda s, h, g: g,
        _post_reduce_grad_callback=lambda *args: None,
    )
    patch_dist(
        monkeypatch,
        is_initialized=lambda: True,
        reduce_scatter_single=lambda out, inp, group: recorded.append(
            (out.numel(), inp.numel(), group)
        )
        or out.copy_(inp.reshape(-1)[: out.numel()]),
    )
    flat_param = tp.arange(6.0)
    flat_param.grad = tp.arange(6.0)
    handle = SimpleNamespace(
        flat_param=flat_param,
        world_size=2,
        process_group=None,
        _sharding_strategy=Strategy.SHARD_GRAD_OP,
    )
    state = SimpleNamespace(
        world_size=2,
        _gradient_predivide_factor=1.0,
        _gradient_postdivide_factor=1.0,
        _comm_hook=None,
        process_group="group",
        _handle=SimpleNamespace(world_size=2),
    )

    result = runtime._reduce_grad(state, handle)

    assert result.tolist() == [0.0, 1.0, 2.0]
    assert recorded == [(3, 6, "group")]


def test_reduce_grad_delegates_to_a_communication_hook(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _accumulate_sharded_grad=lambda s, h, g: g,
        _post_reduce_grad_callback=lambda *args: None,
    )
    flat_param = tp.arange(4.0)
    flat_param.grad = tp.arange(4.0)
    handle = SimpleNamespace(
        flat_param=flat_param,
        world_size=1,
        process_group=None,
        _sharding_strategy=Strategy.SHARD_GRAD_OP,
    )
    state = SimpleNamespace(
        world_size=1,
        _gradient_predivide_factor=1.0,
        _gradient_postdivide_factor=1.0,
        _comm_hook=lambda hook_state, padded, sharded: recorded.append(
            (hook_state, padded.tolist(), sharded.numel())
        ),
        _comm_hook_state="hook-state",
        _handle=SimpleNamespace(world_size=1),
    )

    runtime._reduce_grad(state, handle)

    assert recorded == [("hook-state", [0.0, 1.0, 2.0, 3.0], 4)]


def test_reduce_grad_all_reduces_hybrid_shards(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _accumulate_sharded_grad=lambda s, h, g: g,
        _post_reduce_grad_callback=lambda *args: None,
    )
    patch_dist(
        monkeypatch,
        is_initialized=lambda: False,
        all_reduce=lambda grad, group: recorded.append(group),
    )
    flat_param = tp.arange(4.0)
    flat_param.grad = tp.arange(4.0)
    handle = SimpleNamespace(
        flat_param=flat_param,
        world_size=1,
        process_group=None,
        _sharding_strategy=Strategy.HYBRID_SHARD,
    )
    state = SimpleNamespace(
        world_size=1,
        _gradient_predivide_factor=1.0,
        _gradient_postdivide_factor=1.0,
        _comm_hook=None,
        _inter_node_pg="inter",
        _handle=SimpleNamespace(world_size=1),
    )

    runtime._reduce_grad(state, handle)

    assert recorded == ["inter"]


def test_reduce_grad_skips_hybrid_reduction_without_a_group(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _accumulate_sharded_grad=lambda s, h, g: g,
        _post_reduce_grad_callback=lambda *args: None,
    )
    patch_dist(
        monkeypatch,
        is_initialized=lambda: False,
        all_reduce=lambda *args, **kwargs: recorded.append(True),
    )
    flat_param = tp.arange(4.0)
    flat_param.grad = tp.arange(4.0)
    handle = SimpleNamespace(
        flat_param=flat_param,
        world_size=1,
        process_group=None,
        _sharding_strategy=Strategy.HYBRID_SHARD,
    )
    state = SimpleNamespace(
        world_size=1,
        _gradient_predivide_factor=1.0,
        _gradient_postdivide_factor=1.0,
        _comm_hook=None,
        _inter_node_pg=None,
        _handle=SimpleNamespace(world_size=1),
    )

    runtime._reduce_grad(state, handle)

    assert recorded == []


def test_reduce_scatter_tensors_pad_to_equal_chunks():
    flat = tp.arange(6.0)
    state = SimpleNamespace(world_size=4, _handle=None)

    padded, sharded = runtime._get_reduce_scatter_tensors(state, flat)

    assert padded.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0]
    assert sharded.numel() == 2


def test_reduce_scatter_tensors_prefer_the_handle_world_size():
    flat = tp.arange(6.0)
    state = SimpleNamespace(world_size=2, _handle=SimpleNamespace(world_size=3))

    padded, sharded = runtime._get_reduce_scatter_tensors(state, flat)

    assert padded.numel() == 6
    assert sharded.numel() == 2


def test_accumulate_sharded_grad_starts_a_buffer():
    flat_param = tp.zeros(2)
    handle = SimpleNamespace(flat_param=flat_param)

    result = runtime._accumulate_sharded_grad(
        SimpleNamespace(), handle, tp.ones(2)
    )

    assert result is flat_param._saved_grad_shard
    assert result.tolist() == [1.0, 1.0]


def test_accumulate_sharded_grad_adds_to_an_existing_buffer():
    flat_param = tp.zeros(2)
    flat_param._saved_grad_shard = tp.full((2,), 2.0)
    handle = SimpleNamespace(flat_param=flat_param)

    result = runtime._accumulate_sharded_grad(
        SimpleNamespace(), handle, tp.ones(2)
    )

    assert result.tolist() == [3.0, 3.0]


def test_accumulate_sharded_grad_rejects_mismatched_shapes():
    flat_param = tp.zeros(2)
    flat_param._saved_grad_shard = tp.zeros(3)
    handle = SimpleNamespace(flat_param=flat_param)

    with pytest.raises(ValueError, match="shape mismatch"):
        runtime._accumulate_sharded_grad(
            SimpleNamespace(), handle, tp.ones(2)
        )


def test_accumulate_sharded_grad_rejects_mismatched_devices():
    flat_param = tp.zeros(2)
    flat_param._saved_grad_shard = SimpleNamespace(
        shape=(2,),
        device="cpu",
        dtype=flat_param.dtype,
        __add__=lambda self, other: self,
    )
    handle = SimpleNamespace(flat_param=flat_param)

    with pytest.raises(ValueError, match="device mismatch"):
        runtime._accumulate_sharded_grad(
            SimpleNamespace(),
            handle,
            SimpleNamespace(shape=(2,), device="cuda", dtype=flat_param.dtype),
        )


def test_reduce_grad_without_sharding_returns_missing_gradients():
    handle = SimpleNamespace(flat_param=tp.zeros(2))

    assert runtime._reduce_grad_no_shard(SimpleNamespace(), handle) is None


def test_reduce_grad_without_sharding_keeps_local_gradients(monkeypatch):
    patch_dist(monkeypatch, is_initialized=lambda: False)
    flat_param = tp.arange(4.0)
    flat_param.grad = tp.arange(4.0)
    handle = SimpleNamespace(flat_param=flat_param, world_size=1, process_group=None)
    state = SimpleNamespace(
        _comm_hook=None,
        _gradient_predivide_factor=1.0,
        _gradient_postdivide_factor=1.0,
    )

    result = runtime._reduce_grad_no_shard(state, handle)

    assert result.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_reduce_grad_without_sharding_uses_the_hook(monkeypatch):
    recorded = []
    flat_param = tp.arange(4.0)
    flat_param.grad = tp.arange(4.0)
    handle = SimpleNamespace(flat_param=flat_param, world_size=1, process_group=None)
    state = SimpleNamespace(
        _comm_hook=lambda hook_state, grad: recorded.append(hook_state),
        _comm_hook_state="hook-state",
    )

    runtime._reduce_grad_no_shard(state, handle)

    assert recorded == ["hook-state"]


def test_reduce_grad_without_sharding_can_keep_low_precision(monkeypatch):
    patch_dist(monkeypatch, is_initialized=lambda: False)
    flat_param = tp.zeros(4, dtype=tp.float32)
    flat_param.grad = tp.ones(4, dtype=tp.float64)
    handle = SimpleNamespace(
        flat_param=flat_param,
        world_size=1,
        process_group=None,
        _keep_low_precision_grads=True,
    )

    runtime._reduce_grad_no_shard(SimpleNamespace(_comm_hook=None), handle)

    assert flat_param.grad.dtype == tp.float64


def test_post_reduce_callback_ignores_empty_gradients():
    runtime._post_reduce_grad_callback(SimpleNamespace(), SimpleNamespace(), None)


def test_post_reduce_callback_offloads_and_refreshes_views(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _offload_grad=lambda s, h, g: recorded.append(("offload", g)),
        _post_backward_use_sharded_grad_views=lambda h: recorded.append("views"),
    )

    runtime._post_reduce_grad_callback(
        SimpleNamespace(), SimpleNamespace(), "gradient"
    )

    assert recorded == [("offload", "gradient"), "views"]


# --- gradient offloading ---------------------------------------------------

def test_offload_grad_passes_through_without_offload():
    assert runtime._offload_grad(SimpleNamespace(), SimpleNamespace(), "gradient") == "gradient"


def test_offload_grad_creates_a_cpu_buffer():
    flat_param = tp.zeros(2)
    handle = SimpleNamespace(flat_param=flat_param, _offload_params=True)

    result = runtime._offload_grad(
        SimpleNamespace(), handle, tp.ones(2)
    )

    assert result is flat_param._cpu_grad
    assert result.tolist() == [1.0, 1.0]


def test_offload_grad_reuses_the_cpu_buffer():
    flat_param = tp.zeros(2)
    existing = tp.zeros(2)
    flat_param._cpu_grad = existing
    handle = SimpleNamespace(flat_param=flat_param, _offload_params=True)

    result = runtime._offload_grad(
        SimpleNamespace(), handle, tp.full((2,), 3.0)
    )

    assert result is existing
    assert result.tolist() == [3.0, 3.0]


def test_post_backward_views_are_ignored_for_flat_parameters():
    assert runtime._post_backward_use_sharded_grad_views(
        SimpleNamespace(_use_orig_params=False)
    ) is None
    assert runtime._post_backward_use_sharded_grad_views(None) is None


def test_post_backward_views_reset_and_refresh_originals():
    recorded = []
    handle = SimpleNamespace(
        _use_orig_params=True,
        _reset_is_grad_none=lambda: recorded.append("reset"),
        _use_sharded_grad_views=lambda: recorded.append("views"),
        sharded_grad="gradient",
    )

    assert runtime._post_backward_use_sharded_grad_views(handle) == "gradient"
    assert recorded == ["reset", "views"]


# --- small helpers ---------------------------------------------------------

def test_div_if_needed_skips_missing_and_neutral_factors():
    tensor = tp.full((2,), 4.0)
    runtime._div_if_needed(tensor, None)
    runtime._div_if_needed(tensor, 1)
    assert tensor.tolist() == [4.0, 4.0]
    runtime._div_if_needed(None, 2)


def test_div_if_needed_divides_when_asked():
    tensor = tp.full((2,), 4.0)

    runtime._div_if_needed(tensor, 2)

    assert tensor.tolist() == [2.0, 2.0]


def test_cast_grad_skips_matching_dtypes():
    grad = tp.ones(2, dtype=tp.float32)
    param = tp.zeros(2, dtype=tp.float32)

    result = runtime._cast_grad_to_param_dtype(SimpleNamespace(), grad, param)

    assert result is grad


def test_cast_grad_matches_the_parameter_dtype():
    grad = tp.ones(2, dtype=tp.float64)
    param = tp.zeros(2, dtype=tp.float32)

    runtime._cast_grad_to_param_dtype(SimpleNamespace(), grad, param)

    assert grad.dtype == tp.float32


def test_cast_grad_is_skipped_for_low_precision_hooks():
    grad = tp.ones(2, dtype=tp.float64)
    param = tp.zeros(2, dtype=tp.float32)

    runtime._cast_grad_to_param_dtype(
        SimpleNamespace(_comm_hook=lambda *args: None), grad, param
    )

    assert grad.dtype == tp.float64


def test_check_grad_to_accumulate_returns_the_new_gradient():
    grad = tp.ones(2)

    assert runtime._check_grad_to_accumulate(grad, None) is grad


def test_check_grad_to_accumulate_adds_compatible_gradients():
    result = runtime._check_grad_to_accumulate(tp.ones(2), tp.ones(2))

    assert result.tolist() == [2.0, 2.0]


def test_check_grad_to_accumulate_validates_shape_and_device():
    with pytest.raises(ValueError, match="shape mismatch"):
        runtime._check_grad_to_accumulate(tp.ones(3), tp.ones(2))

    with pytest.raises(ValueError, match="device mismatch"):
        runtime._check_grad_to_accumulate(
            SimpleNamespace(shape=(2,), device="cpu"),
            SimpleNamespace(shape=(2,), device="cuda"),
        )


def test_low_precision_detection_follows_the_hook():
    assert runtime._low_precision_hook_enabled(None) is False
    assert runtime._low_precision_hook_enabled(SimpleNamespace()) is False
    assert runtime._low_precision_hook_enabled(
        SimpleNamespace(_comm_hook=lambda *args: None)
    ) is True


# --- final backward callback ----------------------------------------------

def test_final_callback_prefers_a_root_override():
    recorded = []
    state = SimpleNamespace(
        _root_post_backward_final_callback=lambda: recorded.append("root")
    )

    runtime._post_backward_final_callback(state, None)

    assert recorded == ["root"]


def test_final_callback_waits_and_advances_the_order(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _catch_all_reshard=lambda state: recorded.append("reshard"),
        _finalize_params=lambda state: recorded.append("finalize"),
    )
    current = Stream("current")
    child = SimpleNamespace(
        _training_state=TrainingState.FORWARD_BACKWARD,
        _post_backward_callback_queued=True,
    )
    state = SimpleNamespace(
        _device_handle=SimpleNamespace(current_stream=lambda: current),
        _post_backward_stream="post",
        _exec_order_data=SimpleNamespace(next_iter=lambda: recorded.append("next")),
        _all_fsdp_states=[child],
    )

    runtime._post_backward_final_callback(state, None)

    assert current.waits == ["post"]
    assert recorded == ["next", "reshard", "finalize"]
    assert child._training_state is TrainingState.IDLE
    assert child._post_backward_callback_queued is False


def test_final_callback_uses_the_state_itself_when_none_listed(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _catch_all_reshard=lambda state: recorded.append("reshard"),
        _finalize_params=lambda state: recorded.append("finalize"),
    )
    state = SimpleNamespace(
        _device_handle=None,
        _all_fsdp_states=[],
        _training_state=TrainingState.FORWARD_BACKWARD,
    )

    runtime._post_backward_final_callback(state, None)

    assert recorded == ["reshard", "finalize"]
    assert state._training_state is TrainingState.IDLE


def test_catch_all_reshard_prefers_param_groups():
    recorded = []
    state = SimpleNamespace(
        _all_param_groups=lambda: [SimpleNamespace(reshard=lambda: recorded.append("group"))]
    )

    runtime._catch_all_reshard(state)

    assert recorded == ["group"]


def test_catch_all_reshard_falls_back_to_a_param_group():
    recorded = []
    state = SimpleNamespace(
        _fsdp_param_group=lambda: SimpleNamespace(reshard=lambda: recorded.append("group"))
    )

    runtime._catch_all_reshard(state)

    assert recorded == ["group"]


def test_catch_all_reshard_falls_back_to_a_handle(monkeypatch):
    recorded = []
    patch(monkeypatch, _reshard=lambda s, h, free: recorded.append(free))
    handle = SimpleNamespace(
        uses_sharded_strategy=True, _sharding_strategy=Strategy.FULL_SHARD
    )
    state = SimpleNamespace(_handle=handle, _sync_gradients=True)

    runtime._catch_all_reshard(state)

    assert recorded == [True]


def test_catch_all_reshard_without_handles_does_nothing():
    runtime._catch_all_reshard(SimpleNamespace())


def test_finalize_params_prefers_param_groups():
    recorded = []
    state = SimpleNamespace(
        _all_param_groups=lambda: [
            SimpleNamespace(finalize_backward=lambda: recorded.append("group"))
        ]
    )

    runtime._finalize_params(state)

    assert recorded == ["group"]


def test_finalize_params_falls_back_to_a_param_group():
    recorded = []
    state = SimpleNamespace(
        _fsdp_param_group=lambda: SimpleNamespace(
            finalize_backward=lambda: recorded.append("group")
        )
    )

    runtime._finalize_params(state)

    assert recorded == ["group"]


def test_finalize_params_removes_hooks_and_prepares_gradients():
    recorded = []
    flat_param = tp.zeros(2)
    flat_param._post_backward_hook_state = (
        SimpleNamespace(remove=lambda: recorded.append("remove")),
    )
    handle = SimpleNamespace(
        flat_param=flat_param,
        prepare_gradient_for_optim=lambda: recorded.append("prepare"),
    )
    state = SimpleNamespace(_handle=handle, _sync_gradients=True)

    runtime._finalize_params(state)

    assert recorded == ["remove", "prepare"]
    assert flat_param._post_backward_called is False
    assert not hasattr(flat_param, "_post_backward_hook_state")


def test_finalize_params_skips_preparation_without_sync():
    recorded = []
    flat_param = tp.zeros(2)
    handle = SimpleNamespace(
        flat_param=flat_param,
        prepare_gradient_for_optim=lambda: recorded.append("prepare"),
    )
    state = SimpleNamespace(_handle=handle, _sync_gradients=False)

    runtime._finalize_params(state)

    assert recorded == []
    assert flat_param._post_backward_called is False


def test_finalize_params_without_a_handle_does_nothing():
    runtime._finalize_params(SimpleNamespace())


# --- prefetching -----------------------------------------------------------

def test_prefetch_without_a_handle_does_nothing():
    runtime._prefetch_handle(SimpleNamespace(), None, runtime._PrefetchMode.BACKWARD)


def test_prefetch_without_a_target_does_nothing(monkeypatch):
    recorded = []
    patch(
        monkeypatch,
        _get_handle_to_prefetch=lambda s, h: None,
        _unshard=lambda *args: recorded.append("unshard"),
    )

    runtime._prefetch_handle(SimpleNamespace(), "handle", runtime._PrefetchMode.BACKWARD)

    assert recorded == []


def test_prefetch_marks_and_restores_the_target_state(monkeypatch):
    recorded = []
    target = SimpleNamespace(_training_state=HandleTrainingState.IDLE)
    patch(
        monkeypatch,
        _get_handle_to_prefetch=lambda s, h: target,
        _unshard=lambda s, t, u, p: recorded.append((t, u, p)),
    )
    state = SimpleNamespace(_unshard_stream="unshard", _pre_unshard_stream="pre")

    runtime._prefetch_handle(state, "handle", runtime._PrefetchMode.BACKWARD)

    assert recorded == [(target, "unshard", "pre")]
    assert target._training_state is HandleTrainingState.IDLE
    assert target._prefetched is True


def test_prefetch_uses_the_forward_state(monkeypatch):
    seen = []
    target = SimpleNamespace(_training_state=HandleTrainingState.IDLE)
    patch(
        monkeypatch,
        _get_handle_to_prefetch=lambda s, h: target,
        _unshard=lambda s, t, u, p: seen.append(t._training_state),
    )

    runtime._prefetch_handle(SimpleNamespace(), "handle", runtime._PrefetchMode.FORWARD)

    assert seen == [HandleTrainingState.FORWARD]


def test_prefetch_rejects_unknown_modes(monkeypatch):
    patch(monkeypatch, _get_handle_to_prefetch=lambda s, h: SimpleNamespace())

    with pytest.raises(ValueError, match="invalid prefetch mode"):
        runtime._prefetch_handle(SimpleNamespace(), "handle", "sideways")


def test_prefetch_target_selection_for_backward_pre():
    target = SimpleNamespace(_needs_pre_backward_unshard=True)
    state = SimpleNamespace(
        backward_prefetch=SimpleNamespace(name="BACKWARD_PRE"),
        _exec_order_data=SimpleNamespace(get_handle_to_backward_prefetch=lambda h: target),
    )
    handle = SimpleNamespace(_training_state=HandleTrainingState.BACKWARD_PRE)

    assert runtime._get_handle_to_prefetch(state, handle) is target


def test_prefetch_target_selection_for_backward_post():
    target = SimpleNamespace(_needs_pre_backward_unshard=True)
    state = SimpleNamespace(
        backward_prefetch=SimpleNamespace(name="BACKWARD_POST"),
        _exec_order_data=SimpleNamespace(get_handle_to_backward_prefetch=lambda h: target),
    )
    handle = SimpleNamespace(_training_state=HandleTrainingState.BACKWARD_POST)

    assert runtime._get_handle_to_prefetch(state, handle) is target


def test_prefetch_target_selection_for_forward():
    target = SimpleNamespace(_needs_pre_forward_unshard=True)
    state = SimpleNamespace(
        forward_prefetch=True,
        _exec_order_data=SimpleNamespace(get_handle_to_forward_prefetch=lambda h: target),
    )
    handle = SimpleNamespace(_training_state=HandleTrainingState.FORWARD)

    assert runtime._get_handle_to_prefetch(state, handle) is target


def test_prefetch_target_selection_ignores_wrong_states():
    state = SimpleNamespace(
        backward_prefetch=SimpleNamespace(name="BACKWARD_PRE"),
        forward_prefetch=False,
        _exec_order_data=SimpleNamespace(
            get_handle_to_backward_prefetch=lambda h: SimpleNamespace(
                _needs_pre_backward_unshard=True
            )
        ),
    )

    assert runtime._get_handle_to_prefetch(
        state, SimpleNamespace(_training_state=HandleTrainingState.IDLE)
    ) is None


def test_prefetch_target_is_skipped_when_already_prefetched():
    target = SimpleNamespace(
        _needs_pre_backward_unshard=True, _prefetched=True
    )
    state = SimpleNamespace(
        backward_prefetch=SimpleNamespace(name="BACKWARD_PRE"),
        _exec_order_data=SimpleNamespace(get_handle_to_backward_prefetch=lambda h: target),
    )

    assert runtime._get_handle_to_prefetch(
        state, SimpleNamespace(_training_state=HandleTrainingState.BACKWARD_PRE)
    ) is None


def test_prefetch_target_is_skipped_without_an_unshard_flag():
    target = SimpleNamespace(
        _needs_pre_backward_unshard=False, _needs_pre_forward_unshard=False
    )
    state = SimpleNamespace(
        backward_prefetch=SimpleNamespace(name="BACKWARD_PRE"),
        _exec_order_data=SimpleNamespace(get_handle_to_backward_prefetch=lambda h: target),
    )

    assert runtime._get_handle_to_prefetch(
        state, SimpleNamespace(_training_state=HandleTrainingState.BACKWARD_PRE)
    ) is None


def test_prefetch_target_without_a_current_handle_is_none():
    assert runtime._get_handle_to_prefetch(SimpleNamespace(), None) is None


def test_training_state_prefers_the_underscored_field():
    assert runtime._get_training_state(
        SimpleNamespace(_training_state="first", training_state="second")
    ) == "first"
    assert runtime._get_training_state(
        SimpleNamespace(training_state="second")
    ) == "second"
    assert runtime._get_training_state(SimpleNamespace()) is TrainingState.IDLE


# --- hook registration -----------------------------------------------------

class HookModule:
    def __init__(self):
        self.pre = []
        self.post = []
        self.removed = []

    def register_forward_pre_hook(self, hook, prepend=False, with_kwargs=False):
        marker = SimpleNamespace(remove=lambda: self.removed.append("pre"))
        self.pre.append((hook, prepend, with_kwargs))
        return marker

    def register_forward_hook(self, hook):
        marker = SimpleNamespace(remove=lambda: self.removed.append("post"))
        self.post.append(hook)
        return marker


def test_pre_forward_registration_replaces_previous_handles():
    module = HookModule()
    state = SimpleNamespace(
        _handle="handle", _fully_sharded_module_to_handle={}
    )

    first = runtime._register_pre_forward_hook(state, module)
    second = runtime._register_pre_forward_hook(state, module)

    assert state._pre_forward_handles == [second]
    assert first is not second
    assert module.removed == ["pre"]
    assert module.pre[-1][1:] == (True, True)


def test_post_forward_registration_replaces_previous_handles():
    module = HookModule()
    state = SimpleNamespace(
        _handle="handle", _fully_sharded_module_to_handle={}
    )

    runtime._register_post_forward_hook(state, module)
    second = runtime._register_post_forward_hook(state, module)

    assert state._post_forward_handles == [second]
    assert len(module.post) == 2


def test_post_forward_registration_uses_the_module_mapping():
    module = HookModule()
    mapped = object()
    state = SimpleNamespace(
        _handle="default", _fully_sharded_module_to_handle={mapped: "mapped-handle"}
    )

    runtime._register_post_forward_hook(state, module)

    assert len(state._post_forward_handles) == 1


def test_root_pre_forward_registration_replaces_previous_handles():
    module = HookModule()
    state = SimpleNamespace()

    runtime._register_root_pre_forward_hook(state, module)
    second = runtime._register_root_pre_forward_hook(state, module)

    assert state._root_pre_forward_handles == [second]
    assert module.removed == ["pre"]


def test_pre_backward_registration_is_skipped_without_gradients(monkeypatch):
    monkeypatch.setattr(tp, "is_grad_enabled", lambda: False)
    outputs = SimpleNamespace()

    assert runtime._register_pre_backward_hooks(
        SimpleNamespace(), object(), outputs, SimpleNamespace()
    ) is outputs


def test_pre_backward_registration_marks_outputs_and_handles(monkeypatch):
    state = SimpleNamespace(_is_root=True, _post_backward_callback_queued=True)
    handle = SimpleNamespace(
        _needs_pre_backward_unshard=True, _ran_pre_backward_hook=True
    )
    outputs = {"a": tp.ones(2, requires_grad=True), "b": tp.zeros(2)}

    result = runtime._register_pre_backward_hooks(
        state, tp.nn.Module(), outputs, handle
    )

    assert result["a"] is outputs["a"]
    assert result["b"] is outputs["b"]
    assert state._post_backward_callback_queued is False
    assert handle._ran_pre_backward_hook is False
    assert handle._needs_pre_backward_unshard is True


def test_pre_backward_registration_leaves_non_root_queues_alone(monkeypatch):
    state = SimpleNamespace(_is_root=False, _post_backward_callback_queued=True)
    handle = SimpleNamespace(
        _needs_pre_backward_unshard=True, _ran_pre_backward_hook=True
    )

    runtime._register_pre_backward_hooks(
        state, tp.nn.Module(), {"a": tp.ones(2, requires_grad=True)}, handle
    )

    assert state._post_backward_callback_queued is True


def test_post_backward_registration_ignores_missing_handles():
    runtime._register_post_backward_hook(SimpleNamespace(), None)


def test_post_backward_registration_uses_wrappers(monkeypatch):
    recorded = []
    handle = SimpleNamespace(
        _install_post_backward_wrappers=lambda: recorded.append(True)
    )

    runtime._register_post_backward_hook(SimpleNamespace(), handle)

    assert recorded == [True]


def test_post_backward_registration_requires_gradients(monkeypatch):
    flat_param = tp.zeros(2)
    handle = SimpleNamespace(flat_param=flat_param)

    runtime._register_post_backward_hook(SimpleNamespace(), handle)

    assert not hasattr(flat_param, "_post_backward_hook_state")


def test_post_backward_registration_installs_once(monkeypatch):
    flat_param = tp.ones(2, requires_grad=True)
    handle = SimpleNamespace(flat_param=flat_param)

    runtime._register_post_backward_hook(SimpleNamespace(), handle)
    first_state = flat_param._post_backward_hook_state
    runtime._register_post_backward_hook(SimpleNamespace(), handle)

    assert flat_param._post_backward_hook_state is first_state
    assert len(first_state) == 1


def test_post_backward_registration_fires_on_backward(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        runtime,
        "_post_backward_hook",
        lambda state, handle, flat_param, *unused: recorded.append(True),
    )
    flat_param = tp.ones(2, requires_grad=True)

    runtime._register_post_backward_hook(
        SimpleNamespace(), SimpleNamespace(flat_param=flat_param)
    )
    (flat_param * 2).sum().backward()

    assert recorded == [True]


def test_reshard_only_registration_ignores_missing_handles():
    runtime._register_post_backward_reshard_only_hook(
        SimpleNamespace(), None, (), {}
    )


def test_reshard_only_registration_skips_managed_parameters():
    flat_param = tp.ones(2, requires_grad=True)
    handle = SimpleNamespace(flat_param=flat_param)

    runtime._register_post_backward_reshard_only_hook(
        SimpleNamespace(), handle, (tp.ones(2, requires_grad=True),), {}
    )

    assert not hasattr(flat_param, "_post_backward_hook_state")


def test_reshard_only_registration_needs_input_tensors():
    flat_param = tp.zeros(2)
    handle = SimpleNamespace(flat_param=flat_param)

    runtime._register_post_backward_reshard_only_hook(
        SimpleNamespace(), handle, (), {}
    )

    assert not hasattr(flat_param, "_post_backward_hook_state")


def test_reshard_only_registration_waits_for_all_inputs(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        runtime,
        "_post_backward_reshard_only_hook",
        lambda state, handle: recorded.append(True),
    )
    first = tp.ones(2, requires_grad=True)
    second = tp.ones(2, requires_grad=True)
    flat_param = tp.zeros(2)
    handle = SimpleNamespace(flat_param=flat_param)

    runtime._register_post_backward_reshard_only_hook(
        SimpleNamespace(), handle, (first, second), {}
    )

    assert len(flat_param._post_backward_hook_state) == 2
    (first * 2).sum().backward()
    assert recorded == []
    (second * 2).sum().backward()
    assert recorded == [True]


def test_final_callback_registration_sets_the_queue_flag():
    recorded = []
    state = SimpleNamespace(
        _register_root_post_backward_final_callback=lambda: recorded.append(True)
    )

    runtime._register_post_backward_final_callback(state, None)

    assert recorded == [True]
    assert state._post_backward_callback_queued is True


def test_final_callback_registration_is_idempotent():
    recorded = []
    state = SimpleNamespace(
        _post_backward_callback_queued=True,
        _register_root_post_backward_final_callback=lambda: recorded.append(True),
    )

    runtime._register_post_backward_final_callback(state, None)

    assert recorded == []


def test_final_callback_registration_without_a_callback_is_a_noop():
    state = SimpleNamespace()

    runtime._register_post_backward_final_callback(state, None)

    assert not hasattr(state, "_post_backward_callback_queued")


# --- stream and gradient resets -------------------------------------------

def test_waiting_for_streams_skips_missing_streams():
    current = Stream("current")
    current.wait_stream = None

    runtime._wait_for_computation_stream(current, "unshard", "pre")
    runtime._wait_for_computation_stream(None, "unshard", "pre")


def test_waiting_for_streams_waits_twice():
    current = Stream("current")

    runtime._wait_for_computation_stream(current, "unshard", "pre")

    assert current.waits == ["unshard", "pre"]


def test_gradient_reset_prefers_a_handle_hook():
    recorded = []
    handle = SimpleNamespace(
        _reset_flat_param_grad_info_if_needed=lambda: recorded.append(True)
    )

    runtime._reset_flat_param_grad_info_if_needed([handle])

    assert recorded == [True]


def test_gradient_reset_clears_flat_and_sharded_gradients():
    flat_param = tp.ones(2)
    flat_param.grad = tp.ones(2)
    parameter = SimpleNamespace(_sharded_grad="gradient")
    handle = SimpleNamespace(flat_param=flat_param, params=[parameter])

    runtime._reset_flat_param_grad_info_if_needed([handle])

    assert flat_param.grad is None
    assert parameter._sharded_grad is None


# --- buffers ---------------------------------------------------------------

def test_buffers_fall_back_to_the_root_module():
    root = tp.nn.Module()
    root.register_buffer("weight", tp.zeros(2))

    buffers, dtypes = runtime._get_buffers_and_dtypes_for_computation(
        SimpleNamespace(mixed_precision=None), root
    )

    assert len(buffers) == 1
    assert dtypes == [None]


def test_buffers_use_each_owners_policy(monkeypatch):
    import tensorplay.distributed.fsdp._traversal_utils as traversal

    first = tp.nn.Module()
    first.register_buffer("first", tp.zeros(2))
    second = tp.nn.Module()
    second.register_buffer("second", tp.ones(2))
    first_state = SimpleNamespace(
        mixed_precision=SimpleNamespace(buffer_dtype=tp.float16),
        _ignored_buffer_names=set(),
    )
    second_state = SimpleNamespace(
        mixed_precision=SimpleNamespace(buffer_dtype=tp.bfloat16),
        _ignored_buffer_names=set(),
    )
    monkeypatch.setattr(
        traversal,
        "_get_fsdp_states_with_modules",
        lambda module: ([first_state, second_state], [first, second]),
    )

    buffers, dtypes = runtime._get_buffers_and_dtypes_for_computation(
        SimpleNamespace(), first
    )

    assert [buffer.shape[0] for buffer in buffers] == [2, 2]
    assert dtypes == [tp.bfloat16, tp.float16]


def test_buffers_skip_ignored_and_shared_entries(monkeypatch):
    import tensorplay.distributed.fsdp._traversal_utils as traversal

    shared = tp.zeros(2)
    module = tp.nn.Module()
    module.register_buffer("kept", shared)
    module.register_buffer("ignored", tp.ones(2))
    state = SimpleNamespace(
        mixed_precision=None, _ignored_buffer_names={"ignored"}
    )
    monkeypatch.setattr(
        traversal, "_get_fsdp_states_with_modules", lambda m: ([state], [module])
    )

    buffers, _ = runtime._get_buffers_and_dtypes_for_computation(state, module)

    assert buffers == [shared]


def test_original_buffer_dtypes_are_looked_up():
    state = SimpleNamespace(
        _buffer_name_to_orig_dtype={"a.b": tp.float32, "c": tp.int64}
    )

    assert runtime._get_orig_buffer_dtypes(
        state, ["a._fsdp_wrapped_module.b", "c"]
    ) == [tp.float32, tp.int64]


def test_unknown_buffer_dtypes_are_rejected():
    state = SimpleNamespace(_buffer_name_to_orig_dtype={})

    with pytest.raises(ValueError, match="not registered"):
        runtime._get_orig_buffer_dtypes(state, ["missing"])


def test_buffer_casting_handles_floats_device_only_and_no_dtype():
    floating = tp.zeros(2, dtype=tp.float32)
    integer = tp.zeros(2, dtype=tp.int64)
    no_dtype = tp.zeros(2, dtype=tp.float32)

    runtime._cast_buffers_to_dtype_and_device(
        [floating, integer, no_dtype], [tp.float64, tp.float32, None], "cpu"
    )

    assert floating.dtype == tp.float64
    assert integer.dtype == tp.int64
    assert no_dtype.dtype == tp.float32
