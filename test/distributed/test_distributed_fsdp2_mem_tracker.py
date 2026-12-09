"""Memory tracking for modules that expose sharded parameters."""

import pytest

import tensorplay as tp
from tensorplay.distributed._tools.fsdp2_mem_tracker import (
    FSDPMemTracker,
    _FSDPModMemStats,
    _FSDPModState,
    _FSDPRefType,
    _FSDPState,
    _SavedFSDPMethods,
)
from tensorplay.distributed._tools.mem_tracker import _MemRefType


class _Param:
    def __init__(self, sharded_param):
        self.sharded_param = sharded_param


class _ParamGroup:
    def __init__(self, *params):
        self.fsdp_params = list(params)


def tracker(module=None):
    return FSDPMemTracker(module if module is not None else tp.nn.Linear(2, 2))


def total(tracker, reftype):
    peak = tracker.get_tracker_snapshot("peak")
    return sum(snapshot[reftype] for snapshot in peak.values())


def tracked(tracker):
    """The categories of the storages seen so far.

    Storage references are short lived, so the live snapshot may already have
    dropped them while the classification remains recorded.
    """
    return sorted(winfo.reftype.value for winfo, _ in tracker._WINFO.values())


# --- construction ----------------------------------------------------------

def test_a_plain_object_is_not_a_module():
    with pytest.raises(TypeError, match="must be a module"):
        FSDPMemTracker(object())


def test_the_tracker_starts_before_the_first_forward():
    instance = tracker()

    assert instance._fsdp_state is _FSDPState.PRE_FW
    assert instance._ref_class is _FSDPRefType
    assert instance._fsdp_mod_to_saved_methods == {}
    assert instance._optm is None


def test_the_forward_and_backward_phases_are_distinct():
    names = [member.name for member in _FSDPState]

    assert names == ["PRE_FW", "FW", "POST_FW", "PRE_BW", "BW", "POST_BW"]


def test_each_module_state_has_a_readable_value():
    assert _FSDPModState.BEF_PRE_FW == "Before Pre-Forward"
    assert _FSDPModState.PEAK_BW == "Peak Backward"
    assert _FSDPModState.PRE_FW_AC == "Pre-Forward AC"


def test_module_statistics_start_empty():
    stats = _FSDPModMemStats("layer")

    assert stats.mod_fqn == "layer"
    assert stats.local_peak == {}
    assert stats.snapshots == {}


def test_saved_methods_pair_the_backward_hooks():
    saved = _SavedFSDPMethods(pre_backward=1, post_backward=2)

    assert saved.pre_backward == 1
    assert saved.post_backward == 2


# --- reference categories --------------------------------------------------

def test_sharded_parameters_are_tracked():
    instance = tracker()
    sharded = tp.ones(8)

    instance._instrument_fsdp_sharded_params_grads(
        _ParamGroup(_Param(sharded))
    )

    assert tracked(instance) == ["Sharded Param"]
    assert total(instance, _FSDPRefType.SHARDED_PARAM) == sharded.numel() * 4


def test_sharded_gradients_are_tracked_too():
    instance = tracker()
    sharded = tp.ones(8)
    sharded.grad = tp.ones(8)

    instance._instrument_fsdp_sharded_params_grads(
        _ParamGroup(_Param(sharded))
    )

    assert tracked(instance) == ["Sharded Grad", "Sharded Param"]


def test_parameters_without_a_sharded_tensor_are_skipped():
    instance = tracker()

    instance._instrument_fsdp_sharded_params_grads(
        _ParamGroup(_Param(None), _Param("not a tensor"))
    )

    assert instance._WINFO == {}


def test_an_empty_parameter_group_is_harmless():
    instance = tracker()

    instance._instrument_fsdp_sharded_params_grads(_ParamGroup())

    assert instance._WINFO == {}


def test_inputs_are_tracked_only_when_they_are_tensors():
    instance = tracker()
    value = tp.ones(4)

    instance.track_inputs((value, "text", 3))

    assert total(instance, _FSDPRefType.INP) == 16


def test_external_tensors_are_tracked():
    instance = tracker()
    value = tp.ones(5)

    instance.track_external(value)

    assert tracked(instance) == ["Other"]
    assert total(instance, _MemRefType.OTH) == 20


def test_external_modules_track_their_parameters():
    instance = tracker()

    module = tp.nn.Linear(2, 3, bias=False)
    instance.track_external(module)

    assert tracked(instance) == ["Parameter"]
    assert total(instance, _MemRefType.PARAM) == module.weight.numel() * 4
    assert instance._external_modules == [module]


def test_unsupported_external_objects_are_rejected():
    instance = tracker()

    with pytest.raises(TypeError, match="unsupported"):
        instance.track_external(3)


# --- forward and backward hooks -------------------------------------------

def test_the_pre_forward_hook_marks_the_forward_phase():
    instance = tracker()
    module = instance._root_mod

    hook = instance._fsdp_state_pre_forward(module, lambda *a, **k: "result")

    assert hook() == "result"
    assert instance._fsdp_state is _FSDPState.FW
    snapshots = instance.memory_tracking[module].snapshots
    assert _FSDPModState.BEF_PRE_FW in snapshots
    assert _FSDPModState.AFT_PRE_FW in snapshots


def test_the_pre_forward_hook_names_modules_from_their_class():
    instance = tracker()
    module = instance._root_mod

    instance._fsdp_state_pre_forward(module, lambda *a, **k: None)()

    assert instance.memory_tracking[module].mod_fqn == "Linear"


def test_the_post_forward_hook_marks_the_post_forward_phase():
    instance = tracker()
    module = instance._root_mod

    hook = instance._fsdp_state_post_forward(module, lambda *a, **k: "out")

    assert hook() == "out"
    assert instance._fsdp_state is _FSDPState.POST_FW
    snapshots = instance.memory_tracking[module].snapshots
    assert _FSDPModState.BEF_POST_FW in snapshots
    assert _FSDPModState.AFT_POST_FW in snapshots


def test_the_pre_backward_hook_marks_the_backward_phase():
    instance = tracker()
    sharded = tp.ones(4)

    hook = instance._fsdp_param_group_pre_backward(
        _ParamGroup(_Param(sharded)), lambda *a, **k: "bw"
    )

    assert hook() == "bw"
    assert instance._fsdp_state is _FSDPState.PRE_BW
    assert tracked(instance) == ["Sharded Param"]


def test_the_post_backward_hook_runs_the_original_first():
    instance = tracker()
    events = []
    sharded = tp.ones(4)

    def original():
        events.append("original")
        return "bw"

    hook = instance._fsdp_param_group_post_backward(
        _ParamGroup(_Param(sharded)), original
    )

    assert hook() == "bw"
    assert events == ["original"]
    assert instance._fsdp_state is _FSDPState.POST_BW
    assert tracked(instance) == ["Sharded Param"]


# --- instrumentation -------------------------------------------------------

def test_sharding_state_is_discovered_on_every_module():
    class Sharded(tp.nn.Module):
        def _get_fsdp_state(self):
            return type("State", (), {"_fsdp_param_group": _ParamGroup(_Param(tp.ones(6)))})()

    instance = tracker(Sharded())

    instance._instrument_fsdp_module()

    assert tracked(instance) == ["Sharded Param"]
    assert total(instance, _FSDPRefType.SHARDED_PARAM) == 24


def test_modules_without_a_parameter_group_are_skipped():
    class Unsharded(tp.nn.Module):
        def _get_fsdp_state(self):
            return type("State", (), {"_fsdp_param_group": None})()

    instance = tracker(Unsharded())

    instance._instrument_fsdp_module()

    assert instance._WINFO == {}


def test_optimizer_state_is_tracked():
    class Optimizer:
        state = {0: {"exp_avg": tp.ones(3), "count": 4}}

    instance = tracker()

    instance._instrument_optimizer()

    assert instance._WINFO == {}

    instance._optm = Optimizer()
    instance._instrument_optimizer()

    assert tracked(instance) == ["OptState"]


def test_registering_and_deregistering_clears_saved_methods():
    class Sharded(tp.nn.Module):
        def _get_fsdp_state(self):
            return type("State", (), {"_fsdp_param_group": _ParamGroup(_Param(tp.ones(2)))})()

    instance = tracker(Sharded())
    instance._fsdp_mod_to_saved_methods[Sharded()] = _SavedFSDPMethods(1, 2)

    instance._register_module_and_optimizer_hooks()

    assert tracked(instance) == ["Sharded Param"]
    assert instance._fsdp_mod_to_saved_methods

    instance._deregister_module_and_optimizer_hooks()

    assert instance._fsdp_mod_to_saved_methods == {}


# --- context manager and dispatch -----------------------------------------

def test_entering_the_context_returns_the_tracker():
    instance = tracker()

    with instance as entered:
        assert entered is instance


def test_the_context_tracks_a_forward_pass():
    model = tp.nn.Sequential(tp.nn.Linear(2, 2), tp.nn.ReLU())
    instance = FSDPMemTracker(model)

    with instance:
        output = model(tp.ones(1, 2))

    assert output.shape == (1, 2)
    assert instance._depth == 0
    assert instance._fsdp_mod_to_saved_methods == {}


def test_dispatch_runs_the_function_and_tracks_the_result():
    instance = tracker()

    result = instance.__tensorplay_dispatch__(
        lambda value: value * 2, None, (tp.ones(3),)
    )

    assert result.tolist() == [2.0, 2.0, 2.0]
    assert total(instance, _FSDPRefType.ACT) == 12
