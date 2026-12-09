"""CPU staging of checkpoint state dictionaries with tensor offloading."""

import types

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint._state_dict_stager import (
    StateDictStager,
    _deepcopy_atomic,
    _deepcopy_dict,
    _deepcopy_list,
    _deepcopy_method,
    _deepcopy_tuple,
)


class _RecordingStager:
    def __init__(self, replacements=None):
        self.replacements = replacements or {}
        self.calls = []

    def deepcopy_with_tensor_offload(self, value, memo, non_blocking=False):
        self.calls.append((value, non_blocking))
        return self.replacements.get(id(value), value)


# --- container copiers -----------------------------------------------------


def test_atomic_values_are_returned_unchanged():
    value = object()

    assert _deepcopy_atomic(value, {}) is value


def test_containers_fall_back_to_deep_copy_without_a_stager():
    source = {"a": [1, 2]}

    copied = _deepcopy_dict(source, {})

    assert copied == source
    assert copied is not source
    assert copied["a"] is not source["a"]


def test_lists_fall_back_to_deep_copy_without_a_stager():
    source = [tp.arange(2)]

    copied = _deepcopy_list(source, {})

    assert copied[0].tolist() == [0, 1]
    assert copied[0] is not source[0]


def test_tuples_fall_back_to_deep_copy_without_a_stager():
    source = (1, 2)

    assert _deepcopy_tuple(source, {}) == source


def test_methods_fall_back_to_deep_copy_without_a_stager():
    class Owner:
        def method(self):
            return self

    owner = Owner()
    copied = _deepcopy_method(owner.method, {})

    assert copied.__self__ is not owner
    assert copied() is copied.__self__


def test_dict_copiers_memoize_and_visit_keys_and_values():
    key, child = "key", tp.arange(2)
    stager = _RecordingStager({id(key): "copied-key", id(child): "copied-child"})
    memo = {}

    copied = _deepcopy_dict({key: child}, memo, stager, non_blocking=True)

    assert copied == {"copied-key": "copied-child"}
    assert (key, True) in stager.calls
    assert (child, True) in stager.calls


def test_dict_copiers_record_the_result_in_the_memo():
    source = {"a": 1}
    memo = {}

    copied = _deepcopy_dict(source, memo, _RecordingStager())

    assert memo[id(source)] is copied


def test_list_copiers_record_the_result_in_the_memo():
    source = [1, 2]
    memo = {}

    copied = _deepcopy_list(source, memo, _RecordingStager())

    assert copied == source
    assert memo[id(source)] is copied


def test_tuple_copiers_reuse_identical_children():
    source = (1, 2)

    copied = _deepcopy_tuple(source, {}, _RecordingStager())

    assert copied is source


def test_tuple_copiers_rebuild_when_a_child_changes():
    child = tp.arange(2)
    stager = _RecordingStager({id(child): "copied"})

    copied = _deepcopy_tuple((child, 1), {}, stager)

    assert copied == ("copied", 1)
    assert isinstance(copied, tuple)


def test_tuple_copiers_prefer_a_memoized_result():
    source = (1, 2)
    memo = {id(source): "cached"}

    assert _deepcopy_tuple(source, memo, _RecordingStager()) == "cached"


def test_method_copiers_rebind_to_the_copied_owner():
    class Owner:
        def method(self):
            return "result"

    owner = Owner()
    original = owner.method
    stager = _RecordingStager({id(owner): "copied-owner"})

    copied = _deepcopy_method(original, {}, stager)

    assert isinstance(copied, types.MethodType)
    assert copied.__self__ == "copied-owner"
    assert copied.__func__ is original.__func__


# --- stager configuration --------------------------------------------------


def test_default_configuration_tracks_memory_flags():
    stager = StateDictStager()

    assert stager.share_memory is False
    assert stager.pin_memory_min_bytes == 5
    assert stager._keep_alive_values == []
    assert stager._storage_cache == {}


def test_tensor_offloading_is_not_a_container_copier():
    stager = StateDictStager()

    assert tp.Tensor not in stager._deepcopy_dispatch
    assert dict in stager._deepcopy_dispatch
    assert list in stager._deepcopy_dispatch
    assert tuple in stager._deepcopy_dispatch


def test_storage_views_are_byte_views():
    value = tp.arange(4, dtype=tp.float32)
    view = StateDictStager._storage_view(value.untyped_storage())

    assert view.dtype == tp.uint8
    assert tuple(view.shape) == (16,)


def test_storage_copies_reproduce_the_source_bytes():
    source = tp.arange(4, dtype=tp.float32)
    destination = tp.zeros(4, dtype=tp.float32)
    stager = StateDictStager()

    stager._copy_storage(source.untyped_storage(), destination.untyped_storage())

    assert destination.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_staging_requires_untyped_storage():
    stager = StateDictStager()

    with pytest.raises(TypeError, match="expects an untyped storage"):
        stager._stage_untyped_storage(5)


def test_empty_storage_stages_to_an_empty_tensor():
    stager = StateDictStager()
    storage = tp.empty((0,), dtype=tp.float32).untyped_storage()

    staged = stager._stage_untyped_storage(storage)

    assert tp.is_storage(staged)
    assert int(staged.nbytes()) == 0


def test_non_empty_storage_keeps_its_size():
    stager = StateDictStager()
    storage = tp.arange(4, dtype=tp.float32).untyped_storage()

    staged = stager._stage_untyped_storage(storage)

    assert tp.is_storage(staged)
    assert int(staged.nbytes()) == int(storage.nbytes())


# --- state dictionary staging ---------------------------------------------


def test_stage_offloads_tensors_into_a_new_dictionary():
    stager = StateDictStager()
    source = {"a": tp.arange(4.0)}

    staged = stager.stage(source)

    assert staged is not source
    assert staged["a"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert staged["a"] is not source["a"]


def test_stage_preserves_shared_references():
    stager = StateDictStager()
    shared = tp.arange(2.0)
    source = {"a": shared, "b": shared}

    staged = stager.stage(source)

    assert staged["a"] is staged["b"]


def test_stage_preserves_container_cycles():
    stager = StateDictStager()
    source = {}
    source["self"] = source

    staged = stager.stage(source)

    assert staged["self"] is staged


def test_stage_keeps_atomic_values():
    stager = StateDictStager()
    source = {"number": 3, "text": "x", "flag": True, "nothing": None}

    staged = stager.stage(source)

    assert staged == source


def test_stage_handles_tuples_of_atomic_values_without_copying():
    stager = StateDictStager()
    value = (1, 2)

    assert stager.deepcopy_with_tensor_offload(value) is value


def test_stage_rebuilds_tuples_that_hold_tensors():
    stager = StateDictStager()
    value = (tp.arange(2), (1, 2))

    staged = stager.deepcopy_with_tensor_offload(value)

    assert staged is not value
    assert staged[0].tolist() == [0, 1]
    assert staged[1] is value[1]


def test_stage_reuses_a_supplied_memo():
    stager = StateDictStager()
    value = object()

    memo = {id(value): "cached"}

    assert stager.deepcopy_with_tensor_offload(value, memo) == "cached"


def test_stage_calls_custom_deepcopy_hooks():
    class Custom:
        def __deepcopy__(self, memo):
            memo[id(self)] = "custom-copy"
            return "custom-copy"

    stager = StateDictStager()

    assert stager.deepcopy_with_tensor_offload(Custom()) == "custom-copy"


def test_stage_copies_plain_objects():
    class Plain:
        def __init__(self):
            self.value = 1
            self.tensor = tp.arange(2)

    stager = StateDictStager()
    source = Plain()

    copied = stager.deepcopy_with_tensor_offload(source)

    assert copied is not source
    assert copied.value == 1
    assert copied.tensor.tolist() == [0, 1]
    assert copied.tensor is not source.tensor


def test_stage_reconstructs_list_like_objects():
    class CustomList(list):
        def __reduce_ex__(self, protocol):
            return (list, (), None, iter([1, 2]), None)

    stager = StateDictStager()

    assert stager.deepcopy_with_tensor_offload(CustomList()) == [1, 2]


def test_stage_reconstructs_dict_like_objects():
    class CustomDict(dict):
        def __reduce_ex__(self, protocol):
            return (dict, (), None, None, iter([("a", 1)]))

    stager = StateDictStager()

    assert stager.deepcopy_with_tensor_offload(CustomDict()) == {"a": 1}


def test_stage_applies_reconstructed_state():
    class WithState:
        def __reduce_ex__(self, protocol):
            return (WithState, (), {"value": tp.arange(2)})

    stager = StateDictStager()
    copied = stager.deepcopy_with_tensor_offload(WithState())

    assert copied.value.tolist() == [0, 1]


def test_reconstruction_prefers_setstate():
    class WithSetState:
        def __reduce_ex__(self, protocol):
            return (WithSetState, (), ({"value": 1},))

        def __setstate__(self, state):
            self.state = state

    stager = StateDictStager()
    copied = stager.deepcopy_with_tensor_offload(WithSetState())

    assert copied.state == ({"value": 1},)


def test_reconstruction_assigns_slot_state():
    class Slotted:
        __slots__ = ("first", "second")

        def __reduce_ex__(self, protocol):
            return (Slotted, (), (None, {"first": 1, "second": 2}))

    stager = StateDictStager()

    copied = stager.deepcopy_with_tensor_offload(Slotted())

    assert (copied.first, copied.second) == (1, 2)


def test_string_reductions_leave_the_value_alone():
    class Literal:
        def __reduce_ex__(self, protocol):
            return "literal"

    stager = StateDictStager()
    source = Literal()

    assert stager.deepcopy_with_tensor_offload(source) is source


def test_invalid_reduction_data_is_rejected():
    class Broken:
        def __reduce_ex__(self, protocol):
            return 5

    stager = StateDictStager()

    with pytest.raises(RuntimeError, match="invalid reconstruction data"):
        stager.deepcopy_with_tensor_offload(Broken())


def test_short_reduction_tuples_are_rejected():
    class Short:
        def __reduce_ex__(self, protocol):
            return ("only",)

    stager = StateDictStager()

    with pytest.raises(RuntimeError, match="invalid reconstruction tuple length 1"):
        stager.deepcopy_with_tensor_offload(Short())


def test_reduction_errors_propagate():
    class Broken:
        def __reduce_ex__(self, protocol):
            raise TypeError("cannot reduce")

    stager = StateDictStager()

    with pytest.raises(TypeError, match="cannot reduce"):
        stager.deepcopy_with_tensor_offload(Broken())


def test_methods_are_copied_with_their_owner():
    class Owner:
        def __init__(self):
            self.tensor = tp.arange(2)

        def method(self):
            return self.tensor

    stager = StateDictStager()
    owner = Owner()

    copied = stager.deepcopy_with_tensor_offload(owner.method)

    assert copied.__self__ is not owner
    assert copied().tolist() == [0, 1]


def test_keep_alive_helpers_record_the_source():
    stager = StateDictStager()
    memo = {}
    value = object()

    stager._keep_alive(value, memo)

    assert stager._keep_alive_values == [value]
    assert memo[id(memo)] == [value]


def test_close_releases_every_cache():
    stager = StateDictStager()
    stager.stage({"a": tp.arange(2)})
    stager._shared_storage_markers["handle"] = "value"

    stager.close()

    assert stager._keep_alive_values == []
    assert stager._storage_cache == {}
    assert stager._shared_storage_markers == {}
    assert stager._deepcopy_dispatch == {}
