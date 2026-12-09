"""Utilities shared by checkpoint save/load: views, profiling and wrappers."""

import io
import os
import warnings
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint import utils as utils_module
from tensorplay.distributed.checkpoint.api import _wrap_exception
from tensorplay.distributed.checkpoint.metadata import MetadataIndex
from tensorplay.distributed.checkpoint.utils import (
    _DistWrapper,
    _ReaderView,
    _all_gather_keys,
    _api_bc_check,
    _assert_same_keys,
    _create_file_view,
    _get_failure_dict,
    _profile,
    find_state_dict_object,
    find_tensor_shard,
)


# --- failure collection ----------------------------------------------------


def test_failures_are_keyed_by_their_position():
    results = [1, _wrap_exception(ValueError("bad")), "ok"]

    assert set(_get_failure_dict(results)) == {1}


def test_an_empty_failure_list_is_empty():
    assert _get_failure_dict([]) == {}


def test_only_wrapped_exceptions_count_as_failures():
    assert _get_failure_dict([ValueError("plain")]) == {}


# --- key gathering ---------------------------------------------------------


def test_gathered_keys_are_unioned(monkeypatch):
    def fake_all_gather(output, keys, group=None):
        output[0] = list(keys)
        output[1] = list(keys) + ["remote"]

    monkeypatch.setattr(utils_module.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(utils_module.dist, "all_gather_object", fake_all_gather)

    assert _all_gather_keys({"local": 1}) == {"local", "remote"}


def test_a_single_rank_skips_key_checks(monkeypatch):
    monkeypatch.setattr(utils_module.dist, "get_world_size", lambda group=None: 1)

    def fail(*args, **kwargs):
        raise AssertionError("should not gather")

    monkeypatch.setattr(utils_module, "_all_gather_keys", fail)

    _assert_same_keys({"a": 1})


def test_missing_remote_keys_are_reported(monkeypatch):
    monkeypatch.setattr(utils_module.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(utils_module, "_all_gather_keys", lambda state, group: {"a", "b"})

    with pytest.raises(AssertionError, match="present on another worker"):
        _assert_same_keys({"a": 1})


def test_matching_keys_pass(monkeypatch):
    monkeypatch.setattr(utils_module.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(utils_module, "_all_gather_keys", lambda state, group: {"a"})

    _assert_same_keys({"a": 1})


# --- file views ------------------------------------------------------------


def test_a_file_view_reads_only_its_window():
    view = _create_file_view(io.BytesIO(b"abcdef"), 2, 3)

    assert isinstance(view, _ReaderView)
    assert view.read() == b"cde"
    assert view.read() == b""


def test_a_file_view_limits_partial_reads():
    view = _create_file_view(io.BytesIO(b"abcdef"), 2, 3)

    assert view.read(2) == b"cd"
    assert view.read(10) == b"e"
    assert view.tell() == 3


def test_a_file_view_seeks_relative_to_its_start():
    view = _create_file_view(io.BytesIO(b"abcdef"), 2, 3)

    assert view.seek(1) == 3
    assert view.tell() == 1
    assert view.read() == b"de"


def test_a_file_view_seeks_relative_to_its_end():
    view = _create_file_view(io.BytesIO(b"abcdef"), 2, 3)

    assert view.seek(-1, os.SEEK_END) == 4
    assert view.tell() == 2
    assert view.read() == b"e"


def test_a_file_view_forwards_relative_seeks_to_the_base_stream():
    base = io.BytesIO(b"abcdef")
    view = _create_file_view(base, 2, 3)
    view.seek(1)
    view.read()

    assert view.seek(1, os.SEEK_CUR) == 6
    assert base.tell() == 6
    assert view.tell() == 4


def test_a_file_view_reports_stream_capabilities():
    view = _create_file_view(io.BytesIO(b"abc"), 0, 3)

    assert view.readable() is True
    assert view.seekable() is True


def test_a_file_view_reads_into_a_buffer():
    view = _create_file_view(io.BytesIO(b"abcdef"), 2, 3)
    buffer = bytearray(5)

    assert view.readinto(buffer) == 3
    assert buffer[:3] == b"cde"


def test_a_file_view_truncates_the_readinto_buffer():
    view = _create_file_view(io.BytesIO(b"abcdef"), 2, 2)
    buffer = bytearray(10)

    assert view.readinto(buffer) == 2
    assert buffer[:2] == b"cd"


def test_a_file_view_readinto_returns_zero_at_the_end():
    view = _create_file_view(io.BytesIO(b"abc"), 0, 2)
    view.read()

    assert view.readinto(bytearray(4)) == 0


# --- profile context -------------------------------------------------------


class _FakeProfile:
    instances = []

    def __init__(self):
        self.enabled = False
        self.disabled = False
        _FakeProfile.instances.append(self)

    def enable(self):
        self.enabled = True

    def disable(self):
        self.disabled = True


class _FakeStats:
    calls = []

    def __init__(self, profiler):
        self.profiler = profiler

    def sort_stats(self, key):
        _FakeStats.calls.append(("sort", key))
        return self

    def print_stats(self, limit):
        _FakeStats.calls.append(("print", limit))


def test_profiling_is_a_noop_when_disabled(monkeypatch):
    monkeypatch.setattr(utils_module, "ENABLE_PROFILE", False)
    monkeypatch.setattr(utils_module, "cProfile", SimpleNamespace(Profile=_FakeProfile))
    _FakeProfile.instances.clear()

    with _profile():
        pass

    assert _FakeProfile.instances == []


def test_profiling_reports_on_the_first_rank(monkeypatch):
    monkeypatch.setattr(utils_module, "ENABLE_PROFILE", True)
    monkeypatch.setattr(utils_module, "cProfile", SimpleNamespace(Profile=_FakeProfile))
    monkeypatch.setattr(utils_module, "Stats", _FakeStats)
    monkeypatch.setattr(utils_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(utils_module.dist, "get_rank", lambda: 0)
    _FakeProfile.instances.clear()
    _FakeStats.calls.clear()

    with _profile():
        pass

    profile = _FakeProfile.instances[0]
    assert profile.enabled is True
    assert profile.disabled is True
    assert _FakeStats.calls == [("sort", "time"), ("print", 10)]


def test_profiling_skips_non_zero_ranks(monkeypatch):
    monkeypatch.setattr(utils_module, "ENABLE_PROFILE", True)
    monkeypatch.setattr(utils_module, "cProfile", SimpleNamespace(Profile=_FakeProfile))
    monkeypatch.setattr(utils_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(utils_module.dist, "get_rank", lambda: 1)
    _FakeProfile.instances.clear()

    with _profile():
        pass

    assert _FakeProfile.instances == []


# --- backwards-compatible argument order ----------------------------------


def _legacy_callable(value, *, scale):
    return value * scale


def test_legacy_two_argument_calls_move_the_second_argument_to_a_keyword():
    wrapped = _api_bc_check(_legacy_callable)

    with pytest.warns(UserWarning, match="argument order"):
        assert wrapped(3, 2) == 6


def test_keyword_calls_pass_through_unchanged():
    wrapped = _api_bc_check(_legacy_callable)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert wrapped(3, scale=2) == 6


def test_other_arities_are_forwarded_untouched():
    wrapped = _api_bc_check(_legacy_callable)

    with pytest.raises(TypeError):
        wrapped(3)


def test_a_single_keyword_only_parameter_is_required():
    def two_keywords(value, *, first, second):
        return value

    wrapped = _api_bc_check(two_keywords)

    with pytest.warns(UserWarning):
        with pytest.raises(RuntimeError, match="keyword-only"):
            wrapped(1, 2)


def test_supplying_the_keyword_twice_is_rejected():
    wrapped = _api_bc_check(_legacy_callable)

    with pytest.warns(UserWarning):
        with pytest.raises(AssertionError, match="supplied twice"):
            wrapped(1, 2, scale=3)


def test_wrapping_preserves_the_function_name():
    wrapped = _api_bc_check(_legacy_callable)

    assert wrapped.__name__ == "_legacy_callable"


# --- shard lookup ----------------------------------------------------------


class _IndexedShard:
    def __init__(self):
        self.seen = []

    def __get_tensor_shard__(self, index):
        self.seen.append(index)
        return "shard"


def test_indexed_shards_take_precedence():
    value = _IndexedShard()
    index = MetadataIndex("a", (0,))

    assert find_tensor_shard(value, index) == "shard"
    assert value.seen == [index]


def test_checkpointable_tensors_are_sliced_by_offset():
    value = tp.arange(4)
    value.global_shape = (4,)
    value.global_offsets = ((0,), (2,))
    value.local_offsets = ((0,), (2,))
    value.local_sizes = ((2,), (2,))

    assert find_tensor_shard(value, MetadataIndex("a", (2,), 1)).tolist() == [2, 3]


def test_scalar_tensors_need_no_offset():
    value = tp.tensor(5.0)
    value.global_shape = ()
    value.global_offsets = ((),)
    value.local_offsets = ((),)
    value.local_sizes = ((),)

    assert find_tensor_shard(value, MetadataIndex("a")) is value


def test_plain_tensors_are_only_indexable_at_the_origin():
    value = tp.arange(4)

    assert find_tensor_shard(value, MetadataIndex("a", (0,))) is value
    with pytest.raises(ValueError, match="cannot be indexed by offset"):
        find_tensor_shard(value, MetadataIndex("a", (2,)))


def test_plain_tensors_without_offsets_pass_through():
    value = tp.arange(4)

    assert find_tensor_shard(value, MetadataIndex("a")) is value


def test_state_dict_objects_validate_the_offset_for_plain_values():
    state = {"a": 5, "b": tp.arange(2)}

    assert find_state_dict_object(state, MetadataIndex("a")) == 5
    with pytest.raises(ValueError, match="cannot be indexed by offset"):
        find_state_dict_object(state, MetadataIndex("a", (0,)))
    assert find_state_dict_object(state, MetadataIndex("b", (0,))).tolist() == [0, 1]


# --- distributed wrapper ---------------------------------------------------


def test_distributed_wrappers_resolve_the_global_coordinator(monkeypatch):
    monkeypatch.setattr(utils_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(utils_module.dist, "get_global_rank", lambda group, rank: 100 + rank)
    monkeypatch.setattr(utils_module.dist, "get_rank", lambda group=None: 1)

    wrapper = _DistWrapper("group", True, 0)

    assert wrapper.use_dist is True
    assert wrapper.global_coordinator_rank == 100
    assert wrapper.rank == 1
    assert wrapper.is_coordinator is False


def test_local_wrappers_ignore_the_group(monkeypatch):
    wrapper = _DistWrapper("group", False, 3)

    assert wrapper.use_dist is False
    assert wrapper.rank == 0
    assert wrapper.is_coordinator is True
    assert wrapper.get_world_size() == 1


def test_broadcasting_uses_the_global_coordinator(monkeypatch):
    calls = []
    monkeypatch.setattr(utils_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(utils_module.dist, "get_global_rank", lambda group, rank: 7)
    monkeypatch.setattr(utils_module.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(
        utils_module.dist,
        "broadcast_object_list",
        lambda objects, src, group=None: calls.append((src, group)),
    )
    wrapper = _DistWrapper("group", True, 0)

    assert wrapper.broadcast_object("value") == "value"
    assert calls == [(7, "group")]


def test_barriers_are_skipped_without_distribution(monkeypatch):
    wrapper = _DistWrapper(None, False, 0)

    monkeypatch.setattr(
        utils_module.dist,
        "barrier",
        lambda group=None: (_ for _ in ()).throw(AssertionError("unexpected barrier")),
    )

    wrapper.barrier()


def test_distributed_world_size_uses_the_group(monkeypatch):
    monkeypatch.setattr(utils_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(utils_module.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(utils_module.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(utils_module.dist, "get_world_size", lambda group=None: 4)
    wrapper = _DistWrapper("group", True, 0)

    assert wrapper.get_world_size() == 4
