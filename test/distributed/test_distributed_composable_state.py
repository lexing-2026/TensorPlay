"""Module-to-state bookkeeping for composable distributed wrappers.

The registry is a weak mapping, so the tests check insertion, lookup, duplicate
guards and the weak-reference contract with real modules.
"""

import gc

import pytest

import tensorplay as tp
from tensorplay.distributed._checkpointable import _Checkpointable
from tensorplay.distributed._composable_state import (
    _State,
    _get_module_state,
    _insert_module_state,
)


def module():
    return tp.nn.Linear(2, 2)


def test_a_module_without_state_returns_none():
    assert _get_module_state(module()) is None


def test_inserted_state_is_looked_up_by_module():
    target = module()
    state = _State()

    _insert_module_state(target, state)

    assert _get_module_state(target) is state


def test_a_state_object_is_its_own_state():
    state = _State()

    assert _get_module_state(state) is state


def test_the_same_module_cannot_register_twice():
    target = module()
    _insert_module_state(target, _State())

    with pytest.raises(AssertionError, match="more than once"):
        _insert_module_state(target, _State())


def test_a_collected_state_is_reported():
    target = module()
    state = _State()
    _insert_module_state(target, state)
    del state
    gc.collect()

    with pytest.raises(AssertionError, match="garbage collected"):
        _get_module_state(target)


# --- checkpointable protocol ----------------------------------------------


class _Full:
    def __create_write_items__(self, fqn, object):
        return []

    def __create_chunk_list__(self):
        return []

    def __get_tensor_shard__(self, index):
        return None


class _Empty:
    pass


def test_the_protocol_accepts_an_object_with_every_method():
    assert isinstance(_Full(), _Checkpointable) is True


def test_the_protocol_rejects_an_object_without_the_methods():
    assert isinstance(_Empty(), _Checkpointable) is False


@pytest.mark.parametrize(
    "call,message",
    [
        (lambda: _Checkpointable.__create_write_items__(_Empty(), "x", 1),
         "_create_write_items is not implemented"),
        (lambda: _Checkpointable.__create_chunk_list__(_Empty()),
         "_create_chunk_list is not implemented"),
        (lambda: _Checkpointable.__get_tensor_shard__(_Empty(), 0),
         "_get_tensor_shard is not implemented"),
    ],
)
def test_the_protocol_methods_are_abstract(call, message):
    with pytest.raises(NotImplementedError, match=message):
        call()
