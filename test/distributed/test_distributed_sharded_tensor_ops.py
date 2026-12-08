"""Operations applied to the local shards of an explicit sharded tensor.

Each helper receives the sharded value and dispatches to the dense tensors
that make up its local shards.  A single local shard keeps every operation
directly observable.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed._shard.sharded_tensor import ones, zeros
from tensorplay.distributed._shard.sharded_tensor._ops import (
    allclose,
    binary_cmp,
    constant_,
    equal,
    kaiming_uniform_,
    normal_,
    sharded_clone,
    sharded_deepcopy,
    sharded_detach,
    sharded_inplace_copy,
    tensor_has_compatible_shallow_copy_type,
    uniform_,
)
from tensorplay.distributed._shard.sharded_tensor._ops._common import (
    _register_sharded_op_on_local_shards,
    _sharded_op_common,
)
from tensorplay.distributed._shard.sharded_tensor._ops.init import (
    register_tensor_creation_op,
    validate_param,
)
from tensorplay.distributed._shard.sharded_tensor._ops.tensor_ops import (
    same_dtype,
    sharded_type_as,
    sharded_type_as_check,
    st_is_meta,
    tensor_device,
    tensor_requires_grad_set,
)
from tensorplay.distributed._shard.sharding_spec import ChunkShardingSpec


def sharded(*shape, dtype=None):
    spec = ChunkShardingSpec(0, ["rank:0/cpu"])
    if dtype is None:
        return ones(spec, *shape)
    return zeros(spec, *shape, dtype=dtype)


# --- comparison ------------------------------------------------------------


def test_equal_compares_the_local_values():
    assert equal(sharded(3, 2), sharded(3, 2)) is True
    assert equal(sharded(3, 2), zeros(ChunkShardingSpec(0, ["rank:0/cpu"]), 3, 2)) is False


def test_allclose_forwards_its_tolerance():
    left = sharded(2, 2)
    right = zeros(ChunkShardingSpec(0, ["rank:0/cpu"]), 2, 2)

    assert allclose(left, left) is True
    assert allclose(left, right) is False
    assert allclose(left, right, atol=1.5) is True


def test_binary_cmp_applies_the_operator_to_unpacked_shards():
    result = binary_cmp(lambda a, b: a + b, sharded(2, 2), sharded(2, 2))

    assert result.tolist() == [[2.0, 2.0], [2.0, 2.0]]


# --- initialization --------------------------------------------------------


def test_constant_fills_every_local_shard():
    value = constant_(sharded(2, 2), 5.0)

    assert value.to_local().tolist() == [[5.0, 5.0], [5.0, 5.0]]


def test_uniform_with_equal_bounds_is_deterministic():
    value = uniform_(sharded(2, 2), 2.0, 2.0)

    assert value.to_local().tolist() == [[2.0, 2.0], [2.0, 2.0]]


def test_normal_with_zero_std_is_deterministic():
    value = normal_(sharded(2, 2), 0.0, 0.0)

    assert value.to_local().tolist() == [[0.0, 0.0], [0.0, 0.0]]


def test_kaiming_uniform_initializes_in_place():
    value = kaiming_uniform_(sharded(4, 4))

    assert value.to_local().shape == (4, 4)


def test_initialization_rejects_plain_values():
    with pytest.raises(TypeError, match="expected a sharded tensor"):
        validate_param(5)


def test_creation_operations_can_be_registered():
    from tensorplay.distributed._shard.sharded_tensor.api import _SHARDED_OPS

    marker = object()
    sentinel = lambda value: value

    try:
        assert register_tensor_creation_op(marker, sentinel) is sentinel
        assert _SHARDED_OPS[marker] is sentinel
    finally:
        _SHARDED_OPS.pop(marker, None)


# --- predicates ------------------------------------------------------------


def test_a_sharded_value_is_compatible_with_a_shallow_copy():
    assert tensor_has_compatible_shallow_copy_type(sharded(2)) is True
    assert tensor_has_compatible_shallow_copy_type(tp.ones(2)) is False


def test_the_device_comes_from_the_sharded_value():
    assert tensor_device(sharded(2)) == tp.device("cpu")


def test_a_cpu_value_is_not_a_meta_value():
    assert st_is_meta(sharded(2)) is False


def test_sharding_a_type_checks_for_a_casting_target():
    with pytest.raises(TypeError, match="cannot be cast"):
        sharded_type_as_check(5, tp.ones(2))
    with pytest.raises(TypeError, match="cannot be cast"):
        sharded_type_as_check(tp.ones(2), tp.ones(2))

    assert sharded_type_as_check(sharded(2), tp.ones(2)) is None


def test_the_dtype_predicate_compares_the_sharded_dtype():
    assert same_dtype(sharded(2), tp.float32) is True
    assert same_dtype(sharded(2), tp.float64) is False


def test_casting_converts_the_local_tensors():
    value = sharded(2)

    result = sharded_type_as(value, tp.float64)

    assert result is value
    assert value.to_local().dtype == tp.float64


def test_the_sharded_dtype_metadata_is_not_refreshed_by_a_cast():
    value = sharded(2)

    sharded_type_as(value, tp.float64)

    # The local storage is recast but the recorded dtype keeps its old value.
    assert value.dtype == tp.float32
    assert value.to_local().dtype == tp.float64


# --- copies ----------------------------------------------------------------


def test_clone_copies_the_local_tensors():
    value = sharded(3, 2)

    clone = sharded_clone(value)

    assert isinstance(clone, type(value))
    assert clone.to_local().tolist() == value.to_local().tolist()
    assert clone.to_local().data_ptr() != value.to_local().data_ptr()


def test_deepcopy_returns_a_materialised_copy():
    value = sharded(2, 2)

    copy = sharded_deepcopy(value)

    assert isinstance(copy, type(value))
    assert copy.to_local().data_ptr() != value.to_local().data_ptr()


def test_detach_drops_the_gradient_tracking():
    value = sharded(2)
    value.requires_grad_(True)

    detached = sharded_detach(value)

    assert detached.requires_grad is False


def test_inplace_copy_overwrites_the_destination():
    destination = zeros(ChunkShardingSpec(0, ["rank:0/cpu"]), 3, 2)

    result = sharded_inplace_copy(destination, sharded(3, 2))

    assert result is destination
    assert destination.to_local().tolist() == [
        [1.0, 1.0],
        [1.0, 1.0],
        [1.0, 1.0],
    ]


def test_requires_grad_can_be_toggled():
    value = sharded(2)

    result = tensor_requires_grad_set(value, True)

    assert result is value
    assert value.requires_grad is True


# --- shared dispatch -------------------------------------------------------


def test_the_common_helper_unwraps_every_argument():
    left = sharded(2, 2)
    right = sharded(2, 2)

    result = _sharded_op_common(lambda a, b: a + b, (left, right), {})

    assert result.tolist() == [[2.0, 2.0], [2.0, 2.0]]


def test_the_common_helper_unwraps_keywords():
    value = sharded(2, 2)

    result = _sharded_op_common(lambda a, scale=1: a * scale, (value,), {"scale": 3})

    assert result.tolist() == [[3.0, 3.0], [3.0, 3.0]]


def test_a_shard_operation_can_be_registered():
    from tensorplay.distributed._shard.sharded_tensor.api import _SHARDED_OPS

    marker = object()
    implementation = lambda value: value

    try:
        assert _register_sharded_op_on_local_shards(marker, implementation) is implementation
        assert _SHARDED_OPS[marker] is implementation
    finally:
        _SHARDED_OPS.pop(marker, None)
