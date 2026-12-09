"""Small helpers around sharded registries and sharders."""

import pytest

import tensorplay as tp
from tensorplay.distributed._shard import common_op_utils, op_registry_utils
from tensorplay.distributed._shard.sharder import Sharder
from tensorplay.distributed._shard.sharding_spec.chunk_sharding_spec_ops import (
    embedding_bag,
)


# --- sharder ---------------------------------------------------------------

def test_the_sharder_base_is_abstract():
    with pytest.raises(TypeError, match="abstract"):
        Sharder()


def test_a_sharder_must_implement_shard():
    class Concrete(Sharder):
        def shard(self, module, params, fqn):
            return (module, params, fqn)

    assert Concrete().shard(1, 2, "fqn") == (1, 2, "fqn")


# --- operation registries --------------------------------------------------

def test_a_default_op_is_registered_in_the_sharded_table():
    def implementation(*args, **kwargs):
        return "value"

    result = common_op_utils._register_default_op("probe-op", implementation)

    from tensorplay.distributed._shard.sharded_tensor.api import _SHARDED_OPS

    assert result is implementation
    assert _SHARDED_OPS["probe-op"] is implementation
    _SHARDED_OPS.pop("probe-op")


def test_validation_requires_an_input():
    assert common_op_utils._basic_validation(None, (1,), {}) is None

    with pytest.raises(ValueError, match="requires an input"):
        common_op_utils._basic_validation(None, (), {})


def test_the_registry_decorator_returns_the_function_unchanged():
    table = {}

    def implementation():
        return 1

    decorated = op_registry_utils._register_op("op", table)(implementation)

    assert decorated is implementation
    assert table == {"op": implementation}


def test_the_decorator_helper_registers_directly():
    table = {}

    result = op_registry_utils._decorator_func(len, "len", table)

    assert result is len
    assert table == {"len": len}


def test_registrations_replace_earlier_entries():
    table = {}

    op_registry_utils._decorator_func("first", "op", table)
    op_registry_utils._decorator_func("second", "op", table)

    assert table == {"op": "second"}


# --- embedding bag ---------------------------------------------------------

class Sharded:
    def __init__(self, value):
        self._value = value
        self.local_shards = []

    def gather(self):
        return self._value


@pytest.fixture
def embedding_inputs():
    weight = tp.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    indices = tp.tensor([0, 2, 1], dtype=tp.int64)
    offsets = tp.tensor([0, 2], dtype=tp.int64)
    return weight, indices, offsets


def test_the_weight_must_be_sharded(embedding_inputs):
    weight, indices, offsets = embedding_inputs

    with pytest.raises(TypeError, match="weight must be sharded"):
        embedding_bag.sharded_embedding_bag(indices, weight, offsets=offsets)


def test_a_sharded_weight_is_gathered_before_the_bag(embedding_inputs):
    weight, indices, offsets = embedding_inputs
    expected = tp.nn.functional.embedding_bag(indices, weight, offsets=offsets, mode="sum")

    result = embedding_bag.sharded_embedding_bag(
        indices, Sharded(weight), offsets=offsets, mode="sum"
    )

    assert result.tolist() == expected.tolist()


def test_the_sharded_dispatch_helpers_delegate(embedding_inputs):
    weight, indices, offsets = embedding_inputs
    sharded = Sharded(weight)

    col = embedding_bag._handle_col_wise_sharding(
        indices, sharded, offsets=offsets, mode="sum"
    )
    row = embedding_bag._handle_row_wise_sharding(
        indices, sharded, offsets=offsets, mode="sum"
    )

    assert col.tolist() == [[6.0, 8.0], [3.0, 4.0]]
    assert row.tolist() == col.tolist()


def test_a_plain_tensor_is_mistaken_for_a_sharded_value(embedding_inputs):
    # Tensors also expose a ``gather`` method (the indexed lookup), so the
    # duck-typed check calls it with no arguments and fails.
    weight, _, _ = embedding_inputs

    with pytest.raises(TypeError, match='missing required argument "dim"'):
        embedding_bag._all_gather_embedding_bag_input(weight)


def test_gathering_the_input_resolves_sharded_values(embedding_inputs):
    weight, _, _ = embedding_inputs
    sharded = Sharded(weight)

    assert embedding_bag._all_gather_embedding_bag_input(sharded) is weight
