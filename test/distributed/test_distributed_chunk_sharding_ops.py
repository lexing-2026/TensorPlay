"""Operation helpers bound to chunk sharding specifications.

The helpers gather a chunk-sharded weight and then delegate to the dense
embedding kernels, so a one-rank shard still produces the full result.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed._shard.sharded_tensor import ones
from tensorplay.distributed._shard.sharding_spec import ChunkShardingSpec
from tensorplay.distributed._shard.sharding_spec.chunk_sharding_spec_ops import (
    sharded_embedding,
    sharded_embedding_bag,
)
from tensorplay.distributed._shard.sharding_spec.chunk_sharding_spec_ops._common import (
    _all_gather_base_input,
    _chunk_sharding_spec_check,
    _handle_col_wise_sharding_base,
    _handle_max_norm_col_wise,
    _handle_row_wise_mask,
    _register_sharded_op_on_local_tensor,
    _result_distribute_with_col_rearrange,
)

SPEC = ChunkShardingSpec(0, ["rank:0/cpu"])


def weight(*shape):
    return ones(SPEC, *shape)


# --- specification checks --------------------------------------------------


def test_a_chunk_specification_is_accepted():
    assert _chunk_sharding_spec_check(SPEC) is None


def test_a_plain_value_is_not_a_chunk_specification():
    with pytest.raises(TypeError, match="chunk sharding specification"):
        _chunk_sharding_spec_check(5)


def test_the_sharding_dimension_must_fit_the_tensor():
    # A one-dimensional tensor cannot be sharded on dimension 2.
    with pytest.raises(ValueError, match="outside tensor rank"):
        _chunk_sharding_spec_check(ChunkShardingSpec(2, ["rank:0/cpu"]), tp.ones(1))


def test_operations_can_be_bound_to_the_chunk_specification():
    from tensorplay.distributed._shard.sharding_spec.api import _CUSTOM_SHARDING_SPEC_OPS

    marker = object()
    implementation = lambda *args, **kwargs: None
    table = _CUSTOM_SHARDING_SPEC_OPS.setdefault("ChunkShardingSpec", {})

    try:
        assert _register_sharded_op_on_local_tensor(marker, implementation) is implementation
        assert table[marker] is implementation
    finally:
        table.pop(marker, None)


# --- generic helpers -------------------------------------------------------


def test_gathering_a_shard_materialises_it():
    gathered = _all_gather_base_input(weight(2, 3))

    assert isinstance(gathered, tp.Tensor)
    assert gathered.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]


def test_gathering_a_plain_value_leaves_it_alone():
    assert _all_gather_base_input(5) == 5


def test_the_column_wise_helpers_return_their_first_argument():
    assert _handle_col_wise_sharding_base(1, 2) == 1
    assert _handle_max_norm_col_wise(3) == 3
    assert _result_distribute_with_col_rearrange(5) == 5


def test_the_row_wise_helper_returns_the_value():
    assert _handle_row_wise_mask(4) == 4


# --- embedding -------------------------------------------------------------


def test_embedding_looks_up_the_gathered_weight():
    indices = tp.tensor([0, 2], dtype=tp.int64)

    result = sharded_embedding(indices, weight(5, 3))

    assert isinstance(result, tp.Tensor)
    assert result.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]


def test_the_padding_index_does_not_zero_the_forward_lookup():
    indices = tp.tensor([0, 2], dtype=tp.int64)

    # The padding index is accepted but the gathered lookup is unchanged.
    result = sharded_embedding(indices, weight(5, 3), padding_idx=0)

    assert result.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]


def test_embedding_requires_a_sharded_weight():
    indices = tp.tensor([0], dtype=tp.int64)

    with pytest.raises(TypeError, match="must be sharded"):
        sharded_embedding(indices, tp.ones(2, 3))


def test_embedding_bag_sums_per_bag():
    indices = tp.tensor([0, 1, 0, 2], dtype=tp.int64)
    offsets = tp.tensor([0, 2], dtype=tp.int64)

    result = sharded_embedding_bag(indices, weight(4, 3), offsets, mode="sum")

    assert result.tolist() == [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]


def test_embedding_bag_defaults_to_mean():
    indices = tp.tensor([0, 1, 0, 2], dtype=tp.int64)
    offsets = tp.tensor([0, 2], dtype=tp.int64)

    result = sharded_embedding_bag(indices, weight(4, 3), offsets)

    assert result.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]


def test_embedding_bag_requires_a_sharded_weight():
    with pytest.raises(TypeError, match="must be sharded"):
        sharded_embedding_bag(
            tp.tensor([0], dtype=tp.int64),
            tp.ones(2, 3),
            tp.tensor([0, 1], dtype=tp.int64),
        )
