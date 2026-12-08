"""Placement rules for embedding lookups and their row shard masks."""

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import OpSchema, OpSpec, OpStrategy
from tensorplay.distributed.tensor._ops import _embedding_ops
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Replicate,
    Shard,
    _MaskPartial,
)


@pytest.fixture(autouse=True)
def _mesh(single_rank_group):
    return init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))


def mesh():
    return init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))


def strategy(placements, shape, dtype=tp.float32):
    stride = (shape[1] if len(shape) > 1 else 1, 1)
    spec = DTensorSpec(
        mesh(), tuple(placements), tensor_meta=TensorMeta(shape, stride, dtype)
    )
    return OpStrategy([OpSpec(spec)])


def bare_strategy(placements):
    return OpStrategy([OpSpec(DTensorSpec(mesh(), tuple(placements)))])


def identity(*values):
    return values


def weight():
    return strategy([Shard(0)], (10, 4))


def describe(placements):
    return tuple(repr(placement) for placement in placements)


# --- argument selection ----------------------------------------------------


def test_only_strategy_arguments_are_used():
    schema = OpSchema(identity, (weight(), 3), {"extra": strategy([Replicate()], (2,))})

    selected = _embedding_ops._strategy_args(schema)

    assert len(selected) == 2
    assert all(isinstance(entry, OpStrategy) for entry in selected)


# --- embedding strategy ----------------------------------------------------


def test_one_output_dimension_offers_three_layouts():
    indices = strategy([Replicate()], (3,), tp.int64)

    result = _embedding_ops.embedding_strategy(
        mesh(), OpSchema(identity, (weight(), indices), {})
    )

    assert len(result.strategies) == 3
    assert [describe(entry.output_specs.placements) for entry in result.strategies] == [
        ("Shard(dim=1)",),
        ("_MaskPartial(reduce_op='sum', offset_shape=(10, 4), offset_dim=0)",),
        ("Shard(dim=0)",),
    ]


def test_the_lookup_has_no_output_metadata_of_its_own():
    indices = strategy([Replicate()], (3,), tp.int64)

    result = _embedding_ops.embedding_strategy(
        mesh(), OpSchema(identity, (weight(), indices), {})
    )

    assert all(entry.output_specs.tensor_meta is None for entry in result.strategies)


def test_the_weight_and_indices_are_paired_for_each_layout():
    indices = strategy([Replicate()], (3,), tp.int64)

    result = _embedding_ops.embedding_strategy(
        mesh(), OpSchema(identity, (weight(), indices), {})
    )

    assert [
        [describe(placement.placements) for placement in entry.input_specs]
        for entry in result.strategies
    ] == [
        [("Shard(dim=1)",), ("Replicate()",)],
        [
            ("Shard(dim=0)",),
            ("_MaskPartial(reduce_op='sum', offset_shape=(10, 4), offset_dim=0)",),
        ],
        [("Replicate()",), ("Shard(dim=0)",)],
    ]


def test_a_two_dimensional_index_adds_a_batch_layout():
    indices = strategy([Replicate()], (2, 3), tp.int64)

    result = _embedding_ops.embedding_strategy(
        mesh(), OpSchema(identity, (weight(), indices), {})
    )

    assert len(result.strategies) == 4
    assert ("Shard(dim=2)",) in {
        describe(entry.output_specs.placements) for entry in result.strategies
    }


def test_strategies_may_be_passed_as_keywords():
    indices = strategy([Replicate()], (3,), tp.int64)

    result = _embedding_ops.embedding_strategy(
        mesh(), OpSchema(identity, (), {"weight": weight(), "indices": indices})
    )

    assert len(result.strategies) == 3


def test_missing_weight_metadata_is_rejected():
    indices = strategy([Replicate()], (3,), tp.int64)

    with pytest.raises(ValueError, match="tensor metadata"):
        _embedding_ops.embedding_strategy(
            mesh(), OpSchema(identity, (bare_strategy([Shard(0)]), indices), {})
        )


def test_missing_index_metadata_is_rejected():
    with pytest.raises(ValueError, match="tensor metadata"):
        _embedding_ops.embedding_strategy(
            mesh(),
            OpSchema(
                identity, (weight(), bare_strategy([Replicate()])), {}
            ),
        )


# --- embedding backward ----------------------------------------------------


def test_backward_keeps_the_contracting_dimension_partial():
    grad = strategy([Replicate()], (3, 4))
    indices = strategy([Replicate()], (3,), tp.int64)

    result = _embedding_ops.embedding_dense_backward_strategy(
        mesh(), OpSchema(identity, (grad, indices), {})
    )

    assert len(result.strategies) == 3
    assert [describe(entry.output_specs.placements) for entry in result.strategies] == [
        ("Shard(dim=1)",),
        ("Partial('sum')",),
        ("Partial('sum')",),
    ]


def test_backward_pairs_the_gradient_and_indices():
    grad = strategy([Replicate()], (3, 4))
    indices = strategy([Replicate()], (3,), tp.int64)

    result = _embedding_ops.embedding_dense_backward_strategy(
        mesh(), OpSchema(identity, (grad, indices), {})
    )

    assert [
        [describe(placement.placements) for placement in entry.input_specs]
        for entry in result.strategies
    ] == [
        [("Shard(dim=1)",), ("Replicate()",)],
        [("Shard(dim=0)",), ("Shard(dim=0)",)],
        [("Partial('sum')",), ("Replicate()",)],
    ]


def test_backward_requires_gradient_metadata():
    indices = strategy([Replicate()], (3,), tp.int64)

    with pytest.raises(ValueError, match="tensor metadata"):
        _embedding_ops.embedding_dense_backward_strategy(
            mesh(),
            OpSchema(identity, (bare_strategy([Replicate()]), indices), {}),
        )


# --- row shard masks -------------------------------------------------------


def test_the_mask_marks_entries_outside_the_local_range():
    mask, shifted = _MaskPartial._mask_tensor(
        tp.arange(6), local_offset_on_dim=2, local_shard_size=3
    )

    assert mask.tolist() == [True, True, False, False, False, True]
    assert shifted.tolist() == [0, 0, 0, 1, 2, 0]


def test_two_mask_partials_differ_by_their_buffer():
    first = _MaskPartial(offset_shape=(4, 4))
    second = _MaskPartial(offset_shape=(4, 4))

    assert first == first
    assert first != second


def test_mask_partials_compare_every_option():
    buffer = _MaskPartial(offset_shape=(4, 4)).mask_buffer
    first = _MaskPartial(offset_shape=(4, 4), mask_buffer=buffer, offset_dim=1)

    assert first == _MaskPartial(
        offset_shape=(4, 4), mask_buffer=buffer, offset_dim=1
    )
    assert first != _MaskPartial(
        offset_shape=(4, 4), mask_buffer=buffer, offset_dim=0
    )
    assert first != _MaskPartial(
        reduce_op="avg", offset_shape=(4, 4), mask_buffer=buffer, offset_dim=1
    )


def test_mask_partial_text_formats():
    placement = _MaskPartial(offset_shape=(10, 4), offset_dim=0)

    assert repr(placement) == (
        "_MaskPartial(reduce_op='sum', offset_shape=(10, 4), offset_dim=0)"
    )
    assert str(placement) == "MaskP(sum, (10, 4), 0)"
    text, options = placement.__fx_repr__()
    assert text.endswith("_MaskPartial(reduce_op='sum', offset_shape=(10, 4), offset_dim=0)")
    assert options == {}
