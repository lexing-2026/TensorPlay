"""Placement strategies for elementwise operations.

All specifications are built from light-weight metadata objects, so no device
mesh or collective is involved in these checks.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import OpSchema, OpSpec, OpStrategy, TupleStrategy
from tensorplay.distributed.tensor._ops import _pointwise_ops as module
from tensorplay.distributed.tensor._ops._pointwise_ops import (
    _broadcast_shape,
    _div_pointwise_strategy,
    _output_placement,
    _strategy_args,
    _tuple_argument_strategies,
    common_pointwise_strategy,
    linear_pointwise_strategy,
    list_linear_pointwise_strategy,
    list_pointwise_strategy,
    pointwise_strategy,
    register_pointwise_ops,
)
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Replicate,
    Shard,
    _StridedShard,
)

# --- fixtures -------------------------------------------------------------


class Mesh:
    def __init__(self, sizes=(2,)):
        self._sizes = tuple(sizes)

    def ndim(self):
        return len(self._sizes)

    def size(self, dimension):
        return self._sizes[dimension]

    def get_coordinate(self):
        return None

    @property
    def shape(self):
        return self._sizes


def meta(shape):
    stride = []
    running = 1
    for size in reversed(tuple(shape)):
        stride.append(running)
        running *= int(size)
    return TensorMeta(tuple(shape), tuple(reversed(stride)), tp.float32)


def spec(shape, placements, mesh):
    return DTensorSpec(mesh, tuple(placements), meta(shape))


def strategy(*specs):
    return OpStrategy([OpSpec(output_specs=value) for value in specs])


# --- broadcast shape ------------------------------------------------------


def test_broadcast_shape_of_no_inputs_is_scalar():
    assert _broadcast_shape([]) == ()


def test_broadcast_shape_keeps_matching_ranks():
    assert _broadcast_shape([(2, 3), (2, 3)]) == (2, 3)
    assert _broadcast_shape([(3,), (1,)]) == (3,)
    assert _broadcast_shape([(2, 1, 4), (3, 4)]) == (2, 3, 4)
    assert _broadcast_shape([(), (2, 3)]) == (2, 3)


def test_broadcast_shape_expands_unit_dimensions():
    assert _broadcast_shape([(1, 3), (4, 1)]) == (4, 3)
    assert _broadcast_shape([(5, 1, 2), (1, 7, 1)]) == (5, 7, 2)


def test_broadcast_shape_rejects_incompatible_sizes():
    with pytest.raises(ValueError, match="not broadcastable"):
        _broadcast_shape([(2,), (3,)])
    with pytest.raises(ValueError, match="not broadcastable"):
        _broadcast_shape([(2, 3), (4, 3)])


# --- argument filtering ---------------------------------------------------


def test_strategy_arguments_keep_only_operation_strategies():
    mesh = Mesh()
    first = strategy(spec((2,), (Replicate(),), mesh))
    second = strategy(spec((3,), (Shard(0),), mesh))

    assert _strategy_args([first, None, 5, second]) == [first, second]
    assert _strategy_args([None, 5]) == []


# --- output placement conversion -----------------------------------------


def test_output_placements_keep_shard_rank_offset():
    assert _output_placement(Shard(0), 2, 2, False) == Shard(0)
    assert _output_placement(Shard(1), 2, 3, False) == Shard(2)
    assert _output_placement(Shard(0), 1, 2, False) == Shard(1)


def test_output_placements_normalize_negative_dimensions():
    assert _output_placement(Shard(-1), 2, 2, False) == Shard(1)
    assert _output_placement(Shard(-2), 2, 3, False) == Shard(1)


def test_output_placements_preserve_strided_shards():
    result = _output_placement(_StridedShard(1, split_factor=4), 2, 3, False)

    assert isinstance(result, _StridedShard)
    assert result.dim == 2
    assert result.split_factor == 4


def test_output_placements_replace_partial_without_linearity():
    reduction = Partial("sum")

    assert _output_placement(reduction, 2, 2, False) == Replicate()
    assert _output_placement(reduction, 2, 2, True) is reduction


def test_output_placements_keep_replication():
    placement = Replicate()

    assert _output_placement(placement, 2, 3, False) is placement


# --- choosing the followed strategy --------------------------------------

def test_pointwise_strategy_follows_the_most_sharded_input():
    mesh = Mesh()
    left = strategy(spec((2, 3), (Replicate(),), mesh))
    right = strategy(spec((3,), (Shard(0),), mesh))

    result = pointwise_strategy(mesh, OpSchema("add", [left, right]))

    assert len(result.strategies) == 1
    assert result.strategies[0].output_spec.placements == (Shard(1),)


def test_pointwise_strategy_follows_the_inplace_argument():
    mesh = Mesh()
    target = strategy(spec((2, 3), (Replicate(),), mesh))
    other = strategy(spec((2, 3), (Shard(0),), mesh))

    result = pointwise_strategy(mesh, OpSchema("add_", [target, other]))

    assert result.strategies[0].output_spec.placements == (Replicate(),)


def test_pointwise_strategy_follows_the_out_argument():
    mesh = Mesh()
    out = strategy(spec((2, 3), (Replicate(),), mesh))
    other = strategy(spec((2, 3), (Shard(0),), mesh))

    schema = OpSchema("add", [other], {"out": out})
    result = pointwise_strategy(mesh, schema)

    assert result.strategies[0].output_spec.placements == (Replicate(),)


def test_pointwise_strategy_requires_an_operation_strategy():
    with pytest.raises(AssertionError, match="no pointwise strategy to follow"):
        pointwise_strategy(Mesh(), OpSchema("add", [None]))


# --- common placement derivation -----------------------------------------


def test_common_pointwise_strategy_keeps_replication():
    mesh = Mesh()
    followed = strategy(spec((2, 3), (Replicate(),), mesh))
    input_strategy = strategy(spec((2, 3), (Replicate(),), mesh))

    result = common_pointwise_strategy(mesh, [input_strategy], followed, False)

    assert result.strategies[0].output_spec.placements == (Replicate(),)
    assert result.strategies[0].input_specs[0].placements == (Replicate(),)
    assert result.strategies[0].redistribute_cost == [[0.0]]


def test_common_pointwise_strategy_maps_broadcast_shards():
    mesh = Mesh()
    followed = strategy(spec((2, 3), (Shard(1),), mesh))
    input_strategy = strategy(spec((3,), (Shard(0),), mesh))

    result = common_pointwise_strategy(mesh, [followed, input_strategy], followed, False)

    assert result.strategies[0].output_spec.placements == (Shard(1),)
    assert result.strategies[0].input_specs[1].placements == (Shard(0),)


def test_common_pointwise_strategy_replicates_broadcast_unit_dimensions():
    mesh = Mesh()
    followed = strategy(spec((2, 3), (Shard(1),), mesh))
    input_strategy = strategy(spec((1,), (Shard(0),), mesh))

    result = common_pointwise_strategy(mesh, [followed, input_strategy], followed, False)

    assert result.strategies[0].output_spec.placements == (Shard(1),)
    assert result.strategies[0].input_specs[1].placements == (Replicate(),)


def test_common_pointwise_strategy_converts_reductions_without_linearity():
    mesh = Mesh()
    reduction = Partial("sum")
    followed = strategy(spec((2, 3), (reduction,), mesh))
    input_strategy = strategy(spec((2, 3), (reduction,), mesh))

    result = common_pointwise_strategy(mesh, [followed, input_strategy], followed, False)

    assert result.strategies[0].output_spec.placements == (Replicate(),)
    assert result.strategies[0].input_specs[0].placements == (Replicate(),)


def test_common_pointwise_strategy_keeps_reductions_with_linearity():
    mesh = Mesh()
    reduction = Partial("sum")
    followed = strategy(spec((2, 3), (reduction,), mesh))
    input_strategy = strategy(spec((2, 3), (reduction,), mesh))

    result = common_pointwise_strategy(mesh, [input_strategy], followed, True)

    assert result.strategies[0].output_spec.placements == (Partial("sum"),)
    assert result.strategies[0].input_specs[0].placements == (Partial("sum"),)


def test_common_pointwise_strategy_keeps_strided_shards():
    mesh = Mesh()
    followed = strategy(spec((2, 3), (_StridedShard(1, split_factor=2),), mesh))
    input_strategy = strategy(spec((2, 3), (_StridedShard(1, split_factor=2),), mesh))

    result = common_pointwise_strategy(mesh, [input_strategy], followed, False)

    placement = result.strategies[0].output_spec.placements[0]
    assert isinstance(placement, _StridedShard)
    assert placement.dim == 1
    assert placement.split_factor == 2


def test_common_pointwise_strategy_reuses_input_metadata():
    mesh = Mesh()
    followed = strategy(spec((2, 3), (Replicate(),), mesh))
    input_spec = spec((2, 3), (Replicate(),), mesh)
    input_strategy = strategy(input_spec)

    result = common_pointwise_strategy(mesh, [input_strategy], followed, False)

    assert result.strategies[0].input_specs[0].tensor_meta is input_spec.tensor_meta


def test_common_pointwise_strategy_expands_every_followed_choice():
    mesh = Mesh()
    followed = strategy(
        spec((2, 3), (Replicate(),), mesh),
        spec((2, 3), (Shard(0),), mesh),
    )
    input_strategy = strategy(
        spec((2, 3), (Replicate(),), mesh),
        spec((2, 3), (Shard(0),), mesh),
    )

    result = common_pointwise_strategy(mesh, [input_strategy], followed, False)

    assert [entry.output_spec.placements for entry in result.strategies] == [
        (Replicate(),),
        (Shard(0),),
    ]
    assert result.strategies[0].redistribute_cost == [[0.0, 0.0]]
    assert result.strategies[1].redistribute_cost == [[0.0, 0.0]]


# --- linear and division entry points ------------------------------------


def test_linear_pointwise_strategy_keeps_reductions():
    mesh = Mesh()
    input_strategy = strategy(spec((2, 3), (Partial("sum"),), mesh))

    result = linear_pointwise_strategy(mesh, OpSchema("add", [input_strategy]))

    assert result.strategies[0].output_spec.placements == (Partial("sum"),)


def test_div_pointwise_strategy_is_linear_for_one_operand():
    mesh = Mesh()
    input_strategy = strategy(spec((2, 3), (Partial("sum"),), mesh))

    result = _div_pointwise_strategy(mesh, OpSchema("div", [input_strategy]))

    assert result.strategies[0].output_spec.placements == (Partial("sum"),)


def test_div_pointwise_strategy_converts_reductions_for_two_operands():
    mesh = Mesh()
    reduction = Partial("sum")
    left = strategy(spec((2, 3), (reduction,), mesh))
    right = strategy(spec((2, 3), (Replicate(),), mesh))

    result = _div_pointwise_strategy(mesh, OpSchema("div", [left, right]))

    assert result.strategies[0].output_spec.placements == (Replicate(),)


# --- tuple argument handling ---------------------------------------------


def test_tuple_argument_strategies_expand_scalar_strategies():
    mesh = Mesh()
    first = strategy(spec((2,), (Replicate(),), mesh))
    second = strategy(spec((3,), (Shard(0),), mesh))
    tuple_strategy = TupleStrategy([first, second])
    scalar = strategy(spec((4,), (Replicate(),), mesh))

    result = _tuple_argument_strategies([tuple_strategy, scalar], OpSchema("op", []))

    assert len(result) == 2
    assert [len(entry.children) for entry in result] == [2, 2]
    assert result[1].children == (scalar, scalar)


def test_tuple_argument_strategies_require_a_tuple_first():
    mesh = Mesh()
    scalar = strategy(spec((4,), (Replicate(),), mesh))

    with pytest.raises(AssertionError, match="tuple strategies"):
        _tuple_argument_strategies([scalar], OpSchema("op", []))


def test_tuple_argument_strategies_require_matching_lengths():
    mesh = Mesh()
    first = strategy(spec((2,), (Replicate(),), mesh))
    second = strategy(spec((3,), (Replicate(),), mesh))
    third = strategy(spec((4,), (Replicate(),), mesh))

    with pytest.raises(AssertionError, match="lengths must match"):
        _tuple_argument_strategies(
            [TupleStrategy([first, second]), TupleStrategy([third])],
            OpSchema("op", []),
        )


# --- elementwise lists ----------------------------------------------------


def test_list_pointwise_strategy_builds_one_strategy_per_child():
    mesh = Mesh()
    first = strategy(spec((2, 3), (Replicate(),), mesh))
    second = strategy(spec((2, 3), (Shard(0),), mesh))
    scalar = strategy(spec((2, 3), (Replicate(),), mesh))

    result = list_pointwise_strategy(
        mesh,
        OpSchema("_foreach_add", [TupleStrategy([first, second]), scalar]),
    )

    assert isinstance(result, TupleStrategy)
    assert len(result.children) == 2
    assert result.children[0].strategies[0].output_spec.placements == (Replicate(),)
    assert result.children[1].strategies[0].output_spec.placements == (Shard(0),)


def test_list_pointwise_strategy_rejects_non_operation_children():
    mesh = Mesh()
    first = strategy(spec((2,), (Replicate(),), mesh))

    with pytest.raises(AssertionError, match="child must be an operation strategy"):
        list_pointwise_strategy(
            mesh,
            OpSchema("_foreach_abs", [TupleStrategy([first, "bad"])]),
        )


def test_list_linear_pointwise_strategy_keeps_reductions():
    mesh = Mesh()
    first = strategy(spec((2,), (Partial("sum"),), mesh))
    second = strategy(spec((3,), (Partial("avg"),), mesh))

    result = list_linear_pointwise_strategy(
        mesh,
        OpSchema("_foreach_add", [TupleStrategy([first, second])]),
    )

    assert result.children[0].strategies[0].output_spec.placements == (Partial("sum"),)
    assert result.children[1].strategies[0].output_spec.placements == (Partial("avg"),)


# --- registration ---------------------------------------------------------


def test_register_pointwise_ops_assigns_specialised_functions(monkeypatch):
    calls = []
    original_ready = module._POINTWISE_READY

    def record(names, function, schema_info):
        calls.append((tuple(names), function, schema_info))

    monkeypatch.setattr(module, "_register", record)
    module._POINTWISE_READY = False
    try:
        register_pointwise_ops()

        individual = {
            names[0]: function
            for names, function, _ in calls
            if len(names) == 1
        }
        assert len(individual) == len(module._POINTWISE_OP_NAMES)
        assert individual["div"] is module._div_pointwise_strategy
        assert individual["div_"] is module._div_pointwise_strategy
        assert individual["add"] is module.linear_pointwise_strategy
        assert individual["add_"] is module.linear_pointwise_strategy
        assert individual["abs"] is module.pointwise_strategy

        list_calls = [entry for entry in calls if len(entry[0]) > 1]
        assert len(list_calls) == 3
        assert list_calls[0][1] is module.list_pointwise_strategy
        assert list_calls[1][1] is module.list_linear_pointwise_strategy
        assert list_calls[2][1] is module.list_pointwise_strategy
        assert list_calls[1][0] == ("_foreach_add", "_foreach_add_")
        assert set(list_calls[2][0]) == module._FUSED_OP_NAMES
        assert list_calls[0][2].needs_pytree is True
    finally:
        module._POINTWISE_READY = original_ready


def test_register_pointwise_ops_is_idempotent(monkeypatch):
    calls = []
    original_ready = module._POINTWISE_READY

    def record(names, function, schema_info):
        calls.append(names)

    monkeypatch.setattr(module, "_register", record)
    module._POINTWISE_READY = False
    try:
        register_pointwise_ops()
        count = len(calls)
        register_pointwise_ops()
        assert len(calls) == count
    finally:
        module._POINTWISE_READY = original_ready
