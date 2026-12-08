"""Registration helpers for custom placement strategies."""

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import DTensor
from tensorplay.distributed.tensor._dtensor_spec import TensorMeta
from tensorplay.distributed.tensor._op_schema import (
    OpSchema,
    OpSpec,
    OpStrategy,
    TupleStrategy,
)
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec
from tensorplay.distributed.tensor.experimental import _register_sharding
from tensorplay.distributed.tensor.placement_types import Replicate, Shard


@pytest.fixture(autouse=True)
def _mesh(single_rank_group):
    return init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))


def mesh():
    return init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))


def strategy(placements, shape):
    stride = (shape[1] if len(shape) > 1 else 1, 1)
    meta = TensorMeta(shape, stride, tp.float32)
    return OpStrategy([OpSpec(DTensorSpec(mesh(), tuple(placements), tensor_meta=meta))])


# --- strategy conversion ---------------------------------------------------


def test_an_output_strategy_collapses_to_its_first_spec():
    spec = DTensorSpec(mesh(), (Shard(0),))

    assert _register_sharding._strategy_to_spec(OpStrategy([OpSpec(spec)])).placements == (
        Shard(0),
    )


def test_a_plain_spec_is_returned_unchanged():
    spec = DTensorSpec(mesh(), (Replicate(),))

    assert _register_sharding._strategy_to_spec(spec) is spec


def test_an_empty_strategy_is_rejected():
    with pytest.raises(ValueError, match="at least one choice"):
        _register_sharding._strategy_to_spec(OpStrategy([]))


def test_a_tuple_strategy_maps_each_child():
    first = DTensorSpec(mesh(), (Shard(0),))
    second = DTensorSpec(mesh(), (Replicate(),))
    strategy = TupleStrategy(
        [OpStrategy([OpSpec(first)]), OpStrategy([OpSpec(second)])]
    )

    converted = _register_sharding._strategy_to_spec(strategy)

    assert [spec.placements for spec in converted] == [(Shard(0),), (Replicate(),)]


# --- return count ----------------------------------------------------------


def test_an_operation_without_a_schema_returns_one_value():
    assert _register_sharding._return_count(object()) == 1


def test_the_return_count_follows_the_schema_returns():
    class _Schema:
        returns = (1, 2, 3)

    class _Operation:
        _schema = _Schema()

    assert _register_sharding._return_count(_Operation()) == 3


# --- schema info -----------------------------------------------------------


def test_a_function_marks_the_first_integer_parameter_static():
    def operation(a, b: int, *, c: int = 1):
        return a

    info = _register_sharding._schema_info(operation)

    assert info.static_argnum == 1
    assert info.static_kwargkey == ["c"]
    assert info.needs_pytree is True


def test_a_function_without_integers_uses_the_default_threshold():
    def operation(a, b):
        return a

    info = _register_sharding._schema_info(operation)

    assert info.static_argnum == 100
    assert info.static_kwargkey is None


def test_an_operation_without_inspectable_parameters_is_accepted():
    info = _register_sharding._schema_info(object())

    assert info.static_argnum == 100
    assert info.static_kwargkey is None


def test_schema_arguments_drive_the_static_position():
    class IntType:
        name = "int"

    class OptionalType:
        name = "Optional"

    class _Argument:
        def __init__(self, name, argument_type, kwarg_only=False):
            self.name = name
            self.type = argument_type
            self.kwarg_only = kwarg_only

    class _Schema:
        def __init__(self):
            self.arguments = [
                _Argument("a", None),
                _Argument("b", IntType()),
                _Argument("c", OptionalType(), kwarg_only=True),
            ]

    class _Operation:
        _schema = _Schema()

    info = _register_sharding._schema_info(_Operation())

    assert info.static_argnum == 1
    assert info.static_kwargkey == ["c"]


# --- strategy construction -------------------------------------------------


def test_a_custom_rule_expands_into_full_mesh_strategies():
    schema = OpSchema(
        lambda a, b: a,
        (strategy([Shard(0)], (4, 4)), strategy([Replicate()], (2,))),
        {},
    )

    def rule(weight, indices):
        return [((Shard(1),), (Shard(0), Shard(0)))]

    result = _register_sharding._custom_strategy(rule, mesh(), schema)

    assert len(result.strategies) == 1
    assert result.strategies[0].output_specs.placements == (Shard(1),)
    assert [
        spec.placements for spec in result.strategies[0].input_specs
    ] == [(Shard(0),), (Shard(0),)]


def test_a_multi_output_operation_offsets_the_input_positions():
    class _Schema:
        returns = (1, 2)

    class _Operation:
        _schema = _Schema()

        def __call__(self, *args):
            return None

    schema = OpSchema(
        _Operation(),
        (strategy([Shard(0)], (4,)), strategy([Replicate()], (2,))),
        {},
    )

    def rule(*args):
        return [((Shard(0), Shard(1)), (Replicate(), Replicate()))]

    result = _register_sharding._custom_strategy(rule, mesh(), schema)

    outputs = result.strategies[0].output_specs
    assert isinstance(outputs, tuple)
    assert [spec.placements for spec in outputs] == [(Shard(0),), (Shard(1),)]
    assert len(result.strategies[0].input_specs) == 2


def test_an_in_place_operation_must_keep_its_layout():
    def add_(*args):
        return None

    schema = OpSchema(add_, (strategy([Shard(0)], (4,)),), {})

    def rule(*args):
        return [((Shard(0),), (Shard(0),))]

    result = _register_sharding._custom_strategy(rule, mesh(), schema)

    assert result.strategies[0].output_specs.placements == (Shard(0),)


def test_an_in_place_layout_change_is_rejected():
    def add_(*args):
        return None

    schema = OpSchema(add_, (strategy([Shard(0)], (4,)),), {})

    def rule(*args):
        return [((Shard(1),), (Shard(1),))]

    with pytest.raises(RuntimeError, match="in-place placement change"):
        _register_sharding._custom_strategy(rule, mesh(), schema)


# --- decorator -------------------------------------------------------------


def test_the_decorator_registers_and_returns_the_rule():
    class _Operation:
        def __call__(self, *args):
            return None

    operation = _Operation()
    propagator = DTensor._op_dispatcher.sharding_propagator
    try:

        @_register_sharding.register_sharding(operation)
        def rule(*args):
            return [((Replicate(),), (Replicate(),))]

        entry = propagator.op_strategy_funcs[operation]
        assert entry.args == (rule,)
        assert operation in propagator.op_to_schema_info
        assert rule.__name__ == "rule"
    finally:
        propagator.op_strategy_funcs.pop(operation, None)
        propagator.op_to_schema_info.pop(operation, None)


def test_a_sequence_of_operations_is_registered_together():
    class _Operation:
        def __call__(self, *args):
            return None

    operations = (_Operation(), _Operation())
    propagator = DTensor._op_dispatcher.sharding_propagator
    try:

        @_register_sharding.register_sharding(list(operations))
        def rule(*args):
            return [((Replicate(),), (Replicate(),))]

        assert all(
            operation in propagator.op_strategy_funcs for operation in operations
        )
    finally:
        for operation in operations:
            propagator.op_strategy_funcs.pop(operation, None)
            propagator.op_to_schema_info.pop(operation, None)
