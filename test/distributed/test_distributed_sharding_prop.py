"""Placement propagation on top of the operation strategy registry.

The propagator is exercised with small stand-ins for meshes and strategies so
that the rule lookup, suggestion and metadata handling can be checked without
creating distributed tensors.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor import _sharding_prop as module
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import (
    OpInfo,
    OpSchema,
    OpSpec,
    OpStrategy,
    OutputSharding,
    PlacementStrategy,
    RuntimeSchemaInfo,
    TupleStrategy,
)
from tensorplay.distributed.tensor._sharding_prop import ShardingPropagator
from tensorplay.distributed.tensor.placement_types import Replicate, Shard

# --- fixtures --------------------------------------------------------------


class Mesh:
    """Minimal mesh exposing what propagation helpers read."""

    def __init__(self, ndim=2, sizes=None, coordinate=None):
        self.ndim = ndim
        self.shape = tuple(sizes or (2,) * ndim)
        self._coordinate = coordinate if coordinate is not None else (0,) * ndim

    def size(self, dim=None):
        if dim is None:
            return 1
        return self.shape[dim]

    def get_local_rank(self, dim):
        return 0

    def get_coordinate(self):
        return self._coordinate


def meta(shape=(4, 4), dtype=None):
    stride = []
    running = 1
    for size in reversed(tuple(shape)):
        stride.append(running)
        running *= int(size)
    return TensorMeta(tuple(shape), tuple(reversed(stride)), dtype or tp.float32)


@pytest.fixture
def mesh():
    return Mesh()


def spec(placements=(Shard(0), Replicate()), shape=(4, 4), mesh=None):
    return DTensorSpec(mesh or Mesh(), placements, meta(shape))


@pytest.fixture
def propagator():
    return ShardingPropagator()


def replicated(shape=(4, 4)):
    return spec((Replicate(), Replicate()), shape)


def strategy(output=None, inputs=None, cost=None):
    return OpStrategy(
        [
            OpSpec(
                output if output is not None else replicated(),
                input_specs=inputs,
                redistribute_cost=cost,
            )
        ]
    )


# --- initial state ---------------------------------------------------------


def test_new_propagator_has_default_lookup_tables(propagator):
    assert propagator.op_to_rules == {}
    assert propagator.op_strategy_funcs == {}
    assert propagator.op_single_dim_strategy_funcs == {}
    assert propagator.op_to_schema_info == {}
    assert propagator.op_to_schema_info_for_single_dim_strategy == {}


def test_default_shape_arguments_cover_factory_operations(propagator):
    assert propagator.op_to_shape_and_stride_idx["new_empty"] == 1
    assert propagator.op_to_shape_and_stride_idx["new_empty_strided"] == (1, 2)
    assert propagator.op_to_shape_and_stride_idx["expand"] == 1
    assert propagator.op_to_shape_and_stride_idx["_unsafe_view"] == 1


def test_default_squeeze_variants(propagator):
    assert propagator.squeeze_op_to_dims_variant == {
        "squeeze": "squeeze",
        "squeeze_": "squeeze_",
        "squeeze_dims": "squeeze_dims",
        "squeeze_dims_": "squeeze_dims_",
    }


# --- registration ----------------------------------------------------------


def test_rule_registration_returns_the_rule(propagator):
    rule = lambda schema: None

    assert propagator.register_sharding_prop_rule("op", rule) is rule
    assert propagator.op_to_rules["op"] is rule


def test_rule_registration_stores_the_schema_info(propagator):
    info = RuntimeSchemaInfo(static_argnum=1)

    propagator.register_sharding_prop_rule("op", lambda schema: None, info)

    assert propagator.op_to_schema_info["op"] is info


def test_rule_registration_clears_the_cache(propagator):
    schema = OpSchema("op", (replicated(),), {})
    propagator.propagate_op_sharding.cache(schema)
    assert propagator.propagate_op_sharding.cache_info().currsize == 1

    propagator.register_sharding_prop_rule("op", lambda schema: None)

    assert propagator.propagate_op_sharding.cache_info().currsize == 0


def test_strategy_registration_returns_the_rule(propagator):
    rule = lambda schema: None

    assert propagator.register_op_strategy("op", rule) is rule
    assert propagator.op_strategy_funcs["op"] is rule


def test_strategy_registration_clears_the_cache(propagator):
    schema = OpSchema("op", (replicated(),), {})
    propagator.propagate_op_sharding.cache(schema)

    propagator.register_op_strategy("op", lambda schema: None)

    assert propagator.propagate_op_sharding.cache_info().currsize == 0


def test_single_dim_registration_returns_the_info(propagator):
    info = SimpleNamespace(func=lambda: None)

    assert propagator.register_single_dim_op_strategy("op", info) is info
    assert propagator.op_single_dim_strategy_funcs["op"] is info


def test_single_dim_registration_clears_the_cache(propagator):
    schema = OpSchema("op", (replicated(),), {})
    propagator.propagate_op_sharding.cache(schema)

    propagator.register_single_dim_op_strategy("op", SimpleNamespace())

    assert propagator.propagate_op_sharding.cache_info().currsize == 0


def test_registration_replaces_an_existing_rule(propagator):
    propagator.register_sharding_prop_rule("op", lambda schema: "first")
    propagator.register_sharding_prop_rule("op", lambda schema: "second")

    result = propagator.propagate_op_sharding_non_cached(OpSchema("op", (), {}))

    assert result == "second"


# --- operation naming ------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("add_out", "add"),
        ("add_functional", "add"),
        ("add_default", "add"),
        ("plain", "plain"),
    ],
)
def test_operation_name_strips_variant_suffixes(value, expected):
    assert ShardingPropagator._operation_name(value) == expected


def test_operation_name_keeps_the_last_dotted_component():
    assert ShardingPropagator._operation_name("ns.sub.view_out") == "view"


def test_operation_name_uses_class_and_type_names():
    class Example:
        pass

    assert ShardingPropagator._operation_name(Example) == "Example"
    assert ShardingPropagator._operation_name(Example()) == "Example"


def test_operation_value_prefers_the_exact_key():
    mapping = {"add": "named", "add.Tensor": "exact"}

    assert ShardingPropagator._operation_value(mapping, "add.Tensor") == "exact"


def test_operation_value_falls_back_to_the_operation_name():
    mapping = {"add": "named"}

    assert ShardingPropagator._operation_value(mapping, "ns.add") == "named"


def test_operation_value_returns_none_when_absent():
    assert ShardingPropagator._operation_value({}, "missing") is None


def test_operation_value_rejects_unhashable_operations():
    with pytest.raises(TypeError):
        ShardingPropagator._operation_value({}, SimpleNamespace(name="add"))


# --- global rules ----------------------------------------------------------


@pytest.fixture
def global_registry(monkeypatch):
    from tensorplay.distributed.tensor._ops import utils

    original_prop = dict(utils._PROPAGATION_RULES)
    original_strategy = dict(utils._STRATEGY_RULES)
    original_lookup = utils._lookup_builtin_rule
    utils._PROPAGATION_RULES.clear()
    utils._STRATEGY_RULES.clear()
    utils._lookup_builtin_rule = lambda operation: ("", None)
    yield utils
    utils._PROPAGATION_RULES.clear()
    utils._PROPAGATION_RULES.update(original_prop)
    utils._STRATEGY_RULES.clear()
    utils._STRATEGY_RULES.update(original_strategy)
    utils._lookup_builtin_rule = original_lookup


def test_global_rule_prefers_propagation_rules(global_registry):
    global_registry._PROPAGATION_RULES["custom"] = lambda: "prop"
    global_registry._STRATEGY_RULES["custom"] = lambda: "strategy"

    kind, rule = ShardingPropagator._global_rule("custom")

    assert kind == "prop"
    assert rule() == "prop"


def test_global_rule_then_strategy_rules(global_registry):
    global_registry._STRATEGY_RULES["custom"] = lambda: "strategy"

    kind, rule = ShardingPropagator._global_rule("custom")

    assert kind == "strategy"
    assert rule() == "strategy"


def test_global_rule_falls_back_to_builtin(global_registry):
    global_registry._lookup_builtin_rule = lambda operation: ("builtin", lambda: "x")

    kind, rule = ShardingPropagator._global_rule("custom")

    assert kind == "builtin"
    assert rule() == "x"


def test_global_rule_without_a_match(global_registry):
    assert ShardingPropagator._global_rule("missing") == ("", None)


# --- mesh discovery --------------------------------------------------------


def test_find_mesh_uses_argument_specs(propagator, mesh):
    schema = OpSchema("op", (spec(mesh=mesh),), {})

    assert propagator._find_mesh(schema) is mesh


def test_find_mesh_uses_strategy_arguments(propagator, mesh):
    output = DTensorSpec(mesh, (Replicate(), Replicate()), meta())
    schema = OpSchema("op", (strategy(output),), {})

    assert propagator._find_mesh(schema) is mesh


def test_find_mesh_uses_keyword_specs(propagator):
    mesh = Mesh()

    schema = OpSchema("op", (), {"value": spec(mesh=mesh)})

    assert propagator._find_mesh(schema) is mesh


def test_find_mesh_without_a_spec(propagator):
    assert propagator._find_mesh(OpSchema("op", (1, 2), {})) is None


# --- tensor metadata -------------------------------------------------------


def test_tensor_meta_reads_shape_stride_dtype():
    value = SimpleNamespace(shape=(2, 3), stride=(3, 1), dtype=tp.float32)

    result = ShardingPropagator._tensor_meta(value)

    assert result == TensorMeta((2, 3), (3, 1), tp.float32)


def test_tensor_meta_accepts_callable_strides():
    class Value:
        shape = (2, 3)
        dtype = tp.float32

        def stride(self):
            return (3, 1)

    result = ShardingPropagator._tensor_meta(Value())

    assert result.stride == (3, 1)


@pytest.mark.parametrize("value", [5, SimpleNamespace(shape=(2,))])
def test_tensor_meta_ignores_non_tensors(value):
    assert ShardingPropagator._tensor_meta(value) is None


# --- metadata propagation --------------------------------------------------


def test_meta_propagation_skips_equal():
    propagator = ShardingPropagator()

    assert propagator._propagate_tensor_meta_non_cached(OpSchema("equal", (), {})) is None


def test_meta_propagation_skips_non_callable_operations():
    propagator = ShardingPropagator()

    schema = OpSchema(5, (SimpleNamespace(shape=(2, 2), stride=(2, 1), dtype=tp.float32),), {})

    assert propagator._propagate_tensor_meta_non_cached(schema) is None


def test_meta_propagation_swallows_errors():
    propagator = ShardingPropagator()

    def fail():
        raise RuntimeError("boom")

    schema = OpSchema(
        fail,
        (SimpleNamespace(shape=(2, 2), stride=(2, 1), dtype=tp.float32),),
        {},
    )

    assert propagator._propagate_tensor_meta_non_cached(schema) is None


def test_meta_propagation_single_result():
    propagator = ShardingPropagator()

    def operation(value):
        return SimpleNamespace(shape=(2, 2), stride=(2, 1), dtype=tp.float32)

    result = propagator._propagate_tensor_meta_non_cached(OpSchema(operation, (5,), {}))

    assert result == TensorMeta((2, 2), (2, 1), tp.float32)


def test_meta_propagation_tuple_result_keeps_plain_values():
    propagator = ShardingPropagator()

    def operation(value):
        return (
            SimpleNamespace(shape=(2, 2), stride=(2, 1), dtype=tp.float32),
            5,
        )

    result = propagator._propagate_tensor_meta_non_cached(OpSchema(operation, (5,), {}))

    assert result[0] == TensorMeta((2, 2), (2, 1), tp.float32)
    assert result[1] is None


def test_meta_propagation_list_result():
    propagator = ShardingPropagator()

    def operation(value):
        return [
            SimpleNamespace(shape=(2, 2), stride=(2, 1), dtype=tp.float32),
            SimpleNamespace(shape=(3, 3), stride=(3, 1), dtype=tp.float32),
        ]

    result = propagator._propagate_tensor_meta_non_cached(OpSchema(operation, (5,), {}))

    assert isinstance(result, list)
    assert [item.shape for item in result] == [(2, 2), (3, 3)]


def test_meta_propagation_cached_uses_the_cache(monkeypatch):
    propagator = ShardingPropagator()
    calls = []

    def cached(schema):
        calls.append(schema)
        return "cached"

    monkeypatch.setattr(propagator, "_propagate_tensor_meta_cached", cached)
    schema = OpSchema(lambda: None, (), {})

    assert propagator._propagate_tensor_meta(schema) == "cached"
    assert propagator._propagate_tensor_meta(schema) == "cached"
    assert calls == [schema, schema]


def test_meta_propagation_falls_back_on_unhashable_schema(monkeypatch):
    propagator = ShardingPropagator()

    def cached(schema):
        raise TypeError("unhashable")

    monkeypatch.setattr(propagator, "_propagate_tensor_meta_cached", cached)
    monkeypatch.setattr(
        propagator, "_propagate_tensor_meta_non_cached", lambda schema: "fallback"
    )

    assert propagator._propagate_tensor_meta(OpSchema("x", (), {})) == "fallback"


def test_meta_propagation_uses_non_cached_for_symbolic_shapes(monkeypatch):
    class SymInt(int):
        pass

    SymInt.__name__ = "SymInt"
    propagator = ShardingPropagator()
    schema = OpSchema(
        "x",
        (DTensorSpec(Mesh(), (Replicate(), Replicate()), TensorMeta((SymInt(4),), (1,), tp.float32)),),
        {},
    )
    calls = []
    monkeypatch.setattr(
        propagator, "_propagate_tensor_meta_non_cached", lambda value: calls.append(value) or "live"
    )
    monkeypatch.setattr(
        propagator, "_propagate_tensor_meta_cached", lambda value: "cached"
    )

    assert schema.has_symints is True
    assert propagator._propagate_tensor_meta(schema) == "live"
    assert calls == [schema]


# --- output metadata -------------------------------------------------------


def test_output_spec_passthrough_without_metadata():
    value = replicated()

    assert (
        ShardingPropagator._create_output_spec_with_new_tensor_meta("op", value, None)
        is value
    )


def test_output_spec_gets_new_metadata():
    value = replicated()

    result = ShardingPropagator._create_output_spec_with_new_tensor_meta(
        "op", value, meta((2, 2))
    )

    assert result is not value
    assert result.placements == value.placements
    assert result.shape == (2, 2)


def test_output_spec_rejects_wrong_metadata_for_single_result():
    with pytest.raises(ValueError, match="has one result but metadata contains 2"):
        ShardingPropagator._create_output_spec_with_new_tensor_meta(
            "op", replicated(), (meta(), meta())
        )


def test_output_spec_handles_multiple_results():
    result = ShardingPropagator._create_output_spec_with_new_tensor_meta(
        "op", (replicated(), replicated()), (meta((2, 2)), meta((3, 3)))
    )

    assert isinstance(result, tuple)
    assert [item.shape for item in result] == [(2, 2), (3, 3)]


def test_output_spec_rejects_count_mismatch():
    with pytest.raises(ValueError, match="output spec count for op is 2, metadata count is 3"):
        ShardingPropagator._create_output_spec_with_new_tensor_meta(
            "op", (replicated(), replicated()), [meta(), meta(), meta()]
        )


def test_output_spec_rejects_invalid_element_metadata():
    with pytest.raises(ValueError, match="output 1 for op has invalid metadata"):
        ShardingPropagator._create_output_spec_with_new_tensor_meta(
            "op", (replicated(), replicated()), (meta(), ("invalid",))
        )


def test_output_spec_keeps_plain_entries():
    result = ShardingPropagator._create_output_spec_with_new_tensor_meta(
        "op", [replicated(), 5], [meta((2, 2)), None]
    )

    assert isinstance(result, list)
    assert result[0].shape == (2, 2)
    assert result[1] == 5


def test_output_spec_passthrough_for_plain_values():
    assert (
        ShardingPropagator._create_output_spec_with_new_tensor_meta(
            "op", "value", meta()
        )
        == "value"
    )


def test_attach_tensor_meta_keeps_a_spec_without_metadata():
    value = replicated()

    assert ShardingPropagator._attach_tensor_meta(value, None) is value


def test_attach_tensor_meta_rebuilds_a_spec():
    result = ShardingPropagator._attach_tensor_meta(replicated(), meta((2, 2)))

    assert result.shape == (2, 2)


def test_attach_tensor_meta_walks_tuples():
    result = ShardingPropagator._attach_tensor_meta(
        (replicated(), 5), (meta((2, 2)), None)
    )

    assert result[0].shape == (2, 2)
    assert result[1] == 5


def test_attach_tensor_meta_ignores_plain_values():
    assert ShardingPropagator._attach_tensor_meta(5, meta()) == 5


def test_attach_result_meta_updates_output_sharding():
    sharding = OutputSharding(replicated())

    result = ShardingPropagator._attach_result_meta(sharding, meta((2, 2)))

    assert result is sharding
    assert result.output_spec.shape == (2, 2)


def test_attach_result_meta_handles_plain_results():
    result = ShardingPropagator._attach_result_meta(replicated(), meta((2, 2)))

    assert result.shape == (2, 2)


# --- strategy conversion ---------------------------------------------------


def test_to_strategy_returns_metadata_without_a_mesh():
    value = meta()

    assert ShardingPropagator._to_strategy(value) is value


def test_to_strategy_builds_replicated_output_for_metadata():
    value = meta()

    result = ShardingPropagator._to_strategy(value, Mesh(2))

    assert isinstance(result, OpStrategy)
    assert result.strategies[0].output_spec.placements == (Replicate(), Replicate())
    assert result.strategies[0].output_spec.tensor_meta is value


def test_to_strategy_wraps_specs():
    result = ShardingPropagator._to_strategy(replicated())

    assert isinstance(result, OpStrategy)
    assert result.strategies[0].output_spec.placements == (Replicate(), Replicate())


def test_to_strategy_wraps_tuples():
    result = ShardingPropagator._to_strategy((replicated(), replicated()))

    assert isinstance(result, TupleStrategy)
    assert len(result.childs) == 2


def test_to_strategy_keeps_mixed_tuples_flat():
    result = ShardingPropagator._to_strategy((replicated(), 5))

    assert isinstance(result, tuple)
    assert not isinstance(result, TupleStrategy)
    assert result[1] == 5


def test_to_strategy_wraps_lists():
    result = ShardingPropagator._to_strategy([replicated()])

    assert isinstance(result, TupleStrategy)


def test_to_strategy_maps_dictionaries():
    result = ShardingPropagator._to_strategy({"a": replicated(), "b": 5})

    assert isinstance(result["a"], OpStrategy)
    assert result["b"] == 5


def test_to_strategy_passes_plain_values_through():
    assert ShardingPropagator._to_strategy(5) == 5


def test_wrap_with_op_strategy_converts_auxiliary_arguments():
    value = meta()
    schema = OpSchema("gather", (value, replicated(), 5), {"dim": 0})

    result = ShardingPropagator._wrap_with_op_strategy(schema)

    assert isinstance(result.args_schema[0], OpStrategy)
    assert result.args_schema[0].strategies[0].output_spec.placements == (
        Replicate(),
        Replicate(),
    )
    assert isinstance(result.args_schema[1], OpStrategy)
    assert result.args_schema[2] == 5
    assert result.kwargs_schema["dim"] == 0


def test_wrap_with_op_strategy_keeps_metadata_for_regular_arguments():
    value = meta()
    schema = OpSchema("my_custom_op", (value, replicated()), {})

    result = ShardingPropagator._wrap_with_op_strategy(schema)

    assert result.args_schema[0] is value
    assert isinstance(result.args_schema[1], OpStrategy)


def test_wrap_with_op_strategy_converts_keywords():
    schema = OpSchema("scatter", (), {"source": replicated()})

    result = ShardingPropagator._wrap_with_op_strategy(schema)

    assert isinstance(result.kwargs_schema["source"], OpStrategy)


def test_strategy_schema_is_the_wrapped_schema():
    schema = OpSchema("my_custom_op", (replicated(),), {})

    result = ShardingPropagator._strategy_schema(schema)

    assert isinstance(result.args_schema[0], OpStrategy)


# --- strategy invocation ---------------------------------------------------


def test_call_strategy_uses_explicit_argument_names(mesh):
    def rule(op, args_schema, kwargs_schema):
        return op, args_schema, kwargs_schema

    schema = OpSchema("op", (1, 2), {"k": 3})

    assert ShardingPropagator._call_strategy(rule, schema, mesh) == (
        "op",
        (1, 2),
        {"k": 3},
    )


def test_call_strategy_passes_mesh_and_schema(mesh):
    def rule(mesh_argument, schema):
        return mesh_argument, schema

    schema = OpSchema("op", (1, 2), {})
    result = ShardingPropagator._call_strategy(rule, schema, mesh)

    assert result[0] is mesh
    assert result[1].op == "op"


def test_call_strategy_passes_mesh_and_wrapped_schema(mesh):
    def rule(device_mesh, schema):
        return device_mesh, schema

    result = ShardingPropagator._call_strategy(
        rule, OpSchema("op", (replicated(),), {}), mesh
    )

    assert result[0] is mesh
    assert isinstance(result[1].args_schema[0], OpStrategy)


def test_call_strategy_single_schema_argument(mesh):
    def rule(schema):
        return schema

    schema = OpSchema("op", (1,), {})

    assert ShardingPropagator._call_strategy(rule, schema, mesh) is schema


def test_call_strategy_schema_with_extra_arguments(mesh):
    def rule(schema, *args, **kwargs):
        return schema, args, kwargs

    schema = OpSchema("op", (1, 2, 3), {"k": 4})
    result = ShardingPropagator._call_strategy(rule, schema, mesh)

    assert result[0] is schema
    assert result[1] == (2, 3)
    assert result[2] == {"k": 4}


def test_call_strategy_passes_plain_arguments(mesh):
    def rule(first, second):
        return first, second

    schema = OpSchema("op", (1, 2), {})

    assert ShardingPropagator._call_strategy(rule, schema, mesh) == (1, 2)


def test_call_strategy_calls_a_no_argument_rule(mesh):
    def rule(**kwargs):
        return kwargs

    assert ShardingPropagator._call_strategy(rule, OpSchema("op", (1,), {}), mesh) == {}


# --- strategy output -------------------------------------------------------


def test_strategy_output_selects_the_output_spec():
    output = replicated()

    result = ShardingPropagator._strategy_output(strategy(output))

    assert isinstance(result, OutputSharding)
    assert result.output_spec is output


def test_strategy_output_rejects_empty_strategies():
    with pytest.raises(ValueError, match="strategy has no choices"):
        ShardingPropagator._strategy_output(OpStrategy([]))


def test_strategy_output_collects_tuple_children():
    result = ShardingPropagator._strategy_output(
        TupleStrategy([strategy(replicated()), strategy(spec((Shard(1), Replicate())))])
    )

    assert isinstance(result.output_spec, tuple)
    assert [item.placements for item in result.output_spec] == [
        (Replicate(), Replicate()),
        (Shard(1), Replicate()),
    ]


def test_strategy_output_returns_unconvertible_tuple_strategy():
    value = TupleStrategy([replicated()])

    assert ShardingPropagator._strategy_output(value) is value


def test_strategy_output_passes_values_through():
    assert ShardingPropagator._strategy_output(5) == 5


# --- tuple strategies ------------------------------------------------------


def test_tuple_propagation_selects_each_child(propagator):
    input_spec = replicated()
    children = [
        strategy(replicated(), [input_spec]),
        strategy(spec((Shard(1), Replicate())), [input_spec]),
    ]

    result = propagator._propagate_tuple_strategy(
        OpSchema("op", (replicated(),), {}), TupleStrategy(children), [meta(), meta()]
    )

    assert [item.placements for item in result.output_spec] == [
        (Replicate(), Replicate()),
        (Shard(1), Replicate()),
    ]
    assert result.needs_redistribute is False


def test_tuple_propagation_drops_outputs_without_metadata(propagator):
    children = [strategy(replicated(), [replicated()])]

    result = propagator._propagate_tuple_strategy(
        OpSchema("op", (replicated(),), {}), TupleStrategy(children), None
    )

    assert result.output_spec is None


def test_tuple_propagation_reports_matching_inputs(propagator):
    input_spec = replicated()
    children = [strategy(spec((Shard(0), Replicate())), [input_spec])]

    result = propagator._propagate_tuple_strategy(
        OpSchema("op", (spec((Shard(0), Replicate())),), {}),
        TupleStrategy(children),
        [meta()],
    )

    assert result.needs_redistribute is True
    assert result.redistribute_schema.args_schema[0].placements == (
        Replicate(),
        Replicate(),
    )


def test_tuple_propagation_handles_nested_argument_tuples(propagator):
    input_spec = replicated()
    children = [strategy(replicated(), [input_spec]) for _ in range(2)]

    result = propagator._propagate_tuple_strategy(
        OpSchema("op", ((spec((Shard(0), Replicate())), spec((Shard(0), Replicate()))),), {}),
        TupleStrategy(children),
        [meta(), meta()],
    )

    assert result.redistribute_schema.args_schema[0][1].placements == (
        Replicate(),
        Replicate(),
    )


def test_tuple_propagation_keeps_plain_entries(propagator):
    children = [strategy(replicated(), [replicated()])]

    result = propagator._propagate_tuple_strategy(
        OpSchema("op", ((spec((Shard(0), Replicate())), 5),), {}),
        TupleStrategy(children),
        [meta()],
    )

    assert result.redistribute_schema.args_schema[0][1] == 5


def test_tuple_propagation_rejects_non_strategy_children(propagator):
    with pytest.raises(AssertionError, match="tuple strategy child must be an operation"):
        propagator._propagate_tuple_strategy(
            OpSchema("op", (replicated(),), {}), TupleStrategy([replicated()]), [meta()]
        )


# --- suggestions -----------------------------------------------------------


def test_suggestion_without_input_specs(propagator):
    selected = OpSpec(replicated(), input_specs=None)

    assert propagator._strategy_suggestion(
        OpSchema("op", (replicated(),), {}), selected
    ) == (None, False)


def test_suggestion_with_matching_inputs(propagator):
    current = replicated()
    selected = OpSpec(replicated(), input_specs=[current])

    assert propagator._strategy_suggestion(
        OpSchema("op", (current,), {}), selected
    ) == (None, False)


def test_suggestion_reports_redistribution(propagator):
    current = spec((Shard(0), Replicate()))
    selected = OpSpec(replicated(), input_specs=[replicated()])

    suggestion, needed = propagator._strategy_suggestion(
        OpSchema("op", (current,), {}), selected
    )

    assert needed is True
    assert suggestion.args_schema[0].placements == (Replicate(), Replicate())


def test_suggestion_rejects_too_few_positions(propagator):
    selected = OpSpec(replicated(), input_specs=[replicated()])

    with pytest.raises(ValueError, match="smaller than schema input count"):
        propagator._strategy_suggestion(
            OpSchema("op", (replicated(), replicated()), {}), selected
        )


def test_suggestion_rejects_too_many_positions(propagator):
    selected = OpSpec(replicated(), input_specs=[replicated()])

    with pytest.raises(ValueError, match="larger than schema input count"):
        propagator._strategy_suggestion(OpSchema("op", (), {}), selected)


def test_suggestion_walks_nested_arguments(propagator):
    selected = OpSpec(replicated(), input_specs=[replicated(), replicated()])

    suggestion, needed = propagator._strategy_suggestion(
        OpSchema(
            "op",
            ((spec((Shard(0), Replicate())), 5),),
            {"value": spec((Shard(0), Replicate()))},
        ),
        selected,
    )

    assert needed is True
    assert suggestion.args_schema[0][1] == 5
    assert suggestion.kwargs_schema["value"].placements == (Replicate(), Replicate())


# --- shape and stride adjustment -------------------------------------------


def test_shape_adjustment_updates_the_shape_argument(propagator):
    schema = OpSchema("expand", (1, 1, (8, 4)), {})

    result = propagator._adjust_shape_and_stride_args(
        meta((8, 4)), schema, spec((Shard(0), Replicate()), (8, 4))
    )

    assert len(result.args_schema) == 3
    assert result.args_schema[1] == (4, 4)


def test_shape_adjustment_updates_shape_and_stride(propagator):
    schema = OpSchema("new_empty_strided", (1, (8, 4), (4, 1)), {})

    result = propagator._adjust_shape_and_stride_args(
        meta((8, 4)), schema, spec((Shard(0), Replicate()), (8, 4))
    )

    assert result.args_schema[1] == (4, 4)
    assert result.args_schema[2] == (4, 1)


def test_shape_adjustment_requires_a_known_operation(propagator):
    with pytest.raises(KeyError, match="other"):
        propagator._adjust_shape_and_stride_args(
            meta(), OpSchema("other", (1,), {}), replicated()
        )


# --- squeeze adjustment ----------------------------------------------------


def test_squeeze_ignores_non_tensor_arguments(propagator):
    assert propagator._adjust_squeeze_to_global_singletons(OpSchema("squeeze", (5,), {})) is None


def test_squeeze_requires_metadata(propagator):
    schema = OpSchema(
        "squeeze", (DTensorSpec(Mesh(), (Replicate(), Replicate()), None),), {}
    )

    with pytest.raises(RuntimeError, match="squeeze requires tensor metadata"):
        propagator._adjust_squeeze_to_global_singletons(schema)


def test_squeeze_uses_all_singleton_dimensions(propagator):
    schema = OpSchema("squeeze", (replicated((1, 1, 4)),), {})

    result = propagator._adjust_squeeze_to_global_singletons(schema)

    assert result.op == "squeeze"
    assert result.args_schema[1] == (0, 1)


def test_squeeze_keeps_an_explicit_singleton(propagator):
    schema = OpSchema("squeeze", (replicated((1, 4, 4)),), {"dim": 0})

    result = propagator._adjust_squeeze_to_global_singletons(schema)

    assert result.args_schema[1] == (0,)


def test_squeeze_keeps_an_empty_variant_for_a_non_singleton(propagator):
    schema = OpSchema("squeeze", (replicated((1, 4, 4)),), {"dim": 1})

    result = propagator._adjust_squeeze_to_global_singletons(schema)

    assert result.args_schema[1] == ()


def test_squeeze_normalizes_negative_dimensions(propagator):
    schema = OpSchema("squeeze", (replicated((1, 4, 1)),), {"dim": (-1, 0)})

    result = propagator._adjust_squeeze_to_global_singletons(schema)

    assert result.args_schema[1] == (2, 0)


def test_squeeze_ignores_out_of_range_dimensions(propagator):
    schema = OpSchema("squeeze", (replicated((1, 4, 1)),), {"dim": (-5,)})

    result = propagator._adjust_squeeze_to_global_singletons(schema)

    assert result.args_schema[1] == ()


def test_squeeze_reads_the_positional_dimension(propagator):
    schema = OpSchema("squeeze", (replicated((1, 4, 1)), 0))

    result = propagator._adjust_squeeze_to_global_singletons(schema)

    assert result.args_schema[1] == (0,)


def test_squeeze_dims_leaves_matching_dimensions_alone(propagator):
    schema = OpSchema("squeeze_dims", (replicated((1, 4, 1)), (0, 2)), {})

    assert propagator._adjust_squeeze_to_global_singletons(schema) is None


def test_squeeze_dims_rewrites_different_dimensions(propagator):
    schema = OpSchema("squeeze_dims", (replicated((1, 4, 1)), (0, 1)), {})

    result = propagator._adjust_squeeze_to_global_singletons(schema)

    assert result.args_schema[1] == (0,)


def test_squeeze_ignores_unknown_operations(propagator):
    assert propagator._adjust_squeeze_to_global_singletons(
        OpSchema("custom_reshape", (replicated(),), {})
    ) is None


# --- schema propagation ----------------------------------------------------


def test_propagation_accepts_a_direct_rule(propagator):
    output = replicated()
    propagator.register_sharding_prop_rule("custom_a", lambda schema: output)

    result = propagator._propagate_schema(OpSchema("custom_a", (replicated(),), {}))

    assert isinstance(result, OutputSharding)
    assert result.output_spec.placements == output.placements
    assert result.needs_redistribute is False


def test_propagation_accepts_an_output_sharding(propagator):
    propagator.register_sharding_prop_rule(
        "custom_b", lambda schema: OutputSharding(spec((Shard(1), Replicate())))
    )

    result = propagator._propagate_schema(OpSchema("custom_b", (replicated(),), {}))

    assert result.output_spec.placements == (Shard(1), Replicate())


def test_propagation_retries_with_the_redistribute_schema(propagator):
    calls = []

    def rule(schema):
        calls.append(schema)
        if len(calls) == 1:
            return OutputSharding(
                None,
                redistribute_schema=OpSchema("custom_c", (replicated(),), {}),
            )
        return OutputSharding(spec((Shard(1), Replicate())))

    propagator.register_sharding_prop_rule("custom_c", rule)

    result = propagator._propagate_schema(OpSchema("custom_c", (replicated(),), {}))

    assert len(calls) == 2
    assert result.output_spec.placements == (Shard(1), Replicate())
    assert result.needs_redistribute is True


def test_propagation_retry_without_metadata_keeps_the_spec_empty(propagator):
    calls = []

    def rule(schema):
        calls.append(schema)
        if len(calls) == 1:
            return OutputSharding(None, redistribute_schema=OpSchema("custom_d", (replicated(),), {}))
        return spec((Replicate(), Replicate()))

    propagator.register_sharding_prop_rule("custom_d", rule)

    result = propagator._propagate_schema(OpSchema("custom_d", (replicated(),), {}))

    assert result.output_spec is None
    assert result.needs_redistribute is True


def test_propagation_accepts_a_strategy(propagator):
    output = spec((Shard(0), Replicate()))
    propagator.register_op_strategy(
        "custom_e", lambda schema: strategy(output, [replicated()])
    )

    result = propagator._propagate_schema(OpSchema("custom_e", (replicated(),), {}))

    assert result.output_spec.placements == output.placements


def test_propagation_rejects_an_empty_strategy(propagator):
    propagator.register_op_strategy("custom_f", lambda schema: OpStrategy([]))

    result = propagator._propagate_schema(OpSchema("custom_f", (replicated(),), {}))

    assert result.output_spec is None
    assert result.failed_reason == "strategy has no choices"


def test_propagation_accepts_a_strategy_returning_a_spec(propagator):
    propagator.register_op_strategy(
        "custom_g", lambda schema: spec((Shard(1), Replicate()))
    )

    result = propagator._propagate_schema(OpSchema("custom_g", (replicated(),), {}))

    assert result.output_spec.placements == (Shard(1), Replicate())
    assert result.needs_redistribute is False


def test_propagation_wraps_tuple_strategies(propagator):
    children = [
        strategy(replicated(), [replicated()]),
        strategy(spec((Shard(1), Replicate())), [replicated()]),
    ]
    propagator.register_op_strategy("custom_h", lambda schema: TupleStrategy(children))

    result = propagator._propagate_schema(OpSchema("custom_h", (replicated(),), {}))

    assert isinstance(result, OutputSharding)
    assert result.output_spec is None


def test_propagation_passes_unknown_results_through(propagator):
    propagator.register_sharding_prop_rule("custom_i", lambda schema: "raw")

    assert propagator._propagate_schema(OpSchema("custom_i", (replicated(),), {})) == "raw"


def test_propagation_uses_the_operation_name_fallback(propagator):
    propagator.register_sharding_prop_rule(
        "custom_j", lambda schema: OutputSharding(replicated())
    )

    result = propagator._propagate_schema(
        OpSchema("ns.custom_j_out", (replicated(),), {})
    )

    assert result.output_spec.placements == (Replicate(), Replicate())


def test_propagation_injects_registered_schema_info(propagator):
    info = RuntimeSchemaInfo(static_argnum=1)
    seen = []
    propagator.register_sharding_prop_rule(
        "custom_k", lambda schema: seen.append(schema.schema_info) or OutputSharding(replicated()), info
    )

    propagator._propagate_schema(OpSchema("custom_k", (replicated(),), {}))

    assert seen == [info]


def test_propagation_keeps_explicit_schema_info(propagator):
    registered = RuntimeSchemaInfo(static_argnum=1)
    explicit = RuntimeSchemaInfo(static_argnum=2)
    seen = []
    propagator.register_sharding_prop_rule(
        "custom_l", lambda schema: seen.append(schema.schema_info) or OutputSharding(replicated()), registered
    )

    propagator._propagate_schema(
        OpSchema("custom_l", (replicated(),), {}, schema_info=explicit)
    )

    assert seen == [explicit]


def test_propagation_without_a_rule(propagator):
    assert propagator._propagate_schema(OpSchema("completely_unknown", (replicated(),), {})) is None


def test_propagation_uses_single_dim_strategies(propagator, monkeypatch):
    from tensorplay.distributed.tensor._ops import single_dim_strategy

    captured = []

    def expand(mesh, schema, info, metadata):
        def call(op, args_meta, kwargs_meta):
            captured.append((mesh, info, metadata))
            return strategy(replicated(), [replicated()])

        return call

    monkeypatch.setattr(
        single_dim_strategy, "_expand_single_dim_strategy_to_mesh", expand
    )
    propagator.op_single_dim_strategy_funcs["custom_m"] = SimpleNamespace(func=lambda: None)

    result = propagator._propagate_schema(OpSchema("custom_m", (replicated(),), {}))

    assert result.output_spec.placements == (Replicate(), Replicate())
    assert len(captured) == 1


class FakeDecomposition:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.ensured = []

    def has_decomp(self, operation):
        return True

    def ensure_schema_info(self, operation):
        self.ensured.append(operation)

    def propagate_strategy(self, schema, metadata):
        if self.error is not None:
            raise self.error
        return self.result


def test_propagation_uses_decompositions(propagator):
    propagator.decomp_strategy = FakeDecomposition(
        strategy(spec((Shard(0), Replicate())), [replicated()])
    )

    result = propagator._propagate_schema(OpSchema("custom_n", (replicated(),), {}))

    assert result.output_spec.placements == (Shard(0), Replicate())
    assert propagator.decomp_strategy.ensured == ["custom_n"]


def test_propagation_handles_decompositions_returning_nothing(propagator):
    propagator.decomp_strategy = FakeDecomposition(None)

    assert propagator._propagate_schema(OpSchema("custom_o", (replicated(),), {})) is None


def test_propagation_wraps_decomposition_failures(propagator):
    propagator.decomp_strategy = FakeDecomposition(error=RuntimeError("boom"))

    with pytest.raises(NotImplementedError, match="decomposition propagation failed"):
        propagator._propagate_schema(OpSchema("custom_p", (replicated(),), {}))


def test_propagation_applies_scalar_shape_adjusters(propagator):
    propagator.op_to_scalar_shape_adjuster["custom_q"] = (
        lambda specs, schema: OpSchema("custom_q", (1,), {"x": 2})
    )
    propagator.register_op_strategy(
        "custom_q", lambda schema: strategy(replicated(), [spec((Shard(0), Replicate()))])
    )

    result = propagator._propagate_schema(OpSchema("custom_q", (replicated(),), {}))

    assert result.redistribute_schema.args_schema == (1,)
    assert result.redistribute_schema.kwargs_schema == {"x": 2}
    assert result.needs_redistribute is True


def test_propagation_adjusts_squeeze_schemas(propagator):
    propagator.register_op_strategy(
        "squeeze",
        lambda schema: strategy(replicated((1, 1, 4)), [replicated((1, 1, 4))]),
    )

    result = propagator._propagate_schema(OpSchema("squeeze", (replicated((1, 1, 4)),), {}))

    assert result.redistribute_schema.op == "squeeze"
    assert result.redistribute_schema.args_schema[1] == (0, 1)
    assert result.needs_redistribute is True


# --- non-cached entry points ----------------------------------------------


def test_non_cached_propagation_dispatches_schemas(propagator):
    propagator.register_sharding_prop_rule(
        "custom_r", lambda schema: OutputSharding(replicated())
    )

    result = propagator.propagate_op_sharding_non_cached(
        OpSchema("custom_r", (replicated(),), {})
    )

    assert isinstance(result, OutputSharding)


def test_non_cached_propagation_calls_named_rules(propagator):
    propagator.register_sharding_prop_rule(
        "custom_s", lambda *args: ("rule", args)
    )

    assert propagator.propagate_op_sharding_non_cached("custom_s", 1) == ("rule", (1,))


def test_non_cached_propagation_calls_named_strategies(propagator):
    propagator.register_op_strategy("custom_t", lambda *args: "strategy")

    assert propagator.propagate_op_sharding_non_cached("custom_t") == "strategy"


def test_non_cached_propagation_uses_global_rules(global_registry, monkeypatch):
    global_registry._lookup_builtin_rule = lambda operation: (
        ("prop", lambda *args: ("builtin", args))
        if operation == "custom_u"
        else ("", None)
    )
    propagator = ShardingPropagator()

    assert propagator.propagate_op_sharding_non_cached("custom_u", 5) == (
        "builtin",
        (5,),
    )


def test_non_cached_propagation_calls_global_strategies_without_arguments(
    global_registry,
):
    global_registry._STRATEGY_RULES["custom_v"] = lambda: "empty"
    propagator = ShardingPropagator()

    assert propagator.propagate_op_sharding_non_cached("custom_v") == "empty"


def test_non_cached_propagation_without_a_rule(propagator):
    assert propagator.propagate_op_sharding_non_cached("custom_missing") is None


# --- top level entry point -------------------------------------------------


def test_propagate_requires_a_schema(propagator):
    with pytest.raises(ValueError, match="OpInfo.schema is required"):
        propagator.propagate(OpInfo())


def test_propagate_uses_the_cache_for_static_shapes(propagator):
    calls = []

    def rule(schema):
        calls.append(schema)
        return OutputSharding(replicated())

    propagator.register_sharding_prop_rule("custom_w", rule)
    schema = OpSchema("custom_w", (replicated(),), {})

    propagator.propagate(OpInfo(schema=schema))
    propagator.propagate(OpInfo(schema=schema))

    assert len(calls) == 1


def test_propagate_skips_the_cache_for_symbolic_shapes(propagator, monkeypatch):
    class SymInt(int):
        pass

    SymInt.__name__ = "SymInt"
    schema = OpSchema(
        "custom_x",
        (
            DTensorSpec(
                Mesh(),
                (Replicate(), Replicate()),
                TensorMeta((SymInt(4), 4), (4, 1), tp.float32),
            ),
        ),
        {},
    )
    assert schema.has_symints is True
    direct = []
    monkeypatch.setattr(
        propagator,
        "propagate_op_sharding_non_cached",
        lambda value: direct.append(value) or "direct",
    )
    monkeypatch.setattr(
        propagator,
        "propagate_op_sharding",
        SimpleNamespace(cache_clear=lambda: None, cache_info=lambda: None),
    )
    info = OpInfo(schema=schema)

    propagator.propagate(info)

    assert info.output_sharding == "direct"
    assert direct == [schema]


# --- clearing --------------------------------------------------------------


def test_clear_empties_the_registries(propagator):
    propagator.register_sharding_prop_rule("custom_y", lambda schema: None)
    propagator.register_op_strategy("custom_z", lambda schema: None)
    propagator.register_single_dim_op_strategy("custom_aa", SimpleNamespace())
    info = RuntimeSchemaInfo()
    propagator.op_to_schema_info["custom_ab"] = info
    propagator.op_to_schema_info_for_single_dim_strategy["custom_ac"] = info
    propagator.propagate_op_sharding.cache(OpSchema("custom_y", (), {}))

    propagator.clear()

    assert propagator.op_to_rules == {}
    assert propagator.op_strategy_funcs == {}
    assert propagator.op_single_dim_strategy_funcs == {}
    assert propagator.op_to_schema_info == {}
    assert propagator.op_to_schema_info_for_single_dim_strategy == {}
    assert propagator.op_to_shape_and_stride_idx == {}
    assert propagator.propagate_op_sharding.cache_info().currsize == 0


def test_clear_keeps_adjusters_and_squeeze_variants(propagator):
    propagator.op_to_scalar_shape_adjuster["custom_ad"] = lambda specs, schema: None

    propagator.clear()

    assert "custom_ad" in propagator.op_to_scalar_shape_adjuster
    assert propagator.squeeze_op_to_dims_variant["squeeze"] == "squeeze"
