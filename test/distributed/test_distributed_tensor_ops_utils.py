"""Placement-rule helpers: registration, dimension maths and strategy expansion.

The mesh is a small stand-in that reports its shape and per-dimension size, so
the layout decisions run without a process group.  The expansion tests build
real operation specs from that mesh.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import OpSchema, OpSpec, OpStrategy, TupleStrategy
from tensorplay.distributed.tensor._ops import utils
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Replicate,
    Shard,
    _StridedShard,
)


class FakeMesh:
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)

    def size(self, dim=None):
        if dim is None:
            value = 1
            for item in self.shape:
                value *= item
            return value
        return self.shape[dim]


class FakeSpec:
    def __init__(self, placements, sizes):
        self.placements = tuple(placements)
        self.mesh = FakeMesh(sizes)


def tensor_meta(shape):
    stride = []
    running = 1
    for size in reversed(shape):
        stride.append(running)
        running *= size
    return TensorMeta(shape, tuple(reversed(stride)), tp.float32)


def input_strategy(placements, shape, mesh):
    spec = DTensorSpec(mesh, tuple(placements), tensor_meta(shape))
    return OpSchema(args_schema=(OpStrategy([OpSpec(spec)]),), kwargs_schema={}, op="sum")


# --- registration ----------------------------------------------------------


def test_propagation_rules_are_registered_by_operation():
    operation = object()

    @utils.register_prop_rule(operation)
    def rule(schema):
        return schema

    assert utils._PROPAGATION_RULES[operation] is rule
    assert rule("value") == "value"
    utils._PROPAGATION_RULES.pop(operation)


def test_strategy_rules_are_registered_by_operation():
    operation = object()

    @utils.register_op_strategy(operation)
    def rule(mesh, schema):
        return schema

    assert utils._STRATEGY_RULES[operation] is rule
    utils._STRATEGY_RULES.pop(operation)


def test_builtin_rules_are_installed_once(monkeypatch):
    utils._install_builtin_rules()

    assert utils._BUILTINS_READY is True


def test_builtin_lookup_covers_propagation_and_strategy_names():
    assert utils._lookup_builtin_rule("sum")[0] == "prop"
    assert utils._lookup_builtin_rule("mm")[0] == "prop"
    assert utils._lookup_builtin_rule("embedding")[0] == "strategy"
    assert utils._lookup_builtin_rule("not_an_operation") == ("", None)


def test_operation_names_drop_modules_and_suffixes():
    assert utils._operation_name("pkg.sum_default") == "sum"
    assert utils._operation_name("pkg.sum") == "sum"
    assert (
        utils._operation_name(type("Op", (), {"name": "pkg.mm_out"})()) == "mm"
    )
    assert utils._operation_name(object()).startswith("object")


def test_schema_values_collect_nested_tensor_specs():
    mesh = FakeMesh((1,))
    spec = DTensorSpec(mesh, (Replicate(),), tensor_meta((2,)))

    schema = type("Schema", (), {"args": (1, spec), "kwargs": {"x": [spec, 2]}})()

    assert len(utils._schema_values(schema)) == 2


def test_schema_values_accept_a_plain_sequence():
    mesh = FakeMesh((1,))
    spec = DTensorSpec(mesh, (Replicate(),), tensor_meta((2,)))

    assert utils._schema_values([spec, (spec,)]) == [spec, spec]


def test_schema_arguments_prefer_keywords():
    schema = type("Schema", (), {"args": (1, 2), "kwargs": {"second": 5}})()

    assert utils._schema_argument(schema, 1, "second") == 5


def test_schema_arguments_fall_back_to_position_and_default():
    schema = type("Schema", (), {"args": (1, 2), "kwargs": {}})()

    assert utils._schema_argument(schema, 1, "second") == 2
    assert utils._schema_argument(schema, 5, "sixth", "fallback") == "fallback"


def test_single_input_rule_replicates_the_input_layout():
    mesh = FakeMesh((1,))
    spec = DTensorSpec(mesh, (Shard(0),), tensor_meta((2,)))

    result = utils._single_input_rule([spec])

    assert result.output_spec == spec
    assert result.output_spec is not spec


def test_single_input_rule_requires_a_tensor_input():
    result = utils._single_input_rule([])

    assert result.output_spec is None
    assert result.failed_reason == "no distributed tensor input"


def test_replicate_strategy_uses_the_first_tensor():
    mesh = FakeMesh((2,))
    spec = DTensorSpec(mesh, (Shard(0),), tensor_meta((4,)))

    strategy = utils.replicate_op_strategy(type("Schema", (), {"args": (1, spec)})())

    assert strategy.placements == (Replicate(),)
    assert strategy.tensor_meta is None


def test_replicate_strategy_needs_a_tensor():
    assert utils.replicate_op_strategy(type("Schema", (), {"args": (1,)})()) is None


# --- dimension helpers -----------------------------------------------------


def test_as_list_wraps_single_values():
    assert utils.as_list(1) == [1]
    assert utils.as_list((1, 2)) == [1, 2]
    assert utils.as_list([1, 2]) == [1, 2]


def test_negative_dimensions_are_counted_from_the_end():
    assert utils.normalize_dim(-1, 3) == 2
    assert utils.normalize_dim(0, 3) == 0


def test_a_non_integer_dimension_is_rejected():
    with pytest.raises(TypeError, match="must be an integer"):
        utils.normalize_dim(1.0, 3)


def test_a_dimension_outside_the_rank_is_rejected():
    with pytest.raises(IndexError, match="outside rank"):
        utils.normalize_dim(3, 3)


def test_missing_dimensions_cover_the_whole_rank():
    assert utils.normalize_dims(None, 3) == (0, 1, 2)


def test_one_dimension_is_wrapped_in_a_tuple():
    assert utils.normalize_dims(1, 3) == (1,)


def test_each_dimension_is_normalised():
    assert utils.normalize_dims([0, -1], 3) == (0, 2)


def test_duplicate_dimensions_are_rejected():
    with pytest.raises(ValueError, match="dimensions must be unique"):
        utils.normalize_dims([1, -2], 3)


def test_inserting_a_dimension_shifts_later_shards():
    placements = utils.shift_shard_dims_after_insert(
        [Shard(1), _StridedShard(2, split_factor=3), Replicate()], insert_dim=0
    )

    assert placements == (
        Shard(2),
        _StridedShard(3, split_factor=3),
        Replicate(),
    )


def test_inserting_a_dimension_keeps_earlier_shards():
    placements = utils.shift_shard_dims_after_insert([Shard(0)], insert_dim=1)

    assert placements == (Shard(0),)


def test_removing_a_dimension_shifts_later_shards():
    placements = utils.shift_shard_dims_after_remove(
        [Shard(0), Shard(2), _StridedShard(3, split_factor=2)], remove_dim=0
    )

    assert placements == (Shard(0), Shard(1), _StridedShard(2, split_factor=2))


def test_removing_a_dimension_keeps_the_removed_shard():
    placements = utils.shift_shard_dims_after_remove([Shard(0), Shard(1)], remove_dim=1)

    assert placements == (Shard(0), Shard(1))


def test_prod_multiplies_every_value():
    assert utils.prod([2, 3, 4]) == 24
    assert utils.prod([]) == 1


# --- shardability ----------------------------------------------------------


def test_a_shardable_dimension_is_reported():
    spec = FakeSpec([Shard(0)], (2,))

    assert utils.is_tensor_shardable((4,), spec) is True


def test_a_dimension_smaller_than_the_mesh_is_not_shardable():
    spec = FakeSpec([Shard(0)], (2,))

    assert utils.is_tensor_shardable((1,), spec) is False


def test_shardability_can_be_restricted_to_one_dimension():
    spec = FakeSpec([Shard(1)], (2,))

    assert utils.is_tensor_shardable((4, 4), spec, dim=0) is True
    assert utils.is_tensor_shardable((4, 4), spec, dim=1) is True


def test_negative_shard_dimensions_are_normalised():
    spec = FakeSpec([Shard(-1)], (2,))

    assert utils.is_tensor_shardable((4, 4), spec) is True


def test_a_shard_dimension_outside_the_shape_is_not_shardable():
    spec = FakeSpec([Shard(2)], (2,))

    assert utils.is_tensor_shardable((4, 4), spec) is False


def test_strided_shards_require_the_split_factor():
    spec = FakeSpec([_StridedShard(0, split_factor=2)], (2,))

    assert utils.is_tensor_shardable((4,), spec) is True
    assert utils.is_tensor_shardable((3,), spec) is False


def test_replicated_specs_are_shardable():
    spec = FakeSpec([Replicate(), Partial()], (2, 2))

    assert utils.is_tensor_shardable((4, 4), spec) is True


def test_unbacked_sharding_can_be_reported_as_unknown():
    spec = FakeSpec([Shard(0)], (2,))

    assert utils.is_tensor_shardable((None,), spec) is True
    assert utils.is_tensor_shardable((None,), spec, allow_unbacked_sharding=True) is True
    assert utils.is_tensor_shardable((None,), spec, allow_unbacked_sharding=False) is False


def test_an_invalid_unbacked_flag_is_rejected():
    spec = FakeSpec([Shard(0)], (2,))

    with pytest.raises(ValueError, match="allow_unbacked_sharding"):
        utils.is_tensor_shardable((4,), spec, allow_unbacked_sharding="yes")


def test_a_positional_integer_is_treated_as_a_dimension():
    spec = FakeSpec([Shard(1)], (2,))

    assert utils.is_tensor_shardable((4, 4), spec, 0) is True


def test_even_sharding_checks_every_dimension():
    spec = FakeSpec([Shard(0)], (2,))

    assert utils.is_tensor_evenly_shardable((4, 6), spec) is True
    assert utils.is_tensor_evenly_shardable((3, 6), spec) is False


def test_even_sharding_of_one_dimension_normalises_the_dimension():
    spec = FakeSpec([Shard(1)], (2,))

    assert utils.is_tensor_evenly_shardable_on_dim((4, 6), spec, -1) is True
    assert utils.is_tensor_evenly_shardable_on_dim((4, 5), spec, 1) is False


def test_strided_sharding_divides_by_the_split_factor():
    spec = FakeSpec([_StridedShard(0, split_factor=3)], (2,))

    assert utils.is_tensor_evenly_shardable_on_dim((6,), spec, 0) is True


def test_sharded_and_partial_dimension_predicates():
    spec = FakeSpec([Shard(0), Partial("sum")], (2, 2))

    assert utils.is_tensor_dim_sharded(spec, 0) is True
    assert utils.is_tensor_dim_sharded(spec, 1) is False
    assert utils.is_tensor_partial(spec) is True
    assert utils.is_tensor_partial(FakeSpec([Replicate()], (2,))) is False


# --- broadcasting ----------------------------------------------------------


def test_broadcast_maps_align_from_the_right():
    assert utils.infer_broadcast_dims_map((2, 3, 4), (3, 4)) == (-1, 0, 1)


def test_broadcast_expands_only_singleton_dimensions():
    assert utils.infer_broadcast_dims_map((2, 3, 4), (1, 4)) == (-1, -1, 1)


def test_broadcast_input_rank_cannot_exceed_the_output():
    with pytest.raises(ValueError, match="cannot exceed"):
        utils.infer_broadcast_dims_map((4,), (2, 4))


def test_non_broadcastable_shapes_are_rejected():
    with pytest.raises(ValueError, match="not broadcastable"):
        utils.infer_broadcast_dims_map((2, 3), (2, 4))


def test_placements_follow_the_broadcast_map():
    placements = utils.map_placements_after_broadcast(
        [Shard(1), Replicate(), _StridedShard(1, split_factor=2)],
        (2, 3, 4),
        (-1, 0, 1),
    )

    assert placements == (Shard(0), Replicate(), _StridedShard(0, split_factor=2))


def test_broadcast_placements_without_a_mapping_become_replicated():
    placements = utils.map_placements_after_broadcast(
        [Shard(0), Partial("sum")], (2, 3), (-1, -1)
    )

    assert placements == (Replicate(), Partial("sum"))


# --- redistribution and strategy leaves ------------------------------------


def test_redistribution_cost_of_one_spec_is_a_number(monkeypatch):
    calls = []
    monkeypatch.setattr(
        utils, "redistribute_cost", lambda current, target: calls.append(target) or 2.5
    )
    target = object()

    assert utils.generate_redistribute_costs(object(), target) == 2.5
    assert calls == [target]


def test_redistribution_costs_of_a_strategy_are_listed(monkeypatch):
    mesh = FakeMesh((1,))
    spec = DTensorSpec(mesh, (Replicate(),), tensor_meta((2,)))
    strategy = OpStrategy([OpSpec(spec), OpSpec(spec)])
    monkeypatch.setattr(utils, "redistribute_cost", lambda current, target: 1.0)

    assert utils.generate_redistribute_costs(strategy, spec) == [1.0, 1.0]


def test_strategy_leaves_flatten_nested_containers():
    mesh = FakeMesh((1,))
    spec = DTensorSpec(mesh, (Replicate(),), tensor_meta((2,)))
    leaf = OpStrategy([OpSpec(spec)])

    assert utils._strategy_leaves(leaf) == [leaf]
    assert utils._strategy_leaves((leaf, [leaf])) == [leaf, leaf]
    assert utils._strategy_leaves({"a": leaf}) == [leaf]
    assert utils._strategy_leaves(5) == []


def test_strategy_leaves_descend_into_tuple_strategies():
    mesh = FakeMesh((1,))
    spec = DTensorSpec(mesh, (Replicate(),), tensor_meta((2,)))
    leaf = OpStrategy([OpSpec(spec)])
    tuple_strategy = TupleStrategy((leaf,))

    assert utils._strategy_leaves(tuple_strategy) == [leaf]


# --- full-mesh expansion ---------------------------------------------------


def test_expansion_builds_one_strategy_from_the_single_dim_rules():
    mesh = FakeMesh((2,))
    schema = input_strategy([Shard(0)], (4,), mesh)

    result = utils.expand_to_full_mesh_op_strategy(
        mesh, schema, [[Shard(0), Shard(0)]]
    )

    assert isinstance(result, OpStrategy)
    assert result.strategies[0].output_spec.placements == (Shard(0),)
    assert result.strategies[0].input_specs[0].placements == (Shard(0),)
    assert result.strategies[0].redistribute_cost == [[0.0]]


def test_expansion_requires_single_dim_rules():
    with pytest.raises(ValueError, match="at least one single-dimension"):
        utils.expand_to_full_mesh_op_strategy(FakeMesh((1,)), object(), [])


def test_expansion_requires_a_tensor_input():
    schema = OpSchema(args_schema=(), kwargs_schema={}, op="sum")

    with pytest.raises(ValueError, match="at least one tensor input"):
        utils.expand_to_full_mesh_op_strategy(
            FakeMesh((1,)), schema, [[Shard(0), Shard(0)]]
        )


def test_expansion_rejects_a_mixed_missing_layout():
    mesh = FakeMesh((2, 2))
    schema = input_strategy([Shard(0), Replicate()], (4, 4), mesh)

    with pytest.raises(ValueError, match="cannot mix missing layouts"):
        utils.expand_to_full_mesh_op_strategy(
            mesh,
            schema,
            [[None, Shard(0)], [Shard(0), Shard(0)]],
        )


def test_expansion_rejects_an_unresolved_placement():
    mesh = FakeMesh((2,))
    schema = input_strategy([Shard(0)], (4,), mesh)

    with pytest.raises(TypeError, match="unresolved placement"):
        utils.expand_to_full_mesh_op_strategy(mesh, schema, [[object(), Shard(0)]])


def test_expansion_requires_matching_input_counts():
    mesh = FakeMesh((2,))
    schema = input_strategy([Shard(0)], (4,), mesh)

    with pytest.raises(ValueError, match="do not match strategies"):
        utils.expand_to_full_mesh_op_strategy(mesh, schema, [[Shard(0)], [Shard(0)]])


def test_expansion_filter_can_discard_every_strategy():
    mesh = FakeMesh((2,))
    schema = input_strategy([Shard(0)], (4,), mesh)

    with pytest.raises(RuntimeError, match="no valid expanded placement strategy"):
        utils.expand_to_full_mesh_op_strategy(
            mesh,
            schema,
            [[Shard(0), Shard(0)]],
            full_mesh_strategy_filter=lambda inputs, outputs: False,
        )


def test_expansion_without_enough_elements_finds_no_strategy():
    mesh = FakeMesh((2,))
    schema = input_strategy([Shard(0)], (1,), mesh)

    with pytest.raises(RuntimeError, match="no valid expanded placement strategy"):
        utils.expand_to_full_mesh_op_strategy(mesh, schema, [[Shard(0), Shard(0)]])


def test_expansion_can_allow_uneven_sharding():
    mesh = FakeMesh((2,))
    schema = input_strategy([Shard(0)], (3,), mesh)

    result = utils.expand_to_full_mesh_op_strategy(
        mesh, schema, [[Shard(0), Shard(0)]], allow_uneven_sharding=True
    )

    assert result.strategies[0].output_spec.placements == (Shard(0),)


def test_expansion_can_return_no_output_spec():
    mesh = FakeMesh((2,))
    schema = input_strategy([Shard(0)], (4,), mesh)

    result = utils.expand_to_full_mesh_op_strategy(
        mesh, schema, [[Shard(0)]], input_index=0
    )

    assert result.strategies[0].output_specs is None


def test_expansion_supports_multiple_outputs():
    mesh = FakeMesh((2,))
    schema = input_strategy([Shard(0)], (4,), mesh)

    result = utils.expand_to_full_mesh_op_strategy(
        mesh, schema, [[Shard(0), Replicate(), Shard(0)]], input_index=2
    )

    outputs = result.strategies[0].output_specs
    assert [output.placements for output in outputs] == [(Shard(0),), (Replicate(),)]


def test_expansion_blocks_an_inplace_placement_change():
    mesh = FakeMesh((2,))
    schema = input_strategy([Shard(0)], (4,), mesh)

    with pytest.raises(RuntimeError, match="in-place placement change"):
        utils.expand_to_full_mesh_op_strategy(
            mesh, schema, [[Replicate(), Shard(0)]], inplace_op=True
        )


def test_expansion_records_missing_output_spec_as_no_strategy():
    mesh = FakeMesh((2,))
    schema = input_strategy([Shard(0)], (4,), mesh)

    with pytest.raises(RuntimeError, match="no valid expanded placement strategy"):
        utils.expand_to_full_mesh_op_strategy(mesh, schema, [[None, Shard(0)]])


def test_expansion_keeps_a_replicated_cross_mesh_input():
    mesh = FakeMesh((2,))
    other = FakeMesh((2,))
    spec = DTensorSpec(other, (Replicate(),), tensor_meta((4,)))
    schema = OpSchema(
        args_schema=(OpStrategy([OpSpec(spec)]),), kwargs_schema={}, op="sum"
    )

    result = utils.expand_to_full_mesh_op_strategy(
        mesh, schema, [[Shard(0), Shard(0)]], different_mesh_args=[0]
    )

    assert result.strategies[0].input_specs[0].mesh is other


def test_expansion_rejects_a_sharded_cross_mesh_input():
    mesh = FakeMesh((2,))
    other = FakeMesh((2,))
    spec = DTensorSpec(other, (Shard(0),), tensor_meta((4,)))
    schema = OpSchema(
        args_schema=(OpStrategy([OpSpec(spec)]),), kwargs_schema={}, op="sum"
    )

    with pytest.raises(ValueError, match="cross-mesh input must be replicated"):
        utils.expand_to_full_mesh_op_strategy(
            mesh, schema, [[Shard(0), Shard(0)]], different_mesh_args=[0]
        )


def test_expansion_ignores_out_of_range_mesh_argument_indices():
    mesh = FakeMesh((2,))
    schema = input_strategy([Shard(0)], (4,), mesh)

    result = utils.expand_to_full_mesh_op_strategy(
        mesh, schema, [[Shard(0), Shard(0)]], different_mesh_args=[5]
    )

    assert len(result.strategies) == 1


def test_expansion_names_the_operation_in_its_errors():
    mesh = FakeMesh((2,))
    schema = input_strategy([Shard(0)], (1,), mesh)

    with pytest.raises(RuntimeError, match="sum: no valid expanded placement strategy"):
        utils.expand_to_full_mesh_op_strategy(mesh, schema, [[Shard(0), Shard(0)]])
