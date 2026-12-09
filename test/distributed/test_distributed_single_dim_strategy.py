"""Expansion of one-dimensional placement rules onto a device mesh."""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._api import DTensor
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import OpSchema, OpSpec, OpStrategy, TupleStrategy
from tensorplay.distributed.tensor._ops import single_dim_strategy as strategies
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Placement,
    Replicate,
    Shard,
    _StridedShard,
)


class Mesh:
    def __init__(self, size=2):
        self._size = size

    def ndim(self):
        return 1

    def size(self, dimension):
        return self._size

    def get_group(self, *args):
        return "group"


def meta(shape=(4,)):
    return TensorMeta(shape, tuple(1 for _ in shape), tp.float32)


def spec(mesh, placement, tensor_meta=None):
    return DTensorSpec(mesh, (placement,), tensor_meta=tensor_meta)


def input_strategy(mesh, tensor_meta):
    return OpStrategy([OpSpec(output_specs=spec(mesh, Replicate(), tensor_meta))])


# --- small helpers ---------------------------------------------------------

def test_mesh_ndim_accepts_an_attribute_or_a_method():
    assert strategies._mesh_ndim(SimpleNamespace(ndim=2)) == 2
    assert strategies._mesh_ndim(Mesh()) == 1


def test_only_shard_placements_count_as_sharding():
    assert strategies._is_sharding(Shard(0)) is True
    assert strategies._is_sharding(_StridedShard(0, 2)) is True
    assert strategies._is_sharding(Replicate()) is False
    assert strategies._is_sharding(Partial()) is False
    assert strategies._is_sharding(None) is False


def test_operation_names_are_reduced_to_the_last_component():
    def add():
        pass

    assert strategies._operation_name(add) == "add"
    assert strategies._operation_name(SimpleNamespace(name="custom::add")) == "custom::add"
    assert strategies._operation_name(SimpleNamespace(name=lambda: "torch.ops.x.y")) == "y"


def test_base_operation_names_drop_the_overload():
    assert strategies._base_operation_name("pkg.ops.family.add.Tensor") == "Tensor"
    assert strategies._base_operation_name(SimpleNamespace(name="custom::add.out")) == "out"


def test_output_specs_are_collected_from_every_strategy():
    mesh = Mesh()
    first = spec(mesh, Replicate())
    second = spec(mesh, Shard(0))

    assert strategies._strategy_output_specs(OpStrategy([OpSpec(output_specs=first)])) == [first]
    assert strategies._strategy_output_specs(
        OpStrategy([OpSpec(output_specs=(first, None, second))])
    ) == [first, second]


# --- placeholders ----------------------------------------------------------

def test_a_placeholder_requires_an_integer_dimension():
    assert strategies._ShardingPlaceholder(2).dim == 2

    with pytest.raises(TypeError, match="integer"):
        strategies._ShardingPlaceholder(True)


def test_placeholders_compare_by_dimension():
    assert strategies._ShardingPlaceholder(1) == strategies._ShardingPlaceholder(1)
    assert strategies._ShardingPlaceholder(1) != strategies._ShardingPlaceholder(2)
    assert {strategies._ShardingPlaceholder(1): "value"}[strategies._ShardingPlaceholder(1)] == "value"
    assert repr(strategies._ShardingPlaceholder(3)) == "_ShardingPlaceholder(dim=3)"


def test_a_strategy_info_is_callable():
    info = strategies._SingleDimStrategyInfo(lambda operation, args, kwargs: "result")

    assert info(None, (), {}) == "result"


# --- replication insertion ------------------------------------------------

def test_a_replication_row_is_inserted_first():
    rows = [[Shard(0), Replicate()]]

    result = strategies._insert_single_dim_replication_strategy(rows, 1, 1)

    assert result == [[Replicate(), Replicate()], [Shard(0), Replicate()]]


def test_an_existing_all_replicate_row_is_kept():
    rows = [[Replicate(), Replicate()]]

    assert strategies._insert_single_dim_replication_strategy(rows, 1, 1) is rows


def test_missing_outputs_stay_missing_in_the_replication_row():
    result = strategies._insert_single_dim_replication_strategy(
        [[None, Replicate()]], 1, 1
    )

    assert result[0] == [None, Replicate()]


def test_meta_records_clear_unused_outputs():
    output_meta = meta()

    result = strategies._insert_single_dim_replication_strategy(
        [[Shard(0), Shard(1)], [Shard(1), Shard(0)]], 2, 0, [output_meta, None]
    )

    assert result[0] == [Replicate(), None]


# --- placeholder expansion -------------------------------------------------

def test_a_placeholder_expands_to_every_known_shard_kind():
    result = strategies._fill_single_dim_strategy_placeholders(
        {Shard(0)}, [[strategies._ShardingPlaceholder(1), Replicate()]]
    )

    assert result == [[Shard(1), Replicate()]]


def test_strided_placements_keep_their_split_factor():
    result = strategies._fill_single_dim_strategy_placeholders(
        {_StridedShard(0, 3)}, [[strategies._ShardingPlaceholder(1), Replicate()]]
    )

    assert result[0][0].split_factor == 3
    assert result[0][0].dim == 1


def test_plain_rows_are_passed_through():
    assert strategies._fill_single_dim_strategy_placeholders(
        set(), [[None, Replicate()]]
    ) == [[None, Replicate()]]


def test_a_malformed_row_is_rejected():
    with pytest.raises(TypeError, match="invalid single-dimension strategy"):
        strategies._fill_single_dim_strategy_placeholders(set(), [[5]])


# --- schema inspection -----------------------------------------------------

def test_placements_are_collected_from_nested_inputs():
    mesh = Mesh()
    first = spec(mesh, Shard(0))
    second = spec(mesh, Replicate())
    child = OpStrategy([OpSpec(output_specs=second)])
    schema = OpSchema(
        func=None,
        args_schema=(first, [first, {"key": TupleStrategy([child])}]),
        kwargs_schema={"other": first},
    )

    assert strategies._get_unique_placements(schema) == {Shard(0), Replicate()}


def test_tensor_inputs_are_counted_through_containers():
    mesh = Mesh()
    strategy = OpStrategy([OpSpec(output_specs=spec(mesh, Replicate()))])
    schema = OpSchema(
        func=None,
        args_schema=(strategy, [strategy, {"key": strategy}], "plain"),
        kwargs_schema={"other": strategy},
    )

    assert strategies._get_num_tensor_inputs(schema) == 4


def test_the_output_count_comes_from_the_operation_schema():
    operation = SimpleNamespace(
        _schema=SimpleNamespace(returns=[SimpleNamespace(type="Tensor"), SimpleNamespace(type="int")])
    )

    assert strategies._output_count_from_schema(OpSchema(func=operation)) == 1
    assert strategies._output_count_from_schema(OpSchema(func=object())) is None


# --- output spec construction ---------------------------------------------

def test_one_output_is_built_from_each_mesh_dimension():
    mesh = Mesh()
    output_meta = meta()

    result = strategies._build_output_specs(
        mesh, [(Replicate(),), (Shard(0),)], 1, (output_meta,)
    )

    assert isinstance(result, DTensorSpec)
    assert result.placements == (Replicate(), Shard(0))
    assert result.tensor_meta is output_meta


def test_several_outputs_are_returned_as_a_tuple():
    mesh = Mesh()
    output_meta = meta()

    result = strategies._build_output_specs(
        mesh,
        [(Replicate(), Shard(0)), (Shard(0), Replicate())],
        2,
        (output_meta, output_meta),
    )

    assert isinstance(result, tuple)
    assert [item.placements for item in result] == [
        (Replicate(), Shard(0)),
        (Shard(0), Replicate()),
    ]


def test_missing_placements_produce_missing_outputs():
    mesh = Mesh()

    result = strategies._build_output_specs(
        mesh, [(None, None), (None, None)], 2, (meta(), meta())
    )

    assert result == (None, None)


def test_at_least_one_output_is_required():
    with pytest.raises(ValueError, match="at least one output"):
        strategies._build_output_specs(Mesh(), [(Replicate(),)], 0, ())


def test_every_output_needs_metadata():
    with pytest.raises(ValueError, match="output metadata records"):
        strategies._build_output_specs(Mesh(), [(Replicate(),)], 1, ())


def test_missing_and_present_layouts_cannot_be_mixed():
    with pytest.raises(ValueError, match="mix missing and concrete"):
        strategies._build_output_specs(Mesh(), [(Replicate(),), (None,)], 1, (meta(),))


# --- prepared strategies ---------------------------------------------------

def make_strategy(rows, output_meta=None):
    return strategies._PreparedSingleDimStrategy(
        lambda operation, args, kwargs: rows,
        OpSchema(func=lambda *args: None, args_schema=(input_strategy(Mesh(), meta()),)),
        output_meta if output_meta is not None else meta(),
    )


def test_a_prepared_strategy_records_its_shape():
    prepared = make_strategy([[Replicate(), Replicate()]])

    assert prepared.num_inputs == 1
    assert prepared.num_outputs == 1
    assert prepared.output_metas == (meta(),)


def test_propagation_requires_a_matching_lookup_row():
    prepared = make_strategy([[Replicate(), Replicate()]])
    mesh = Mesh()
    input_spec = spec(mesh, Replicate(), meta())

    result = prepared.try_propagate(mesh, ((Replicate(),),), [input_spec])

    assert isinstance(result, OpStrategy)
    assert result.strategies[0].output_specs.placements == (Replicate(),)

    assert prepared.try_propagate(mesh, ((Shard(0),),), [input_spec]) is None


def test_propagation_rejects_the_wrong_number_of_inputs():
    prepared = make_strategy([[Replicate(), Replicate()]])

    assert prepared.try_propagate(Mesh(), (), []) is None


def test_allowed_sharding_and_partial_inputs_are_recorded():
    sharded = make_strategy([[Shard(0), Shard(0)]])
    partial = make_strategy([[Replicate(), Partial()]])

    assert sharded.allowed_sharding_per_input[0] == {Shard(0)}
    assert partial.allowed_partial_per_input[0] == {Partial()}


def test_a_partial_input_propagates_to_a_replicate_output():
    prepared = make_strategy([[Replicate(), Partial()]])
    mesh = Mesh()
    input_spec = spec(mesh, Replicate(), meta())

    result = prepared.try_propagate(mesh, ((Partial(),),), [input_spec])

    assert result.strategies[0].output_specs.placements == (Replicate(),)


def test_inputs_on_different_meshes_are_rejected():
    schema = OpSchema(
        func=lambda *args: None,
        args_schema=(input_strategy(Mesh(), meta()), input_strategy(Mesh(), meta())),
    )

    with pytest.raises(ValueError, match="different meshes"):
        strategies._PreparedSingleDimStrategy(
            lambda operation, args, kwargs: [[Replicate(), Replicate(), Replicate()]],
            schema,
            meta(),
        )


def test_different_meshes_can_be_allowed_by_argument():
    schema = OpSchema(
        func=lambda *args: None,
        args_schema=(input_strategy(Mesh(), meta()), input_strategy(Mesh(), meta())),
    )
    info = strategies._SingleDimStrategyInfo(
        lambda operation, args, kwargs: [[Replicate(), Replicate(), Replicate()]],
        different_mesh_args=[1],
    )

    prepared = strategies._PreparedSingleDimStrategy(info, schema, meta())

    assert prepared.remapped_different_mesh_args == [1]
    assert prepared.num_inputs == 2


def test_the_rule_width_must_match_the_outputs_and_inputs():
    with pytest.raises(ValueError, match="does not match expected"):
        strategies._PreparedSingleDimStrategy(
            lambda operation, args, kwargs: [[Replicate()]],
            OpSchema(func=lambda *args: None, args_schema=(input_strategy(Mesh(), meta()),)),
            [meta()],
        )


# --- tuple strategies ------------------------------------------------------

def test_a_tuple_strategy_is_replaced_by_the_selected_child():
    mesh = Mesh()
    child = input_strategy(mesh, meta())
    value = (TupleStrategy([child, child]), [5])

    result = strategies._replace_tuple_strategy(value, 1)

    assert result[0] is child
    assert result[1] == [5]


def test_values_without_tuple_strategies_are_unchanged():
    assert strategies._replace_tuple_strategy(5, 0) == 5


def test_the_tuple_length_is_read_from_nested_inputs():
    mesh = Mesh()
    child = input_strategy(mesh, meta())
    schema = OpSchema(func=None, args_schema=([TupleStrategy([child, child])],))

    assert strategies._tuple_strategy_length(schema) == 2
    assert strategies._tuple_strategy_length(OpSchema(func=None, args_schema=({},))) is None


def test_tuple_strategies_must_have_equal_lengths():
    mesh = Mesh()
    child = input_strategy(mesh, meta())
    schema = OpSchema(
        func=None,
        args_schema=(TupleStrategy([child, child]), TupleStrategy([child])),
    )

    with pytest.raises(ValueError, match="equal lengths"):
        strategies._tuple_strategy_length(schema)


# --- queue entries and neighbours -----------------------------------------

def test_queue_entries_order_by_cost():
    cheap = strategies._PQEntry(1.0, 0, ((Replicate(),),), [], (0.0,), (0.0,))
    costly = strategies._PQEntry(2.0, 0, ((Shard(0),),), [], (0.0,), (0.0,))

    assert cheap < costly


def test_a_replicate_can_move_to_any_allowed_shard_or_partial():
    assert strategies._get_neighbor_placements(
        {Shard(0), Shard(1)}, {Partial()}, Replicate(), (Replicate(), Replicate()), 0
    ) == [Shard(0), Shard(1), Partial()]


def test_a_shard_cannot_move_to_a_dimension_already_sharded_to_its_right():
    assert strategies._get_neighbor_placements(
        {Shard(0), Shard(1)}, {Partial()}, Shard(0), (Shard(0), Shard(0)), 0
    ) == []


def test_a_partial_moves_to_replicate_or_a_free_shard():
    neighbours = strategies._get_neighbor_placements(
        {Shard(0), Shard(1)}, {Partial()}, Partial(), (Partial(), Replicate()), 0
    )

    assert neighbours[0] == Replicate()
    assert set(neighbours[1:]) == {Shard(0), Shard(1)}


# --- communication sizes ---------------------------------------------------

def test_dtype_sizes_are_read_from_the_dtype_or_its_name():
    assert strategies._dtype_itemsize(tp.float32) == 4
    assert strategies._dtype_itemsize(tp.complex128) == 16
    assert strategies._dtype_itemsize("float64") == 8


def test_an_unknown_dtype_has_no_estimate():
    with pytest.raises(TypeError, match="cannot estimate communication size"):
        strategies._dtype_itemsize(object())


# --- registration ----------------------------------------------------------

def test_registration_requires_a_dispatcher(monkeypatch):
    monkeypatch.setattr(DTensor, "_op_dispatcher", None)

    with pytest.raises(RuntimeError, match="dispatcher is not initialized"):
        strategies.register_single_dim_strategy("op")(lambda operation, args, kwargs: [])


def test_registration_forwards_every_operation(monkeypatch):
    registered = []
    dispatcher = SimpleNamespace(
        sharding_propagator=SimpleNamespace(
            register_single_dim_op_strategy=lambda operation, info, schema_info: registered.append(
                (operation, info, schema_info)
            )
        )
    )
    monkeypatch.setattr(DTensor, "_op_dispatcher", dispatcher)

    def rule(operation, args, kwargs):
        return []

    decorated = strategies.register_single_dim_strategy(("a", "b"), allow_uneven_sharding=True)(rule)

    assert decorated is rule
    assert [entry[0] for entry in registered] == ["a", "b"]
    assert all(isinstance(entry[1], strategies._SingleDimStrategyInfo) for entry in registered)
    assert registered[0][1].allow_uneven_sharding is True


class TwoDimMesh(Mesh):
    def ndim(self):
        return 2


def test_schema_hash_distinguishes_placements():
    mesh = TwoDimMesh()
    tensor_meta = TensorMeta((8, 8), (8, 1), tp.float32)
    first = DTensorSpec(mesh, (Shard(0), Replicate()), tensor_meta)
    second = DTensorSpec(mesh, (Shard(0), Replicate()), tensor_meta)
    third = DTensorSpec(mesh, (Replicate(), Shard(1)), tensor_meta)

    schema_one = OpSchema("add", (OpStrategy([OpSpec(first)]),), {})
    schema_two = OpSchema("add", (OpStrategy([OpSpec(second)]),), {})
    schema_three = OpSchema("add", (OpStrategy([OpSpec(third)]),), {})

    assert hash(schema_one) == hash(schema_two)
    assert hash(schema_one) != hash(schema_three)


def test_unique_placements_include_keyword_tensors():
    mesh = Mesh()
    tensor_meta = meta((8, 8))
    arg_spec = DTensorSpec(mesh, (Shard(0),), tensor_meta)
    kwarg_spec = DTensorSpec(mesh, (Shard(1),), tensor_meta)
    schema = OpSchema(
        "mul.out",
        (
            OpStrategy([OpSpec(arg_spec)]),
            OpStrategy([OpSpec(arg_spec)]),
        ),
        {"out": OpStrategy([OpSpec(kwarg_spec)])},
    )

    placements = strategies._get_unique_placements(schema)

    assert Shard(0) in placements
    assert Shard(1) in placements


def test_tensor_input_count_includes_keyword_tensors():
    mesh = Mesh()
    tensor_meta = meta((8, 8))
    spec_ = DTensorSpec(mesh, (Shard(0),), tensor_meta)
    schema = OpSchema(
        "mul.out",
        (
            OpStrategy([OpSpec(spec_)]),
            OpStrategy([OpSpec(spec_)]),
        ),
        {"out": OpStrategy([OpSpec(spec_)])},
    )

    assert strategies._get_num_tensor_inputs(schema) == 3
