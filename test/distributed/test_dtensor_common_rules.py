"""Placement propagation for elementwise and Einstein-style operations."""

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import OpSchema
from tensorplay.distributed.tensor._ops import _common_rules
from tensorplay.distributed.tensor.placement_types import Partial, Replicate, Shard


@pytest.fixture(autouse=True)
def _mesh(single_rank_group):
    return init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))


def mesh():
    return init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))


def spec(placements, shape=(3, 4)):
    stride = (shape[1], 1)
    return DTensorSpec(
        mesh(),
        tuple(placements),
        tensor_meta=TensorMeta(shape, stride, tp.float32),
    )


def identity(*values):
    return values


def operation(*inputs):
    return OpSchema(identity, tuple(inputs), {})


# --- helpers ---------------------------------------------------------------


def test_a_character_is_replaced_at_one_index():
    assert _common_rules._replace_char_in_str("abc", "x", 1) == "axc"
    assert _common_rules._replace_char_in_str("abc", "x", 0) == "xbc"


def test_specs_are_collected_from_arguments_and_keywords():
    first = spec([Replicate()])
    second = spec([Shard(0)])
    third = spec([Shard(1)])

    schema = OpSchema(identity, (first, second), {"third": third})

    assert _common_rules._schema_specs(schema) == (first, second, third)


def test_specs_nested_inside_an_argument_sequence_are_not_collected():
    # Argument specs are only taken from the top level of the argument tuple;
    # a specification buried in a nested list is invisible to the rule.
    first = spec([Replicate()])
    nested = spec([Shard(0)])
    schema = OpSchema(identity, (first, [nested]), {})

    assert _common_rules._schema_specs(schema) == (first,)


def test_the_equation_and_schema_may_be_passed_in_either_order():
    schema = operation(spec([Replicate()]))

    first = _common_rules._parse_einop_call("i->i", schema)
    second = _common_rules._parse_einop_call(schema, "i->i")

    assert first == ("i->i", schema)
    assert second == ("i->i", schema)


def test_parsing_rejects_missing_parts():
    schema = operation(spec([Replicate()]))

    with pytest.raises(TypeError, match="operation schema"):
        _common_rules._parse_einop_call("i->i", None)
    with pytest.raises(TypeError, match="einsum equation"):
        _common_rules._parse_einop_call(schema, None)


# --- pointwise rule --------------------------------------------------------


def test_replicated_inputs_stay_replicated():
    result = _common_rules.pointwise_rule(
        operation(spec([Replicate()]), spec([Replicate()]))
    )

    assert result.output_spec.placements == (Replicate(),)
    assert result.needs_redistribute is False


def test_matching_sharding_is_propagated():
    result = _common_rules.pointwise_rule(
        operation(spec([Shard(0)]), spec([Shard(0)]))
    )

    assert result.output_spec.placements == (Shard(0),)
    assert result.needs_redistribute is False


def test_mismatched_sharding_suggests_one_layout():
    result = _common_rules.pointwise_rule(
        operation(spec([Shard(0)]), spec([Shard(1)]))
    )

    assert result.output_spec is None
    assert result.needs_redistribute is True
    assert [
        entry.placements for entry in result.redistribute_schema.args_schema
    ] == [(Shard(0),), (Shard(0),)]


@pytest.mark.parametrize(
    "placements",
    [
        [Partial("sum"), Partial("sum")],
        [Partial("sum"), Replicate()],
        [Replicate(), Partial("sum")],
    ],
)
def test_partial_inputs_are_reduced_to_replicate(placements):
    result = _common_rules.pointwise_rule(
        operation(spec([placements[0]]), spec([placements[1]]))
    )

    assert result.output_spec is None
    assert result.needs_redistribute is True
    assert [
        entry.placements for entry in result.redistribute_schema.args_schema
    ] == [(Replicate(),), (Replicate(),)]


def test_a_linear_operation_stays_partial():
    result = _common_rules.pointwise_rule(
        operation(spec([Partial("sum")]), spec([Partial("sum")])), linearity=True
    )

    assert result.output_spec.placements == (Partial("sum"),)
    assert result.needs_redistribute is False


def test_linearity_requires_every_input_to_be_partial():
    result = _common_rules.pointwise_rule(
        operation(spec([Partial("sum")]), spec([Replicate()])), linearity=True
    )

    assert result.output_spec is None
    assert result.needs_redistribute is True


# --- einop rule ------------------------------------------------------------


def test_an_elementwise_equation_keeps_replication():
    result = _common_rules.einop_rule(
        "ij,ij->ij", operation(spec([Replicate()]), spec([Replicate()]))
    )

    assert result.output_spec.placements == (Replicate(),)
    assert result.needs_redistribute is False


def test_the_schema_and_equation_can_be_swapped():
    result = _common_rules.einop_rule(
        operation(spec([Replicate()]), spec([Replicate()])), "ij,ij->ij"
    )

    assert result.output_spec.placements == (Replicate(),)


def test_a_replicated_matmul_stays_replicated():
    result = _common_rules.einop_rule(
        "ij,jk->ik",
        operation(spec([Replicate()], (3, 4)), spec([Replicate()], (4, 5))),
    )

    assert result.output_spec.placements == (Replicate(),)


def test_a_contracted_shard_becomes_partial():
    result = _common_rules.einop_rule(
        "ij,jk->ik",
        operation(spec([Shard(1)], (3, 4)), spec([Shard(0)], (4, 5))),
    )

    assert result.output_spec.placements == (Partial("sum"),)
    assert result.needs_redistribute is False


def test_a_unary_equation_propagates_the_shard():
    result = _common_rules.einop_rule("ij->ij", operation(spec([Shard(0)])))

    assert result.output_spec.placements == (Shard(0),)


def test_an_enforced_sharding_requests_a_redistribution():
    result = _common_rules.einop_rule(
        "ij,ij->ij",
        operation(spec([Replicate()]), spec([Replicate()])),
        enforce_sharding={"i": 0},
    )

    assert result.output_spec is None
    assert [
        entry.placements for entry in result.redistribute_schema.args_schema
    ] == [(Shard(0),), (Shard(0),)]


def test_an_enforced_sharding_beyond_the_mesh_rank_is_not_validated():
    # The suggestion builder indexes the placement list directly.
    with pytest.raises(IndexError):
        _common_rules.einop_rule(
            "ij,ij->ij",
            operation(spec([Replicate()]), spec([Replicate()])),
            enforce_sharding={"i": 1},
        )


def test_only_one_output_expression_is_supported():
    with pytest.raises(ValueError, match="one output expression"):
        _common_rules.einop_rule(
            "ij,ij->ij,ij",
            operation(spec([Replicate()]), spec([Replicate()])),
        )


def test_the_input_count_must_match_the_equation():
    with pytest.raises(ValueError, match="does not match"):
        _common_rules.einop_rule(
            "ij,ij,jk->ij",
            operation(spec([Replicate()]), spec([Replicate()])),
        )


def test_an_equation_without_distributed_inputs_is_rejected():
    with pytest.raises(ValueError, match="distributed input count"):
        _common_rules.einop_rule("ij,ij->ij", OpSchema(identity, (1, 2), {}))
