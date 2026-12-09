"""Placement propagation helpers: caching, metadata counts and cost choice."""

import threading
from types import SimpleNamespace

import pytest

from tensorplay.distributed.tensor import _sharding_prop as prop
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import (
    OpSchema,
    OpSpec,
    OpStrategy,
    RuntimeSchemaInfo,
)
from tensorplay.distributed.tensor.placement_types import (
    Replicate,
    Shard,
    _StridedShard,
)


class Tensor:
    pass


class Other:
    pass


def replicated():
    return DTensorSpec(None, (Replicate(),))


def sharded(dim=0):
    return DTensorSpec(None, (Shard(dim),))


def strided(dim=0, **kwargs):
    return DTensorSpec(None, (_StridedShard(dim, 2),), **kwargs)


def fake_op(return_types=None, with_schema=True):
    if return_types is None:
        return SimpleNamespace()
    returns = tuple(SimpleNamespace(type=item) for item in return_types)
    schema = SimpleNamespace(returns=returns)
    op = SimpleNamespace()
    if with_schema:
        op._schema = schema
    else:
        op._schema = None
    return op


def op_schema(op, args=()):
    return OpSchema(op, args)


# --- local cache -----------------------------------------------------------

def test_a_hashed_call_is_cached():
    calls = []
    cached = prop.LocalLRUCache(lambda value: calls.append(value) or value * 2)

    assert cached(2) == 4
    assert cached(2) == 4
    assert calls == [2]
    assert cached.cache_info().hits == 1
    assert cached.cache_info().misses == 1


def test_an_unhashable_argument_skips_the_cache():
    calls = []
    cached = prop.LocalLRUCache(lambda value: calls.append(value) or len(value))

    assert cached([1, 2]) == 2
    assert cached([1, 2]) == 2
    assert len(calls) == 2


def test_the_cache_can_be_cleared():
    calls = []
    cached = prop.LocalLRUCache(lambda: calls.append(1) or 0)

    cached()
    cached()
    cached.cache_clear()
    cached()

    assert len(calls) == 2


def test_each_thread_keeps_its_own_cache():
    calls = []
    cached = prop.LocalLRUCache(lambda: calls.append(threading.get_ident()) or 0)

    cached()
    worker = threading.Thread(target=cached)
    worker.start()
    worker.join()
    cached()

    assert len(calls) == 2


# --- count helpers ---------------------------------------------------------

def test_length_handles_none_sequences_and_scalars():
    assert prop._length(None) == 0
    assert prop._length((1, 2)) == 2
    assert prop._length([1, 2, 3]) == 3
    assert prop._length("abc") == 3
    assert prop._length(5) == 1


def test_a_single_tensor_return_expects_one_output():
    schema = op_schema(fake_op([Tensor]))

    assert prop._get_expected_num_tensor_outputs(schema) == 1
    assert prop._expected_tensor_outputs(schema) == 1


def test_several_tensor_returns_expect_one_result_each():
    schema = op_schema(fake_op([Tensor, Tensor, Tensor]))

    assert prop._get_expected_num_tensor_outputs(schema) == 3


def test_a_tensor_list_return_has_no_fixed_count():
    class TensorList:
        pass

    schema = op_schema(fake_op([TensorList]))

    assert prop._get_expected_num_tensor_outputs(schema) is None


def test_a_non_tensor_return_expects_no_outputs():
    schema = op_schema(fake_op([Other]))

    assert prop._get_expected_num_tensor_outputs(schema) == 0


def test_an_operation_without_a_schema_has_no_expected_count():
    assert prop._get_expected_num_tensor_outputs(SimpleNamespace()) is None
    assert prop._get_expected_num_tensor_outputs(fake_op([], with_schema=False)) is None


def test_an_operation_without_returns_expects_none():
    schema = op_schema(fake_op([]))

    assert prop._get_expected_num_tensor_outputs(schema) == 0


# --- metadata validation ---------------------------------------------------

def test_absent_metadata_satisfies_a_no_output_operation():
    schema = op_schema(fake_op([Other]))

    prop._validate_tensor_meta_count(schema, None)


def test_a_single_output_accepts_one_tensor_meta():
    schema = op_schema(fake_op([Tensor]))
    meta = TensorMeta((2,), (1,), "float32")

    prop._validate_tensor_meta_count(schema, meta)


def test_a_missing_output_metadata_is_rejected():
    schema = op_schema(fake_op([Tensor]))

    with pytest.raises(AssertionError, match="count mismatch"):
        prop._validate_tensor_meta_count(schema, None)


def test_extra_output_metadata_is_rejected():
    schema = op_schema(fake_op([Tensor]))
    meta = TensorMeta((2,), (1,), "float32")

    with pytest.raises(AssertionError, match="count mismatch"):
        prop._validate_tensor_meta_count(schema, [meta, meta])


def test_a_variable_output_operation_requires_a_list():
    class TensorList:
        pass

    schema = op_schema(fake_op([TensorList]))

    prop._validate_tensor_meta_count(schema, [1, 2])
    with pytest.raises(AssertionError, match="must be a list"):
        prop._validate_tensor_meta_count(schema, TensorMeta((1,), (1,), "float32"))


def test_an_unannotated_operation_skips_validation():
    schema = op_schema(fake_op([], with_schema=False))

    prop._validate_tensor_meta_count(schema, [1, 2])


# --- spec collection -------------------------------------------------------

def test_nested_specs_are_collected_in_order():
    first, second, third = replicated(), sharded(), strided()
    value = {"a": first, "b": [second, {"c": third}], "d": 1}

    assert prop._spec_leaves(value) == [first, second, third]


def test_plain_values_contribute_no_specs():
    assert prop._spec_leaves({"a": 1, "b": (2, [3])}) == []


# --- strided shard flag propagation ---------------------------------------

def test_a_strided_argument_turns_on_the_output_flag():
    schema = op_schema(len, (strided(),))
    output = strided(use_strided_shard_as_shard_order=False)
    strategy = OpStrategy([OpSpec(output)])

    prop._propagate_use_strided_shard_flag(strategy, schema)

    assert strategy.strategies[0].output_specs.use_strided_shard_as_shard_order is True


def test_a_disabling_argument_turns_off_the_output_flag():
    schema = op_schema(len, (strided(use_strided_shard_as_shard_order=False),))
    output = strided()
    strategy = OpStrategy([OpSpec(output)])

    prop._propagate_use_strided_shard_flag(strategy, schema)

    rewritten = strategy.strategies[0].output_specs
    assert rewritten.use_strided_shard_as_shard_order is False
    assert rewritten.shard_order is not None
    assert rewritten.shard_order == DTensorSpec.compute_default_shard_order(
        rewritten.placements
    )


def test_the_flag_reaches_nested_outputs_and_inputs():
    schema = op_schema(len, (strided(),))
    output = (strided(use_strided_shard_as_shard_order=False), replicated())
    inputs = (strided(use_strided_shard_as_shard_order=False), replicated())
    strategy = OpStrategy([OpSpec(output, inputs)])

    prop._propagate_use_strided_shard_flag(strategy, schema)

    selected = strategy.strategies[0]
    assert selected.output_specs[0].use_strided_shard_as_shard_order is True
    assert selected.output_specs[1] is output[1]
    assert selected.input_specs[0].use_strided_shard_as_shard_order is True
    assert selected.input_specs[1] is inputs[1]
    assert isinstance(selected.input_specs, tuple)


def test_a_matching_flag_keeps_the_spec_identity():
    schema = op_schema(len, (strided(),))
    output = strided()
    strategy = OpStrategy([OpSpec(output)])

    prop._propagate_use_strided_shard_flag(strategy, schema)

    assert strategy.strategies[0].output_specs is output


def test_any_enabling_argument_enables_the_output_flag():
    schema = op_schema(
        len, (strided(use_strided_shard_as_shard_order=False), strided())
    )
    output = strided(use_strided_shard_as_shard_order=False)
    strategy = OpStrategy([OpSpec(output)])

    prop._propagate_use_strided_shard_flag(strategy, schema)

    assert strategy.strategies[0].output_specs.use_strided_shard_as_shard_order is True


def test_a_non_strided_output_is_kept():
    schema = op_schema(len, (strided(),))
    plain = replicated()
    output = ("plain", plain)
    strategy = OpStrategy([OpSpec(output)])

    prop._propagate_use_strided_shard_flag(strategy, schema)

    assert strategy.strategies[0].output_specs[0] == "plain"
    assert strategy.strategies[0].output_specs[1] is plain


def test_without_a_strided_argument_nothing_changes():
    schema = op_schema(len, (replicated(), sharded()))
    output = strided()
    strategy = OpStrategy([OpSpec(output)])

    prop._propagate_use_strided_shard_flag(strategy, schema)

    assert strategy.strategies[0].output_specs is output


# --- formatting ------------------------------------------------------------

def test_specs_are_formatted_recursively():
    value = (replicated(), [sharded()], 3)

    formatted = prop._format_spec(value)

    assert formatted[0] == str(replicated())
    assert formatted[1] == [str(sharded())]
    assert formatted[2] == 3


def test_the_hinting_log_names_the_selected_strategy():
    input_spec = replicated()
    schema = op_schema(len, (input_spec,))
    strategy = OpSpec(replicated(), (input_spec,))

    message = prop._format_unbacked_hinting_log(
        schema, [strategy], 0, {"n": 4}
    )

    assert "selected strategy" in message
    assert str(replicated()) in message
    assert "using symbolic hints: {'n': 4}" in message


def test_the_hinting_log_copes_without_input_specs():
    schema = op_schema(len, (replicated(),))
    strategy = OpSpec(replicated())

    message = prop._format_unbacked_hinting_log(schema, [strategy], 0, {})

    assert "None ->" in message


# --- redistribute cost selection ------------------------------------------

def test_the_cheapest_strategy_wins():
    strategies = [OpSpec(replicated()), OpSpec(sharded())]

    assert prop._select_min_redistribute_cost([3.0, 1.0], strategies) == 1


def test_a_tie_selects_the_earlier_strategy():
    strategies = [OpSpec(replicated()), OpSpec(sharded())]

    assert prop._select_min_redistribute_cost([1.0, 1.0], strategies) == 0


def test_cost_and_strategy_counts_must_match():
    with pytest.raises(ValueError, match="must match"):
        prop._select_min_redistribute_cost([1.0], [])
    with pytest.raises(ValueError, match="must match"):
        prop._select_min_redistribute_cost([], [OpSpec(replicated())])


# --- strategy choice -------------------------------------------------------

def test_an_empty_strategy_cannot_be_selected():
    with pytest.raises(ValueError, match="no choices"):
        prop._select_min_cost_strategy(OpStrategy([]))


def test_a_single_strategy_is_returned_directly():
    only = OpSpec(replicated())

    assert prop._select_min_cost_strategy(OpStrategy([only])) is only


def test_missing_costs_are_rejected():
    strategy = OpStrategy([OpSpec(replicated()), OpSpec(replicated())])

    with pytest.raises(AssertionError, match="costs are required"):
        prop._select_min_cost_strategy(strategy)


def test_the_most_negative_cost_wins():
    cheap = OpSpec(replicated(), redistribute_cost=[[-1.0]])
    cheaper = OpSpec(sharded(), redistribute_cost=[[-5.0]])
    strategy = OpStrategy([cheap, cheaper])

    assert prop._select_min_cost_strategy(strategy) is cheaper


def test_a_zero_cost_match_beats_a_zero_cost_mismatch():
    current = OpSchema(len, (sharded(),))
    mismatch = OpSpec(replicated(), (replicated(),), redistribute_cost=[[0.0]])
    match = OpSpec(sharded(), (sharded(),), redistribute_cost=[[0.0]])
    strategy = OpStrategy([mismatch, match])

    assert prop._select_min_cost_strategy(strategy, current) is match


def test_a_zero_cost_mismatch_is_used_when_nothing_matches():
    current = OpSchema(len, (replicated(),))
    mismatch = OpSpec(sharded(), (sharded(),), redistribute_cost=[[0.0]])
    positive = OpSpec(replicated(), (replicated(),), redistribute_cost=[[1.0]])
    strategy = OpStrategy([positive, mismatch])

    assert prop._select_min_cost_strategy(strategy, current) is mismatch


def test_positive_costs_fall_back_to_the_minimum():
    first = OpSpec(replicated(), redistribute_cost=[[2.0]])
    second = OpSpec(sharded(), redistribute_cost=[[1.0]])
    strategy = OpStrategy([first, second])

    assert prop._select_min_cost_strategy(strategy) is second


def test_zero_costs_without_a_schema_pick_the_first():
    first = OpSpec(replicated(), redistribute_cost=[[0.0]])
    second = OpSpec(sharded(), redistribute_cost=[[0.0]])
    strategy = OpStrategy([first, second])

    assert prop._select_min_cost_strategy(strategy) is first


# --- schema equality -------------------------------------------------------

def test_schema_equality_checks_nested_spec_lists():
    spec = DTensorSpec(mesh=None, placements=(), tensor_meta=None)
    shorter = OpSchema(op=None, args_schema=(spec, [spec]), kwargs_schema={})
    longer = OpSchema(op=None, args_schema=(spec, [spec, spec]), kwargs_schema={})

    assert shorter != longer
    assert hash(shorter) != hash(longer)


def test_schema_equality_respects_static_arguments_and_kwargs():
    def schemas(static_arg, static_kwarg):
        spec = DTensorSpec(mesh=None, placements=(), tensor_meta=None)
        info = RuntimeSchemaInfo(static_argnum=2, static_kwargkey=["statickwarg"])
        return [
            (False, False, None),
            (True, False, RuntimeSchemaInfo(static_argnum=2)),
            (False, True, RuntimeSchemaInfo(static_kwargkey=["statickwarg"])),
            (True, True, info),
        ], OpSchema(
            op=None,
            args_schema=(spec, 1, static_arg),
            kwargs_schema={"ignored": 7, "statickwarg": static_kwarg},
        )

    variants, _ = schemas(1, 2)
    for has_arg, has_kwarg, info in variants:
        lhs = OpSchema(
            op=None,
            args_schema=(DTensorSpec(mesh=None, placements=(), tensor_meta=None), 1, 1),
            kwargs_schema={"ignored": 7, "statickwarg": 2},
            schema_info=info,
        )
        same = OpSchema(
            op=None,
            args_schema=(DTensorSpec(mesh=None, placements=(), tensor_meta=None), 99, 1),
            kwargs_schema={"ignored": 8, "statickwarg": 2},
            schema_info=info,
        )
        assert lhs == same

        changed_arg = OpSchema(
            op=None,
            args_schema=(DTensorSpec(mesh=None, placements=(), tensor_meta=None), 1, 3),
            kwargs_schema={"ignored": 7, "statickwarg": 2},
            schema_info=info,
        )
        assert (lhs == changed_arg) is (not has_arg)

        changed_kwarg = OpSchema(
            op=None,
            args_schema=(DTensorSpec(mesh=None, placements=(), tensor_meta=None), 1, 1),
            kwargs_schema={"ignored": 7, "statickwarg": 4},
            schema_info=info,
        )
        assert (lhs == changed_kwarg) is (not has_kwarg)


def test_schema_comparison_key_is_available_after_construction():
    schema = OpSchema(
        op=None,
        args_schema=(DTensorSpec(mesh=None, placements=(), tensor_meta=None), 1),
        kwargs_schema={},
    )

    assert schema._comparison_key is not None
    first = schema._comparison_key
    assert hash(schema) == hash((schema.func, first))
